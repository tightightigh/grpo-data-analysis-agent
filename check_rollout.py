"""从单轮 GRPO 训练集抽题，统计每题 4 个回答的执行奖励。"""

import argparse
import json
import random
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import pyarrow.parquet as pq

from model_inference import InputLimitError, MODEL_DIR, PROJECT_DIR, save_json
from model_inference_vllm import VLLMModel, lora_rank_limit
from reward import database_path, score_generation
from sql_executor import execute_sql


ROLLOUTS = 4
MERGED_MODEL_DIR = PROJECT_DIR / "outputs/sft/reasoning_2000_export/merged"


def select_questions(args, runner):
    rows = pq.read_table(args.data_file).to_pylist()
    random.Random(args.seed).shuffle(rows)
    selected = []
    excluded = Counter()
    for row in rows:
        messages = row["prompt"]
        if row["agent_name"] != "single_turn_agent" or len(messages) != 1 or messages[0]["role"] != "user":
            raise ValueError("请用 prepare_grpo.py 生成的单轮训练 Parquet")
        info = row["extra_info"]
        db_path = database_path(info["db_id"], args.db_root)
        try:
            inputs = runner.prepare_inputs(messages[0]["content"])
        except InputLimitError:
            excluded["prompt_too_long"] += 1
            continue
        gold_sql = row["reward_model"]["ground_truth"]
        gold = execute_sql(db_path, gold_sql, timeout_seconds=args.timeout_seconds, max_rows=args.max_rows)
        if gold["status"] in {"db_not_found", "executor_error"}:
            raise RuntimeError(f"无法校验样本 {info['index']}：{gold['error']}")
        if gold["status"] != "ok":
            excluded[f"gold_{gold['status']}"] += 1
            continue
        selected.append((info, db_path, gold_sql, inputs))
        if len(selected) == args.limit:
            return selected, dict(excluded)
    raise ValueError(f"需要 {args.limit} 道可评分的题，只找到 {len(selected)} 道")


def summarize(groups):
    all_results = [result for group in groups.values() for result in group]
    valid_groups = [group for group in groups.values()
                    if len(group) == ROLLOUTS and all(item["reward"] is not None for item in group)]
    counts = Counter(sum(item["reward"] for item in group) for group in valid_groups)
    rewards = [item["reward"] for item in all_results if item["reward"] is not None]
    mixed = sum(counts[k] for k in range(1, ROLLOUTS))
    return {
        "questions": len(groups),
        "rollouts": len(all_results),
        "scored_rollouts": len(rewards),
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "scored_groups": len(valid_groups),
        "unscored_groups": len(groups) - len(valid_groups),
        "groups_by_number_correct": {str(k): counts[k] for k in range(ROLLOUTS + 1)},
        "all_wrong_groups": counts[0],
        "all_correct_groups": counts[ROLLOUTS],
        "mixed_reward_groups": mixed,
        "mixed_reward_rate": mixed / len(valid_groups) if valid_groups else None,
        "pass_at_4": (len(valid_groups) - counts[0]) / len(valid_groups) if valid_groups else None,
        "truncated_rollouts": sum(item["finish_reason"] == "length_limit" for item in all_results),
        "status_counts": dict(Counter(item["status"] for item in all_results)),
        "sql_status_counts": dict(Counter(item["sql_status"] for item in all_results if item["sql_status"])),
    }


def run(args):
    if (args.output_dir / "rollouts.jsonl").exists() or (args.output_dir / "summary.json").exists():
        raise FileExistsError("输出目录已有实验记录，请指定其他 --output-dir")
    adapter_dir = args.adapter_dir
    lora_options = {}
    if adapter_dir is not None:
        lora_options = {"adapter_dir": adapter_dir, "max_lora_rank": lora_rank_limit(adapter_dir)}
        print(f"基座模型：{args.model_dir}，LoRA：{adapter_dir}", flush=True)
    runner = VLLMModel(args)
    print(f"正在选择 {args.limit} 道标准 SQL 可执行的训练题……", flush=True)
    questions, excluded = select_questions(args, runner)
    # 每次采样用独立请求 ID，复用 vLLM 入口按 seed + 请求 ID 设种子的逻辑。
    encoded = {index * ROLLOUTS + attempt: inputs
               for index, (_, _, _, inputs) in enumerate(questions) for attempt in range(ROLLOUTS)}
    runner.load_model(**lora_options)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    print(f"正在生成 {len(questions)} 道题 × {ROLLOUTS} 次，共 {len(encoded)} 条……", flush=True)
    with (args.output_dir / "rollouts.jsonl").open("x", encoding="utf-8") as output:
        with closing(runner.stream_generations(encoded, encoded)) as stream:
            for count, (request_id, generation) in enumerate(stream, 1):
                index, attempt = divmod(request_id, ROLLOUTS)
                info, db_path, gold_sql, _ = questions[index]
                result = score_generation(db_path, generation, gold_sql, args.timeout_seconds, args.max_rows)
                record = {
                    "sample_id": info["index"], "db_id": info["db_id"], "attempt": attempt + 1,
                    "sample_seed": generation["sample_seed"], "finish_reason": generation["finish_reason"],
                    "generated_tokens": generation["generated_tokens"], "content": generation["content"],
                    **result,
                }
                groups[index].append(record)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()
                if count % 20 == 0 or count == len(encoded):
                    print(f"已完成 {count}/{len(encoded)} 条", flush=True)
    summary = {
        "config": {
            "model_dir": str(args.model_dir), "data_file": str(args.data_file), "seed": args.seed,
            "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
            "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
            "max_prompt_tokens": args.max_prompt_tokens, "max_new_tokens": args.max_new_tokens,
            "timeout_seconds": args.timeout_seconds, "max_rows": args.max_rows,
            "sample_ids": [info["index"] for info, _, _, _ in questions],
        },
        "excluded_questions_by_status": excluded,
        **summarize(groups),
    }
    save_json(args.output_dir / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path,
                        default=PROJECT_DIR / "data/bird/train/train_single_turn.parquet")
    parser.add_argument("--model-dir", type=Path,
                        help="完整模型目录，使用 --adapter-dir 时填写训练所用的基座模型目录")
    parser.add_argument("--adapter-dir", type=Path,
                        help="包含 adapter_config.json 和 adapter_model.safetensors 的 LoRA 目录")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/grpo/rollout_100x4")
    parser.add_argument("--db-root", type=Path, help="训练数据库根目录，默认使用项目的 BIRD train_databases")
    parser.add_argument("--limit", type=int, default=100, help="抽取的题数，每题固定采样 4 次")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-prompt-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.set_defaults(do_sample=True, temperature=0.8, top_p=0.95, top_k=0,
                        timeout_seconds=5.0, max_rows=10_000, max_num_batched_tokens=8192,
                        enforce_eager=False)
    args = parser.parse_args()
    if args.adapter_dir is not None:
        args.adapter_dir = args.adapter_dir.resolve()
    default_model = MODEL_DIR if args.adapter_dir is not None else MERGED_MODEL_DIR
    args.model_dir = (args.model_dir or default_model).resolve()
    if min(args.limit, args.max_num_seqs, args.max_prompt_tokens, args.max_new_tokens) <= 0:
        parser.error("题数、并发数和 token 上限必须大于 0")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization 必须在 (0, 1) 内")
    try:
        run(args)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
