"""在 AutoDL 单卡上训练多轮 SQL Agent，默认试跑一步。"""

import argparse
import json
import os
import shlex
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path

from agent.sql_agent import agent_prompt_ids
from model_inference import MODEL_DIR, PROJECT_DIR
from reward import database_path
from sql_executor import execute_sql
from train_grpo import DATA_DIR, SEED, build_command, run_training_process


AGENT_CONFIG = PROJECT_DIR / "configs/agent.yaml"


def prepare_data(source, destination, tokenizer, args, *, validation=False, rlve=False, cache_gold=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from omegaconf import OmegaConf

    table = pq.read_table(source)
    rows = table.to_pylist()
    if rlve:
        from sql_curriculum import add_exercises
        add_exercises(rows, DATA_DIR / "train_databases", args.rlve_seed)
        table = pa.Table.from_pylist(rows)
    max_explorations = OmegaConf.load(AGENT_CONFIG)[0].max_explorations
    excluded = Counter()

    # 同一模板换参数后常对应相同的对照查询，避免反复启动 SQL 子进程。
    @lru_cache(maxsize=32)
    def control(db, sql):
        return execute_sql(db, sql)

    def check(row):
        sample_id = row["extra_info"]["index"]
        [message] = row["prompt"]
        question = message["content"]
        if validation and row["agent_name"] == "single_turn_agent":
            _, marker, question = question.replace("\r\n", "\n").rpartition("\nQuestion:\n")
            if not marker:
                raise ValueError(f"验证题 {sample_id} 缺少 Question 段")
        elif row["agent_name"] != "sql_agent":
            raise ValueError(f"样本 {sample_id} 需要 sql_agent 数据格式")
        if row["data_source"] != "text2sql" or message["role"] != "user" or not question.strip():
            raise ValueError(f"样本 {sample_id} 缺少有效用户问题")
        if len(agent_prompt_ids(question.strip(), tokenizer, max_explorations)) > args.max_prompt_tokens:
            return row, "prompt_too_long"
        db = database_path(row["extra_info"]["db_id"])
        gold = execute_sql(db, row["reward_model"]["ground_truth"])
        if gold["status"] in {"db_not_found", "executor_error"}:
            raise RuntimeError(f"样本 {sample_id} 的标准 SQL 无法检查：{gold['error']}")
        if cache_gold and gold["status"] == "ok":
            from dapo_data import pack_gold, quality, template_id
            info = row["extra_info"]
            info.setdefault("env", "bird")
            info.setdefault("level", 0)
            info.setdefault("lookup_targets", "[]")
            sql = row["reward_model"]["ground_truth"]
            if rlve and not validation and info["env"] == "bird":
                from lookup_reward import bird_lookup_targets
                info["lookup_targets"] = json.dumps(bird_lookup_targets(sql, question), ensure_ascii=False)
            status = "original" if info["env"] == "bird" else quality(
                info, sql, gold, lambda probe: control(db, probe))
            info.update(gold=pack_gold(gold), template=template_id(info, sql), quality=status)
        row["agent_name"] = "sql_agent"
        row["prompt"] = [{"role": "user", "content": question.strip()}]
        return row, None if gold["status"] == "ok" else f"gold_{gold['status']}"

    target = args.val_samples if validation else args.steps * args.batch_size if args.steps else len(rows)
    kept = []
    pending = iter(rows)
    with ThreadPoolExecutor(max_workers=args.reward_workers) as pool:
        while len(kept) < target:
            batch = list(islice(pending, min(args.reward_workers, target - len(kept))))
            if not batch:
                break
            for row, reason in pool.map(check, batch):
                if reason is None:
                    kept.append(row)
                else:
                    excluded[reason] += 1
    minimum = 1 if validation else target if args.steps else args.batch_size
    if len(kept) < minimum:
        raise ValueError(f"{source} 只有 {len(kept)} 条可用样本，至少需要 {minimum} 条")
    if rlve and cache_gold:
        from dapo_data import curate, separate
        kept, held = separate(curate(kept, args.rlve_seed, excluded))
        pq.write_table(pa.Table.from_pylist(held), destination.with_name("special.parquet"))
    pq.write_table(pa.Table.from_pylist(kept, schema=None if cache_gold else table.schema), destination)
    return f"{source.name} 保留 {len(kept)} 条，跳过 {dict(excluded)}"


def build_agent_command(args, train_file, val_file):
    command = build_command(args, train_file, val_file)
    overrides = {
        "data.train_batch_size": args.batch_size,
        "data.dataloader_num_workers": args.dataloader_workers,
        "data.val_max_samples": -1,
        "data.return_raw_chat": "true",
        "actor_rollout_ref.actor.ppo_mini_batch_size": args.batch_size,
        "actor_rollout_ref.rollout.n": args.rollouts,
        "actor_rollout_ref.rollout.temperature": args.temperature,
        "actor_rollout_ref.rollout.mode": "async",
        "actor_rollout_ref.rollout.max_num_seqs": args.max_num_seqs,
        # 让 vLLM 选择捕获尺寸，避免 verl 0.6.1 将列表作为单个 CLI 参数传入。
        "actor_rollout_ref.rollout.cudagraph_capture_sizes": "null",
        "actor_rollout_ref.rollout.multi_turn.enable": "true",
        "actor_rollout_ref.rollout.agent.default_agent_loop": "sql_agent",
        "actor_rollout_ref.rollout.agent.agent_loop_config_path": json.dumps(str(AGENT_CONFIG), ensure_ascii=False),
        "actor_rollout_ref.rollout.agent.num_workers": 1,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 0,
        "actor_rollout_ref.rollout.val_kwargs.top_p": 1,
        "reward_model.reward_manager": "naive",
        "trainer.project_name": "sql_agent_grpo",
        "trainer.balance_batch": "true",
        "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH": json.dumps(str(PROJECT_DIR), ensure_ascii=False),
        "++ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS": '"1"',
    }
    existing = [item for item in command[4:] if item.split("=", 1)[0] not in overrides
                and not item.startswith(("custom_reward_function.", "+reward_model.reward_kwargs."))]
    return [*command[:2], "-c", "from verl_loop import launch_verl; launch_verl()", *existing,
            *(f"{key}={value}" for key, value in overrides.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR, help="基座或已合并的 SFT 权重")
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train_multi_turn.parquet")
    parser.add_argument("--val-file", type=Path, default=DATA_DIR / "val.parquet")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs/grpo/multi_turn")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, default=1)
    budget.add_argument("--full-epoch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0, help="训练 rollout 的采样温度")
    parser.add_argument("--dataloader-workers", type=int, default=0)
    parser.add_argument("--max-num-seqs", type=int, default=16, help="vLLM 同时调度的序列数")
    parser.add_argument("--enforce-eager", action="store_true", help="发生 CUDA Graph 兼容或显存问题时使用")
    parser.add_argument("--reward-workers", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-response-tokens", type=int, default=12288)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--val-samples", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=-1, help="checkpoint 保存间隔，默认 -1 关闭保存")
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(oom_retries=0, keep_checkpoints=2)
    args = parser.parse_args()
    if (min(args.steps, args.batch_size, args.reward_workers, args.max_prompt_tokens,
            args.max_response_tokens, args.val_samples, args.max_num_seqs) < 1
            or args.rollouts < 2 or args.dataloader_workers < 0
            or args.eval_every < 0 or not 0 < args.gpu_memory_utilization < 1
            or not 0 < args.learning_rate < float("inf")):
        parser.error("参数无效：请检查训练数量、token 预算、学习率和显存比例，GRPO 每题至少采样两条")
    if args.save_every != -1 and args.save_every < 1:
        parser.error("--save-every 必须为 -1 或正整数")
    if not 0 < args.temperature < float("inf"):
        parser.error("--temperature 必须为有限正数")
    if args.full_epoch:
        args.steps = None
    for name in ("model_dir", "train_file", "val_file", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    train_file = args.output_dir / "train_filtered.parquet"
    val_file = args.output_dir / "val_filtered.parquet"
    command = build_agent_command(args, train_file, val_file)
    if args.dry_run:
        print(shlex.join(command))
        return

    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    from transformers import AutoConfig, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "请在 AutoDL CUDA 环境运行训练\n")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.exit(1, f"输出目录已有内容，请更换 --output-dir：{args.output_dir}\n")
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if args.max_prompt_tokens + args.max_response_tokens > config.max_position_embeddings:
        parser.error("输入和响应预算之和超过模型上下文")
    prompt = agent_prompt_ids("List the tables.", tokenizer, 8)
    if not tokenizer.decode(prompt, skip_special_tokens=False).rstrip().endswith("<think>"):
        parser.error("请使用 Qwen3 Thinking 模型的 tokenizer")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "train.log").open("x", encoding="utf-8", buffering=1) as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        report("正在检查多轮输入和标准 SQL……")
        report(prepare_data(args.train_file, train_file, tokenizer, args))
        report(prepare_data(args.val_file, val_file, tokenizer, args, validation=True))
        report(shlex.join(command))
        try:
            run_training_process(args, command, log, report)
        except subprocess.CalledProcessError as error:
            parser.exit(error.returncode, f"verl 退出，退出码 {error.returncode}，详见 train.log\n")


if __name__ == "__main__":
    main()
