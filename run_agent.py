"""在 AutoDL 上运行 Qwen3 Thinking 多轮 SQL Agent 或批量评估。"""

import argparse
import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

from agent.sql_agent import DEFAULT_MAX_TURN_TOKENS, agent_session
from agent.tools import SQLTools
from agent.sql_agent import behavior
from lookup_reward import evaluation_lookup
from model_inference import DATASETS, MODEL_DIR, PROJECT_DIR, file_digest, save_json
from model_inference_vllm import VLLMModel, lora_rank_limit
from reward import database_path, score_generation


DEFAULT_DATA = DATASETS["train"][1].parent / "train_multi_turn.parquet"
DEFAULT_ADAPTER = PROJECT_DIR / "models/SFT/adapter"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-id", type=int, help="Parquet 中 extra_info.index 的值")
    selection.add_argument("--limit", type=int, help="按 Parquet 顺序评估前 N 道题")
    parser.add_argument("--db-root", type=Path, default=DATASETS["train"][1])
    parser.add_argument("--model-dir", type=Path, help="本地模型目录，指定后默认按合并权重加载")
    parser.add_argument("--adapter-dir", type=Path, help="显式加载指定的 LoRA")
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-turn-tokens", type=int, default=DEFAULT_MAX_TURN_TOKENS)
    parser.add_argument("--max-response-tokens", type=int, default=12288)
    parser.add_argument("--max-explorations", type=int, default=8, help="最终提交轮之前的探索上限")
    parser.add_argument("--concurrency", type=int, default=48, help="同时进行的题目数")
    parser.add_argument("--sql-workers", type=int, default=4, help="工具执行和评分线程数")
    parser.add_argument("--enforce-eager", action="store_true", help="关闭 CUDA Graph")
    parser.add_argument("--resume", action="store_true", help="续跑同一目录的批量评测")
    parser.add_argument("--verbose", action="store_true", help="输出完整的逐轮记录")
    parser.add_argument("--output-dir", type=Path, help="批量评测输出目录，默认在 outputs/agent 下新建")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.max_prompt_tokens, args.max_turn_tokens, args.max_response_tokens) <= 0:
        parser.error("token 上限必须大于 0")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0")
    if min(args.max_explorations, args.concurrency, args.sql_workers) <= 0:
        parser.error("探索次数、并发数和 SQL 线程数必须大于 0")
    if args.output_dir is not None and args.limit is None:
        parser.error("--output-dir 需要配合 --limit 使用")
    if args.resume and (args.limit is None or args.output_dir is None):
        parser.error("--resume 需要同时指定 --limit 和 --output-dir")
    if args.model_dir is None:
        args.model_dir = MODEL_DIR
        args.adapter_dir = args.adapter_dir or DEFAULT_ADAPTER
    args.model_dir = args.model_dir.resolve()
    if args.adapter_dir is not None:
        args.adapter_dir = args.adapter_dir.resolve()

    # vLLM 的上下文容量要覆盖整条轨迹。每轮上限由 Agent 传入。
    args.max_new_tokens = args.max_response_tokens
    args.max_num_seqs = min(args.concurrency, args.limit or 1)
    args.max_num_batched_tokens = max(args.max_num_seqs, args.max_prompt_tokens + args.max_response_tokens)
    args.gpu_memory_utilization = 0.85
    args.do_sample, args.temperature, args.top_p, args.top_k = True, 0.6, 0.95, 20
    return args


def load_samples(path, sample_id, limit):
    import pyarrow.parquet as pq

    columns = ["agent_name", "prompt", "extra_info"]
    if limit is not None:
        columns.append("reward_model")
    rows = pq.read_table(path, columns=columns).to_pylist()
    samples = []
    for row in rows:
        info = row["extra_info"]
        if sample_id is not None and info["index"] != sample_id:
            continue
        messages = row["prompt"]
        if (row["agent_name"] != "sql_agent" or len(messages) != 1
                or messages[0]["role"] != "user" or not messages[0]["content"].strip()):
            raise ValueError("样本必须使用 sql_agent 格式，prompt 只包含一条用户问题。")
        gold_sql = row["reward_model"]["ground_truth"] if limit is not None else None
        samples.append((info["index"], info["db_id"], messages[0]["content"], gold_sql))
        if len(samples) == (limit or 1):
            break
    if not samples:
        raise ValueError(f"未找到样本 {sample_id!r}，请检查 {path}。")
    if limit is not None and len(samples) < limit:
        raise ValueError(f"{path} 只有 {len(samples)} 条样本，无法评估 {limit} 道题。")
    return samples


def print_turn(record):
    action = record["action"]
    action_text = (
        f'{action["name"]}({json.dumps(action["arguments"], ensure_ascii=False)})'
        if action else "无有效动作"
    )
    print(f'\n第 {record["turn"]} 轮 · {record["generated_tokens"]} tokens · {action_text}')
    if not record["thinking_complete"]:
        print("思考未结束，未生成 </think>。")
    print("逐轮记录", json.dumps(record, ensure_ascii=False), flush=True)


def run_samples(args, samples, model):
    """持续提交就绪的轮次，SQLite 工作在线程池中执行。"""
    pending = iter(enumerate(samples))
    active, decoding, sql_tasks = {}, {}, {}
    engine = model.engine

    def submit(key, request):
        prompt_ids, limit, turn = request
        sample_id = active[key][0][0]
        request_id = f"{key}-{turn}"
        model.submit_generation(request_id, {"input_ids": prompt_ids, "max_new_tokens": limit},
                                (sample_id << 32) + turn)
        decoding[request_id] = key

    def advance(sample, db_path, session, ids, reason):
        try:
            request = session.send({"token_ids": ids, "finish_reason": reason})
        except StopIteration as finished:
            result = finished.value
            evaluation = evaluate_sample(sample, db_path, result) if args.limit is not None else None
            return None, result, evaluation
        return request, None, None

    pool = ThreadPoolExecutor(max_workers=args.sql_workers)
    try:
        while True:
            for task in [task for task in sql_tasks if task.done()]:
                key = sql_tasks.pop(task)
                request, result, evaluation = task.result()
                if request is not None:
                    submit(key, request)
                else:
                    sample, _, _ = active.pop(key)
                    yield sample, result, evaluation

            while len(active) < args.max_num_seqs:
                item = next(pending, None)
                if item is None:
                    break
                key, sample = item
                db_path = database_path(sample[1], args.db_root)
                session = agent_session(
                    sample[2], SQLTools(db_path), model.tokenizer,
                    max_prompt_tokens=args.max_prompt_tokens, max_turn_tokens=args.max_turn_tokens,
                    max_response_tokens=args.max_response_tokens, max_explorations=args.max_explorations,
                    on_turn=print_turn if args.limit is None else None,
                )
                active[key] = sample, db_path, session
                submit(key, next(session))
            if not active:
                break
            if not decoding:
                wait(sql_tasks, return_when=FIRST_COMPLETED)
                continue
            for output in engine.step():
                if output.finished:
                    ids, reason = model.completed_tokens(output)
                    key = decoding.pop(output.request_id)
                    task = pool.submit(advance, *active[key], ids, reason)
                    sql_tasks[task] = key
    finally:
        try:
            if decoding:
                engine.abort_request(list(decoding))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            for _, _, session in active.values():
                session.close()


def evaluate_sample(sample, db_path, result):
    sample_id, db_id, _, gold_sql = sample
    final_sql = result["final_sql"]
    score = score_generation(
        db_path, {"content": final_sql or "", "thinking_complete": True, "finish_reason": None}, gold_sql,
    )
    turns = result["turns"]
    return {
        **behavior(turns, score), **evaluation_lookup(turns, final_sql, gold_sql, score),
        "turns": [{key:t[key] for key in ("turn","action","feedback","feedback_added","generated_tokens","finish_reason")} for t in turns],
        "sample_id": sample_id, "db_id": db_id, "submitted": final_sql is not None,
        "final_sql": final_sql, "stop_reason": result["stop_reason"], "submission_limit": result["submission_limit"],
        "reward": score["reward"], "status": score["status"], "sql_status": score["sql_status"],
        "gold_status": score["gold_status"],
        "generation_turns": len(turns),
        "valid_format_turns": sum(turn["tool_call_count"] == 1 and turn["action"] is not None for turn in turns),
        "tool_calls": sum(turn["action"] is not None for turn in turns),
        "multi_call_turns": sum(turn["tool_call_count"] > 1 for turn in turns),
        "invalid_call_turns": sum(turn["thinking_complete"] and turn["action"] is None for turn in turns),
        "truncated_turns": sum(turn["finish_reason"] == "length_limit" for turn in turns),
        "generated_tokens": sum(turn["generated_tokens"] for turn in turns),
    }


def summarize(evaluations):
    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    total = len(evaluations)
    scored = sum(item["reward"] is not None for item in evaluations)
    correct = sum(item["reward"] == 1 for item in evaluations)
    executed = sum(item["submitted"] and item["sql_status"] is not None for item in evaluations)
    execution_successes = sum(item["sql_status"] == "ok" for item in evaluations)
    exploration_limit = sum(item["submission_limit"] == "turn_limit" for item in evaluations)
    token_limit = sum(item["submission_limit"] == "response_token_limit" for item in evaluations)
    summary = {
        "total": total, "scored": scored, "correct": correct, "execution_attempts": executed,
        "execution_successes": execution_successes, "exploration_limit_samples": exploration_limit,
        "response_token_limit_samples": token_limit,
    }
    for key in ("submitted", "generation_turns", "valid_format_turns", "tool_calls", "multi_call_turns",
                "invalid_call_turns", "truncated_turns", "generated_tokens"):
        summary[key] = sum(item[key] for item in evaluations)
    for key in ("lookup_target","lookup_found","lookup_used","run_sql_used","attempted","first_ok","repair","repair_ok","repair_correct"):
        summary[key] = sum(item[key] for item in evaluations)
    summary.update(
        lookup_rate=ratio(summary["lookup_found"], summary["lookup_target"]),
        lookup_use_rate=ratio(summary["lookup_used"], summary["lookup_found"]),
        run_sql_rate=ratio(summary["run_sql_used"], total),
        first_execution_rate=ratio(summary["first_ok"], summary["attempted"]),
        repair_execution_rate=ratio(summary["repair_ok"], summary["repair"]),
        repair_accuracy=ratio(summary["repair_correct"], summary["repair"]),
        tool_call_format_accuracy=ratio(summary["valid_format_turns"], summary["generation_turns"]),
        sql_submission_rate=ratio(summary["submitted"], total),
        sql_execution_success_rate=ratio(execution_successes, executed),
        execution_accuracy=ratio(correct, scored),
        average_tool_calls=ratio(summary["tool_calls"], total),
        average_generated_tokens=ratio(summary["generated_tokens"], total),
        exploration_limit_rate=ratio(exploration_limit, total),
        response_token_limit_rate=ratio(token_limit, total),
    )
    return summary


def print_sample(sample):
    print(f"样本 {sample[0]} · 数据库 {sample[1]}\n{sample[2]}", flush=True)


def print_result(result):
    print(f'\n结束原因 · {result["stop_reason"]}')
    print(f'最终 SQL\n{result["final_sql"] or "未提交"}', flush=True)


@contextmanager
def evaluation_lock(path):
    with path.open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"输出目录已有评测进程：{path.parent}") from error
        yield


def restore_evaluations(path, samples):
    expected = {sample[0]: sample[1] for sample in samples}
    records = {}
    with path.open("r+b") as file:
        while line := file.readline():
            if not line.endswith(b"\n"):
                file.truncate(file.tell() - len(line))
                print("已移除未写完的最后一行。", flush=True)
                break
            row = json.loads(line)
            key = row["sample_id"]
            if key not in expected or key in records or row["db_id"] != expected[key]:
                raise ValueError("已有结果的题目 ID 或数据库与本次评测不一致。")
            records[key] = row
    return records


def evaluation_config(args):
    model_files = sorted(args.model_dir.glob("*.safetensors"))
    return {
        "agent_version": "v3-retry", "model_dir": str(args.model_dir), "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "model_weights": {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in model_files},
        "adapter_sha256": {name: file_digest(args.adapter_dir / name)
                           for name in ("adapter_config.json", "adapter_model.safetensors")}
        if args.adapter_dir else None,
        "data": str(args.data.resolve()), "data_sha256": file_digest(args.data),
        "db_root": str(args.db_root.resolve()), "seed": args.seed, "limit": args.limit,
        "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
        "max_explorations": args.max_explorations, "max_prompt_tokens": args.max_prompt_tokens,
        "max_turn_tokens": args.max_turn_tokens, "max_response_tokens": args.max_response_tokens,
    }


def evaluate_batch(args, samples, load_model, output_dir):
    config_path = output_dir / "run_config.json"
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"
    config = evaluation_config(args)
    if args.resume:
        if not results_path.is_file():
            raise FileNotFoundError(f"找不到续跑文件：{results_path}")
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("续跑的数据、权重或采样设置与已有记录不一致。")
        else:
            if summary_path.exists():
                raise ValueError("这个旧评测已生成汇总，请使用新的输出目录。")
            raise ValueError("旧版评测缺少 V3 配置，请指定新目录。")
        evaluations = restore_evaluations(results_path, samples)
    else:
        if any(path.exists() for path in (results_path, summary_path, config_path)):
            raise FileExistsError("评测记录已存在，请指定新目录或使用 --resume。")
        evaluations = {}

    pending = [sample for sample in samples if sample[0] not in evaluations]
    print(f"评测结果目录 {output_dir.resolve()} · 已有 {len(evaluations)}/{len(samples)} 题", flush=True)
    with results_path.open("a" if args.resume else "x", encoding="utf-8", newline="\n") as file:
        if not config_path.exists():
            save_json(config_path, config)
        if pending:
            model = load_model()
            started = monotonic()
            last_report = None
            generated = 0
            with closing(run_samples(args, pending, model)) as results:
                for index, (sample, result, evaluation) in enumerate(results, 1):
                    if args.verbose:
                        print_sample(sample)
                        for turn in result["turns"]:
                            print_turn(turn)
                        print_result(result)
                    row = json.dumps(evaluation, ensure_ascii=False)
                    file.write(row + "\n")
                    file.flush()
                    evaluations[sample[0]] = evaluation
                    generated += evaluation["generated_tokens"]
                    now = monotonic()
                    if last_report is None or now - last_report >= 10 or index == len(pending):
                        elapsed = max(now - started, 1e-6)
                        eta = elapsed / index * (len(pending) - index)
                        print(f"进度 {len(evaluations)}/{len(samples)} · 本次 {index / elapsed * 3600:.0f} 题/小时"
                              f" · {generated / elapsed:.0f} 生成 tokens/s · 预计剩余 {eta / 60:.1f} 分钟", flush=True)
                        last_report = now
    summary = summarize(evaluations.values())
    summary["config"] = {**config, "concurrency": args.max_num_seqs, "sql_workers": args.sql_workers,
                         "enforce_eager": args.enforce_eager}
    save_json(summary_path, summary)
    print("批量汇总", json.dumps(summary, ensure_ascii=False), flush=True)


def main(argv=None):
    args = parse_args(argv)
    samples = load_samples(args.data, args.sample_id, args.limit)
    print(f"模型 {args.model_dir} · LoRA {args.adapter_dir or '无'} · 种子 {args.seed}", flush=True)
    print(f"并发 {args.max_num_seqs} · 探索上限 {args.max_explorations} · 响应预算 {args.max_response_tokens}",
          flush=True)
    def load_model():
        adapter_rank = lora_rank_limit(args.adapter_dir) if args.adapter_dir else None
        model = VLLMModel(args)
        if not model.thinking:
            raise ValueError("模型目录需要使用 Qwen3 Thinking 聊天模板。")
        if args.max_prompt_tokens + args.max_response_tokens > model.config.max_position_embeddings:
            raise ValueError("Prompt 和响应预算之和超过模型的上下文容量。")
        model.load_model(adapter_dir=args.adapter_dir, max_lora_rank=adapter_rank)
        return model

    if args.limit is None:
        print_sample(samples[0])
        with closing(run_samples(args, samples, load_model())) as results:
            _, result, _ = next(results)
            print_result(result)
        return 0 if result["final_sql"] is not None else 1

    output_dir = args.output_dir
    if output_dir is None:
        root = PROJECT_DIR / "outputs/agent"
        root.mkdir(parents=True, exist_ok=True)
        output_dir = Path(mkdtemp(prefix="eval-", dir=root))
    output_dir.mkdir(parents=True, exist_ok=True)
    with evaluation_lock(output_dir / "run.lock"):
        evaluate_batch(args, samples, load_model, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
