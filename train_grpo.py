"""在 AutoDL 单卡上用 veRL 运行单轮 SQL GRPO。"""

import argparse
import json
import math
import random
import re
import shlex
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from itertools import islice
from pathlib import Path

from model_inference import PROJECT_DIR, BaselineModel, InputLimitError, save_json


DATA_DIR = PROJECT_DIR / "data/bird/train"
MODEL_DIR = PROJECT_DIR / "outputs/sft/reasoning_2000_export/merged"
RUN_DIR = PROJECT_DIR / "outputs/grpo/single_turn"
BATCH_SIZE = 8
ROLLOUTS = 4
SEED = 42
PROMPT_TOKENS = 4096
RESPONSE_TOKENS = 4096
CUDA_OOM = re.compile(r"torch(?:\.cuda)?\.OutOfMemoryError\b|CUDA (?:error:\s*)?out of memory\b", re.I)
STEP_METRIC = re.compile(r"\bstep:\s*(\d+)\s+-")


def question_prompt(row):
    messages = row["prompt"]
    if (row["data_source"] != "text2sql" or row["agent_name"] != "single_turn_agent"
            or len(messages) != 1 or messages[0]["role"] != "user"):
        raise ValueError("Parquet 必须使用单轮 Text-to-SQL 格式")
    return messages[0]["content"]


def filter_rows(source, runner, workers, limit=None, shuffle=False):
    import pyarrow.parquet as pq

    from reward import database_path
    from sql_executor import execute_sql

    rows = pq.read_table(source).to_pylist()
    if shuffle:
        random.Random(SEED).shuffle(rows)
    kept = []
    excluded = Counter()
    def check_gold(row):
        info = row["extra_info"]
        db_path = database_path(info["db_id"])
        gold = execute_sql(db_path, row["reward_model"]["ground_truth"])
        if gold["status"] in {"db_not_found", "executor_error"}:
            raise RuntimeError(f"无法检查样本 {info['index']} 的标准 SQL：{gold['error']}")
        return row, gold["status"]

    def within_context():
        for row in rows:
            try:
                runner.prepare_inputs(question_prompt(row))
            except InputLimitError:
                excluded["prompt_too_long"] += 1
                continue
            yield row

    candidates = within_context()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while limit is None or len(kept) < limit:
            count = workers if limit is None else min(workers, limit - len(kept))
            batch = list(islice(candidates, count))
            if not batch:
                break
            for row, status in pool.map(check_gold, batch):
                if status == "ok":
                    kept.append(row)
                else:
                    excluded[f"gold_{status}"] += 1
    return kept, dict(excluded)


def build_command(args, train_file, val_file):
    actor = "actor_rollout_ref.actor"
    model = "actor_rollout_ref.model"
    rollout = "actor_rollout_ref.rollout"
    output = args.output_dir
    step_limit = args.steps if args.steps is not None else "null"
    context_length = args.max_prompt_tokens + args.max_response_tokens
    if args.oom_retries:
        entrypoint = ["-c", "from train_grpo import run_tracked_verl; run_tracked_verl()"]
        tracking_config = [f"+trainer.oom_tracking_dir={json.dumps(str(output), ensure_ascii=False)}"]
    else:
        entrypoint = ["-m", "verl.trainer.main_ppo"]
        tracking_config = []
    return [
        sys.executable, "-u", *entrypoint,
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=false",
        f"data.train_files={json.dumps(str(train_file), ensure_ascii=False)}",
        f"data.val_files={json.dumps(str(val_file), ensure_ascii=False)}",
        f"data.val_max_samples={-1 if args.eval_every else 1}",
        f"data.train_batch_size={BATCH_SIZE}",
        f"data.seed={SEED}",
        f"data.max_prompt_length={args.max_prompt_tokens}",
        f"data.max_response_length={args.max_response_tokens}",
        "data.filter_overlong_prompts=true",
        "data.truncation=error",
        f"{model}.path={json.dumps(str(args.model_dir), ensure_ascii=False)}",
        f"{model}.lora_rank=32",
        f"{model}.lora_alpha=64",
        f"{model}.target_modules=all-linear",
        f"{model}.enable_gradient_checkpointing=true",
        f"{model}.use_remove_padding=true",
        f"{actor}.strategy=fsdp",
        f"{actor}.optim.lr={args.learning_rate}",
        f"{actor}.ppo_mini_batch_size={BATCH_SIZE}",
        f"{actor}.ppo_micro_batch_size_per_gpu=1",
        f"{actor}.ppo_epochs=1",
        f"{actor}.use_kl_loss=true",
        f"{actor}.kl_loss_coef=0.001",
        f"{actor}.kl_loss_type=low_var_kl",
        f"{rollout}.name=vllm",
        f"{rollout}.mode=sync",
        f"{rollout}.load_format=safetensors",
        f"{rollout}.tensor_model_parallel_size=1",
        f"{rollout}.dtype=bfloat16",
        f"{rollout}.gpu_memory_utilization={args.gpu_memory_utilization}",
        f"{rollout}.enforce_eager={str(args.enforce_eager).lower()}",
        f"{rollout}.cudagraph_capture_sizes=[1,2,4,8]",
        f"{rollout}.n={ROLLOUTS}",
        f"{rollout}.temperature=0.8",
        f"{rollout}.top_p=0.95",
        f"{rollout}.top_k=-1",
        f"{rollout}.max_model_len={context_length}",
        f"{rollout}.max_num_batched_tokens={context_length}",
        f"{rollout}.max_num_seqs=8",
        f"{rollout}.log_prob_micro_batch_size_per_gpu=1",
        f"{rollout}.val_kwargs.n=1",
        f"{rollout}.val_kwargs.do_sample=false",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        "reward_model.reward_manager=batch",
        f"+reward_model.reward_kwargs.workers={args.reward_workers}",
        f"custom_reward_function.path={json.dumps(str(PROJECT_DIR / 'reward.py'), ensure_ascii=False)}",
        "custom_reward_function.name=compute_batch_scores",
        "trainer.nnodes=1",
        "trainer.n_gpus_per_node=1",
        "trainer.total_epochs=1",
        f"trainer.total_training_steps={step_limit}",
        "trainer.val_before_train=false",
        f"trainer.test_freq={args.eval_every or -1}",
        f"trainer.save_freq={min(args.save_every, args.steps) if args.steps is not None else args.save_every}",
        f"trainer.max_actor_ckpt_to_keep={args.keep_checkpoints}",
        f"trainer.resume_mode={'auto' if args.oom_retries else 'disable'}",
        "trainer.logger=[console]",
        "trainer.project_name=sql_grpo",
        f"trainer.default_local_dir={json.dumps(str(output / 'checkpoints'), ensure_ascii=False)}",
        *tracking_config,
    ]


def run_tracked_verl():
    """在 Ray TaskRunner 中记录真实训练批次，保留 veRL 的训练和续训流程。"""
    from functools import partial

    import ray
    from verl.trainer import main_ppo

    class TrackedTaskRunner(main_ppo.TaskRunner):
        def run(self, config):
            directory = Path(config.trainer.oom_tracking_dir)
            skip_file = directory / "oom_skipped.json"
            skipped = {row["sample_id"] for row in json.loads(skip_file.read_text(encoding="utf-8"))}
            original_trainer = main_ppo.RayPPOTrainer

            class TrackedTrainer(original_trainer):
                validating = False

                def record_batch(self, batch, phase):
                    sizes = {}
                    tokens = batch.batch["attention_mask"].sum(dim=-1).tolist()
                    for info, length in zip(batch.non_tensor_batch["extra_info"], tokens, strict=True):
                        idx = int(info["index"])
                        sizes[idx] = max(sizes.get(idx, 0), int(length))
                    save_json(directory / "active_batch.json", {
                        "step": int(self.global_steps), "phase": phase,
                        "samples": [{"sample_id": idx, "tokens": length} for idx, length in sizes.items()],
                    })

                def _get_gen_batch(self, batch):
                    if self.validating:
                        return super()._get_gen_batch(batch)
                    ids = [int(info["index"]) for info in batch.non_tensor_batch["extra_info"]]
                    keep = [pos for pos, idx in enumerate(ids) if idx not in skipped]
                    if not keep:
                        raise RuntimeError("当前批次的所有题目均已被跳过")
                    if len(keep) < len(ids):
                        remaining = batch.select_idxs(keep)
                        batch.batch = remaining.batch
                        batch.non_tensor_batch = remaining.non_tensor_batch
                    self.record_batch(batch, "generation")
                    return super()._get_gen_batch(batch)

                def _balance_batch(self, batch, *args, **kwargs):
                    if not self.validating:
                        self.record_batch(batch, "after_generation")
                    return super()._balance_batch(batch, *args, **kwargs)

                def _validate(self):
                    (directory / "active_batch.json").unlink(missing_ok=True)
                    self.validating = True
                    try:
                        return super()._validate()
                    finally:
                        self.validating = False

            main_ppo.RayPPOTrainer = TrackedTrainer
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = original_trainer

    main_ppo.run_ppo = partial(main_ppo.run_ppo, task_runner_class=ray.remote(num_cpus=1)(TrackedTaskRunner))
    main_ppo.main()


def retry_after_oom(directory, skipped, retries, last_finished):
    active_file = directory / "active_batch.json"
    if len(skipped) >= retries or not active_file.is_file():
        return None
    active = json.loads(active_file.read_text(encoding="utf-8"))
    if active["step"] <= last_finished or len(active["samples"]) <= 1:
        return None
    tracker = directory / "checkpoints" / "latest_checkpointed_iteration.txt"
    resume_step = int(tracker.read_text(encoding="utf-8").strip()) if tracker.is_file() else 0
    if resume_step >= active["step"]:
        return None
    if resume_step:
        checkpoint = tracker.parent / f"global_step_{resume_step}"
        if not (checkpoint / "data.pt").is_file() or not (checkpoint / "actor").is_dir():
            raise RuntimeError(f"恢复所需的检查点文件不完整：{checkpoint}")
    candidate = max(active["samples"], key=lambda sample: sample["tokens"])
    if any(row["sample_id"] == candidate["sample_id"] for row in skipped):
        return None
    return {**candidate, "step": active["step"], "phase": active["phase"], "resume_step": resume_step}


def run_training_process(args, command, log, report):
    directory = args.output_dir
    active_file = directory / "active_batch.json"
    skip_file = directory / "oom_skipped.json"
    skipped = []
    if args.oom_retries:
        save_json(skip_file, skipped)
    while True:
        active_file.unlink(missing_ok=True)
        saw_oom = False
        last_finished = 0
        with subprocess.Popen(command, cwd=PROJECT_DIR, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as process:
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
                saw_oom |= bool(CUDA_OOM.search(line))
                metric = STEP_METRIC.search(line)
                if metric:
                    last_finished = max(last_finished, int(metric.group(1)))
            status = process.wait()
        if status == 0:
            return
        candidate = retry_after_oom(directory, skipped, args.oom_retries, last_finished) if saw_oom else None
        if candidate is None:
            if saw_oom and args.oom_retries:
                report("CUDA OOM 无法按单题恢复。请查看上面的回溯和 oom_skipped.json。")
            raise subprocess.CalledProcessError(status, command)
        skipped.append(candidate)
        save_json(skip_file, skipped)
        source = f"第 {candidate['resume_step']} 步检查点" if candidate["resume_step"] else "SFT 初始模型"
        report(f"第 {candidate['step']} 步 CUDA OOM，跳过批次中最长的题 "
               f"sample_id={candidate['sample_id']}（{candidate['tokens']} tokens），从{source}重试")


def run(args):
    train_file = args.output_dir / "train_filtered.parquet"
    val_file = args.output_dir / "val_filtered.parquet"
    command = build_command(args, train_file, val_file)
    if args.dry_run:
        print(f"训练数据：{args.train_file}\n验证数据：{args.val_file}", flush=True)
        print(shlex.join(command), flush=True)
        return

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("请在 AutoDL 的 CUDA 环境运行训练")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"输出目录已有内容，请更换 --output-dir：{args.output_dir}")

    args.max_new_tokens = args.max_response_tokens
    runner = BaselineModel(args)
    if not runner.thinking:
        raise ValueError("当前奖励函数需要 Qwen Thinking 模型，请检查 --model-dir")
    target_rows = args.steps * BATCH_SIZE if args.steps is not None else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "train.log").open("x", encoding="utf-8", buffering=1) as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        report("正在过滤长输入和不可评分的标准 SQL……")
        try:
            train_rows, train_excluded = filter_rows(
                args.train_file, runner, args.reward_workers, limit=target_rows, shuffle=True,
            )
            report(f"训练集保留 {len(train_rows)} 条，跳过 {train_excluded}")
            if len(train_rows) < (target_rows or BATCH_SIZE):
                raise ValueError(f"可用训练数据只有 {len(train_rows)} 条，请减少步数或检查输入")
            val_rows, val_excluded = filter_rows(args.val_file, runner, args.reward_workers)
            report(f"验证集保留 {len(val_rows)} 条，跳过 {val_excluded}")
            if not val_rows:
                raise ValueError("验证集没有可评分的样本")
            pq.write_table(pa.Table.from_pylist(train_rows), train_file)
            pq.write_table(pa.Table.from_pylist(val_rows), val_file)
            report(shlex.join(command))
            run_training_process(args, command, log, report)
        except Exception as error:
            print(f"训练退出：{error}", file=log, flush=True)
            raise


def validate(args):
    import pyarrow.parquet as pq

    from check_rollout import lora_rank_limit
    from model_inference_vllm import VLLMModel
    from reward import database_path, score_generation

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"输出目录已有内容，请更换 --output-dir：{args.output_dir}")
    args.max_new_tokens = args.max_response_tokens
    args.max_num_seqs = 8
    args.max_num_batched_tokens = args.max_prompt_tokens + args.max_response_tokens
    args.do_sample = False
    args.seed = SEED
    runner = VLLMModel(args)
    rows = pq.read_table(args.val_file).to_pylist()
    samples = {row["extra_info"]["index"]: row for row in rows}
    if not rows or len(samples) != len(rows):
        raise ValueError("验证集为空或样本 ID 重复")
    encoded = {idx: runner.prepare_inputs(question_prompt(row)) for idx, row in samples.items()}
    databases = {idx: database_path(row["extra_info"]["db_id"]) for idx, row in samples.items()}
    options = {}
    if args.adapter_dir:
        options = {"adapter_dir": args.adapter_dir, "max_lora_rank": lora_rank_limit(args.adapter_dir)}
    runner.load_model(**options)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def score(idx, generation):
        result = score_generation(databases[idx], generation, samples[idx]["reward_model"]["ground_truth"])
        return {"sample_id": idx, "db_id": samples[idx]["extra_info"]["db_id"],
                "generated_tokens": generation["generated_tokens"], "finish_reason": generation["finish_reason"],
                **result}

    counts = Counter()
    print(f"开始独立验证，共 {len(samples)} 道题", flush=True)
    with (args.output_dir / "predictions.jsonl").open("x", encoding="utf-8") as output:
        with ThreadPoolExecutor(max_workers=args.reward_workers) as pool:
            with closing(runner.stream_generations(encoded, encoded)) as stream:
                pending = [pool.submit(score, idx, generation) for idx, generation in stream]
            for future in as_completed(pending):
                row = future.result()
                counts[row["reward"]] += 1
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "model_dir": str(args.model_dir), "adapter_dir": str(args.adapter_dir) if args.adapter_dir else None,
        "val_file": str(args.val_file), "questions": len(rows), "correct": counts[1],
        "unscored": counts[None], "execution_accuracy": counts[1] / len(rows),
    }
    save_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train_single_turn.parquet")
    parser.add_argument("--val-file", type=Path, help="独立验证时传入训练产出的 val_filtered.parquet")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate", action="store_true", help="单独启动 vLLM 做贪心验证")
    parser.add_argument("--adapter-dir", type=Path, help="独立验证时加载检查点的 actor/lora_adapter")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, default=1, help="训练步数，默认 1 步")
    budget.add_argument("--full-epoch", action="store_true", help="使用过滤后的全部训练数据跑一轮")
    parser.add_argument("--gpu-memory-utilization", type=float, help="训练默认 0.4，独立验证默认 0.85")
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction,
                        default=None, help="训练默认开启；--no-enforce-eager 启用 CUDA Graph")
    parser.add_argument("--reward-workers", type=int, default=4, help="并行执行 SQLite 的数量")
    parser.add_argument("--max-prompt-tokens", type=int, default=PROMPT_TOKENS, help="输入 token 上限")
    parser.add_argument("--max-response-tokens", type=int, default=RESPONSE_TOKENS, help="输出 token 上限")
    parser.add_argument("--oom-retries", type=int, default=3, help="CUDA OOM 后最多跳过的题数，0 关闭")
    parser.add_argument("--learning-rate", type=float, default=5e-6, help="训练学习率")
    parser.add_argument("--eval-every", type=int, default=0, help="训练内验证间隔，0 关闭")
    parser.add_argument("--save-every", type=int, help="检查点间隔，开启 OOM 恢复时默认 10 步，否则 50 步")
    parser.add_argument("--keep-checkpoints", type=int, default=2, help="保留最近的检查点数")
    parser.add_argument("--dry-run", action="store_true", help="只打印启动命令")
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps 必须大于 0")
    if args.gpu_memory_utilization is None:
        args.gpu_memory_utilization = 0.85 if args.validate else 0.4
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization 必须在 (0, 1) 内")
    if args.reward_workers < 1:
        parser.error("--reward-workers 必须大于 0")
    if min(args.max_prompt_tokens, args.max_response_tokens) < 1:
        parser.error("输入和输出 token 上限必须大于 0")
    if args.oom_retries < 0 or (args.save_every is not None and args.save_every < 1):
        parser.error("--oom-retries 不能为负，--save-every 必须大于 0")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate 必须为有限正数")
    if args.eval_every < 0 or args.keep_checkpoints < 1:
        parser.error("--eval-every 不能为负，--keep-checkpoints 必须大于 0")
    if args.validate and args.eval_every:
        parser.error("--eval-every 用于训练模式；独立验证用 --validate")
    if args.save_every is None:
        args.save_every = 10 if args.oom_retries else 50
    if args.adapter_dir and not args.validate:
        parser.error("--adapter-dir 需要同时使用 --validate")
    if args.validate and args.dry_run:
        parser.error("--dry-run 仅用于打印训练启动命令")
    if args.enforce_eager is None:
        args.enforce_eager = not args.validate
    if args.full_epoch:
        args.steps = None
    args.output_dir = args.output_dir or (RUN_DIR / "validation" if args.validate else RUN_DIR)
    args.val_file = args.val_file or (RUN_DIR / "val_filtered.parquet" if args.validate else DATA_DIR / "val.parquet")
    for name in ("model_dir", "train_file", "val_file", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    try:
        if args.validate:
            validate(args)
        else:
            run(args)
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, f"veRL 退出，退出码 {error.returncode}\n")
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
