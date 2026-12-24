"""单卡 DAPO 默认训练 4 轮，第 2 轮结束保存并退出。原命令加 --resume 继续，试跑用 --steps 3。"""

import argparse
import json
import os
import shlex
import subprocess
from time import perf_counter
from pathlib import Path

from train_agent_grpo import (
    DATA_DIR, MODEL_DIR, PROJECT_DIR, agent_prompt_ids, build_agent_command,
    run_training_process,
)


def build_dapo_command(args, train_file, val_file):
    command = build_agent_command(args, train_file, val_file)
    if args.rlve:
        command.append("+trainer.rlve=true")
        command.append(f"+trainer.rlve_seed={args.rlve_seed}")
    overrides = {
        "actor_rollout_ref.actor.ppo_mini_batch_size": args.mini_batch_size,
        "actor_rollout_ref.actor.clip_ratio_low": 0.2,
        "actor_rollout_ref.actor.clip_ratio_high": 0.28,
        "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
        "data.val_batch_size": args.max_num_seqs,
        "trainer.max_actor_ckpt_to_keep": "null",
        "trainer.resume_mode": "auto" if args.resume else "disable",
        "trainer.total_epochs": args.epochs,
        "trainer.project_name": "sql_agent_dapo",
        "+trainer.dapo_target_groups": args.target_groups,
        "+trainer.dapo_max_sampling_batches": args.max_sampling_batches,
    }
    if args.rlve:
        overrides["data.val_files"] = json.dumps([str(val_file), str(val_file.with_name("special.parquet"))], ensure_ascii=False)
    existing = [arg for arg in command[4:] if arg.split("=", 1)[0] not in overrides]
    return [*command[:2], "-c", "from verl_dapo import launch; launch()", *existing,
            *(f"{key}={value}" for key, value in overrides.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refresh-cache", action="store_true", help="重新出题、执行标准 SQL 并更新缓存")
    mode.add_argument("--resume", action="store_true", help="按原参数从最近完整检查点恢复")
    parser.add_argument("--rlve", action="store_true", help="60%% BIRD + 四个独立升级的五级 SQL 环境")
    parser.add_argument("--rlve-seed", type=int, default=42, help="控制专项题参数和采样顺序")
    parser.add_argument("--model-dir", type=Path, help="RLVE 默认使用合并 DAPO Step20 后的模型")
    parser.add_argument("--train-file", type=Path, default=DATA_DIR / "train_multi_turn.parquet")
    parser.add_argument("--val-file", type=Path, default=DATA_DIR / "val.parquet")
    parser.add_argument("--output-dir", type=Path)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=int, help="最多完成多少个动态采样更新批次")
    budget.add_argument("--full-run", action="store_true", help="按 --epochs 完成训练（默认）")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8, help="每批采样题数")
    parser.add_argument("--rollouts", type=int, default=8)
    parser.add_argument("--target-groups", type=int, default=8)
    parser.add_argument("--max-sampling-batches", type=int, default=10)
    parser.add_argument("--mini-batch-size", type=int, default=4, help="每个 PPO mini-batch 对应的题数组")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, help="RLVE 默认 1e-6，普通 DAPO 默认 3e-6")
    parser.add_argument("--eval-every", type=int, default=10, help="每隔多少个完整更新批次验证，0 关闭")
    parser.add_argument("--val-samples", type=int, default=200)
    parser.add_argument("--max-num-seqs", type=int, default=24)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--reward-workers", type=int, default=4)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(max_prompt_tokens=2048, max_response_tokens=12288, dataloader_workers=0,
                        oom_retries=0, keep_checkpoints=1, save_every=-1)
    args = parser.parse_args()
    if args.model_dir is None:
        args.model_dir = MODEL_DIR.parent / "dapo_step20_merged" if args.rlve else MODEL_DIR
    if args.learning_rate is None:
        args.learning_rate = 1e-6 if args.rlve else 3e-6
    if ((args.steps is not None and args.steps < 1)
            or min(args.epochs, args.batch_size, args.target_groups, args.max_sampling_batches,
            args.mini_batch_size, args.max_num_seqs, args.val_samples, args.reward_workers) < 1
            or args.rollouts < 2 or args.eval_every < 0
            or not 0 < args.learning_rate < float("inf") or not 0 < args.temperature < float("inf")
            or not 0 < args.gpu_memory_utilization < 1):
        parser.error("请检查训练、采样和验证参数")
    if args.target_groups % args.mini_batch_size:
        parser.error("--target-groups 必须是 --mini-batch-size 的整数倍")
    if args.target_groups > args.batch_size * args.max_sampling_batches:
        parser.error("目标有效组数超过单次更新的采样题数上限")
    args.full_run = args.steps is None
    if args.output_dir is None:
        name = "dapo_rlve_v3" if args.rlve else "dapo"
        args.output_dir = PROJECT_DIR / "outputs/grpo" / (name if args.full_run else "dapo_smoke")
    for name in ("model_dir", "train_file", "val_file", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    train_file = args.output_dir / "train_filtered.parquet"
    val_file = args.output_dir / "val_filtered.parquet"
    command = build_dapo_command(args, train_file, val_file)
    if args.dry_run:
        print(shlex.join(command))
        return
    if not (args.model_dir / "config.json").is_file():
        parser.error(f"找不到模型 {args.model_dir}，请先用 merge_agent_lora.py 合并权重或指定 --model-dir")

    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    from transformers import AutoConfig, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "请在 AutoDL CUDA 环境中运行训练\n")
    if args.resume and not (args.output_dir / "curriculum_state.json").is_file():
        parser.error("没有可恢复的完整检查点")
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.exit(1, f"输出目录已有内容，请更换 --output-dir：{args.output_dir}\n")
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if args.max_prompt_tokens + args.max_response_tokens > config.max_position_embeddings:
        parser.error("输入和响应预算之和超过模型上下文")
    prompt = agent_prompt_ids("List the tables.", tokenizer, 8)
    if not tokenizer.decode(prompt, skip_special_tokens=False).rstrip().endswith("<think>"):
        parser.error("请使用 Qwen3 Thinking 模型的 tokenizer")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "train.log").open("a" if args.resume else "x", encoding="utf-8", buffering=1) as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        from dapo_data import prepare
        started = perf_counter()
        prepare(args, tokenizer, report, DATA_DIR / "train_databases")
        report(f"准备数据耗时 {perf_counter()-started:.2f}s")
        report(shlex.join(command))
        try:
            run_training_process(args, command, log, report)
        except subprocess.CalledProcessError as error:
            parser.exit(error.returncode, f"verl 退出，退出码 {error.returncode}，详见 train.log\n")
        from dapo_report import render
        render(args.output_dir)


if __name__ == "__main__":
    main()
