"""准备 BIRD 数据、运行 veRL 单卡 SFT、导出 LoRA 和合并模型。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from model_inference import DATASETS, MODEL_DIR, PROJECT_DIR


OUTPUT_DIR = PROJECT_DIR / "outputs/sft" / MODEL_DIR.name
BASELINE_DATA_DIR = OUTPUT_DIR / "data"
REASONING_DATA_DIR = DATASETS["train"][0].parent
SAMPLE_COUNT = 2000
REASONING_SAMPLE_COUNT = 2000
MAX_LENGTH = 8192
BATCH_SIZE = 8
TOTAL_STEPS = SAMPLE_COUNT // BATCH_SIZE
LORA_RANK = 16
LORA_ALPHA = 32
LORA_TARGETS = ["q_proj", "v_proj"]


def load_training_rows(path, with_reasoning=False):
    rows = []
    seen = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("sample_id") if isinstance(row, dict) else None
            if type(sample_id) is not int or sample_id in seen:
                raise ValueError(f"{path}:{line_number} 的 sample_id 无效或重复")
            fields = ("prompt", "gold_sql", "reasoning_content") if with_reasoning else ("prompt", "gold_sql")
            for key in fields:
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"sample_id={sample_id} 缺少有效的 {key}")
            seen.add(sample_id)
            assistant = {"role": "assistant", "content": row["gold_sql"]}
            if with_reasoning:
                assistant["reasoning_content"] = row["reasoning_content"]
            rows.append({
                "sample_id": sample_id,
                "messages": [
                    {"role": "user", "content": row["prompt"]},
                    assistant,
                ],
            })
            if not with_reasoning and len(rows) == SAMPLE_COUNT:
                return rows
    if with_reasoning and rows:
        return sorted(rows, key=lambda row: row["sample_id"])
    if with_reasoning:
        raise ValueError(f"{path} 没有可用的推理样本")
    raise ValueError(f"{path} 需要 {SAMPLE_COUNT} 条训练样本，实际只有 {len(rows)} 条")


def sample_length(tokenizer, row, max_length=MAX_LENGTH):
    messages = row["messages"]
    user_text = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=False, tokenize=False)
    prompt = tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, tokenize=False)
    conversation = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
    # veRL 分别编码用户消息、助手生成前缀和助手续写，只对最后一段计算损失。
    response = conversation[len(prompt):]
    assistant = messages[-1]
    reasoning = (assistant.get("reasoning_content") or "").strip("\n")
    content = assistant["content"].lstrip("\n")
    expected = f"{reasoning}\n</think>\n\n{content}{tokenizer.eos_token}\n"
    if (not prompt.startswith(user_text) or not prompt.endswith("<think>\n") or not conversation.startswith(prompt)
            or response != expected):
        raise ValueError(f"sample_id={row['sample_id']} 的 Qwen Thinking 模板输出格式不符")
    parts = (user_text, prompt[len(user_text):], response)
    length = sum(len(tokenizer.encode(part, add_special_tokens=False)) for part in parts)
    if max_length is not None and length > max_length:
        raise ValueError(f"sample_id={row['sample_id']} 有 {length} tokens，超过上限 {max_length}")
    return length


def prepare(model_dir, data_dir, reasoning_file=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if reasoning_file and any((data_dir / name).exists() for name in ("train.parquet", "longest.parquet")):
        raise ValueError(f"输出目录已有训练数据，请指定新的 --data-dir：{data_dir}")
    rows = load_training_rows(reasoning_file or DATASETS["train"][0], with_reasoning=reasoning_file is not None)
    lengths = [sample_length(tokenizer, row, None if reasoning_file else MAX_LENGTH) for row in rows]
    if reasoning_file:
        excluded = [row["sample_id"] for row, length in zip(rows, lengths) if length > MAX_LENGTH]
        usable = [(row, length) for row, length in zip(rows, lengths) if length <= MAX_LENGTH]
        if excluded:
            print(f"超过 {MAX_LENGTH} tokens，跳过 {len(excluded)} 条，sample_id={excluded}")
        if not usable:
            raise ValueError("没有符合长度上限的推理样本")
        rows, lengths = zip(*usable)
        rows = list(rows)
    longest_index = lengths.index(max(lengths))
    data_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), data_dir / "train.parquet")
    pq.write_table(pa.Table.from_pylist([rows[longest_index]]), data_dir / "longest.parquet")
    print(f"准备了 {len(rows)} 条，首尾 sample_id={rows[0]['sample_id']}/{rows[-1]['sample_id']}，"
          f"最长 sample_id={rows[longest_index]['sample_id']}（{lengths[longest_index]} tokens）")


def train(model_dir, data_dir, output_dir, mode, steps):
    import pyarrow.parquet as pq

    longest = mode == "longest"
    parquet = data_dir / ("longest.parquet" if longest else "train.parquet")
    sample_count = pq.read_metadata(parquet).num_rows
    expected = None
    if longest:
        expected = 1
    elif data_dir == BASELINE_DATA_DIR.resolve():
        expected = SAMPLE_COUNT
    if expected is not None and sample_count != expected:
        raise ValueError(f"{parquet} 应有 {expected} 条样本，请重新运行 prepare")
    sample_limit = REASONING_SAMPLE_COUNT if not longest and data_dir == REASONING_DATA_DIR.resolve() else -1
    if sample_limit > 0:
        sample_count = min(sample_count, sample_limit)
    if not longest and sample_count < BATCH_SIZE:
        raise ValueError(f"训练集至少需要 {BATCH_SIZE} 条样本")
    if mode == "benchmark" and not 1 <= steps <= sample_count // BATCH_SIZE:
        raise ValueError(f"--steps 必须在 1 到 {sample_count // BATCH_SIZE} 之间")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"输出目录已有内容，请指定新的 --output-dir：{output_dir}")
    total_steps = 1 if longest else steps if mode == "benchmark" else "null"
    save_contents = "[model,optimizer,extra]" if mode == "full" else "[extra]"
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
        "-m", "verl.trainer.sft_trainer",
        f"data.train_files={json.dumps(str(parquet), ensure_ascii=False)}",
        f"data.train_max_samples={sample_limit}",
        f"data.train_batch_size={1 if longest else BATCH_SIZE}",
        # veRL 0.6.1 固定批大小走 TensorDict.split，PyTorch 2.8 无法沿批维切分 NestedTensor。
        "data.use_dynamic_bsz=true",
        f"data.max_token_len_per_gpu={MAX_LENGTH}",
        "data.pad_mode=no_padding",
        f"data.max_length={MAX_LENGTH}",
        f"model.path={json.dumps(str(model_dir), ensure_ascii=False)}",
        "model.enable_gradient_checkpointing=true",
        "model.use_remove_padding=false",
        "+model.override_config.attn_implementation=sdpa",
        f"model.lora_rank={LORA_RANK}",
        f"model.lora_alpha={LORA_ALPHA}",
        f"model.target_modules=[{','.join(LORA_TARGETS)}]",
        "engine.strategy=fsdp2",
        "engine.model_dtype=bf16",
        "engine.dtype=bfloat16",
        "engine.offload_policy=false",
        "engine.param_offload=false",
        "engine.optimizer_offload=false",
        "engine.use_torch_compile=false",
        "optim.lr=2e-4",
        "trainer.total_epochs=1",
        f"trainer.total_training_steps={total_steps}",
        "trainer.seed=42",
        "trainer.logger=[console]",
        "trainer.save_freq=-1",
        "trainer.test_freq=-1",
        "trainer.resume_mode=disable",
        f"trainer.default_local_dir={json.dumps(str(output_dir), ensure_ascii=False)}",
        f"checkpoint.save_contents={save_contents}",
        "hydra.output_subdir=null",
        "hydra.run.dir=.",
        "hydra/job_logging=disabled",
    ]
    subprocess.run(command, check=True)


def export_model(model_dir, checkpoint, output_dir):
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.distributed.tensor import DTensor
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if output_dir.exists():
        raise ValueError(f"导出目录已存在，请指定新的 --output-dir：{output_dir}")
    shard = checkpoint / "model_world_size_1_rank_0.pt"
    if not shard.is_file():
        raise FileNotFoundError(f"找不到单卡训练权重：{shard}")
    base = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=LORA_TARGETS,
    ))
    # 读取本项目生成的 veRL 检查点。单卡 DTensor 的本地张量就是完整权重。
    state = torch.load(shard, map_location="cpu", weights_only=False, mmap=True)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            value = state.get(name)
            if isinstance(value, DTensor):
                value = value.to_local()
            if value is None or value.shape != parameter.shape:
                raise ValueError(f"检查点缺少匹配的 LoRA 权重：{name}")
            parameter.copy_(value)
    del state
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "export"
        model.save_pretrained(staged / "adapter")
        merged = model.merge_and_unload(safe_merge=True)
        merged.save_pretrained(staged / "merged")
        tokenizer.save_pretrained(staged / "merged")
        staged.rename(output_dir)
    print(f"已导出适配器和合并模型：{output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_args = commands.add_parser("prepare", help="准备原始或带推理的 SFT Parquet")
    train_args = commands.add_parser("train", help="启动 veRL 单卡训练")
    export_args = commands.add_parser("export", help="从单卡检查点导出两种模型")
    for command in (prepare_args, train_args, export_args):
        command.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    for command in (prepare_args, train_args):
        command.add_argument("--data-dir", type=Path)
    prepare_args.add_argument("--reasoning-file", type=Path, help="通过校验的推理 JSONL")
    train_args.add_argument("--mode", choices=("full", "longest", "benchmark"), default="full")
    train_args.add_argument("--steps", type=int, default=20, help="benchmark 模式训练步数")
    train_args.add_argument("--output-dir", type=Path)
    export_args.add_argument("--checkpoint", type=Path, default=OUTPUT_DIR / f"full/global_step_{TOTAL_STEPS}")
    export_args.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "export")
    args = parser.parse_args()
    if args.command == "prepare":
        data_dir = args.data_dir or (REASONING_DATA_DIR if args.reasoning_file else BASELINE_DATA_DIR)
        prepare(args.model_dir.resolve(), data_dir.resolve(), args.reasoning_file)
    elif args.command == "train":
        data_dir = (args.data_dir or REASONING_DATA_DIR).resolve()
        run_name = f"reasoning_{args.mode}" if data_dir == REASONING_DATA_DIR.resolve() else args.mode
        train(args.model_dir.resolve(), data_dir,
              (args.output_dir or OUTPUT_DIR / run_name).resolve(), args.mode, args.steps)
    else:
        export_model(args.model_dir.resolve(), args.checkpoint.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
