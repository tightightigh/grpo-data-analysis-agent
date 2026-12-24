"""检查输入或批量评测未经本项目额外训练的 Qwen 模型。

默认只检查输入；显式传入 --generate 才加载 GPU 模型并生成 SQL。
"""

import argparse
import copy
import hashlib
import json
import platform
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_NAME = "Qwen/Qwen3-4B-Thinking-2507"
MODEL_DIR = PROJECT_DIR / "models" / MODEL_NAME.split("/")[-1]
DATASETS = {
    "train": (
        PROJECT_DIR / "data/bird/train/train_prompts_final.jsonl",
        PROJECT_DIR / "data/bird/train/train_databases",
    ),
    "test": (
        PROJECT_DIR / "data/bird/test/mini_dev_prompts_final.jsonl",
        PROJECT_DIR / "data/bird/test/dev_databases",
    ),
}


class InputLimitError(ValueError):
    def __init__(self, message, prompt_tokens):
        super().__init__(message)
        self.prompt_tokens = prompt_tokens


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=DATASETS, default="test")
    parser.add_argument("--limit", type=int, help="按文件顺序只选择前 N 条")
    parser.add_argument("--sample-id", type=int, help="只选择指定 sample_id")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--model-name", help="评测记录中的模型名称；默认读取下载清单或目录名")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=8192,
                        help="思考与最终答案合计的生成 token 上限")
    parser.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=True,
                        help="默认采样；--no-do-sample 使用贪心生成")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate", dest="generate", action="store_true")
    mode.add_argument("--check-only", dest="generate", action="store_false")
    parser.set_defaults(generate=False)
    parser.add_argument("--resume", action="store_true", help="继续同一配置的中断评测")
    args = parser.parse_args(argv)
    for name in ("max_prompt_tokens", "max_new_tokens", "max_rows"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if not 0 < args.timeout_seconds < float("inf"):
        parser.error("--timeout-seconds 必须是有限正数")
    if not 0 < args.temperature < float("inf"):
        parser.error("--temperature 必须是有限正数")
    if not 0 < args.top_p <= 1:
        parser.error("--top-p 必须在 (0, 1] 内")
    if args.top_k < 0:
        parser.error("--top-k 不能小于 0")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须大于 0")
    if args.resume and not args.generate:
        parser.error("--resume 需要同时传入 --generate")
    args.model_dir = args.model_dir.resolve()
    if not args.model_name:
        manifest = args.model_dir / "_download_manifest.json"
        known_models = {MODEL_DIR.name: MODEL_NAME, "qwen": "Qwen/Qwen3-4B-Instruct-2507"}
        args.model_name = (json.loads(manifest.read_text(encoding="utf-8"))["repo_id"]
                           if manifest.is_file() else known_models.get(args.model_dir.name, args.model_dir.name))
    model_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model_name.split("/")[-1])
    if model_tag in {"", ".", ".."}:
        parser.error("--model-name 必须包含有效的模型名称")
    args.output_dir = (args.output_dir or PROJECT_DIR / "outputs/baseline" / model_tag / args.split).resolve()
    return args


def generation_settings(args):
    """生成和评测记录共用同一组参数，避免记录与实际采样行为不一致。"""
    return {
        "do_sample": args.do_sample, "num_beams": 1, "num_return_sequences": 1,
        "temperature": args.temperature if args.do_sample else None,
        "top_p": args.top_p if args.do_sample else None,
        "top_k": args.top_k if args.do_sample else None,
        "min_p": 0.0 if args.do_sample else None,
        "max_new_tokens": args.max_new_tokens,
    }


def load_samples(split, limit=None, sample_id=None):
    data_path, database_root = DATASETS[split]
    samples = []
    seen = set()
    with data_path.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            if not isinstance(sample, dict):
                raise ValueError(f"{data_path}:{number} 应为 JSON 对象")
            identifier = sample.get("sample_id")
            if type(identifier) is not int or identifier in seen:
                raise ValueError(f"{data_path}:{number} 的 sample_id 无效或重复")
            seen.add(identifier)
            for field in ("db_id", "prompt", "gold_sql"):
                if not isinstance(sample.get(field), str) or not sample[field].strip():
                    raise ValueError(f"{data_path}:{number} 缺少有效的 {field}")
            if sample_id is None or identifier == sample_id:
                samples.append(sample)
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("没有选中样本，请检查 --split 和 --sample-id")
    database_root = database_root.resolve()
    for sample in samples:
        db_id = sample["db_id"]
        if db_id in {".", ".."} or "/" in db_id or "\\" in db_id:
            raise ValueError(f"无效的 db_id：{db_id}")
        db_path = database_root / db_id / f"{db_id}.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"找不到数据库：{db_path}")
    return samples


def extract_sql(raw_output):
    """只处理最终答案的空白和 Markdown 围栏，不改写 SQL。"""
    text = raw_output.strip()
    fence = re.escape(chr(96) * 3)
    fenced = re.fullmatch(
        rf"{fence}(?:sql|sqlite)?[ \t]*\r?\n(.*?)\r?\n{fence}", text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return fenced.group(1).strip() if fenced else text


def split_completion(tokenizer, completion_ids, thinking):
    """按结束思考的 token 分离输出；不能把未结束的思考当成答案。"""
    raw_output = tokenizer.decode(completion_ids, skip_special_tokens=True)
    thinking = thinking or raw_output.lstrip().startswith("<think>")
    if not thinking:
        return {
            "raw_output": raw_output, "reasoning_content": "", "content": raw_output.strip(),
            "thinking_complete": None, "reasoning_tokens": 0, "answer_tokens": len(completion_ids),
        }
    end_token = tokenizer.convert_tokens_to_ids("</think>")
    boundaries = [index for index, token in enumerate(completion_ids) if token == end_token]
    if not boundaries:
        return {
            "raw_output": raw_output,
            "reasoning_content": raw_output.strip().removeprefix("<think>").strip(),
            "content": "", "thinking_complete": False,
            "reasoning_tokens": len(completion_ids), "answer_tokens": 0,
        }
    boundary = boundaries[-1]
    reasoning = tokenizer.decode(completion_ids[:boundary], skip_special_tokens=True)
    # token 计数包含生成出的边界标记和 EOS，两部分之和等于 generated_tokens。
    return {
        "raw_output": raw_output,
        "reasoning_content": reasoning.strip().removeprefix("<think>").strip(),
        "content": tokenizer.decode(completion_ids[boundary + 1:], skip_special_tokens=True).strip(),
        "thinking_complete": True, "reasoning_tokens": boundary + 1,
        "answer_tokens": len(completion_ids) - boundary - 1,
    }


def evaluate_completion(db_path, generation, gold_sql, timeout_seconds, max_rows, *, gold_result=None):
    """生成失败也计入准确率，但只在 Gold 可执行时判错。"""
    from sql_evaluator import evaluate_sql
    from sql_executor import execute_sql

    failure = None
    if generation["thinking_complete"] is False:
        failure = ("thinking_incomplete", "模型未生成 </think>，没有可评测的最终答案。")
    elif generation["finish_reason"] == "length_limit":
        failure = ("generation_truncated", "生成达到 token 上限，最终答案可能不完整。")
    predicted_sql = extract_sql(generation["content"]) if failure is None else None
    if failure is None and not predicted_sql:
        failure = ("empty_answer", "模型的最终答案为空。")
    if failure is not None:
        gold = gold_result if gold_result is not None else execute_sql(
            db_path, gold_sql, timeout_seconds=timeout_seconds, max_rows=max_rows,
        )
        valid_gold = gold["status"] == "ok"
        return None, {
            "status": failure[0] if valid_gold else "gold_unavailable",
            "match": False if valid_gold else None, "error": failure[1],
            "generation_failure": failure[0], "order_sensitive": None,
            "gold": gold, "predicted": None,
        }
    return predicted_sql, evaluate_sql(
        db_path, predicted_sql, gold_sql, timeout_seconds=timeout_seconds, max_rows=max_rows,
        **({"gold_result": gold_result} if gold_result is not None else {}),
    )


class BaselineModel:
    """分词器加载一次；需要生成时再加载一次模型，供全部样本复用。"""

    def __init__(self, args):
        # 保持重型导入在函数内，SQL 的 spawn 子进程不会加载模型库。
        from transformers import AutoConfig, AutoTokenizer

        self.args = args
        self.config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        generation_prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}], add_generation_prompt=True, tokenize=False,
        )
        self.thinking = generation_prompt.rstrip().endswith("<think>")
        self.model = None
        self.load_seconds = None

    def prepare_inputs(self, prompt):
        # 只接收 prompt，Gold SQL 不会传给模型；不截断 Schema。
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True, tokenize=True, return_dict=True,
        )
        count = len(encoded["input_ids"])
        if count > self.args.max_prompt_tokens:
            raise InputLimitError(
                f"输入有 {count} tokens，超过上限 {self.args.max_prompt_tokens}；未截断。", count,
            )
        capacity = self.config.max_position_embeddings
        if count + self.args.max_new_tokens > capacity:
            raise InputLimitError("输入长度加生成上限超过模型上下文容量。", count)
        return encoded

    def load_model(self):
        import torch
        from transformers import AutoModelForCausalLM

        if self.model is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("当前环境无法使用 CUDA；请在 GPU 环境加 --generate 运行。")
        self.device = torch.device("cuda:0")
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.manual_seed(self.args.seed)
        torch.cuda.reset_peak_memory_stats(self.device)
        print("正在加载模型权重（本次评测只加载一次）……", flush=True)
        started = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(
            self.args.model_dir, local_files_only=True, dtype=self.dtype,
            device_map={"": 0}, attn_implementation="sdpa",
        )
        self.model.eval()
        torch.cuda.synchronize(self.device)
        self.load_seconds = round(time.perf_counter() - started, 3)
        self.generation_config = copy.deepcopy(self.model.generation_config)
        for name, value in generation_settings(self.args).items():
            setattr(self.generation_config, name, value)
        self.generation_config.pad_token_id = self.tokenizer.pad_token_id

    def generate_sql(self, encoded, sample_id):
        import torch

        # 每条样本使用固定种子，续跑时无需重放已完成样本的随机数状态。
        sample_seed = (self.args.seed + sample_id) % 2**63
        torch.manual_seed(sample_seed)
        tensors = {name: torch.tensor([value], device=self.device) for name, value in encoded.items()}
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(**tensors, generation_config=self.generation_config)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        count = len(encoded["input_ids"])
        completion_ids = outputs[0, count:].tolist()
        eos_ids = self.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        if completion_ids and completion_ids[-1] in (eos_ids or []):
            finish_reason = "eos"
        elif len(completion_ids) >= self.args.max_new_tokens:
            finish_reason = "length_limit"
        else:
            finish_reason = "other"
        return {
            **split_completion(self.tokenizer, completion_ids, self.thinking),
            **generation_settings(self.args),
            "prompt_tokens": count, "generated_tokens": len(completion_ids),
            "finish_reason": finish_reason, "thinking_mode": self.thinking,
            "seed": self.args.seed, "sample_seed": sample_seed, "dtype": str(self.dtype),
            "device": torch.cuda.get_device_name(self.device), "torch_version": torch.__version__,
            "model_load_seconds": self.load_seconds, "generation_seconds": round(elapsed, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(self.device) / 1024**3, 3),
        }


def _json_default(value):
    if isinstance(value, bytes):
        return {"sqlite_blob_hex": value.hex()}
    raise TypeError(f"无法写入 JSON 的类型：{type(value).__name__}")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8",
    )
    temporary.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_config(args, samples):
    from sql_executor import register_sqlite_math_functions

    versions = {}
    for package in ("torch", "transformers", "accelerate", "sqlglot", "tokenizers", "safetensors"):
        versions[package] = metadata.version(package)
    with closing(sqlite3.connect(":memory:")) as connection:
        fallback_functions = register_sqlite_math_functions(connection)
    data_path, database_root = DATASETS[args.split]
    model_files = sorted(args.model_dir.glob("*.safetensors"))
    config_files = [args.model_dir / name for name in (
        "config.json", "generation_config.json", "tokenizer_config.json",
        "tokenizer.json", "model.safetensors.index.json",
    )]
    if not model_files:
        raise FileNotFoundError(f"没有找到 safetensors 模型权重：{args.model_dir}")
    index_path = args.model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        expected_files = set(index["weight_map"].values())
        if not expected_files:
            raise ValueError("模型权重索引为空。")
        for filename in expected_files:
            path = args.model_dir / filename
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"模型分片缺失或为空：{path}")
    elif not (args.model_dir / "model.safetensors").is_file():
        raise FileNotFoundError("缺少 model.safetensors 或模型分片索引。")
    if any(path.stat().st_size == 0 for path in model_files):
        raise ValueError("存在空模型权重文件。")
    return {
        "schema_version": 2, "model": args.model_name, "model_dir": str(args.model_dir),
        "split": args.split, "data_file": str(data_path.resolve()),
        "data_sha256": file_digest(data_path), "database_root": str(database_root.resolve()),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "model_config_sha256": {path.name: file_digest(path) for path in config_files if path.is_file()},
        "weight_files": {path.name: {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
                         for path in model_files},
        "max_prompt_tokens": args.max_prompt_tokens, **generation_settings(args),
        "seed": args.seed, "sample_seed_formula": "(seed + sample_id) % 2**63",
        "timeout_seconds": args.timeout_seconds, "max_rows": args.max_rows,
        "python": platform.python_version(), "package_versions": versions,
        "sqlite_version": sqlite3.sqlite_version, "sqlite_fallback_functions": fallback_functions,
        "code_sha256": {name: file_digest(PROJECT_DIR / name)
                        for name in ("model_inference.py", "sql_executor.py", "sql_evaluator.py")},
    }


def load_results(path, samples):
    """续跑时仅恢复完整行；写入时中断留下的最后半行会被舍弃。"""
    if not path.exists():
        return []
    expected = {sample["sample_id"]: sample for sample in samples}
    raw = path.read_bytes()
    records = []
    seen = set()
    committed_bytes = 0
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        record = json.loads(line)
        identifier = record["sample_id"]
        if identifier not in expected or identifier in seen:
            raise ValueError("已有预测的 sample_id 无效或重复，请使用新的输出目录。")
        for field in ("db_id", "prompt", "gold_sql"):
            if record[field] != expected[identifier][field]:
                raise ValueError("已有预测与当前数据不一致，请使用新的输出目录。")
        seen.add(identifier)
        records.append(record)
        committed_bytes += len(line)
    if committed_bytes != len(raw):
        with path.open("r+b") as file:
            file.truncate(committed_bytes)
        print("已移除中断时未写完的最后一行，将重新评测该样本。", flush=True)
    return records


def summarize(records, total):
    correct = sum(record["evaluation"]["match"] is True for record in records)
    incorrect = sum(record["evaluation"]["match"] is False for record in records)
    scored = correct + incorrect
    generations = [record["generation"] for record in records if record["generation"] is not None]
    predicted = [record["evaluation"].get("predicted") for record in records]
    predicted = [result for result in predicted if result is not None]
    sql_errors = sum(result["status"] in {"sql_error", "blocked", "timeout", "result_limit"}
                     for result in predicted)
    truncated = sum(item["finish_reason"] == "length_limit" for item in generations)
    return {
        "total_samples": total, "completed_samples": len(records), "complete": len(records) == total,
        "scored_samples": scored, "correct_samples": correct, "incorrect_samples": incorrect,
        "unscored_samples": len(records) - scored,
        "execution_accuracy": correct / scored if scored else None,
        "evaluation_coverage": scored / total if total else 0,
        "accuracy_definition": "correct_samples / scored_samples；无法判分的样本单独统计",
        "status_counts": dict(Counter(record["evaluation"]["status"] for record in records)),
        "predicted_status_counts": dict(Counter(result["status"] for result in predicted)),
        "sql_error_rate": sql_errors / len(predicted) if predicted else None,
        "sql_error_rate_definition": "(sql_error + blocked + timeout + result_limit) / 预测 SQL 实际执行数",
        "generated_samples": len(generations), "truncated_samples": truncated,
        "truncation_rate": truncated / len(generations) if generations else None,
        "unfinished_thinking_samples": sum(item["thinking_complete"] is False for item in generations),
        "generation_failure_counts": dict(Counter(
            record["evaluation"]["generation_failure"] for record in records
            if "generation_failure" in record["evaluation"]
        )),
        "average_prompt_tokens": sum(item["prompt_tokens"] for item in generations) / len(generations)
        if generations else None,
        "average_generated_tokens": sum(item["generated_tokens"] for item in generations) / len(generations)
        if generations else None,
        "average_reasoning_tokens": sum(item["reasoning_tokens"] for item in generations) / len(generations)
        if generations else None,
        "average_answer_tokens": sum(item["answer_tokens"] for item in generations) / len(generations)
        if generations else None,
        "average_generation_seconds": sum(item["generation_seconds"] for item in generations) / len(generations)
        if generations else None,
    }


def run(args):
    samples = load_samples(args.split, args.limit, args.sample_id)
    config = run_config(args, samples)
    config_path = args.output_dir / "run_config.json"
    predictions_path = args.output_dir / "predictions.jsonl"
    summary_path = args.output_dir / "summary.json"
    records = []
    if args.generate:
        if args.resume:
            if not config_path.is_file():
                raise ValueError("没有找到原运行配置；首次评测请去掉 --resume。")
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if previous["config"] != config:
                raise ValueError("数据、模型、选中样本、参数或环境版本发生变化，请使用新的输出目录。")
            records = load_results(predictions_path, samples)
        elif any(path.exists() for path in (config_path, predictions_path, summary_path)):
            raise FileExistsError("输出目录已有评测记录；请加 --resume 或使用新的 --output-dir。")

    runner = BaselineModel(args)
    counts = []
    issues = {}
    for sample in samples:
        try:
            encoded = runner.prepare_inputs(sample["prompt"])
            counts.append(len(encoded["input_ids"]))
        except InputLimitError as error:
            counts.append(error.prompt_tokens)
            issues[sample["sample_id"]] = str(error)
    check = {
        "mode": "check-only", "split": args.split, "samples": len(samples),
        "model": args.model_name, "model_dir": str(args.model_dir),
        "thinking_mode": runner.thinking, "generation_settings": generation_settings(args),
        "output_dir": str(args.output_dir),
        "databases": len({sample["db_id"] for sample in samples}),
        "min_prompt_tokens": min(counts), "max_prompt_tokens": max(counts),
        "input_limit_samples": len(issues), "input_limit_details": issues,
        "sqlite_fallback_functions": config["sqlite_fallback_functions"],
        "note": "仅检查输入长度、数据库路径和运行配置；未加载模型权重或执行全部 Gold SQL。",
    }
    print(json.dumps(check, ensure_ascii=False, indent=2), flush=True)
    if not args.generate:
        return check

    completed = {record["sample_id"] for record in records}
    pending = [sample for sample in samples if sample["sample_id"] not in completed]
    if any(sample["sample_id"] not in issues for sample in pending):
        runner.load_model()
    if not args.resume:
        save_json(config_path, {"created_at": datetime.now(timezone.utc).isoformat(), "config": config})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with predictions_path.open("a", encoding="utf-8", newline="\n") as file:
            for sample in pending:
                identifier = sample["sample_id"]
                generation = None
                predicted_sql = None
                if identifier in issues:
                    evaluation = {"status": "input_limit", "match": None, "error": issues[identifier]}
                else:
                    encoded = runner.prepare_inputs(sample["prompt"])
                    generation = runner.generate_sql(encoded, identifier)
                    db_path = DATASETS[args.split][1] / sample["db_id"] / f"{sample['db_id']}.sqlite"
                    predicted_sql, evaluation = evaluate_completion(
                        db_path, generation, sample["gold_sql"],
                        timeout_seconds=args.timeout_seconds, max_rows=args.max_rows,
                    )
                record = {
                    **sample, "generation": generation,
                    "predicted_sql": predicted_sql, "evaluation": evaluation,
                }
                file.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")
                file.flush()
                records.append(record)
                save_json(summary_path, summarize(records, len(samples)))
                print(f"[{len(records)}/{len(samples)}] sample_id={identifier} "
                      f"status={evaluation['status']} match={evaluation['match']}", flush=True)
    finally:
        save_json(summary_path, summarize(records, len(samples)))
    summary = summarize(records, len(samples))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"saved_to={args.output_dir}", flush=True)
    return summary


def main():
    args = parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()

