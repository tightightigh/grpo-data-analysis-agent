"""使用 vLLM 持续批处理评测 SQL，每条请求完成后立即保存结果。

目标为 requirement.txt 中的 Linux / CUDA 环境。模型、prompt 和 SQL
评测逻辑与原入口共用；每条请求使用独立种子，续跑只重新提交未保存的样本。
"""

import argparse
import json
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import model_inference as baseline


TIMING_DEFINITION = "engine step wall time shared by completions; excludes SQL evaluation and initialization"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--adapter-dir", type=Path, help="LoRA 权重目录，配合 --model-dir 使用")
    argv = list(sys.argv[1:] if argv is None else argv)
    engine, remaining = parser.parse_known_args(argv)
    if engine.max_num_seqs <= 0 or engine.max_num_batched_tokens < engine.max_num_seqs:
        parser.error("--max-num-seqs 必须为正；--max-num-batched-tokens 不能小于它。")
    if not 0 < engine.gpu_memory_utilization < 1:
        parser.error("--gpu-memory-utilization 必须在 (0, 1) 内。")
    if "--help" in remaining or "-h" in remaining:
        print("vLLM 额外参数：--max-num-seqs（默认 8）、--max-num-batched-tokens（8192）、"
              "--gpu-memory-utilization（0.85）、--enforce-eager、--adapter-dir。\n")
    args = baseline.parse_args(remaining)
    for name, value in vars(engine).items():
        setattr(args, name, value)
    if args.adapter_dir is not None:
        if not any(option == "--model-dir" or option.startswith("--model-dir=") for option in remaining):
            parser.error("--adapter-dir 需要显式指定训练 LoRA 时使用的 --model-dir。")
        args.adapter_dir = args.adapter_dir.resolve()
    if not any(option == "--output-dir" or option.startswith("--output-dir=") for option in remaining):
        suffix = "_lora" if args.adapter_dir is not None else ""
        args.output_dir = args.output_dir.parent / f"{args.split}_vllm{suffix}"
    return args


def lora_rank_limit(adapter_dir):
    config_path = adapter_dir / "adapter_config.json"
    for path in (config_path, adapter_dir / "adapter_model.safetensors"):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"LoRA 文件缺失或为空：{path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ranks = [config.get("r"), *(config.get("rank_pattern") or {}).values()]
    if config.get("peft_type") != "LORA" or any(type(rank) is not int or rank <= 0 for rank in ranks):
        raise ValueError(f"LoRA 配置无效：{config_path}")
    for limit in (8, 16, 32, 64, 128, 256, 320, 512):
        if limit >= max(ranks):
            return limit
    raise ValueError(f"LoRA rank 超过 vLLM 0.11.0 支持的上限：{max(ranks)}")


def engine_settings(args, context_capacity):
    return {
        "model": str(args.model_dir), "dtype": "bfloat16", "tensor_parallel_size": 1,
        "max_model_len": min(context_capacity, args.max_prompt_tokens + args.max_new_tokens),
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_chunked_prefill": True, "enable_prefix_caching": True,
        "enforce_eager": args.enforce_eager, "seed": args.seed,
        "generation_config": "auto", "trust_remote_code": False,
    }


def sampling_settings(args, sample_id):
    return {
        "n": 1, "max_tokens": args.max_new_tokens,
        "temperature": args.temperature if args.do_sample else 0.0,
        "top_p": args.top_p if args.do_sample else 1.0,
        "top_k": args.top_k if args.do_sample and args.top_k else -1,
        "min_p": 0.0, "seed": (args.seed + sample_id) % 2**63,
        "detokenize": False,
    }


class VLLMModel(baseline.BaselineModel):
    lora_request = None

    def __init__(self, args):
        super().__init__(args)
        self.engine = None
        generation_config = args.model_dir / "generation_config.json"
        eos_ids = self.config.eos_token_id
        if generation_config.is_file():
            eos_ids = json.loads(generation_config.read_text(encoding="utf-8")).get("eos_token_id", eos_ids)
        self.eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())

    def load_model(self, *, adapter_dir=None, max_lora_rank=16):
        import torch
        from vllm import EngineArgs, LLMEngine, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        if self.engine is not None:
            return
        if not torch.cuda.is_available():
            raise RuntimeError("vLLM 入口需要 Linux / NVIDIA GPU 环境。")
        print("正在初始化 vLLM（包括权重加载、缓存规划和可能的编译预热）……", flush=True)
        started = time.perf_counter()
        options = engine_settings(self.args, self.config.max_position_embeddings)
        if adapter_dir is not None:
            from vllm.lora.request import LoRARequest

            options.update(enable_lora=True, max_lora_rank=max_lora_rank)
            self.lora_request = LoRARequest("sft", 1, str(adapter_dir))
        self.engine = LLMEngine.from_engine_args(EngineArgs(**options))
        self.load_seconds = round(time.perf_counter() - started, 3)
        self.SamplingParams = SamplingParams
        self.output_kind = RequestOutputKind.FINAL_ONLY
        self.device_name = torch.cuda.get_device_name(0)
        self.torch_version = torch.__version__

    def submit_generation(self, request_id, item, sampling_id, max_new_tokens=None):
        settings = sampling_settings(self.args, item.get("sampling_id", sampling_id))
        limit = item.get("max_new_tokens", max_new_tokens)
        if limit is not None:
            settings["max_tokens"] = limit
        params = self.SamplingParams(**settings, output_kind=self.output_kind)
        kwargs = {"lora_request": self.lora_request} if self.lora_request is not None else {}
        self.engine.add_request(
            str(request_id), {"prompt_token_ids": item["input_ids"]}, params, **kwargs,
        )
        return settings

    def completed_tokens(self, output):
        if len(output.outputs) != 1:
            raise RuntimeError("vLLM 返回了非单候选的结果。")
        candidate = output.outputs[0]
        reason = {"stop": "eos", "length": "length_limit"}.get(candidate.finish_reason)
        if reason is None:
            raise RuntimeError(f"vLLM 请求 {output.request_id} 异常结束：{candidate.finish_reason}")
        ids = list(candidate.token_ids)
        if reason == "length_limit" and ids and ids[-1] in self.eos_ids:
            reason = "eos"
        return ids, reason

    def stream_generations(self, encoded, identifiers, *, max_new_tokens=None, return_token_ids=False):
        remaining = set()
        submitted = {}
        since_completion = 0.0
        try:
            for sample_id in identifiers:
                started = time.perf_counter()
                settings = self.submit_generation(sample_id, encoded[sample_id], sample_id, max_new_tokens)
                submitted[sample_id] = (started, settings)
                remaining.add(sample_id)
            while self.engine.has_unfinished_requests():
                started = time.perf_counter()
                outputs = self.engine.step()
                finished_at = time.perf_counter()
                since_completion += finished_at - started
                finished = [output for output in outputs if output.finished]
                if not finished:
                    continue
                shared_seconds = since_completion / len(finished)
                since_completion = 0.0
                for output in finished:
                    sample_id = int(output.request_id)
                    if sample_id not in remaining:
                        raise RuntimeError("vLLM 返回了重复或未知的结果。")
                    ids, reason = self.completed_tokens(output)
                    candidate = output.outputs[0]
                    submitted_at, settings = submitted[sample_id]
                    generation = {
                        **baseline.split_completion(self.tokenizer, ids, self.thinking),
                        **baseline.generation_settings(self.args),
                        "prompt_tokens": len(encoded[sample_id]["input_ids"]),
                        "generated_tokens": len(ids), "finish_reason": reason,
                        "engine_finish_reason": candidate.finish_reason,
                        "stop_reason": candidate.stop_reason, "thinking_mode": self.thinking,
                        "seed": self.args.seed, "sample_seed": settings["seed"],
                        "generation_seconds": round(shared_seconds, 6),
                        "request_latency_seconds": round(finished_at - submitted_at, 3),
                        "dtype": "torch.bfloat16", "device": self.device_name,
                        "torch_version": self.torch_version, "model_load_seconds": self.load_seconds,
                        # vLLM 的模型通常位于工作进程，父进程的 PyTorch 峰值没有代表性。
                        "peak_allocated_gib": None,
                    }
                    if return_token_ids:
                        generation["token_ids"] = ids
                    generation["max_new_tokens"] = settings["max_tokens"]
                    remaining.remove(sample_id)
                    yield sample_id, generation
            if remaining:
                raise RuntimeError(f"vLLM 未返回全部请求：{sorted(remaining)}")
        finally:
            if remaining:
                self.engine.abort_request([str(sample_id) for sample_id in sorted(remaining)])


def run_config(args, samples, context_capacity, adapter=None):
    config = baseline.run_config(args, samples)
    config.update({
        "schema_version": 4, "inference_backend": "vllm",
        "engine_settings": engine_settings(args, context_capacity),
        "generation_seconds_definition": TIMING_DEFINITION,
        "request_latency_seconds_definition": "wall time since submission, including queue; overlaps other requests",
    })
    config["package_versions"]["vllm"] = baseline.metadata.version("vllm")
    config["code_sha256"][Path(__file__).name] = baseline.file_digest(Path(__file__))
    if adapter is not None:
        directory = adapter["adapter_dir"]
        config["adapter"] = {
            "path": str(directory),
            "sha256": {name: baseline.file_digest(directory / name)
                       for name in ("adapter_config.json", "adapter_model.safetensors")},
        }
        config["engine_settings"].update(enable_lora=True, max_lora_rank=adapter["max_lora_rank"])
    return config


def summarize(records, total):
    summary = baseline.summarize(records, total)
    generations = [row["generation"] for row in records if row["generation"] is not None]
    seconds = sum(row["generation_seconds"] for row in generations)
    summary.update({
        "inference_backend": "vllm", "generation_seconds_definition": TIMING_DEFINITION,
        "engine_step_seconds": round(seconds, 6),
        "output_tokens_per_second": sum(row["generated_tokens"] for row in generations) / seconds
        if seconds else None,
        "average_request_latency_seconds": sum(row["request_latency_seconds"] for row in generations) / len(generations)
        if generations else None,
    })
    return summary


def run(args):
    adapter_dir = getattr(args, "adapter_dir", None)
    adapter = {"adapter_dir": adapter_dir, "max_lora_rank": lora_rank_limit(adapter_dir)} if adapter_dir else None
    samples = baseline.load_samples(args.split, args.limit, args.sample_id)
    runner = VLLMModel(args)
    config = run_config(args, samples, runner.config.max_position_embeddings, adapter=adapter)
    config_path = args.output_dir / "run_config.json"
    predictions_path = args.output_dir / "predictions.jsonl"
    summary_path = args.output_dir / "summary.json"
    records = []
    if args.generate:
        if args.resume:
            if not config_path.is_file():
                raise ValueError("没有找到原运行配置；首次评测请去掉 --resume。")
            if json.loads(config_path.read_text(encoding="utf-8"))["config"] != config:
                raise ValueError("数据、模型、vLLM 参数或环境发生变化，请使用新的输出目录。")
            records = baseline.load_results(predictions_path, samples)
        elif any(path.exists() for path in (config_path, predictions_path, summary_path)):
            raise FileExistsError("输出目录已有评测记录；请加 --resume 或使用新的 --output-dir。")

    encoded = {}
    counts = []
    issues = {}
    for sample in samples:
        try:
            item = runner.prepare_inputs(sample["prompt"])
            encoded[sample["sample_id"]] = item
            counts.append(len(item["input_ids"]))
        except baseline.InputLimitError as error:
            counts.append(error.prompt_tokens)
            issues[sample["sample_id"]] = str(error)
    check = {
        "mode": "check-only", "model": args.model_name, "samples": len(samples),
        "thinking_mode": runner.thinking, "engine_settings": config["engine_settings"],
        "generation_settings": baseline.generation_settings(args),
        "min_prompt_tokens": min(counts), "max_prompt_tokens": max(counts),
        "input_limit_samples": len(issues), "input_limit_details": issues,
        "output_dir": str(args.output_dir),
        "note": "仅检查配置和输入，未初始化 GPU 引擎或验证速度与显存。",
    }
    if adapter is not None:
        check["adapter_dir"] = str(adapter_dir)
    print(json.dumps(check, ensure_ascii=False, indent=2), flush=True)
    if not args.generate:
        return check
    completed = {row["sample_id"] for row in records}
    pending = [sample for sample in samples if sample["sample_id"] not in completed]
    active = [sample["sample_id"] for sample in pending if sample["sample_id"] not in issues]
    if active:
        runner.load_model(**(adapter or {}))
    if not args.resume:
        baseline.save_json(config_path, {"created_at": datetime.now(timezone.utc).isoformat(), "config": config})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected = {sample["sample_id"]: sample for sample in samples}
    try:
        with predictions_path.open("a", encoding="utf-8", newline="\n") as file:
            def commit(sample_id, generation, predicted_sql, evaluation):
                if sample_id in completed:
                    raise RuntimeError(f"重复的预测记录：{sample_id}")
                record = {**expected[sample_id], "generation": generation,
                          "predicted_sql": predicted_sql, "evaluation": evaluation}
                file.write(json.dumps(record, ensure_ascii=False, default=baseline._json_default) + "\n")
                file.flush()
                records.append(record)
                completed.add(sample_id)
                baseline.save_json(summary_path, summarize(records, len(samples)))
                print(f"[{len(records)}/{len(samples)}] sample_id={sample_id} "
                      f"status={evaluation['status']} match={evaluation['match']}", flush=True)

            for sample in pending:
                sample_id = sample["sample_id"]
                if sample_id in issues:
                    commit(sample_id, None, None, {"status": "input_limit", "match": None, "error": issues[sample_id]})
            if active:
                print(f"已提交 {len(active)} 条请求，最多同时调度 {args.max_num_seqs} 条。", flush=True)
                with closing(runner.stream_generations(encoded, active)) as stream:
                    for sample_id, generation in stream:
                        sample = expected[sample_id]
                        db_path = baseline.DATASETS[args.split][1] / sample["db_id"] / f"{sample['db_id']}.sqlite"
                        predicted_sql, evaluation = baseline.evaluate_completion(
                            db_path, generation, sample["gold_sql"], args.timeout_seconds, args.max_rows,
                        )
                        commit(sample_id, generation, predicted_sql, evaluation)
    finally:
        baseline.save_json(summary_path, summarize(records, len(samples)))
    summary = summarize(records, len(samples))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"saved_to={args.output_dir}", flush=True)
    return summary


def main():
    args = parse_args()
    try:
        run(args)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
