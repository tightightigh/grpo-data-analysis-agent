"""将评测使用的固定 LoRA 合并为 vLLM 可直接加载的模型。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"输出目录已存在：{args.output_dir}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(base, args.adapter_dir, local_files_only=True)
    merged = model.merge_and_unload(safe_merge=True)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        staged = Path(temporary) / "merged"
        merged.save_pretrained(staged, safe_serialization=True)
        tokenizer.save_pretrained(staged)
        staged.rename(args.output_dir)
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()
