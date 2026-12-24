"""划分 BIRD 的 GRPO 数据并生成 veRL Parquet。"""

import argparse
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data/bird/train/train_prompts_grpo.jsonl"
OUTPUT_DIR = PROJECT_DIR / "outputs/grpo/data"
SINGLE_TURN_COUNT = 1600
MULTI_TURN_COUNT = 800
VAL_COUNT = 200


def load_rows(input_file):
    rows = []
    seen_ids = set()
    seen_questions = set()
    with input_file.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row.get("sample_id")
            if type(sample_id) is not int or sample_id in seen_ids:
                raise ValueError(f"第 {line_number} 行的 sample_id 无效或重复")
            seen_ids.add(sample_id)
            for field in ("prompt", "db_id", "gold_sql"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"sample_id={sample_id} 缺少有效的 {field}")
            prompt = row["prompt"].replace("\r\n", "\n")
            _, marker, question = prompt.rpartition("\nQuestion:\n")
            question = question.strip()
            if not marker or not question:
                raise ValueError(f"sample_id={sample_id} 缺少 Question 段")
            key = (row["db_id"], " ".join(question.split()).casefold())
            if key not in seen_questions:
                seen_questions.add(key)
                rows.append({**row, "question": question})
    return rows


def to_verl_row(row, multi_turn):
    return {
        "data_source": "text2sql",
        "agent_name": "sql_agent" if multi_turn else "single_turn_agent",
        "prompt": [{"role": "user", "content": row["question"] if multi_turn else row["prompt"]}],
        "reward_model": {"style": "rule", "ground_truth": row["gold_sql"]},
        "extra_info": {"db_id": row["db_id"], "index": row["sample_id"]},
    }


def prepare(input_file, output_dir, seed, val_mode):
    rows = load_rows(input_file)
    random.Random(seed).shuffle(rows)
    multi_start = SINGLE_TURN_COUNT
    val_start = multi_start + MULTI_TURN_COUNT
    end = val_start + VAL_COUNT
    if len(rows) < end:
        raise ValueError(f"需要至少 {end} 道不同的题，实际有 {len(rows)} 道")
    splits = {
        "train_single_turn.parquet": (rows[:multi_start], False),
        "train_multi_turn.parquet": (rows[multi_start:val_start], True),
        "val.parquet": (rows[val_start:end], val_mode == "multi-turn"),
    }
    for filename in splits:
        path = output_dir / filename
        if path.exists():
            raise FileExistsError(f"{path} 已存在，请指定其他 --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, (samples, multi_turn) in splits.items():
        path = output_dir / filename
        table = pa.Table.from_pylist([to_verl_row(row, multi_turn) for row in samples])
        pq.write_table(table, path)
        print(f"{path}  {table.num_rows} 条")
    print(f"剩余 {len(rows) - end} 道不同的题未分配")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=INPUT_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-mode", choices=("single-turn", "multi-turn"), default="single-turn",
                        help="验证集的提示词和 Agent 格式")
    args = parser.parse_args()
    prepare(args.input_file, args.output_dir, args.seed, args.val_mode)


if __name__ == "__main__":
    main()
