"""验证批量生成的 padding、EOS、时间统计及部分批次续跑。"""

import json
import sqlite3
import sys
from contextlib import closing, nullcontext
from types import SimpleNamespace

import pytest

import model_inference as baseline
import model_inference_batch as batch


@pytest.mark.parametrize(
    "tokens,eos,limit,expected,reason",
    [
        ([10, 151645, 151643, 151643], [151645, 151643], 4, [10, 151645], "eos"),
        ([10, 151643, 151643], 151643, 3, [10, 151643], "eos"),
        ([10, 11, 12], None, 3, [10, 11, 12], "length_limit"),
    ],
)
def test_finished_rows_discard_batch_padding(tokens, eos, limit, expected, reason):
    assert batch.completion_tokens(tokens, eos, limit) == (expected, reason)


def test_batch_arguments_have_separate_outputs():
    args = batch.parse_args(["--batch-size", "4"])
    assert args.batch_size == 4
    assert args.output_dir.name == "test_batch4"
    assert args.output_dir != baseline.parse_args([]).output_dir
    explicit = batch.parse_args(["--batch-size", "2", "--output-dir", "outputs/custom_batch"])
    assert explicit.output_dir.name == "custom_batch"
    with pytest.raises(SystemExit):
        batch.parse_args(["--batch-size", "0"])


@pytest.fixture(scope="module")
def tokenizer():
    if not (baseline.MODEL_DIR / "tokenizer.json").is_file():
        pytest.skip("需要本地 Thinking tokenizer")
    transformers = pytest.importorskip("transformers")
    value = transformers.AutoTokenizer.from_pretrained(baseline.MODEL_DIR, local_files_only=True)
    value.padding_side = "left"
    return value


def test_variable_lengths_keep_complete_answers_and_correct_token_counts(tokenizer, monkeypatch):
    short = tokenizer.encode("Done</think>SELECT 1<|im_end|>", add_special_tokens=False)
    long = tokenizer.encode("Still thinking " * 30, add_special_tokens=False)
    assert len(long) > len(short)
    seeds = []
    captured = {}
    fake_torch = SimpleNamespace(
        manual_seed=seeds.append, tensor=lambda value, device: value,
        inference_mode=nullcontext, __version__="test",
        cuda=SimpleNamespace(
            synchronize=lambda device: None, get_device_name=lambda device: "test GPU",
            max_memory_allocated=lambda device: 2**30,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    ticks = iter([10.0, 14.0])
    monkeypatch.setattr(batch.time, "perf_counter", lambda: next(ticks))

    class Output:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, key):
            return SimpleNamespace(tolist=lambda: self.values[key[0]][key[1]])

    def generate(input_ids, attention_mask, generation_config):
        captured.update(input_ids=input_ids, attention_mask=attention_mask)
        completions = [short + [tokenizer.pad_token_id] * (len(long) - len(short)), long]
        return Output([prompt + completion for prompt, completion in zip(input_ids, completions)])

    runner = batch.BatchModel.__new__(batch.BatchModel)
    runner.args = batch.parse_args(["--max-new-tokens", str(len(long))])
    runner.tokenizer = tokenizer
    runner.thinking = True
    runner.device, runner.dtype, runner.load_seconds = "cuda:0", "bfloat16", 0
    runner.model = SimpleNamespace(generate=generate)
    runner.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
    encoded = [
        {"input_ids": [100, 101], "attention_mask": [1, 1]},
        {"input_ids": [100, 101, 102, 103], "attention_mask": [1, 1, 1, 1]},
    ]
    result = runner.generate_batch(encoded, [5, 6], group_first_id=5)
    assert captured["input_ids"][0][:2] == [tokenizer.pad_token_id] * 2
    assert captured["attention_mask"][0] == [0, 0, 1, 1]
    assert result[5]["content"] == "SELECT 1"
    assert result[5]["generated_tokens"] == len(short)
    assert result[5]["prompt_tokens"] == 2
    assert result[5]["finish_reason"] == "eos"
    assert result[6]["finish_reason"] == "length_limit"
    assert result[6]["thinking_complete"] is False
    assert result[6]["content"] == ""
    assert seeds == [47]
    assert result[5]["sample_seed"] is None
    assert result[5]["batch_seed"] == result[6]["batch_seed"] == 47
    assert sum(row["generation_seconds"] for row in result.values()) == 4.0
    for row in result.values():
        assert row["reasoning_tokens"] + row["answer_tokens"] == row["generated_tokens"]


def test_partial_batch_resume_preserves_original_groups(tokenizer, tmp_path, monkeypatch):
    db_root = tmp_path / "databases"
    db_dir = db_root / "numbers"
    db_dir.mkdir(parents=True)
    with closing(sqlite3.connect(db_dir / "numbers.sqlite")) as connection:
        connection.execute("CREATE TABLE numbers (n INTEGER)")
        connection.execute("INSERT INTO numbers VALUES (6)")
        connection.commit()
    samples = [
        {"sample_id": index, "db_id": "numbers", "prompt": "oversized" if index == 2 else "Read n", "gold_sql": "SELECT n FROM numbers"}
        for index in range(4)
    ]
    data_file = tmp_path / "samples.jsonl"
    data_file.write_text("".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"mock backend only")
    monkeypatch.setitem(baseline.DATASETS, "test", (data_file, db_root))
    monkeypatch.setattr(baseline.metadata, "version", lambda name: "test")
    generated_groups = []
    loads = []

    class FakeRunner:
        thinking = True

        def __init__(self, args):
            self.args = args

        def prepare_inputs(self, prompt):
            if prompt == "oversized":
                raise baseline.InputLimitError("too long", 999999)
            return {"input_ids": [42]}

        def load_model(self):
            loads.append(True)

        def generate_batch(self, encoded, identifiers, group_first_id):
            generated_groups.append((list(identifiers), group_first_id))
            batch_seed = (self.args.seed + group_first_id) % 2**63
            result = {}
            for identifier in identifiers:
                text = f"Reasoning with batch seed {batch_seed}</think>SELECT n FROM numbers<|im_end|>"
                ids = tokenizer.encode(text, add_special_tokens=False)
                result[identifier] = {
                    **baseline.split_completion(tokenizer, ids, True),
                    "finish_reason": "eos", "generated_tokens": len(ids), "prompt_tokens": 1,
                    "generation_seconds": 4 / len(identifiers), "batch_generation_seconds": 4,
                    "batch_sample_ids": list(identifiers), "batch_seed": batch_seed,
                }
            return result

    monkeypatch.setattr(batch, "BatchModel", FakeRunner)
    original_evaluate = baseline.evaluate_completion
    evaluations = [0]

    def interrupt_once(*args, **kwargs):
        evaluations[0] += 1
        if evaluations[0] == 2:
            raise RuntimeError("interrupted between batch records")
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(baseline, "evaluate_completion", interrupt_once)
    options = ["--generate", "--batch-size", "2", "--model-dir", str(model_dir), "--output-dir", str(tmp_path / "results")]
    with pytest.raises(RuntimeError, match="interrupted"):
        batch.run(batch.parse_args(options))
    prediction_file = tmp_path / "results/predictions.jsonl"
    first_committed = prediction_file.read_text(encoding="utf-8").splitlines()[0]
    summary = batch.run(batch.parse_args(options + ["--resume"]))
    records = [json.loads(line) for line in prediction_file.read_text(encoding="utf-8").splitlines()]
    assert prediction_file.read_text(encoding="utf-8").splitlines()[0] == first_committed
    assert [row["sample_id"] for row in records] == [0, 1, 2, 3]
    assert generated_groups == [([0, 1], 0), ([0, 1], 0), ([3], 2)]
    assert records[0]["generation"]["batch_seed"] == records[1]["generation"]["batch_seed"] == 42
    assert records[3]["generation"]["batch_seed"] == 44
    assert summary["execution_accuracy"] == 1
    assert summary["scored_samples"] == 3
    assert summary["status_counts"] == {"compared": 3, "input_limit": 1}
    assert summary["generation_seconds"] == 8
    assert summary["output_tokens_per_second"] > 0
    batch.run(batch.parse_args(options + ["--resume"]))
    assert len(loads) == 2
    assert generated_groups == [([0, 1], 0), ([0, 1], 0), ([3], 2)]
    with pytest.raises(ValueError, match="批大小"):
        batch.run(batch.parse_args(options + ["--resume", "--batch-size", "4"]))
