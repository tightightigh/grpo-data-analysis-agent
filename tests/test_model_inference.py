"""Thinking 输出与评测回归测试；不加载模型权重或使用 GPU。"""

import json
import random
import sqlite3
import sys
from contextlib import closing, nullcontext
from types import SimpleNamespace

import pytest

import model_inference as inference


@pytest.fixture(scope="module")
def tokenizer():
    from jinja2 import Environment
    from tokenizers import Tokenizer

    model_dir = inference.MODEL_DIR
    if not (model_dir / "tokenizer.json").is_file():
        pytest.skip("需要本地 Thinking 模型的 tokenizer.json")
    config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    backend = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    template = Environment().from_string(config["chat_template"])

    class LocalTokenizer:
        pad_token_id = 151643

        def encode(self, text):
            return backend.encode(text, add_special_tokens=False).ids

        def decode(self, ids, skip_special_tokens=True):
            return backend.decode(ids, skip_special_tokens=skip_special_tokens)

        def convert_tokens_to_ids(self, token):
            return backend.token_to_id(token)

        def apply_chat_template(self, messages, add_generation_prompt, tokenize, return_dict=False):
            text = template.render(messages=messages, add_generation_prompt=add_generation_prompt)
            if not tokenize:
                return text
            ids = self.encode(text)
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return LocalTokenizer()


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "numbers.sqlite"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE numbers (n INTEGER)")
        connection.executemany("INSERT INTO numbers VALUES (?)", [(1,), (2,), (3,)])
        connection.commit()
    return path


def completion(tokenizer, text, *, thinking=True, finish_reason="eos"):
    ids = tokenizer.encode(text)
    return {
        **inference.split_completion(tokenizer, ids, thinking),
        "finish_reason": finish_reason, "generated_tokens": len(ids),
        "prompt_tokens": 1, "generation_seconds": 0.1,
    }


@pytest.mark.parametrize("opening", ["", "<think>\n"])
def test_only_final_sql_reaches_evaluator(tokenizer, database, opening):
    generation = completion(
        tokenizer, opening + "An incorrect candidate is SELECT 999.\n</think>\n"
        "```sql\nSELECT SUM(n) FROM numbers\n```<|im_end|>",
    )
    sql, evaluation = inference.evaluate_completion(
        database, generation, "SELECT 6", timeout_seconds=10, max_rows=100,
    )
    assert sql == "SELECT SUM(n) FROM numbers"
    assert evaluation["match"] is True
    assert "SELECT 999" in generation["reasoning_content"]
    assert "</think>" in generation["raw_output"]
    assert generation["reasoning_tokens"] + generation["answer_tokens"] == generation["generated_tokens"]


@pytest.mark.parametrize(
    "text,finish_reason,status",
    [
        ("I might try SELECT 999", "length_limit", "thinking_incomplete"),
        ("Still thinking", "eos", "thinking_incomplete"),
        ("Done</think>SELECT 6", "length_limit", "generation_truncated"),
        ("Done</think><|im_end|>", "eos", "empty_answer"),
    ],
)
def test_generation_failures_never_execute_a_prediction(
    tokenizer, database, monkeypatch, text, finish_reason, status,
):
    import sql_evaluator
    import sql_executor

    calls = []
    execute = sql_executor.execute_sql

    def gold_only(db_path, sql, **kwargs):
        calls.append(sql)
        return execute(db_path, sql, **kwargs)

    def unexpected_prediction(*args, **kwargs):
        pytest.fail("不完整或空白答案不能交给 SQL 比较器")

    monkeypatch.setattr(sql_executor, "execute_sql", gold_only)
    monkeypatch.setattr(sql_evaluator, "evaluate_sql", unexpected_prediction)
    generation = completion(tokenizer, text, finish_reason=finish_reason)
    sql, evaluation = inference.evaluate_completion(database, generation, "SELECT 6", 10, 100)
    assert sql is None
    assert calls == ["SELECT 6"]
    assert evaluation["status"] == status
    assert evaluation["match"] is False
    assert evaluation["predicted"] is None
    summary = inference.summarize([{"generation": generation, "evaluation": evaluation}], 1)
    assert summary["execution_accuracy"] == 0
    assert summary["scored_samples"] == 1
    assert summary["generation_failure_counts"] == {status: 1}
    assert summary["sql_error_rate"] is None


def test_unavailable_gold_is_not_a_model_failure(tokenizer, database):
    generation = completion(tokenizer, "Unfinished reasoning", finish_reason="length_limit")
    _, evaluation = inference.evaluate_completion(database, generation, "SELECT missing FROM nowhere", 10, 100)
    assert evaluation["status"] == "gold_unavailable"
    assert evaluation["match"] is None
    summary = inference.summarize([{"generation": generation, "evaluation": evaluation}], 1)
    assert summary["scored_samples"] == 0
    assert summary["execution_accuracy"] is None


def test_instruct_sql_literal_is_not_a_thinking_boundary(tokenizer, database):
    generation = completion(tokenizer, "SELECT '</think>'<|im_end|>", thinking=False)
    sql, evaluation = inference.evaluate_completion(database, generation, "SELECT '</think>'", 10, 100)
    assert sql == "SELECT '</think>'"
    assert evaluation["match"] is True
    assert generation["thinking_complete"] is None


def test_defaults_and_model_output_directories():
    thinking = inference.parse_args([])
    instruct = inference.parse_args(["--model-dir", str(inference.PROJECT_DIR / "models/qwen")])
    assert thinking.model_name == "Qwen/Qwen3-4B-Thinking-2507"
    assert instruct.model_name == "Qwen/Qwen3-4B-Instruct-2507"
    assert thinking.output_dir != instruct.output_dir
    assert thinking.max_new_tokens == 8192
    assert inference.generation_settings(thinking)["temperature"] == 0.6
    greedy = inference.parse_args(["--no-do-sample"])
    assert not inference.generation_settings(greedy)["do_sample"]
    assert inference.generation_settings(greedy)["temperature"] is None


@pytest.mark.parametrize("option,value", [("--temperature", "nan"), ("--top-p", "0"), ("--top-k", "-1")])
def test_invalid_sampling_parameters_are_rejected(option, value):
    with pytest.raises(SystemExit):
        inference.parse_args([option, value])


def test_generation_has_repeatable_per_sample_seeds(tokenizer, monkeypatch):
    rng = random.Random()
    torch = SimpleNamespace(
        manual_seed=rng.seed, tensor=lambda value, device: value,
        inference_mode=nullcontext, __version__="test",
        cuda=SimpleNamespace(
            synchronize=lambda device: None,
            get_device_name=lambda device: "test GPU",
            max_memory_allocated=lambda device: 0,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Output:
        def __init__(self, ids):
            self.ids = ids

        def __getitem__(self, key):
            return SimpleNamespace(tolist=lambda: self.ids[key[1]])

    def generate(input_ids, generation_config):
        answer = f"Reasoning</think>SELECT {rng.randrange(1_000_000)}<|im_end|>"
        return Output(input_ids[0] + tokenizer.encode(answer))

    runner = inference.BaselineModel.__new__(inference.BaselineModel)
    runner.args = inference.parse_args([])
    runner.tokenizer = tokenizer
    runner.thinking = True
    runner.device, runner.dtype, runner.load_seconds = "cuda:0", "bfloat16", 0
    runner.model = SimpleNamespace(generate=generate)
    runner.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
    original = runner.generate_sql({"input_ids": [42]}, sample_id=7)
    runner.generate_sql({"input_ids": [42]}, sample_id=99)
    resumed = runner.generate_sql({"input_ids": [42]}, sample_id=7)
    assert original["content"] == resumed["content"]
    assert original["sample_seed"] == resumed["sample_seed"]
    assert original["finish_reason"] == "eos"
    assert original["thinking_complete"] is True


def test_interrupted_run_resumes_without_duplicates(tokenizer, database, tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"test weights; fake model backend only")
    samples = [
        {"sample_id": identifier, "db_id": "numbers", "prompt": "Sum the numbers", "gold_sql": "SELECT 6"}
        for identifier in range(3)
    ]
    data_file = tmp_path / "samples.jsonl"
    data_file.write_text("".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
    monkeypatch.setitem(inference.DATASETS, "test", (data_file, tmp_path))
    db_folder = tmp_path / "numbers"
    db_folder.mkdir()
    database.rename(db_folder / "numbers.sqlite")
    monkeypatch.setattr(inference.metadata, "version", lambda name: "test")
    interrupted = [False]

    class FakeRunner:
        thinking = True

        def __init__(self, args):
            self.args = args

        def prepare_inputs(self, prompt):
            return {"input_ids": [42]}

        def load_model(self):
            pass

        def generate_sql(self, encoded, sample_id):
            if sample_id == 1 and not interrupted[0]:
                interrupted[0] = True
                raise RuntimeError("simulated interruption")
            return completion(tokenizer, "Reasoning</think>SELECT SUM(n) FROM numbers<|im_end|>")

    monkeypatch.setattr(inference, "BaselineModel", FakeRunner)
    options = ["--generate", "--model-dir", str(model_dir), "--output-dir", str(tmp_path / "results")]
    with pytest.raises(RuntimeError, match="simulated interruption"):
        inference.run(inference.parse_args(options))
    summary = inference.run(inference.parse_args(options + ["--resume"]))
    predictions = [json.loads(line) for line in (tmp_path / "results/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["sample_id"] for record in predictions] == [0, 1, 2]
    assert all(record["predicted_sql"] == "SELECT SUM(n) FROM numbers" for record in predictions)
    assert summary["execution_accuracy"] == 1
    assert summary["completed_samples"] == 3
    with pytest.raises(ValueError, match="输出目录"):
        inference.run(inference.parse_args(options + ["--resume", "--temperature", "0.7"]))


def test_local_chat_template_opens_thinking(tokenizer):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Return a SQL query."}],
        add_generation_prompt=True, tokenize=False,
    )
    assert prompt.rstrip().endswith("<think>")
    assert tokenizer.convert_tokens_to_ids("</think>") == 151668
