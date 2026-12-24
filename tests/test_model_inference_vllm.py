"""vLLM 适配器的 CPU 合约测试；不安装 vLLM 或加载 GPU 模型。"""

import itertools
import json
import sqlite3
import sys
from contextlib import closing
from types import ModuleType, SimpleNamespace

import pytest

import model_inference as baseline
import model_inference_vllm as backend


@pytest.fixture(scope="module")
def tokenizer():
    if not (baseline.MODEL_DIR / "tokenizer.json").is_file():
        pytest.skip("需要本地 Thinking tokenizer")
    from tokenizers import Tokenizer

    native = Tokenizer.from_file(str(baseline.MODEL_DIR / "tokenizer.json"))
    return SimpleNamespace(
        encode=lambda text: native.encode(text, add_special_tokens=False).ids,
        decode=lambda ids, skip_special_tokens=True: native.decode(ids, skip_special_tokens=skip_special_tokens),
        convert_tokens_to_ids=native.token_to_id,
    )


def test_engine_and_sampling_settings():
    args = backend.parse_args(["--max-new-tokens", "16384"])
    assert args.output_dir.name == "test_vllm"
    options = backend.engine_settings(args, 262144)
    assert options["max_model_len"] == 24576
    assert options["max_num_seqs"] == 8
    assert options["gpu_memory_utilization"] == 0.85
    assert options["enable_chunked_prefill"] is True
    assert backend.sampling_settings(args, 8)["seed"] == 50
    assert backend.sampling_settings(args, 8)["max_tokens"] == 16384
    greedy = backend.parse_args(["--no-do-sample"])
    assert backend.sampling_settings(greedy, 8)["temperature"] == 0
    assert backend.sampling_settings(greedy, 8)["top_k"] == -1
    unfiltered = backend.parse_args(["--top-k", "0"])
    assert backend.sampling_settings(unfiltered, 8)["top_k"] == -1


@pytest.mark.parametrize("options", [["--max-num-seqs", "0"], ["--gpu-memory-utilization", "nan"], ["--max-num-batched-tokens", "4"]])
def test_invalid_engine_settings(options):
    with pytest.raises(SystemExit):
        backend.parse_args(options)


def request_output(identifier, ids, reason="stop"):
    return SimpleNamespace(
        request_id=str(identifier), finished=True,
        outputs=[SimpleNamespace(token_ids=ids, finish_reason=reason, stop_reason=None)],
    )


def make_runner(tokenizer, frames):
    class Engine:
        def __init__(self):
            self.requests = []
            self.frames = list(frames)
            self.aborted = []

        def add_request(self, identifier, prompt, params):
            self.requests.append((identifier, prompt, params))

        def has_unfinished_requests(self):
            return bool(self.frames)

        def step(self):
            return self.frames.pop(0)

        def abort_request(self, identifiers):
            assert isinstance(identifiers, list)
            self.aborted.extend(identifiers)

    runner = backend.VLLMModel.__new__(backend.VLLMModel)
    runner.args = backend.parse_args(["--max-new-tokens", "16384"])
    runner.engine = Engine()
    runner.tokenizer, runner.thinking = tokenizer, True
    runner.eos_ids = {151643, 151645}
    runner.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    runner.output_kind = "FINAL_ONLY"
    runner.device_name, runner.torch_version, runner.load_seconds = "test GPU", "test", 0
    return runner


def test_finished_requests_are_emitted_out_of_order_with_individual_seeds(tokenizer, monkeypatch):
    answer = tokenizer.encode("Done</think>SELECT 6<|im_end|>")
    unfinished = tokenizer.encode("Still reasoning about this query")
    runner = make_runner(tokenizer, [[], [request_output(8, answer)], [request_output(0, unfinished, "length")]])
    ticks = itertools.count()
    monkeypatch.setattr(backend.time, "perf_counter", lambda: float(next(ticks)))
    encoded = {0: {"input_ids": [1, 2]}, 8: {"input_ids": [3, 4, 5]}}
    results = list(runner.stream_generations(encoded, [0, 8]))
    assert [identifier for identifier, generation in results] == [8, 0]
    finished = results[0][1]
    assert finished["content"] == "SELECT 6"
    assert finished["thinking_complete"] is True
    assert finished["sample_seed"] == 50
    assert results[1][1]["sample_seed"] == 42
    assert results[1][1]["finish_reason"] == "length_limit"
    assert results[1][1]["thinking_complete"] is False
    assert results[1][1]["content"] == ""
    assert sum(generation["generation_seconds"] for _, generation in results) == 3
    assert runner.engine.aborted == []
    for identifier, prompt, params in runner.engine.requests:
        assert set(prompt) == {"prompt_token_ids"}
        assert params.seed == 42 + int(identifier)
        assert params.output_kind == "FINAL_ONLY"
        assert params.detokenize is False


def test_closing_stream_aborts_only_unfinished_requests(tokenizer):
    answer = tokenizer.encode("Done</think>SELECT 6<|im_end|>")
    runner = make_runner(tokenizer, [[request_output(8, answer)], [request_output(0, answer)]])
    stream = runner.stream_generations({0: {"input_ids": [1]}, 8: {"input_ids": [2]}}, [0, 8])
    assert next(stream)[0] == 8
    stream.close()
    assert runner.engine.aborted == ["0"]


def test_engine_abort_is_not_scored_as_a_model_answer(tokenizer):
    runner = make_runner(tokenizer, [[request_output(0, [], "abort")]])
    with pytest.raises(RuntimeError, match="异常结束"):
        list(runner.stream_generations({0: {"input_ids": [1]}}, [0]))
    assert runner.engine.aborted == ["0"]


def test_eos_at_the_token_limit_is_a_complete_answer(tokenizer):
    answer = tokenizer.encode("Done</think>SELECT 6<|im_end|>")
    runner = make_runner(tokenizer, [[request_output(8, answer, "length")]])
    runner.args.max_new_tokens = len(answer)
    [(_, generation)] = runner.stream_generations({8: {"input_ids": [1]}}, [8])
    assert generation["engine_finish_reason"] == "length"
    assert generation["finish_reason"] == "eos"
    assert generation["content"] == "SELECT 6"


def test_engine_initializes_once_with_matching_context_budget(tokenizer, monkeypatch):
    options = []
    engine = SimpleNamespace()
    fake = ModuleType("vllm")
    fake.EngineArgs = lambda **kwargs: SimpleNamespace(**kwargs)
    fake.LLMEngine = SimpleNamespace(from_engine_args=lambda args: options.append(vars(args)) or engine)
    fake.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", sampling)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=lambda device: "test GPU"),
        __version__="2.8.0+cu128",
    ))
    runner = backend.VLLMModel.__new__(backend.VLLMModel)
    runner.args = backend.parse_args(["--max-new-tokens", "16384"])
    runner.config = SimpleNamespace(max_position_embeddings=262144)
    runner.engine = None
    runner.load_model()
    runner.load_model()
    assert runner.engine is engine
    assert len(options) == 1
    assert options[0]["max_model_len"] == 24576
    assert options[0]["tensor_parallel_size"] == 1
    assert options[0]["dtype"] == "bfloat16"


def test_resume_saves_completed_requests_and_submits_only_missing_ids(tokenizer, tmp_path, monkeypatch):
    db_dir = tmp_path / "databases/numbers"
    db_dir.mkdir(parents=True)
    with closing(sqlite3.connect(db_dir / "numbers.sqlite")) as connection:
        connection.execute("CREATE TABLE numbers (n INTEGER)")
        connection.execute("INSERT INTO numbers VALUES (6)")
        connection.commit()
    data = [
        {"sample_id": index, "db_id": "numbers", "prompt": "too long" if index == 0 else "Read n", "gold_sql": "SELECT n FROM numbers"}
        for index in range(3)
    ]
    source = tmp_path / "samples.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in data), encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors").write_bytes(b"mock engine only")
    monkeypatch.setitem(baseline.DATASETS, "test", (source, tmp_path / "databases"))
    monkeypatch.setattr(baseline.metadata, "version", lambda name: "test")
    submitted, loaded, closed = [], [], []

    class FakeRunner:
        thinking = True
        config = SimpleNamespace(max_position_embeddings=262144)

        def __init__(self, args):
            self.args = args

        def prepare_inputs(self, prompt):
            if prompt == "too long":
                raise baseline.InputLimitError("too long", 999999)
            return {"input_ids": [42]}

        def load_model(self):
            loaded.append(True)

        def stream_generations(self, encoded, identifiers):
            submitted.append(list(identifiers))
            try:
                for identifier in reversed(identifiers):
                    ids = tokenizer.encode("Done</think>SELECT n FROM numbers<|im_end|>")
                    yield identifier, {
                        **baseline.split_completion(tokenizer, ids, True),
                        "finish_reason": "eos", "generated_tokens": len(ids), "prompt_tokens": 1,
                        "generation_seconds": 1.0, "request_latency_seconds": 2.0,
                        "sample_seed": 42 + identifier,
                    }
            finally:
                closed.append(list(identifiers))

    monkeypatch.setattr(backend, "VLLMModel", FakeRunner)
    evaluate = baseline.evaluate_completion
    counter = [0]

    def interrupt_once(*args, **kwargs):
        counter[0] += 1
        if counter[0] == 2:
            raise RuntimeError("interrupted after a committed request")
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(baseline, "evaluate_completion", interrupt_once)
    options = ["--generate", "--model-dir", str(model_dir), "--output-dir", str(tmp_path / "results")]
    with pytest.raises(RuntimeError, match="interrupted"):
        backend.run(backend.parse_args(options))
    summary = backend.run(backend.parse_args(options + ["--resume"]))
    records = [json.loads(line) for line in (tmp_path / "results/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["sample_id"] for row in records] == [0, 2, 1]
    assert submitted == closed == [[1, 2], [1]]
    assert summary["execution_accuracy"] == 1
    assert summary["scored_samples"] == 2
    assert summary["status_counts"] == {"input_limit": 1, "compared": 2}
    assert summary["engine_step_seconds"] == 2
    backend.run(backend.parse_args(options + ["--resume"]))
    assert len(loaded) == 2
    assert submitted == [[1, 2], [1]]
    with pytest.raises(ValueError, match="vLLM 参数"):
        backend.run(backend.parse_args(options + ["--resume", "--max-num-seqs", "4"]))
