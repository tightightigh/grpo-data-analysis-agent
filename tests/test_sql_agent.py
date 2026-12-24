"""CPU 模拟多轮生成，使用真实 SQLite 工具。"""

import json
import sqlite3
from contextlib import closing

from agent.sql_agent import run_agent
from agent.tools import SQLTools
from run_agent import print_turn


class ScriptedTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, tools=None, return_dict=None):
        if tokenize:
            assert return_dict is False
        text = "\n".join(message["content"] for message in messages) + "\n<think>\n"
        return self.encode(text) if tokenize else text

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(chr(token) for token in ids if token != self.eos_token_id)

    def convert_tokens_to_ids(self, token):
        assert token == "</think>"
        return 1


def call(name, **args):
    return "<tool_call>" + json.dumps({"name": name, "arguments": args}) + "</tool_call>"


def test_sql_agent_carries_feedback_and_stops_at_submission(tmp_path, capsys):
    path = tmp_path / "shop.sqlite"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE orders (amount INTEGER)")
        connection.execute("INSERT INTO orders VALUES (100)")
        connection.commit()

    tokenizer = ScriptedTokenizer()
    sql = "SELECT SUM(amount) FROM orders"
    first_calls = "<tool_call>{bad}</tool_call>" + call("list_tables") + call(
        "submit_sql", sql="SELECT '</tool_call>'",
    )
    calls = [
        call("submit_sql", sql="SELECT 0") + "\x01" + first_calls,
        "\x01" + call("run_sql", sql="SELECT missing FROM orders"),
        "\x01" + call("run_sql", sql=sql),
        "\x01" + call("submit_sql", sql=sql),
    ]
    prompts = []

    def generate(prompt_ids, max_tokens, turn):
        prompts.append(prompt_ids)
        return tokenizer.encode(calls[turn - 1]) + [tokenizer.eos_token_id]

    result = run_agent("What is the total?", SQLTools(path), tokenizer, generate, on_turn=print_turn)
    assert result["stop_reason"] == "submitted"
    assert result["final_sql"] == sql
    assert len(result["turns"]) == len(prompts) == 4
    assert "orders" in tokenizer.decode(prompts[1])
    assert "no such column: missing" in tokenizer.decode(prompts[2])
    assert "[[100]]" in tokenizer.decode(prompts[3])

    # 每轮推理和调用的原始 token 保持原样，模型实际看到的上下文是轨迹前缀。
    model_ids = [token for token, mask in zip(result["response_ids"], result["response_mask"]) if mask]
    assert model_ids == [token for output in calls for token in tokenizer.encode(output) + [0]]
    full_ids = result["prompt_ids"] + result["response_ids"]
    assert all(full_ids[:len(prompt)] == prompt for prompt in prompts)
    assert not result["turns"][-1]["feedback_added"]
    logged_turns = [
        json.loads(line.removeprefix("逐轮记录 "))
        for line in capsys.readouterr().out.splitlines() if line.startswith("逐轮记录 ")
    ]
    assert logged_turns == result["turns"]
    first = logged_turns[0]
    assert first["raw_output"] == calls[0]
    assert first["reasoning_content"] == call("submit_sql", sql="SELECT 0")
    assert first["content"] == first_calls
    assert first["action"]["name"] == "list_tables"
    assert first["tool_call_count"] == 3
    assert first["ignored_tool_calls"] == 2
    assert "Wait for its result" in tokenizer.decode(prompts[1])
    assert first["reasoning_tokens"] > 0
    assert first["finish_reason"] == "eos"


def test_sql_agent_reserves_last_turn_for_submit():
    tokenizer = ScriptedTokenizer()
    observed = []
    tools = SQLTools("unused.sqlite")

    def generate(prompt_ids, max_tokens, turn):
        observed.append(tokenizer.decode(prompt_ids))
        content = "Thinking without closing tag" if turn == 1 else "\x01" + call("list_tables", extra=True)
        if turn == 6:
            content = "\x01" + call("list_tables")
        return {"token_ids": tokenizer.encode(content),
                "finish_reason": "length_limit" if turn == 1 else "eos"}

    result = run_agent("Question", tools, tokenizer, generate)
    assert result["stop_reason"] == "turn_limit"
    assert len(result["turns"]) == 7
    assert "Thinking did not finish" in observed[1]
    assert result["turns"][0]["finish_reason"] == "length_limit"
    assert result["turns"][0]["content"] == ""
    assert result["turns"][1]["action"] is None
    assert "Invalid arguments" in result["turns"][1]["feedback"]["error"]
    assert "Call submit_sql" in observed[5]
    assert result["final_sql"] is None


def test_repair_can_explore_then_correct_format_once(tmp_path):
    db = tmp_path / "sample.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t (amount INTEGER)")
    tokenizer = ScriptedTokenizer()
    sql = "SELECT amount FROM t"
    calls = [call("list_tables"), call("submit_sql", sql="SELECT missing FROM t"),
             call("describe_tables", tables=["t"]), "bad format", call("submit_sql", sql=sql)]

    def generate(prompt_ids, max_tokens, turn):
        return [1] + tokenizer.encode(calls[turn-1]) + [0]

    result = run_agent("Total?", SQLTools(db), tokenizer, generate, max_explorations=1)
    assert result["final_sql"] == sql
    assert len(result["response_ids"]) == len(result["response_mask"]) <= 8192
    assert result["turns"][2]["feedback"]["success"]
    assert result["turns"][3]["feedback_added"]


def test_single_repair(tmp_path):
    db = tmp_path/"sample.sqlite"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE t (amount INTEGER)")
    tokenizer = ScriptedTokenizer()
    for second in ("SELECT amount FROM t", "SELECT another_missing FROM t"):
        def generate(prompt_ids, max_tokens, turn):
            assert turn <= 2
            if turn == 2:
                assert "no such column" in tokenizer.decode(prompt_ids)
            sql = "SELECT missing FROM t" if turn==1 else second
            return [1]+tokenizer.encode(call("submit_sql", sql=sql))+[0]
        result = run_agent("Total?", SQLTools(db), tokenizer, generate)
        assert result["final_sql"] == second
        assert result["turns"][0]["feedback_added"]
        assert len(result["turns"])==2 and len(result["response_ids"])<=8192
