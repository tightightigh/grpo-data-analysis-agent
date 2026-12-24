"""Qwen3 Thinking 的多轮 SQL 交互和轨迹记录。"""

import json
import re

from model_inference import split_completion


SYSTEM_PROMPT = """You are a SQL agent. Answer the user's question by submitting one read-only SQLite query.
Think briefly. Output exactly one tool call per turn and wait for its result.
Call submit_sql as soon as you can write the query. Skip routine previews of the final SQL.
Explore only to resolve a specific uncertainty that could change the SQL. Reuse previous results.
Use list_tables if needed. Check columns and join keys for related tables in one describe_tables call.
If a filter value is uncertain, use a targeted run_sql to check its exact spelling, case or format.
Empty or zero results can be valid. Recheck only if you suspect a specific filter or join error.
You have at most {max_explorations} exploration attempts, including invalid calls. Stop early when ready.
Read an existing count or total directly when it answers the question. Otherwise distinguish
counting rows, counting distinct entities and summing quantities.
Return only requested columns. Do not add LIMIT unless required by the question.
If submit_sql returns an SQL error, fix it directly when possible and resubmit once within budget.
Use database values in your query and do not hardcode the query result."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }
    for name, description, properties in (
        ("list_tables", "List user tables in the current SQLite database.", {}),
        ("describe_tables", "Get column names, SQLite types, keys, descriptions, and value notes as compact text.",
         {"tables": {"type": "array", "minItems": 1, "items": {"type": "string"}}}),
        ("run_sql", "Run one read-only SQLite query for a preview of up to 10 rows or an error.",
         {"sql": {"type": "string"}}),
        ("submit_sql", "Submit the final read-only SQLite query for evaluation. A SQL error may allow one correction.",
         {"sql": {"type": "string"}}),
    )
]
TOOL_PARAMETERS = {
    tool["function"]["name"]: set(tool["function"]["parameters"]["required"])
    for tool in TOOLS
}
# JSON 字符串里的标签属于参数内容。
CALL_BLOCK = re.compile(r'<tool_call>((?:"(?:\\.|[^"\\])*"|[^"<]|<(?!/?tool_call>))*)</tool_call>', re.DOTALL)
MAX_EXPLORATIONS = 5
DEFAULT_MAX_TURN_TOKENS = 4096
FINAL_NOTICE = "Exploration has ended. Call submit_sql with your final SQL now."


def parse_action(payload):
    try:
        action = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError("Invalid JSON. Return exactly one tool call.") from error
    if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
        raise ValueError("A tool call must contain name and arguments.")
    name, args = action["name"], action["arguments"]
    if not isinstance(name, str) or name not in TOOL_PARAMETERS:
        raise ValueError("Use one of: list_tables, describe_tables, run_sql, submit_sql.")
    if not isinstance(args, dict) or set(args) != TOOL_PARAMETERS[name]:
        raise ValueError(f"Invalid arguments for {name}. Check its tool definition.")
    if name == "describe_tables":
        tables = args["tables"]
        if not isinstance(tables, list) or not tables or any(
            not isinstance(table, str) or not table.strip() for table in tables
        ):
            raise ValueError("tables must be a non-empty list of table names.")
    if "sql" in args and (not isinstance(args["sql"], str) or not args["sql"].strip()):
        raise ValueError("sql must be a non-empty string.")
    return action


def feedback_tokens(tokenizer, result, *, final_only=False):
    if final_only:
        result = {**result, "instruction": FINAL_NOTICE}
    schema = result.get("schema")
    metadata = {key: value for key, value in result.items() if key != "schema"}
    content = json.dumps(metadata, ensure_ascii=False)
    if schema is not None:
        content += "\n" + schema
    # 避免 SQL 结果中的文本被解释成 Qwen 模板标签。
    content = content.replace("<", r"\u003c").replace(">", r"\u003e")
    tool_turn = tokenizer.apply_chat_template(
        [{"role": "tool", "content": content}], tokenize=False, add_generation_prompt=True,
    )
    return tokenizer.encode("\n" + tool_turn, add_special_tokens=False)


def agent_prompt_ids(question, tokenizer, max_explorations, *, final_only=False):
    system_prompt = SYSTEM_PROMPT.format(max_explorations=max_explorations)
    if final_only:
        system_prompt += "\n" + FINAL_NOTICE
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}],
        tools=TOOLS, tokenize=True, return_dict=False, add_generation_prompt=True,
    )


def agent_session(question, tools, tokenizer, *, max_prompt_tokens=2048,
                  max_turn_tokens=DEFAULT_MAX_TURN_TOKENS, max_response_tokens=8192,
                  max_feedback_tokens=2048, max_explorations=MAX_EXPLORATIONS, on_turn=None):
    """等待生成时交出本轮请求，收到结果后继续执行工具。"""
    if max_explorations < 1:
        raise ValueError("最大探索次数必须大于 0。")
    response_ids, response_mask, turns = [], [], []
    eos_id = tokenizer.eos_token_id
    fallback = {"success": False, "error": "Tool feedback is too long. Narrow the next request."}
    fallback_ids = feedback_tokens(tokenizer, fallback)
    final_fallback_ids = feedback_tokens(tokenizer, fallback, final_only=True)
    if len(final_fallback_ids) > max_feedback_tokens:
        raise ValueError("工具反馈预算不足以容纳最终提交提示。")
    final_reserve = min(1024, max_turn_tokens)
    min_exploration = min(256, max_turn_tokens)
    # 多预留一个 token，以便补全被截断的 assistant 消息边界。
    exploration_headroom = final_reserve + len(final_fallback_ids) + 1
    final_only = max_response_tokens < exploration_headroom + min_exploration
    submission_limit = "response_token_limit" if final_only else None
    final_reason = submission_limit or "turn_limit"
    prompt_ids = agent_prompt_ids(question, tokenizer, max_explorations, final_only=final_only)
    if len(prompt_ids) > max_prompt_tokens:
        raise ValueError(f"初始 Prompt 有 {len(prompt_ids)} tokens，超过上限 {max_prompt_tokens}。")

    repairing = False
    format_retried = False
    # 正常探索 + 首次提交 + 修复探索 + 修正提交 + 一次格式纠正。
    for turn in range(1, max_explorations + 5):
        remaining = max_response_tokens - len(response_ids)
        allowance = remaining if final_only else remaining - exploration_headroom
        limit = min(max_turn_tokens, allowance)
        if limit <= 0:
            submission_limit = final_reason = "response_token_limit"
            break

        output = yield prompt_ids + response_ids, limit, turn
        if isinstance(output, dict):
            ids = list(output["token_ids"])
            finish_reason = output["finish_reason"]
        else:
            ids = list(output)
            if ids and ids[-1] == eos_id:
                finish_reason = "eos"
            else:
                finish_reason = "length_limit" if len(ids) == limit else "unknown"
        if len(ids) > limit:
            raise ValueError("模型返回的 token 数超过本轮预算。")
        response_ids.extend(ids)
        response_mask.extend([1] * len(ids))
        generation = split_completion(tokenizer, ids, thinking=True)
        calls = CALL_BLOCK.findall(generation["content"])
        action = None
        errors = []
        for payload in calls:
            try:
                candidate = parse_action(payload)
                if final_only and candidate["name"] != "submit_sql":
                    raise ValueError(FINAL_NOTICE)
            except ValueError as error:
                errors.append(str(error))
                continue
            action = candidate
            break
        if action is not None:
            try:
                retry = None
                if action["name"] == "submit_sql" and not repairing:
                    # 仅预检候选 SQL，不读取标准答案。
                    preview = tools.run_sql(**action["arguments"])
                    if preview.get("status") == "sql_error":
                        error = dict(success=False, status="sql_error", error=preview["error"],
                                     instruction="Correct the SQL and call submit_sql. You may use one tool to check the database first.")
                        tokens = feedback_tokens(tokenizer, error)
                        allow_check = remaining-len(ids)-len(tokens)-1 >= exploration_headroom + min_exploration
                        if not allow_check or len(tokens) > max_feedback_tokens:
                            allow_check = False
                            error["instruction"] = "Correct the SQL error and call submit_sql once now."
                            tokens = feedback_tokens(tokenizer, error)
                        if len(tokens) <= max_feedback_tokens and len(tokens)+1+min_exploration <= remaining-len(ids):
                            retry = error
                feedback = retry or getattr(tools, action["name"])(**action["arguments"])
            except ValueError as error:
                feedback = {"success": False, "error": str(error)}
        else:
            error = errors[0] if errors else "Return exactly one <tool_call> containing a JSON object."
            if not generation["thinking_complete"]:
                error = "Thinking did not finish. Think briefly, then call one tool."
            feedback = {"success": False, "error": error}
        record = {
            "turn": turn, "action": action, "feedback": feedback, "generated_tokens": len(ids),
            "tool_call_count": len(calls), "ignored_tool_calls": len(calls) - int(action is not None),
            "thinking_complete": generation["thinking_complete"], "feedback_added": False,
            "raw_output": tokenizer.decode(ids, skip_special_tokens=False),
            "reasoning_content": generation["reasoning_content"],
            "content": generation["content"],
            "reasoning_tokens": generation["reasoning_tokens"],
            "finish_reason": finish_reason,
        }
        if tools.done:
            final_reason = "submitted"
        elif action and action["name"] == "submit_sql" and feedback.get("status") == "sql_error" and not repairing:
            boundary = [] if ids and ids[-1] == eos_id else [eos_id]
            appended_ids = boundary + tokens
            response_ids.extend(appended_ids)
            response_mask.extend([0] * len(appended_ids))
            record["feedback_added"] = True
            repairing = True
            final_only = not allow_check
            final_reason = "repair_failed"
        elif (final_only or repairing) and action is None and not format_retried:
            boundary = [] if ids and ids[-1] == eos_id else [eos_id]
            notice = dict(success=False, error="Invalid final call. Return exactly one submit_sql tool call.",
                          instruction=FINAL_NOTICE)
            tokens = feedback_tokens(tokenizer, notice)
            if len(tokens) <= max_feedback_tokens and len(boundary)+len(tokens)+min_exploration <= remaining-len(ids):
                appended_ids = boundary + tokens
                response_ids.extend(appended_ids)
                response_mask.extend([0] * len(appended_ids))
                record["feedback"] = notice
                record["feedback_added"] = True
                format_retried = final_only = True
        elif not final_only and (not repairing or action is not None):
            if len(calls) > 1:
                feedback = {
                    **feedback,
                    "warning": "Only the first valid call can run. Wait for its result before calling again.",
                }
                record["feedback"] = feedback
            boundary = [] if ids and ids[-1] == eos_id else [eos_id]
            remaining = max_response_tokens - len(response_ids)
            observation = feedback_tokens(tokenizer, feedback)
            if len(observation) > max_feedback_tokens:
                record["feedback"] = fallback
                observation = fallback_ids
            final_only = repairing or turn == max_explorations or (
                remaining - len(boundary) - len(observation) < exploration_headroom + min_exploration
            )
            if final_only:
                if not repairing:
                    submission_limit = final_reason = (
                        "turn_limit" if turn == max_explorations else "response_token_limit"
                    )
                observation = feedback_tokens(tokenizer, record["feedback"], final_only=True)
                if len(observation) > min(max_feedback_tokens, remaining - len(boundary) - final_reserve):
                    record["feedback"] = fallback
                    observation = final_fallback_ids
                record["feedback"] = {**record["feedback"], "instruction": FINAL_NOTICE}
            appended_ids = boundary + observation
            response_ids.extend(appended_ids)
            response_mask.extend([0] * len(appended_ids))
            record["feedback_added"] = True
        turns.append(record)
        if on_turn is not None:
            on_turn(record)
        if tools.done or not record["feedback_added"]:
            break

    return {
        "prompt_ids": prompt_ids,
        "response_ids": response_ids,
        "response_mask": response_mask,
        "turns": turns,
        "final_sql": tools.final_sql,
        "stop_reason": final_reason,
        "submission_limit": submission_limit,
    }


def behavior(turns, score):
    names = [(turn["action"] or {}).get("name") for turn in turns]
    repaired = any(n == "submit_sql" and t["feedback_added"] and t["feedback"].get("status")=="sql_error"
                   for n,t in zip(names,turns))
    ok = score["sql_status"] == "ok"
    return dict(run_sql_used=int("run_sql" in names), attempted=int("submit_sql" in names),
                first_ok=int(ok and not repaired), repair=int(repaired),
                repair_ok=int(repaired and ok), repair_correct=int(repaired and score["reward"]==1))


def run_agent(question, tools, tokenizer, generate, **options):
    """用同步生成回调驱动单题交互。"""
    session = agent_session(question, tools, tokenizer, **options)
    try:
        request = next(session)
        while True:
            output = generate(*request)
            try:
                request = session.send(output)
            except StopIteration as finished:
                return finished.value
    finally:
        session.close()
