"""用 SQLite 执行结果为 Text-to-SQL 回答打分。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from model_inference import DATASETS, evaluate_completion


def database_path(db_id, db_root=None):
    if not isinstance(db_id, str) or db_id in {"", ".", ".."} or "/" in db_id or "\\" in db_id:
        raise ValueError(f"无效的 db_id：{db_id!r}")
    root = DATASETS["train"][1] if db_root is None else Path(db_root)
    path = root / db_id / f"{db_id}.sqlite"
    if not path.is_file():
        raise FileNotFoundError(f"找不到数据库：{path}")
    return path


def score_generation(db_path, generation, gold_sql, timeout_seconds=5.0, max_rows=10_000, *, gold_result=None):
    """复用现有评测口径，reward=None 表示无法判分。"""
    sql, evaluation = evaluate_completion(
        db_path, generation, gold_sql, timeout_seconds, max_rows, gold_result=gold_result,
    )
    match = evaluation["match"]
    return {
        "reward": None if match is None else int(match),
        "status": evaluation["status"],
        "predicted_sql": sql,
        "sql_status": (evaluation.get("predicted") or {}).get("status"),
        "gold_status": (evaluation.get("gold") or {}).get("status"),
    }


def compute_score(data_source, solution_str, ground_truth, extra_info=None, *, gold_result=None):
    """veRL 自定义奖励入口，适用于当前 Qwen Thinking 单轮模型。"""
    if data_source != "text2sql":
        raise ValueError(f"不支持的 data_source：{data_source!r}")
    info = extra_info or {}
    # 当前 Qwen tokenizer 会在 veRL 解码后的回答中保留 </think>。
    _, boundary, answer = solution_str.rpartition("</think>")
    generation = {
        "content": answer if boundary else "",
        "thinking_complete": bool(boundary),
        "finish_reason": info.get("finish_reason"),
    }
    result = score_generation(
        database_path(info.get("db_id")), generation, ground_truth, gold_result=gold_result,
    )
    if result["status"] == "evaluation_error" or result["gold_status"] == "executor_error":
        raise RuntimeError(f"SQL 评分器异常，sample_id={info.get('index')}")
    return {
        "score": float(result["reward"] or 0),
        "unscored": result["reward"] is None,
        "status": result["status"],
    }


def compute_batch_scores(data_sources, solution_strs, ground_truths, extra_infos, workers=4):
    """并行执行 SQLite，每批只执行一次同库同 SQL 的标准答案。"""
    from sql_executor import execute_sql

    entries = list(zip(data_sources, solution_strs, ground_truths, extra_infos, strict=True))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        gold_queries = {}
        for _, _, gold_sql, info in entries:
            key = (info["db_id"], gold_sql)
            if key not in gold_queries:
                gold_queries[key] = pool.submit(execute_sql, database_path(key[0]), gold_sql)
        gold_results = {key: future.result() for key, future in gold_queries.items()}
        scores = [
            pool.submit(compute_score, source, response, gold_sql, info,
                        gold_result=gold_results[(info["db_id"], gold_sql)])
            for source, response, gold_sql, info in entries
        ]
        return [future.result() for future in scores]
