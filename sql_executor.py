"""只读执行 SQLite 查询；后续评测器和奖励函数共用这个模块。"""

import json
import math
import multiprocessing
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import sqlglot
from sqlglot import exp


MAX_RESULT_BYTES = 8 * 1024 * 1024
QUERY_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)


def _result(status, error=None):
    return {"status": status, "columns": [], "rows": [], "error": error}


def _sqlite_floor(value):
    """兼容未编译数学函数的 SQLite，保留 NULL 和无效参数语义。"""
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
            return None
    elif not isinstance(value, float):
        return None
    number = float(value)
    if not math.isfinite(number):
        return number if math.isinf(number) else None
    return float(math.floor(number))


def register_sqlite_math_functions(connection):
    """只在原生 FLOOR 不存在时注册兼容实现，返回补充的函数名。"""
    try:
        connection.execute("SELECT FLOOR(1.5)").fetchone()
    except sqlite3.OperationalError as error:
        if "no such function" not in str(error).lower():
            raise
        connection.create_function("floor", 1, _sqlite_floor, deterministic=True)
        return ["floor"]
    return []


def _authorize(action, arg1, arg2, database, trigger):
    # 只允许读取、SELECT、普通函数和递归查询；写入、ATTACH、PRAGMA 等均拒绝。
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
    if action not in allowed:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        if (arg2 or arg1 or "").lower() in {"load_extension", "readfile", "writefile"}:
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _execute_worker(db_path, sql, timeout_seconds, max_rows, sender, preview):
    result = _result("sql_error")
    deadline = time.monotonic() + timeout_seconds
    try:
        statements = [node for node in sqlglot.parse(sql, read="sqlite") if node is not None]
        if len(statements) != 1 or not isinstance(statements[0], QUERY_TYPES):
            result = _result("blocked", "Only one SELECT query is allowed.")
            return

        # mode=ro 阻止数据库写入，也不会因路径拼错而创建空数据库。
        uri = f"{Path(db_path).as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            register_sqlite_math_functions(connection)
            connection.execute("PRAGMA query_only=ON")
            connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000)
            connection.set_authorizer(_authorize)
            connection.set_progress_handler(lambda: time.monotonic() >= deadline, 1000)

            cursor = connection.execute(sql)
            columns = [item[0] for item in cursor.description]
            rows = []
            size = 0
            for row in cursor:
                if time.monotonic() >= deadline:
                    result = _result("timeout", "Query exceeded its time limit.")
                    return
                size += sum(
                    len(value) if isinstance(value, bytes) else len(str(value).encode("utf-8"))
                    for value in row
                )
                if len(rows) >= max_rows or size > MAX_RESULT_BYTES:
                    if preview:
                        result = {
                            "status": "ok", "columns": columns, "rows": rows,
                            "error": None, "truncated": True,
                        }
                        return
                    # 超出上限时整次查询不参与比较，不能把截断结果当作完整答案。
                    result = _result("result_limit", "Query result exceeded its size limit.")
                    return
                rows.append(row)
            result = {"status": "ok", "columns": columns, "rows": rows, "error": None}
            if preview:
                result["truncated"] = False
    except sqlglot.errors.SqlglotError as error:
        result = _result("sql_error", str(error))
    except sqlite3.Error as error:
        if time.monotonic() >= deadline:
            result = _result("timeout", "Query exceeded its time limit.")
        elif "not authorized" in str(error).lower():
            result = _result("blocked", str(error))
        else:
            result = _result("sql_error", str(error))
    except Exception as error:
        result = _result("executor_error", f"{type(error).__name__}: {error}")
    finally:
        try:
            sender.send(result)
        finally:
            sender.close()


def execute_sql(db_path, sql, timeout_seconds=5.0, max_rows=10_000, *, preview=False):
    """在独立进程中执行一条查询，返回状态、列名、完整结果及错误信息。

    超时包含子进程启动时间。preview=True 时可返回带 truncated 标记的预览。
    用于评测时要求完整结果，使用默认的 preview=False。
    返回的 rows 保留原始顺序、重复行和 NULL，不做集合转换。
    """
    if timeout_seconds <= 0 or max_rows <= 0:
        raise ValueError("timeout_seconds and max_rows must be positive.")
    if not isinstance(sql, str) or not sql.strip():
        return _result("sql_error", "SQL is empty or is not a string.")
    db_path = Path(db_path).resolve()
    if not db_path.is_file():
        return _result("db_not_found", f"Database file not found: {db_path}")

    started = time.monotonic()
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_execute_worker,
        args=(str(db_path), sql, timeout_seconds, max_rows, sender, preview),
    )
    try:
        process.start()
        sender.close()
        if receiver.poll(max(0.0, timeout_seconds - (time.monotonic() - started))):
            result = receiver.recv()
        else:
            result = _result("timeout", "Query exceeded its time limit.")
    except (EOFError, OSError) as error:
        result = _result("executor_error", str(error))
    finally:
        sender.close()
        receiver.close()
        if process.pid is not None:
            process.join(timeout=0.1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join()

    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def main():
    # 模块自检也使用评测集，正式模型评测由 model_inference.py 负责。
    test_dir = Path(__file__).resolve().parent / "data" / "bird" / "test"
    data_path = test_dir / "mini_dev_prompts_final.jsonl"
    with data_path.open(encoding="utf-8-sig") as file:
        sample = next(json.loads(line) for line in file if line.strip())
    db_id = sample["db_id"]
    db_path = test_dir / "dev_databases" / db_id / f"{db_id}.sqlite"

    gold = execute_sql(db_path, sample["gold_sql"])
    # 故意查询不存在的表，检查是否能正常返回错误。
    invalid = execute_sql(db_path, "SELECT * FROM __sqlrl_missing_table__")
    # 故意提交写入语句，检查其在执行前被拦截。
    blocked = execute_sql(db_path, "CREATE TABLE __sqlrl_should_not_exist__(id INTEGER)")
    print("mode=executor_self_check")
    print("split=test")
    print(f"data_file={data_path}")
    print(f"sample_id={sample['sample_id']}")
    print(f"db_id={db_id}")
    print(f"gold_status={gold['status']}")
    print(f"gold_row_count={len(gold['rows'])}")
    print(f"gold_preview={gold['rows'][:3]}")
    if gold["error"]:
        print(f"gold_error={gold['error']}")
    print(f"invalid_status={invalid['status']}")
    print(f"blocked_status={blocked['status']}")


if __name__ == "__main__":
    main()
