"""比较 SQL 的执行结果；不向模型提供标准答案，也不比较 SQL 文本。"""

import json
import math
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import sqlglot

from sql_executor import execute_sql


class ComparisonLimitError(RuntimeError):
    """比较耗时或模糊匹配规模过大，此次评测应跳过。"""


def _is_number(value):
    return isinstance(value, (int, float))


def _cell_equal(left, right, abs_tol, rel_tol):
    if left is None or right is None:
        return left is None and right is None
    if _is_number(left) and _is_number(right):
        left_integral = isinstance(left, int) or left.is_integer()
        right_integral = isinstance(right, int) or right.is_integer()
        if left_integral and right_integral:
            # 整数计数、整数 ID 必须相等，不能因为数值大就允许相差 1。
            return left == right
        return math.isclose(left, right, abs_tol=abs_tol, rel_tol=rel_tol)
    return type(left) is type(right) and left == right


def _row_equal(left, right, abs_tol, rel_tol):
    return all(_cell_equal(a, b, abs_tol, rel_tol) for a, b in zip(left, right))


def _bucket_key(row):
    # 非数值字段必须完全一致；只有数值字段可能进行浮点近似匹配。
    return tuple(("number",) if _is_number(value) else (type(value), value) for value in row)


def _match_group(left_rows, right_rows, abs_tol, rel_tol, deadline):
    """用一一匹配处理近似相等的行，避免贪心匹配丢失合法配对。"""
    neighbors = {}
    edges = 0

    def candidates(index):
        nonlocal edges
        if index not in neighbors:
            matches = []
            for other, right_row in enumerate(right_rows):
                if other % 128 == 0 and time.monotonic() >= deadline:
                    raise ComparisonLimitError("Result comparison exceeded its time limit.")
                if _row_equal(left_rows[index], right_row, abs_tol, rel_tol):
                    matches.append(other)
                    edges += 1
                    if edges > 200_000:
                        raise ComparisonLimitError("Too many approximate row matches.")
            neighbors[index] = matches
        return neighbors[index]

    left_match = [-1] * len(left_rows)
    right_match = [-1] * len(right_rows)
    for start in range(len(left_rows)):
        if time.monotonic() >= deadline:
            raise ComparisonLimitError("Result comparison exceeded its time limit.")
        pending = deque([start])
        seen_left = {start}
        parent_right = {}
        free_right = None
        while pending and free_right is None:
            if time.monotonic() >= deadline:
                raise ComparisonLimitError("Result comparison exceeded its time limit.")
            left = pending.popleft()
            for right in candidates(left):
                if right in parent_right:
                    continue
                parent_right[right] = left
                if right_match[right] == -1:
                    free_right = right
                    break
                previous_left = right_match[right]
                if previous_left not in seen_left:
                    seen_left.add(previous_left)
                    pending.append(previous_left)
        if free_right is None:
            return False
        right = free_right
        while right != -1:
            left = parent_right[right]
            previous_right = left_match[left]
            left_match[left] = right
            right_match[right] = left
            right = previous_right
    return True


def _match_bags(left_rows, right_rows, abs_tol, rel_tol, deadline):
    left_groups, right_groups = defaultdict(list), defaultdict(list)
    for row in left_rows:
        left_groups[_bucket_key(row)].append(row)
    for row in right_rows:
        right_groups[_bucket_key(row)].append(row)
    if left_groups.keys() != right_groups.keys():
        return False
    for key, left_group in left_groups.items():
        right_group = right_groups[key]
        if len(left_group) != len(right_group):
            return False
        if Counter(left_group) == Counter(right_group):
            continue
        if not _match_group(left_group, right_group, abs_tol, rel_tol, deadline):
            return False
    return True


def results_equal(predicted, gold, order_sensitive=False, abs_tol=1e-6, rel_tol=1e-9,
                  comparison_timeout_seconds=5.0):
    """比较两个 execute_sql 返回值。

    保留列的位置与重复行，忽略列别名。无排序要求时忽略行顺序。
    比较达到资源上限会抛出 ComparisonLimitError，不能直接判成模型答错。
    """
    if (not math.isfinite(abs_tol) or not math.isfinite(rel_tol)
            or abs_tol < 0 or not 0 <= rel_tol < 1
            or not math.isfinite(comparison_timeout_seconds) or comparison_timeout_seconds <= 0):
        raise ValueError("Invalid comparison tolerance or time limit.")
    if predicted["status"] != "ok" or gold["status"] != "ok":
        return False
    width = len(gold["columns"])
    if len(predicted["columns"]) != width:
        return False
    left_rows = [tuple(row) for row in predicted["rows"]]
    right_rows = [tuple(row) for row in gold["rows"]]
    if len(left_rows) != len(right_rows):
        return False
    if any(len(row) != width for row in left_rows + right_rows):
        return False
    if any(isinstance(value, float) and math.isnan(value)
           for row in left_rows + right_rows for value in row):
        return False
    if order_sensitive:
        return all(_row_equal(a, b, abs_tol, rel_tol) for a, b in zip(left_rows, right_rows))

    left_counts, right_counts = Counter(left_rows), Counter(right_rows)
    if left_counts == right_counts:
        return True
    if not any(isinstance(value, float) for row in left_rows + right_rows for value in row):
        return False
    deadline = time.monotonic() + comparison_timeout_seconds
    unmatched_left = list((left_counts - right_counts).elements())
    unmatched_right = list((right_counts - left_counts).elements())
    if _match_bags(unmatched_left, unmatched_right, abs_tol, rel_tol, deadline):
        return True
    # 近似相等不具有传递性；快速配对失败时，重新考虑已经精确配对的行。
    return _match_bags(left_rows, right_rows, abs_tol, rel_tol, deadline)


def evaluate_sql(db_path, predicted_sql, gold_sql, order_sensitive=None,
                 timeout_seconds=5.0, max_rows=10_000, *, gold_result=None):
    """执行并比较 SQL。match=None 表示本次无法判分，不能计作模型答错。

    默认根据 gold_sql 最外层的 ORDER BY 决定是否检查行顺序；可手动覆盖。
    match=True 仅表示在当前数据库上结果一致，不保证 SQL 在其他数据上等价。
    """
    gold = gold_result if gold_result is not None else execute_sql(
        db_path, gold_sql, timeout_seconds=timeout_seconds, max_rows=max_rows,
    )
    evaluation = {"status": "gold_unavailable", "match": None, "order_sensitive": order_sensitive,
                  "gold": gold, "predicted": None}
    if gold["status"] != "ok":
        return evaluation
    if order_sensitive is None:
        order_sensitive = bool(sqlglot.parse_one(gold_sql, read="sqlite").args.get("order"))
    evaluation["order_sensitive"] = order_sensitive

    predicted = execute_sql(db_path, predicted_sql, timeout_seconds=timeout_seconds, max_rows=max_rows)
    evaluation["predicted"] = predicted
    if predicted["status"] != "ok":
        if predicted["status"] in {"executor_error", "db_not_found"}:
            evaluation["status"] = "evaluation_error"
        else:
            evaluation.update(status="prediction_failed", match=False)
        return evaluation
    try:
        matched = results_equal(predicted, gold, order_sensitive=order_sensitive)
    except ComparisonLimitError as error:
        evaluation.update(status="comparison_limit", error=str(error))
        return evaluation
    evaluation.update(status="compared", match=matched)
    return evaluation


def main():
    # 模块自检使用 Mini-Dev 首条样本，不输出模型 Baseline 准确率。
    test_dir = Path(__file__).resolve().parent / "data" / "bird" / "test"
    data_path = test_dir / "mini_dev_prompts_final.jsonl"
    with data_path.open(encoding="utf-8-sig") as file:
        sample = next(json.loads(line) for line in file if line.strip())
    db_id = sample["db_id"]
    db_path = test_dir / "dev_databases" / db_id / f"{db_id}.sqlite"
    # 首条样本是无排序的 MAX 聚合，包一层查询不改变其执行结果。
    gold_sql = sample["gold_sql"].strip().removesuffix(";")
    equivalent_sql = f"SELECT * FROM (\n{gold_sql}\n) AS evaluator_self_check"
    equivalent = evaluate_sql(db_path, equivalent_sql, sample["gold_sql"])
    wrong = evaluate_sql(db_path, "SELECT 0 AS deliberately_wrong", sample["gold_sql"])
    print("mode=evaluator_self_check")
    print("split=test")
    print(f"data_file={data_path}")
    print(f"sample_id={sample['sample_id']}")
    print(f"gold_preview={equivalent['gold']['rows'][:3]}")
    print(f"equivalent_sql_match={equivalent['match']}")
    print(f"wrong_sql_match={wrong['match']}")
    if equivalent["status"] != "compared" or wrong["status"] != "compared":
        print(f"equivalent_status={equivalent['status']}")
        print(f"wrong_status={wrong['status']}")

    def example(rows):
        return {"status": "ok", "columns": ["value"], "rows": rows}

    assert results_equal(example([(2,), (1,)]), example([(1,), (2,)]))
    assert not results_equal(example([(2,), (1,)]), example([(1,), (2,)]), order_sensitive=True)
    assert not results_equal(example([(1,), (1,), (2,)]), example([(1,), (2,), (2,)]))
    assert results_equal(example([(0.1 + 0.2,)]), example([(0.3,)]))
    assert not results_equal(example([(None,)]), example([(0,)]))
    print("comparison_rules_checked=True")


if __name__ == "__main__":
    main()
