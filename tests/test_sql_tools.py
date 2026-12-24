"""从项目根目录运行 python -m pytest -q -s tests/test_sql_tools.py 查看工具返回。"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from agent.tools import SQLTools


def _print_results(results):
    for label, result in results:
        print(f"\n{label}")
        print(json.dumps(result, ensure_ascii=False, indent=2))


def test_sql_tools_outputs(tmp_path):
    db_path = tmp_path / "shop.sqlite"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE customers (id INTEGER PRIMARY KEY);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER REFERENCES customers(id),
                amount INTEGER
            );
            INSERT INTO customers VALUES (1);
        """)
        db.executemany(
            "INSERT INTO orders VALUES (?, 1, ?)",
            [(order_id, order_id * 100) for order_id in range(1, 12)],
        )

    description_dir = tmp_path / "database_description"
    description_dir.mkdir()
    (description_dir / "orders.csv").write_text(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        'amount,订单金额,订单支付金额,text,"commonsense evidence:\n单位为分"\n',
        encoding="utf-8",
    )
    tools = SQLTools(db_path)
    final_sql = "SELECT SUM(amount) / 100.0 FROM orders"

    tables = tools.list_tables()
    description = tools.describe_tables(["orders"])
    preview = tools.run_sql("SELECT id, amount FROM orders ORDER BY id")
    error = tools.run_sql("SELECT missing_column FROM orders")
    submitted = tools.submit_sql(final_sql)

    _print_results([
        ("list_tables()", tables),
        ("describe_tables(['orders'])", description),
        ("run_sql() 查询成功", preview),
        ("run_sql() 查询失败", error),
        ("submit_sql()", submitted),
    ])

    assert tables == {"success": True, "tables": ["customers", "orders"]}
    assert description == {
        "success": True,
        "schema": (
            "Table: orders\n"
            "Primary key: (id)\n"
            "Foreign key: (customer_id) -> customers (id)\n"
            "id INTEGER\ncustomer_id INTEGER\n"
            "amount INTEGER — 订单支付金额 | Values: 单位为分"
        ),
    }
    assert preview["success"] and len(preview["rows"]) == 10 and preview["truncated"]
    assert error["success"] is False and error["status"] == "sql_error"
    assert submitted == {"success": True, "done": True, "sql": final_sql}
    assert tools.done and tools.final_sql == final_sql


def test_sql_tools_bird_world():
    world_dir = Path(__file__).resolve().parents[1] / "data/bird/train/train_databases/world"
    db_path = world_dir / "world.sqlite"
    csv_path = world_dir / "database_description" / "City.csv"
    if not db_path.is_file() or not csv_path.is_file():
        pytest.skip("需要 BIRD world 数据库和 City.csv")

    tools = SQLTools(db_path)
    preview_sql = "SELECT Name, Population FROM City ORDER BY ID LIMIT 3"
    final_sql = "SELECT COUNT(*) FROM City"

    tables = tools.list_tables()
    description = tools.describe_tables(["City"])
    preview = tools.run_sql(preview_sql)
    submitted = tools.submit_sql(final_sql)

    _print_results([
        ("list_tables()", tables),
        ("describe_tables(['City'])", description),
        (f"run_sql({preview_sql!r})", preview),
        (f"submit_sql({final_sql!r})", submitted),
    ])

    assert tables == {"success": True, "tables": ["City", "Country", "CountryLanguage"]}
    assert "Primary key: (ID)" in description["schema"]
    assert "Population INTEGER — " in description["schema"]
    assert preview["success"] and len(preview["rows"]) == 3 and not preview["truncated"]
    assert submitted == {"success": True, "done": True, "sql": final_sql}
    assert tools.done and tools.final_sql == final_sql
