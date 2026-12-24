"""绑定一个 SQLite 数据库，供一条 SQL Agent 轨迹使用。"""

import csv
from functools import lru_cache
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from sql_executor import execute_sql


def _table_names(connection):
    rows = connection.execute(
        "SELECT name FROM sqlite_schema "
        "WHERE type = 'table' AND lower(name) NOT GLOB 'sqlite_*' "
        "ORDER BY name COLLATE NOCASE"
    )
    return [row[0] for row in rows]


def _column_metadata(path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=encoding, newline="") as file:
                return {
                    row["original_column_name"].strip().casefold(): row
                    for row in csv.DictReader(file)
                    if row.get("original_column_name")
                }
        except UnicodeDecodeError:
            continue
    return {}


def _metadata_field(row, field):
    value = (row.get(field) or "").strip()
    value = re.sub(r"^commonsense evidence:\s*", "", value, flags=re.IGNORECASE)
    return " ".join(line.strip() for line in value.splitlines() if line.strip())


def _describe_table(connection, table, metadata):
    columns = []
    primary_key = []
    for name, column_type, key_position in connection.execute(
        "SELECT name, type, pk FROM pragma_table_xinfo(?) WHERE hidden != 1 ORDER BY cid",
        (table,),
    ):
        row = metadata.get(name.casefold(), {})
        column = f"{name} {column_type}".rstrip()
        description = _metadata_field(row, "column_description")
        values = _metadata_field(row, "value_description")
        if description:
            column += f" — {description}"
        if values:
            column += f" | Values: {values}"
        columns.append(column)
        if key_position:
            primary_key.append((key_position, name))

    foreign_keys = {}
    for key_id, target, source_column, target_column in connection.execute(
        'SELECT id, "table", "from", "to" FROM pragma_foreign_key_list(?) ORDER BY id, seq',
        (table,),
    ):
        key = foreign_keys.setdefault(key_id, {
            "columns": [], "referenced_table": target, "referenced_columns": [],
        })
        key["columns"].append(source_column)
        key["referenced_columns"].append(target_column)

    lines = [f"Table: {table}"]
    if primary_key:
        keys = ", ".join(name for _, name in sorted(primary_key))
        lines.append(f"Primary key: ({keys})")
    for key in foreign_keys.values():
        source = ", ".join(key["columns"])
        target = key["referenced_table"]
        references = key["referenced_columns"]
        if all(references):
            target += f" ({', '.join(references)})"
        lines.append(f"Foreign key: ({source}) -> {target}")
    return "\n".join([*lines, *columns])


def _json_value(value):
    if isinstance(value, bytes):
        return "0x" + value.hex()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@lru_cache(maxsize=128)
def _tables(db, version):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        return tuple(_table_names(connection))


@lru_cache(maxsize=2048)
def _schema(db, version, name, path, csv_version):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        return _describe_table(connection, name, _column_metadata(path) if path else {})


class SQLTools:
    """db_path 由调用方根据数据集和 db_id 解析。每条轨迹创建一个实例。"""

    def __init__(self, db_path, description_dir=None):
        self.db_path = Path(db_path).resolve()
        self.description_dir = (
            Path(description_dir) if description_dir is not None
            else self.db_path.parent / "database_description"
        )
        self.final_sql = None

    @property
    def done(self):
        return self.final_sql is not None

    def list_tables(self):
        try:
            return {"success": True, "tables": list(_tables(self.db_path, self.db_path.stat().st_mtime_ns))}
        except (sqlite3.Error, OSError) as error:
            return {"success": False, "error": str(error)}

    def describe_tables(self, tables):
        """返回指定表的 SQLite 结构和对应的 BIRD 字段说明。"""
        if not isinstance(tables, list) or not tables or any(
            not isinstance(name, str) or not name.strip() for name in tables
        ):
            return {"success": False, "error": "tables must be a non-empty list of table names."}

        try:
            version = self.db_path.stat().st_mtime_ns
            names = {n.casefold(): n for n in _tables(self.db_path, version)}
            missing = [n for n in tables if n.casefold() not in names]
            if missing:
                return {"success": False, "error": "Unknown tables: " + ", ".join(missing)}
            files = {p.stem.casefold(): p for p in self.description_dir.glob("*.csv") if p.is_file()}
            descriptions = []
            for name in dict.fromkeys(names[n.casefold()] for n in tables):
                path = files.get(name.casefold())
                descriptions.append(_schema(self.db_path, version, name, path, path.stat().st_mtime_ns if path else 0))
            return {"success": True, "schema": "\n\n".join(descriptions)}
        except (sqlite3.Error, OSError, csv.Error) as error:
            return {"success": False, "error": str(error)}

    def run_sql(self, sql):
        """只读试查，最多返回 10 行，超时为 5 秒。"""
        result = execute_sql(self.db_path, sql, timeout_seconds=5.0, max_rows=10, preview=True)
        if result["status"] != "ok":
            return {"success": False, "status": result["status"], "error": result["error"]}
        return {
            "success": True,
            "columns": result["columns"],
            "rows": [[_json_value(value) for value in row] for row in result["rows"]],
            "truncated": result["truncated"],
        }

    def submit_sql(self, sql):
        """保存最终 SQL 并标记轨迹结束。最终成绩由调用方计算。"""
        if self.done:
            return {"success": False, "error": "SQL has already been submitted.", "done": True}
        if not isinstance(sql, str) or not sql.strip():
            return {"success": False, "error": "SQL must be a non-empty string.", "done": False}
        self.final_sql = sql.strip()
        return {"success": True, "done": True, "sql": self.final_sql}
