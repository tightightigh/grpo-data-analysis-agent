"""Only reward values actually observed in a database column before submission."""
import json

import sqlglot
from sqlglot import exp


def simple_select(sql):
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except (sqlglot.errors.SqlglotError, ValueError, RecursionError):
        return None
    if not isinstance(tree, exp.Select):
        return None
    # 只展开直接透传原列的单来源 CTE / 派生表，不给未引用的子查询加分。
    source = tree.args.get("from_")
    ctes = tree.args.get("with_")
    if source and not tree.args.get("joins"):
        src = source.this
        inner = None
        if isinstance(src, exp.Subquery) and not ctes:
            inner = src.this
        elif ctes and len(ctes.expressions) == 1 and not ctes.args.get("recursive"):
            cte = ctes.expressions[0]
            if isinstance(src, exp.Table) and src.name == cte.alias and not cte.alias_column_names:
                inner = cte.this
        if (isinstance(inner, exp.Select) and not src.alias_column_names and
                not inner.args.get("joins") and not inner.args.get("with_") and
                len(list(inner.find_all(exp.Select))) == 1 and
                all(isinstance(x, (exp.Column, exp.Star)) for x in inner.expressions)):
            base = inner.args.get("from_")
            if base and isinstance(base.this, exp.Table):
                table = base.this.copy()
                table.set("alias", exp.TableAlias(this=exp.to_identifier(src.alias_or_name or table.name)))
                source.set("this", table)
                tree.set("with_", None)
    if len(list(tree.find_all(exp.Select))) != 1:
        return None
    return tree


def matches_column(tree, col, table, field):
    if not isinstance(col, exp.Column) or col.name.casefold() != field.casefold():
        return False
    tables = list(tree.find_all(exp.Table))
    return any(t.name.casefold() == table.casefold() and
               (t.alias_or_name.casefold() == col.table.casefold() if col.table else len(tables)==1)
               for t in tables)


def normalized(expr):
    expr = expr.unnest()
    if isinstance(expr, exp.Collate) and expr.expression.name.lower() == "nocase":
        return expr.this, str.lower
    if isinstance(expr, exp.Lower):
        return expr.this, str.lower
    if isinstance(expr, exp.Upper):
        return expr.this, str.upper
    return expr, str


def literal_value(expr):
    literal, convert = normalized(expr)
    if isinstance(literal, exp.Literal) and literal.is_string:
        return convert(literal.this)
    return None


def uses_value(tree, table, field, value):
    where = tree.args.get("where")
    if not where:
        return False
    root = where.this.unnest()
    for test in root.flatten() if isinstance(root, exp.And) else [root]:
        test = test.unnest()
        if isinstance(test, exp.In) and len(test.expressions) == 1:
            # 多候选 IN 和通配 LIKE 无法证明已确定唯一目标。
            pairs = [(test.this, test.expressions[0])]
        elif isinstance(test, exp.Like):
            pattern = literal_value(test.expression)
            if pattern is None or "%" in pattern or "_" in pattern:
                continue
            pairs = [(test.this, test.expression)]
        elif isinstance(test, exp.EQ):
            pairs = [(test.left, test.right), (test.right, test.left)]
        else:
            continue
        for expr, literal in pairs:
            col, convert = normalized(expr)
            actual = literal_value(literal)
            if actual is None or not matches_column(tree, col, table, field):
                continue
            if isinstance(expr, exp.Collate) or isinstance(test, exp.Like):
                if actual.lower() == value.lower():
                    return True
            elif actual == convert(value):
                return True
    return False


def lookup_signal(turns, final_sql, targets):
    final = simple_select(final_sql) if final_sql else None
    found = False
    for table, field, value, *source in targets:
        used = final is not None and uses_value(final,table,field,value)
        if source:
            table, field = source
        for turn in turns:
            action = turn.get("action") or {}
            if action.get("name")=="submit_sql":
                break
            feedback = turn.get("feedback") or {}
            if action.get("name")!="run_sql" or not turn.get("feedback_added") or not feedback.get("success"):
                continue
            query = simple_select(action["arguments"]["sql"])
            if query is None or query.find(exp.Star):
                continue
            for j, expr in enumerate(query.expressions):
                if matches_column(query,expr.unalias(),table,field) and any(
                        len(row)>j and row[j]==value for row in feedback.get("rows",[])):
                    if used:
                        return 1.0
                    found = True
    return 0.2 if found else 0.0


def verified_lookup(turns, final_sql, targets):
    return lookup_signal(turns, final_sql, targets) == 1.0


def bird_lookup_targets(sql, question):
    """只取训练原题中未明示的文本等值条件，跳过歧义列和复杂查询。"""
    tree = simple_select(sql)
    if tree is None or not tree.args.get("where") or tree.args.get("with_"):
        return []
    tables = list(tree.find_all(exp.Table))
    root = tree.args["where"].this.unnest()
    targets = []
    for test in root.flatten() if isinstance(root, exp.And) else [root]:
        test = test.unnest()
        if not isinstance(test, exp.EQ):
            continue
        col, literal = test.left, test.right
        if isinstance(col, exp.Literal):
            col, literal = literal, col
        if not (isinstance(col, exp.Column) and isinstance(literal, exp.Literal) and literal.is_string):
            continue
        value = literal.this
        if value in question or not any(c.isalpha() for c in value):
            continue
        sources = [t for t in tables if not col.table or t.alias_or_name.casefold() == col.table.casefold()]
        if len(sources) == 1 and isinstance(sources[0].this, exp.Identifier):
            targets.append((sources[0].name, col.name, value))
    return targets


def lookup_bonus(info, turns, final_sql, score):
    targets = json.loads(info.get("lookup_targets") or "[]")
    if not targets:
        return 0.0
    return lookup_signal(turns, final_sql if score["sql_status"]=="ok" else None, targets)


def evaluation_lookup(turns, final_sql, gold_sql, score):
    """评测结束后，用可解析的文本等值过滤条件统计查值，不向 Agent 回传。"""
    gold = simple_select(gold_sql)
    targets = []
    if gold is not None and gold.args.get("where"):
        tables = list(gold.find_all(exp.Table))
        for test in gold.args["where"].find_all(exp.EQ):
            col, value = test.left, test.right
            if isinstance(col, exp.Column) and isinstance(value, exp.Literal) and value.is_string:
                matches = [t for t in tables if matches_column(gold, col, t.name, col.name)]
                if len(matches) == 1:
                    targets.append((matches[0].name, col.name, value.this))
    signal = lookup_signal(turns, final_sql if score["sql_status"]=="ok" else None, targets) if targets else 0
    return dict(lookup_target=int(bool(targets)), lookup_found=int(signal>0), lookup_used=int(signal==1))
