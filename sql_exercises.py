"""按 BIRD 训练库生成 SQL 题，题面、答案用同一组真实参数。"""

import random
import re
from dataclasses import dataclass
from itertools import combinations

from sql_domains import DOMAINS, EXTRA_LINKS


@dataclass(frozen=True)
class Domain:
    table: str
    records: str
    entity: str
    objects: str
    field: str
    key: str
    related: str
    target: str
    attribute: str


# 大表按有索引的业务字段限定范围，范围也会明确写进题面。
RANGES = {
    "authors": ("Id", 50000), "bike_share_1": ("id", 80000),
    "sales": ("SalesID", 100000), "donor": ("donationid", 35000),
    "image_and_language": ("IMG_ID", 70000), "menu": ("id", 80000),
}


def literal(value):
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(value)


def label(column):
    words = column.strip("_").replace("_", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", words)


def usable(value):
    return value is not None and 0 < len(str(value).strip()) <= 75 and str(value).isprintable()


def scopes(db, name, d):
    if name not in RANGES:
        return "", ""
    col, limit = RANGES[name]
    end = db.execute(f"SELECT [{col}] FROM [{d.table}] ORDER BY [{col}] LIMIT 1 OFFSET ?", (limit,)).fetchone()
    if not end:
        return "", ""
    return f"t.[{col}] <= {literal(end[0])} AND ", f" Only include {d.records} with {col} <= {end[0]}."


def lookup(db, d, prefix, note, entities, values, rng, seed=42):
    """题面给线索，真实过滤值仅存放在 gold 和评分元数据中。"""
    entity, field = f"t.[{d.entity}]", f"t.[{d.field}]"
    source = f"FROM [{d.table}] t"
    joined = f"{source} JOIN [{d.related}] r ON t.[{d.key}] = r.[{d.target}]"
    # 只用库内唯一可还原的大小写、简写和前缀。重复前缀用额外后缀消歧。
    for alias, table, col, path in [('t', d.table, d.field, source), ('r', d.related, d.attribute, joined)]:
        ref = f"{alias}.[{col}]"
        if alias == 't':
            candidates = values
        else:
            candidates = [x for x, in db.execute(
                f"SELECT DISTINCT {ref} {joined} WHERE {prefix}{ref} IS NOT NULL LIMIT 60")]
            rng.shuffle(candidates)
        candidates = [x for x in candidates if usable(x) and isinstance(x,str)
                      and x.isascii() and x.lower()!=x.upper()][:10]
        if not candidates:
            continue
        # 整列检查，避免只在局部样本中唯一。
        buckets = {}
        for x, in db.execute(f"SELECT DISTINCT [{col}] FROM [{table}] WHERE typeof([{col}])='text'"):
            if x.isascii():
                buckets.setdefault(x.lower(), set()).add(x)
        name = label(col).lower()
        for i, v in enumerate(candidates):
            low = v.lower()
            if buckets.get(low) != {v}:
                continue
            # 独立随机流，避免改变其他环境的采样顺序。
            forms = list(dict.fromkeys((low, v.upper(), v.title(), v.capitalize())))
            forms = [x for x in forms if x != v and x.lower() == low]
            random.Random(f"{seed}:{table}:{col}:{v}").shuffle(forms)
            variants = [(level, f'{name} "{forms[level % len(forms)]}"') for level in range(3)]
            compact = re.sub(r"[^a-z0-9]", "", low)
            if compact and compact != low and sum(re.sub(r"[^a-z0-9]", "", x)==compact for x in buckets)==1:
                variants.append((3, f'{name} listed as "{compact}" without punctuation or spaces'))
            elif len(low)>3:
                start = low[:max(2,len(low)//2)]
                if sum(x.startswith(start) for x in buckets)==1:
                    variants.append((3, f'{name} beginning with "{start}"'))
            if len(low)>3 and len(variants)==3:
                head, tail = low[:2], low[-2:]
                similar = [x for x in buckets if x.startswith(head)]
                if len(similar)>1 and sum(x.endswith(tail) for x in similar)==1:
                    variants.append((3, f'{name} starting with "{head}" and ending with "{tail}"'))
            if alias=='r':
                variants = [(4, variants[-1][1])]
            for level, clue in variants:
                hint = ""
                if level == 0:
                    hint = (f" First use run_sql to inspect {table}.{col} for a case-insensitive match "
                            "and use the exact stored value in your final query.")
                elif level == 1:
                    hint = " The stored value may have different capitalization or formatting."
                test = f"{ref} = {literal(v)}"
                if level == 3:
                    test += f" AND {entity} IS NOT NULL"
                    clue += f" and a known {label(d.entity)}"
                if level==4:
                    row = db.execute(f"SELECT {field} {path} WHERE {prefix}{test} AND {field} IS NOT NULL LIMIT 1").fetchone()
                    if not row or not usable(row[0]):
                        continue
                    test += f" AND {field} = {literal(row[0])}"
                    clue += f' and {label(d.field)} "{row[0]}"'
                action, expr = [
                    ("How many records are there", "COUNT(*)"),
                    (f"How many different {d.objects} are represented", f"COUNT(DISTINCT {entity})"),
                    (f"List the distinct non-null {d.objects}", f"DISTINCT {entity}"),
                ][(i+level)%3]
                if level == 3:
                    action, expr = (f"Give each {label(d.entity)} and its frequency", f"{entity}, COUNT(*)")
                yield level, f"{action} among {d.records} with {clue}?" + note + hint, (
                    f"SELECT {expr} {path} WHERE {prefix}{test}" + (f" AND {entity} IS NOT NULL" if expr.startswith("DISTINCT") else "") + (f" GROUP BY {entity}" if level==3 else "")), [(table,col,v)]


def frequency_cut(histogram, percentile):
    """以实体数为权重找最接近目标分位的切点，同频实体不能拆开。"""
    total = sum(size for _, size in histogram)
    below = 0
    choices = []
    for freq, size in histogram:
        if below:
            # 优先避免一侧只剩一个实体，距离相同时选更均衡的切点。
            minority = min(below, total - below)
            choices.append((minority == 1, abs(100 * below - percentile * total), -minority, freq))
        below += size
    return min(choices)[-1] if choices else None


def counting(db, d, prefix, note, values, rng):
    entity, field = f"t.[{d.entity}]", f"t.[{d.field}]"
    # 选择有重复实体的范围。按真实频次确定门槛，三种答案必须不同。
    common = values[:8]
    conditions = [(f"= {literal(v)}", f'is "{v}"') for v in common]
    conditions += [(f"IN ({literal(a)}, {literal(b)})", f'is either "{a}" or "{b}"')
                   for a, b in combinations(common[:5], 2) if len(common) > 2]
    if len(common) > 2:
        conditions += [(f"<> {literal(v)}", f'is known and differs from "{v}"') for v in common]
    rng.shuffle(conditions)
    conditions = [("", "")] + conditions[:10]
    percentiles = [25, 50, 75]
    rng.shuffle(percentiles)
    for i, (test, phrase) in enumerate(conditions):
        where = f"{prefix}{entity} IS NOT NULL"
        scope = f"with a known {label(d.entity)}"
        if test:
            where += f" AND {field} {test}"
            scope += f' where {label(d.field)} {phrase}'
        source = f"FROM [{d.table}] t WHERE {where}"
        grouped = f"{source} GROUP BY {entity}"
        histogram = db.execute(
            f"SELECT n, COUNT(*) FROM (SELECT COUNT(*) n {grouped}) GROUP BY n ORDER BY n"
        ).fetchall()
        k = frequency_cut(histogram, percentiles[i % 3])
        if k is None:
            continue
        if i % 3 == 2:
            q0 = f"Taking all {d.records} {scope} together, how many entries are there?"
            q1 = f"How many {d.objects} are represented in the {d.records} {scope}? Exclude duplicates."
            q2 = f"How many {d.objects} appear more than {k - 1} times in the {d.records} {scope}?"
            op = ">="
        elif i % 3 == 1:
            q0 = f"Give the total number of {d.records} {scope}, including repeats."
            q1 = f"Among {d.records} {scope}, count each {label(d.entity)} only once. What is the total?"
            q2 = f"How many {d.objects} occur fewer than {k} times among {d.records} {scope}? Count only those present."
            op = "<"
        else:
            q0 = f"How many {d.records} are there {scope}?"
            q1 = f"How many distinct {d.objects} appear among {d.records} {scope}?"
            q2 = f"Among {d.records} {scope}, how many {d.objects} appear at least {k} times?"
            op = ">="
        yield 0, q0 + note, f"SELECT COUNT(*) {source}"
        yield 1, q1 + note, f"SELECT COUNT(DISTINCT {entity}) {source}"
        if i == 1:
            yield 2, q2 + note, f"SELECT COUNT(*) FROM (SELECT {entity} {grouped} HAVING COUNT(*) {op} {k})"
        if i == 0:
            yield 3, (f"For each non-null {label(d.field)}, how many different {d.objects} are represented "
                      f"in {d.records}? Include the {label(d.field)} in the answer."+note), (
                f"SELECT {field}, COUNT(DISTINCT {entity}) {source} AND {field} IS NOT NULL GROUP BY {field}")
        elif i <= 4:
            yield 3, f"What percentage of {d.records} {scope} does the most frequent {label(d.entity)} account for?"+note, (
                f"SELECT 100.0 * MAX(n) / SUM(n) FROM (SELECT COUNT(*) AS n {grouped})")


def joined_counts(d, prefix, note, values):
    e, f, a = f"t.[{d.entity}]", f"t.[{d.field}]", f"r.[{d.attribute}]"
    path = f"FROM [{d.table}] t JOIN [{d.related}] r ON t.[{d.key}] = r.[{d.target}]"
    for v in values[:6]:
        subset = f'{d.records} with {label(d.field)} "{v}"'
        target = f"{label(d.related)} {label(d.attribute)}"
        match = f"{path} WHERE {prefix}{f} = {literal(v)} AND {a} IS NOT NULL AND {e} IS NOT NULL"
        scope = f"{subset} with known {target} and {label(d.entity)}"
        yield 3, f"How many different {d.objects} occur in {scope}?"+note, (
            f"SELECT COUNT(DISTINCT {e}) {match}")
        yield 3, f"How many entries are there among {scope}?"+note, f"SELECT COUNT(*) {match}"
        yield 4, f"For {scope}, report each {target} and its number of records."+note, (
            f"SELECT {a}, COUNT(*) {match} GROUP BY {a}")
        yield 4, f"For {scope}, how many different {d.objects} correspond to each {target}? Show the value and count."+note, (
            f"SELECT {a}, COUNT(DISTINCT {e}) {match} GROUP BY {a}")


def projection(d, source, values, rng):
    e, f = f"t.[{d.entity}]", f"t.[{d.field}]"
    name, field = label(d.entity), label(d.field)
    for i, value in enumerate(values[:4]):
        k = rng.choice([3, 5, 8, 10])
        match = f"{source} AND {f} = {literal(value)}"
        scope = f'{d.records} with {field} "{value}"'
        direction, word = ("DESC", "descending") if i % 2 else ("ASC", "ascending")
        yield 0, f"Return just the first {k} {d.objects} in {word} order for {scope}. Keep repeated entries.", (
            f"SELECT {e} {match} ORDER BY {e} {direction} LIMIT {k}")
        cols, names = (f"{e}, {f}", f"{name} then {field}") if i % 2 else (f"{f}, {e}", f"{field} then {name}")
        yield 1, f"For {scope}, show {names}, keeping duplicates. Sort by {name} and take the first {k} rows.", (
            f"SELECT {cols} {match} ORDER BY {e}, {f} LIMIT {k}")
        yield 2, f"List up to {k} unique pairs of {names} in {d.records}. Sort by both output columns in order.", (
            f"SELECT DISTINCT {cols} {source} ORDER BY 1, 2 LIMIT {k}")
        extreme = "most" if direction == "DESC" else "least"
        yield 3, f"Which {name} occurs {extreme} often in {scope}? Break ties by smallest {name}. Return only the {name}.", (
            f"SELECT {e} {match} GROUP BY {e} ORDER BY COUNT(*) {direction}, {e} LIMIT 1")


MEASURES = {
    "books": "num_pages", "movie_3": "amount", "works_cycles": "ListPrice",
    "shipping": "weight", "regional_sales": "Order Quantity", "superstore": "Profit",
    "professional_basketball": "points", "sales": "Quantity", "trains": "wheels",
    "world": "Population", "airline": "DEP_DELAY", "bike_share_1": "duration",
    "public_review_platform": "review_stars", "beer_factory": "StarRating",
    "olympics": "age", "food_inspection": "score", "human_resources": "salary",
}


def measures(db, name, d, prefix, note):
    if name not in MEASURES:
        return
    column = MEASURES[name]
    metric = f"t.[{column}]"
    source = f"FROM [{d.table}] t WHERE {prefix}{metric} IS NOT NULL"
    if not db.execute(f"SELECT 1 {source} LIMIT 1").fetchone():
        return
    yield 0, f"What is the average {label(column)} across {d.records}, ignoring missing values?" + note, (
        f"SELECT AVG({metric}) {source}")
    if name == "sales":
        yield 1, "What is total sales revenue, using quantity times the listed price of each product?" + note, (
            f"SELECT SUM(t.Quantity * p.Price) FROM Sales t JOIN Products p ON t.ProductID = p.ProductID "
            f"WHERE {prefix}t.Quantity IS NOT NULL")
    elif name == "regional_sales":
        yield 1, "What is total sales revenue before discounts, using order quantity times unit price?" + note, (
            f"SELECT SUM({metric} * t.[Unit Price]) {source}")
    elif name == "works_cycles":
        yield 1, "Sum the difference between list price and standard cost over all products." + note, (
            f"SELECT SUM({metric} - t.StandardCost) {source}")
    else:
        yield 1, f"What is the range (maximum minus minimum) of {label(column)} for {d.records}?" + note, (
            f"SELECT MAX({metric}) - MIN({metric}) {source}")


def relations(db, name, d, prefix, note, rng):
    e, f, a = f"t.[{d.entity}]", f"t.[{d.field}]", f"r.[{d.attribute}]"
    path = f"FROM [{d.table}] t JOIN [{d.related}] r ON t.[{d.key}] = r.[{d.target}]"
    cond = f"{prefix}{a} IS NOT NULL AND {f} IS NOT NULL AND {e} IS NOT NULL"
    rows = db.execute(f"SELECT DISTINCT {e},{f},{a} {path} WHERE {cond} LIMIT 100").fetchall()
    rng.shuffle(rows)
    target = f"{d.related} {label(d.attribute)}"
    for i,(item,v,attr) in enumerate([r for r in rows if all(map(usable,r))][:8]):
        scope = f'{d.records} with {label(d.field)} "{v}"'
        match = f"{path} WHERE {prefix}{f} = {literal(v)} AND {a} IS NOT NULL"
        if i%2:
            yield 0, f"List the distinct non-null {target} values linked to {scope}."+note, f"SELECT DISTINCT {a} {match}"
        else:
            yield 0, f"How many different non-null {target} values are linked to {scope}?"+note, f"SELECT COUNT(DISTINCT {a}) {match}"
        linked = f'{d.records} linked to {target} "{attr}"'
        base = f"{path} WHERE {prefix}{a} = {literal(attr)}"
        yield 1, f"Which distinct non-null {d.objects} occur in {linked}?"+note, (
            f"SELECT DISTINCT {e} {base} AND {e} IS NOT NULL")
        yield 1, f'How many {linked} have {label(d.field)} "{v}"?'+note, (
            f"SELECT COUNT(*) {base} AND {f} = {literal(v)}")
        if name in EXTRA_LINKS:
            left,table,right,col = EXTRA_LINKS[name]
            other = f"s.[{col}]"
            more = f"{path} JOIN [{table}] s ON {left}=s.[{right}]"
            filtered = f"{more} WHERE {prefix}{f} = {literal(v)} AND {a} IS NOT NULL AND {other} IS NOT NULL"
            pair = f"{target} and {table} {label(col)}"
            yield 2, f"List distinct pairs of {pair} for {scope}, excluding missing pairs."+note, (
                f"SELECT DISTINCT {a}, {other} {filtered}")
            yield 2, f"How many different {table} {label(col)} values occur for {scope} linked to {target} \"{attr}\"?"+note, (
                f"SELECT COUNT(DISTINCT {other}) {filtered} AND {a}={literal(attr)}")
            yield 4, f"For each non-null pair of {pair} in {scope}, return both values and the number of different {d.objects}."+note, (
                f"SELECT {a},{other},COUNT(DISTINCT {e}) {filtered} GROUP BY {a},{other}")
            yield 3, f'For {scope} linked to {target} "{attr}", which different non-null {table} {label(col)} values occur?'+note, (
                f"SELECT DISTINCT {other} {filtered} AND {a}={literal(attr)}")
            yield 3, f"List all pairs of {pair} for {scope}, including repeated pairs but excluding missing pairs."+note, (
                f"SELECT {a}, {other} {filtered}")
            yield 4, f"For each non-null pair of {pair} in {scope}, show both values and the number of matching rows."+note, (
                f"SELECT {a},{other},COUNT(*) {filtered} GROUP BY {a},{other}")
    if name=='works_cycles':
        for order, in db.execute("SELECT DISTINCT d.SalesOrderID FROM SalesOrderDetail d JOIN (SELECT ProductID FROM SpecialOfferProduct GROUP BY ProductID HAVING COUNT(*)>1) p ON p.ProductID=d.ProductID LIMIT 24"):
            yield 3, f"List the product IDs and offer IDs with valid product-offer pairs for order {order}, preserving line items.", (
                "SELECT d.ProductID,d.SpecialOfferID FROM SalesOrderDetail d JOIN SpecialOfferProduct p "
                f"ON d.ProductID=p.ProductID AND d.SpecialOfferID=p.SpecialOfferID WHERE d.SalesOrderID={order}")


LONG_PATHS = {
    "books": ("customer email", "c.email", "book titles", "b.title", "publisher names", "p.publisher_name",
              "FROM customer c JOIN cust_order o ON o.customer_id=c.customer_id "
              "JOIN order_line l ON l.order_id=o.order_id JOIN book b ON b.book_id=l.book_id "
              "JOIN publisher p ON p.publisher_id=b.publisher_id"),
    "movie_3": ("payment ID", "p.payment_id", "film titles", "f.title", "film languages", "l.name",
                "FROM payment p JOIN rental r ON r.rental_id=p.rental_id "
                "JOIN inventory i ON i.inventory_id=r.inventory_id JOIN film f ON f.film_id=i.film_id "
                "JOIN language l ON l.language_id=f.language_id"),
    "retail_world": ("customer name", "c.CustomerName", "product names", "p.ProductName",
                     "product category names", "g.CategoryName",
                     "FROM Customers c JOIN Orders o ON o.CustomerID=c.CustomerID "
                     "JOIN OrderDetails d ON d.OrderID=o.OrderID JOIN Products p ON p.ProductID=d.ProductID "
                     "JOIN Categories g ON g.CategoryID=p.CategoryID"),
}


def long_paths(db, name, rng):
    key_name, key, item_name, item, group_name, group, path = LONG_PATHS[name]
    sql = f"{path} WHERE {key} IS NOT NULL AND {item} IS NOT NULL AND {group} IS NOT NULL"
    choices = db.execute(f"SELECT DISTINCT {key} {sql} ORDER BY {key} LIMIT 200").fetchall()
    for value, in rng.sample(choices, min(5, len(choices))):
        scope = f'For {key_name} "{value}"'
        matched = f"{sql} AND {key} = {literal(value)}"
        yield 3, f"{scope}, list the distinct {item_name} associated with the transactions.", (
            f"SELECT DISTINCT {item} {matched}")
        yield 4, (f"{scope}, return the {group_name} and the number of different {item_name} "
                  "associated with each, ordered by descending count and then name."), (
            f"SELECT {group}, COUNT(DISTINCT {item}) {matched} GROUP BY {group} ORDER BY 2 DESC, 1")


def result_pairs(db, d, prefix, note, values):
    """在同一范围内分别问实体集合和逐条记录，只用标识字段。"""
    if not d.objects.endswith((" IDs", " codes", " numbers")):
        return
    entity = f"t.[{d.entity}]"
    source = f"FROM [{d.table}] t"
    field = label(d.field)

    def pair(level, scope, path, condition, index):
        query = f"{entity} AS entity_id {path} WHERE {prefix}{condition} AND {entity} IS NOT NULL"
        key = label(d.entity)
        entities, records = [
            (f"Which {d.objects} appear in {scope}?", f"For each record in {scope}, return its {key}."),
            (f"List the {d.objects} represented in {scope}.", f"List the {key} for every entry in {scope}."),
            (f"What {d.objects} are associated with {scope}?", f"Show the {key} for {scope}, one row per record."),
        ][index]
        suffix = f" Ignore missing {key} values." + note
        yield "result", level, entities + suffix, f"SELECT DISTINCT {query}"
        yield "result", level, records + suffix, f"SELECT {query}"

    for i, (a, b) in enumerate(zip(values[:6:2], values[1:6:2])):
        scope = f'{d.records} with {field} "{a}" or "{b}"'
        yield from pair(1, scope, source, f"t.[{d.field}] IN ({literal(a)}, {literal(b)})", i)

    # 关联表必须每个键至多一行，避免 JOIN 本身放大记录数。
    pk = [r[1] for r in db.execute(f"PRAGMA table_info([{d.related}])") if r[5]]
    if pk != [d.target]:
        return
    path = f"{source} JOIN [{d.related}] r ON t.[{d.key}] = r.[{d.target}]"
    attr = f"r.[{d.attribute}]"
    choices = db.execute(f"SELECT DISTINCT {attr} {path} WHERE {prefix}{attr} IS NOT NULL LIMIT 3")
    for i, (value,) in enumerate(choices):
        if usable(value):
            scope = f'{d.records} linked to {label(d.related)} records with {label(d.attribute)} "{value}"'
            yield from pair(2, scope, path, f"{attr} = {literal(value)}", i)


def generate(db, name, seed):
    d = Domain(*DOMAINS[name])
    rng = random.Random(f"{seed}:{name}")
    prefix, note = scopes(db, name, d)
    source = (f"FROM [{d.table}] t WHERE {prefix}t.[{d.entity}] IS NOT NULL "
              f"AND t.[{d.field}] IS NOT NULL")
    # 对整段数据统计分类值，避免表按评分、年份排序时只采到一种值。
    field = f"t.[{d.field}]"
    candidates = db.execute(f"SELECT {field} {source} GROUP BY {field} ORDER BY COUNT(*) DESC, {field} LIMIT 24")
    values = [v for v, in candidates if usable(v)]
    rng.shuffle(values)
    sample = db.execute(f"SELECT DISTINCT t.[{d.entity}] {source} LIMIT 500")
    entities = [e for e, in sample if usable(e)]
    rng.shuffle(entities)
    if name in ("address","world"):
        table,key,title,ref,measure = {
            "address": ("state","abbreviation","name","state","population_2020"),
            "world": ("Country","Code","Name","CountryCode","Population"),
        }[name]
        for code,desc in db.execute(f"SELECT [{key}],[{title}] FROM [{table}] WHERE [{title}] IS NOT NULL ORDER BY 1 LIMIT 16"):
            base = f"FROM [{d.table}] WHERE [{ref}]={literal(code)}"
            yield "lookup",3,f'How many {d.records} are in {desc}?', (
                f"SELECT COUNT(*) {base}"), [(d.table,ref,code,table,key)]
            yield "counting",2,f'What is the total {label(measure)} for {d.records} with {ref} "{code}"?', (
                f"SELECT SUM([{measure}]) {base}")
        ident = "zip_code" if name=="address" else "ID"
        for item, in db.execute(f"SELECT [{ident}] FROM [{d.table}] WHERE [{measure}]>1 ORDER BY 1 LIMIT 12"):
            yield "counting",0,f'What is the recorded {label(measure)} for {d.table} {ident} {item}?', (
                f"SELECT [{measure}] FROM [{d.table}] WHERE [{ident}]={literal(item)}")
    for level, q, sql, targets in lookup(db,d,prefix,note,entities,values,rng,seed):
        yield "lookup",level,q,sql,targets
    for level,q,sql in counting(db,d,prefix,note,values,rng):
        yield "counting", (1,1,4,4)[level],q,sql
    for level,q,sql in joined_counts(d,prefix,note,values):
        yield "counting",level,q,sql
    for level,q,sql in measures(db,name,d,prefix,note):
        yield "counting",2,q,sql
    if name in MEASURES:
        col = MEASURES[name]
        metric = f"t.[{col}]"
        for v in values[:6]:
            subset = f'{d.records} with {label(d.field)} "{v}"'
            match = f"FROM [{d.table}] t WHERE {prefix}t.[{d.field}]={literal(v)} AND {metric} IS NOT NULL"
            yield "counting",0,f"List the recorded {label(col)} values for {subset}, including repeats, excluding nulls."+note,f"SELECT {metric} {match}"
            yield "counting",2,f"How many {subset} have a reported {label(col)}?"+note,f"SELECT COUNT({metric}) {match}"
            yield "counting",2,f"What is the total {label(col)} across {subset}?"+note,f"SELECT SUM({metric}) {match}"
    for v in values[:5]:
        e = f"t.[{d.entity}]"
        subset = f'{d.records} with {label(d.field)} "{v}"'
        match = f"FROM [{d.table}] t WHERE {prefix}t.[{d.field}]={literal(v)} AND {e} IS NOT NULL"
        yield "counting",0,f"Give the recorded {label(d.entity)} for each of the {subset}, skipping missing values."+note,f"SELECT {e} {match}"
        yield "counting",2,f"How many {subset} have a known {label(d.entity)}?"+note,f"SELECT COUNT({e}) {match}"
        yield "result",0,f"Which {d.objects} appear in {subset}? Keep all entries, even those with missing values."+note, (
            f"SELECT {e} FROM [{d.table}] t WHERE {prefix}{field}={literal(v)}")
        yield "result",0,f"What is the smallest non-null {label(d.entity)} among {subset}?"+note, (
            f"SELECT {e} {match} ORDER BY {e} LIMIT 1")
        yield "result",0,f"List only the {label(d.entity)} and {label(d.field)} for all {subset} with known {label(d.entity)}."+note,f"SELECT {e}, {field} {match}"
        yield "result",1,f"Which unique non-null {d.objects} occur in {subset}?"+note,f"SELECT DISTINCT {e} {match}"
        yield "result",2,f"List all distinct non-null {d.objects} in {subset} in descending order."+note, (
            f"SELECT DISTINCT {e} {match} ORDER BY {e} DESC")
        yield "result",2,f"List all non-null {d.objects} in {subset} in ascending order, including repeats."+note, (
            f"SELECT {e} {match} ORDER BY {e}")
        ranked = f"{match} GROUP BY {e} ORDER BY COUNT(*) DESC, {e}"
        for expr, request in [(e, f"Rank the different {d.objects}"),
                              (f"{e}, COUNT(*)", f"Give each {label(d.entity)} and its frequency")]:
            yield "result",3,f"{request} in {subset} by decreasing frequency, breaking ties by ascending {label(d.entity)}. Exclude nulls."+note, (
                f"SELECT {expr} {ranked}")
            yield "result",3,f"{request} in {subset} for the three most frequent non-null values, most frequent first, preferring smaller values on ties."+note, (
                f"SELECT {expr} {ranked} LIMIT 3")
    for level, q, sql in projection(d, source, values, rng):
        yield "result", (2,2,1,3)[level], q+f" Ignore rows with null {label(d.entity)} or {label(d.field)}."+note, sql
    yield from result_pairs(db, d, prefix, note, values)
    for level,q,sql in relations(db,name,d,prefix,note,rng):
        yield "relations",level,q,sql
    if name in LONG_PATHS:
        for level,q,sql in long_paths(db,name,rng):
            yield "relations",level,q,sql
    for v in values[:4]:
        attr = f"r.[{d.attribute}]"
        path = (f"FROM [{d.table}] t JOIN [{d.related}] r ON t.[{d.key}]=r.[{d.target}] "
                f"WHERE {prefix}{field}={literal(v)} AND {attr} IS NOT NULL")
        title = f"{label(d.related)} {label(d.attribute)}"
        scope = f'{d.records} with {label(d.field)} "{v}"'
        yield "result",4,f"Rank all non-null {title} values in {scope} by decreasing frequency, then by ascending value."+note, (
            f"SELECT {attr} {path} GROUP BY {attr} ORDER BY COUNT(*) DESC, {attr}")
        yield "result",4,f"How often does each non-null {title} occur in {scope}? Show the value and count, highest frequency first, then ascending value."+note, (
            f"SELECT {attr}, COUNT(*) {path} GROUP BY {attr} ORDER BY COUNT(*) DESC, {attr}")
        yield "result",4,f"Which non-null {title} values occur most often in {scope}? Include all ties."+note, (
            f"WITH totals AS (SELECT {attr} AS item,COUNT(*) AS n {path} GROUP BY {attr}) "
            "SELECT item FROM totals WHERE n=(SELECT MAX(n) FROM totals)")
        for direction,word in [('DESC','most'),('ASC','least')]:
            yield "result",4,(f'Which non-null {d.related} {label(d.attribute)} occurs {word} often among '
                              f'{d.records} with {label(d.field)} "{v}"? Return only the value, preferring the smallest on ties.'+note), (
                f"SELECT {attr} {path} GROUP BY {attr} ORDER BY COUNT(*) {direction}, {attr} LIMIT 1")
