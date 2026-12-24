"""DAPO 题库缓存与固定专项验证集。"""
import base64
import hashlib
import json
import os
import random
import re
import shutil
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4


def pack_gold(result):
    raw = json.dumps(result, default=lambda b: {"blob": b.hex()}, ensure_ascii=False)
    return base64.b64encode(zlib.compress(raw.encode())).decode()


def unpack_gold(value):
    if value:
        raw = zlib.decompress(base64.b64decode(value))
        return json.loads(raw, object_hook=lambda d: bytes.fromhex(d["blob"]) if "blob" in d else d)


def template_id(info, sql):
    if info["env"] == "bird":
        return "bird"
    # 按 SQL 结构归类，忽略具体的字段、表名、数字和文本参数。
    # 保留实体列与分类列的角色，区分输出顺序相反的模板。
    from sql_domains import DOMAINS
    domain = DOMAINS[info["db_id"]]
    roles = {f"t.[{domain[2]}]": "ENTITY", f"t.[{domain[4]}]": "CATEGORY"}
    shape = re.sub(r"'(?:''|[^'])*'|(?:t\.)?\[[^]]+\]|\b\d+(\.\d+)?\b",
                   lambda m: roles.get(m[0], "?"), sql)
    return f"{info['env']}.{info['level']}." + hashlib.sha1(shape.encode()).hexdigest()[:8]


def control_sql(sql):
    """只改动一道专项题的一个条件，用执行结果判断这个条件是否有效。"""
    import sqlglot
    from sqlglot import exp
    tree = sqlglot.parse_one(sql, read="sqlite")
    having = tree.find(exp.Having)
    if having:
        having.pop()
    else:
        where = tree.args.get("where")
        if not where:
            return None
        test = next((x for x in where.find_all(exp.EQ, exp.NEQ, exp.In)
                     if isinstance(x.expression, exp.Literal) or isinstance(x, exp.In)), None)
        if test is None:
            return None
        test.replace(exp.true())
    return tree.sql(dialect="sqlite")


def contrast_sql(info, sql):
    """由生成器的已知 SQL 构造错误答案，不能区分的题不进入专项题库。"""
    import sqlglot
    from sqlglot import exp
    env = info["env"]
    if (env == "result" and info["level"] == 1 and sql.startswith("SELECT DISTINCT ")
            and " ORDER BY " not in sql and " AS entity_id FROM " not in sql):
        yield sql.replace("SELECT DISTINCT ", "SELECT ", 1)
    if env == "result" and info["level"] == 3 and sql.endswith(" LIMIT 3"):
        yield sql.removesuffix(" LIMIT 3") + " LIMIT 4"
    if env == "relations" and info["level"] >= 2:
        tree = sqlglot.parse_one(sql, read="sqlite")
        joins = tree.args["joins"]
        on = joins[-1].args["on"]
        if isinstance(on, exp.And):
            for condition in [on.left, on.right]:
                joins[-1].set("on", condition.copy())
                yield tree.sql(dialect="sqlite")
        elif len(joins) >= 2:
            # 错将前一跳的关联键用于最后一跳。
            prev = joins[-2].args["on"]
            side = "expression" if on.left.table == joins[-1].this.alias_or_name else "this"
            wrong = next((col for col in (prev.left, prev.right)
                          if col.sql() != on.args[side].sql()), None)
            if wrong is not None:
                on.set(side, wrong.copy())
                yield tree.sql(dialect="sqlite")
    if env == "counting" and " JOIN " in sql and info["level"] >= 3:
        from sql_domains import DOMAINS
        entity = DOMAINS[info["db_id"]][2]
        distinct = f"COUNT(DISTINCT t.[{entity}])"
        if distinct in sql:
            yield sql.replace(distinct, "COUNT(*)")
        elif "COUNT(*)" in sql and " t JOIN " in sql:
            yield sql.replace("COUNT(*)", distinct)
    if env == "counting" and info["level"] == 2 and sql.startswith("SELECT SUM(t.["):
        yield sql.replace("SELECT SUM(", "SELECT COUNT(", 1)


def quality(info, sql, gold, execute):
    """0/1 只检查统计量，不能误删编号为 1 的查值题。"""
    rows = gold["rows"]
    if not rows or all(all(v is None for v in r) for r in rows):
        return "empty"
    if info["env"] == "result" and sql.startswith("WITH totals AS") and len(rows) == 1:
        return "indistinguishable"
    from sql_evaluator import results_equal, ComparisonLimitError
    for wrong in contrast_sql(info, sql):
        other = execute(wrong)
        if other["status"] != "ok":
            return "contrast_failed"
        try:
            if results_equal(other, gold):
                return "indistinguishable"
        except ComparisonLimitError:
            return "contrast_failed"
    if len(rows) == len(rows[0]) == 1 and re.match(r"SELECT (COUNT|AVG|SUM|MAX)\(", sql):
        if rows[0][0] in (0, 1):
            return "small_scalar"
    if "100.0 *" in sql and all(r[-1] is None or r[-1] <= 1 or r[-1] >= 99 for r in rows):
        return "extreme_percent"
    # 统计对象 L1/L2 已由频次分布保证去重、次数门槛能改变结果。
    # 对查值、关联等题另做一次对照。无需重跑标准 SQL。
    if info["env"] in ("lookup", "relations", "result"):
        probe = control_sql(sql)
        if probe:
            result = execute(probe)
            if result["status"] != "ok":
                return "unchecked"
            try:
                if results_equal(result, gold, order_sensitive="ORDER BY" in sql):
                    return "redundant"
            except ComparisonLimitError:
                return "unchecked"
    return "ok"


def result_pair_key(row):
    info = row["extra_info"]
    if info["env"] == "result" and info["level"] in (1, 2):
        sql = row["reward_model"]["ground_truth"]
        if " AS entity_id FROM " in sql:
            return info["db_id"], sql.replace("SELECT DISTINCT ", "SELECT ", 1)
    return None


def curate(rows, seed, excluded):
    """每库同级同结构最多留三组参数，入门级最多五组。弱题只用于补足稀缺覆盖。"""
    bird, pools = [], defaultdict(list)
    pairs = defaultdict(list)
    for row in rows:
        info = row["extra_info"]
        if info["env"] == "bird":
            bird.append(row)
        elif (pair := result_pair_key(row)) is not None:
            pairs[pair].append(row)
        else:
            pools[info["env"], info["level"], info["db_id"]].append(row)
    rng = random.Random(seed)
    selected = []
    for pool in pools.values():
        rng.shuffle(pool)
        pool.sort(key=lambda r: {"ok": 0, "unchecked": 1}.get(r["extra_info"]["quality"], 2))
        counts = Counter()
        for row in pool:
            info = row["extra_info"]
            reason = info["quality"]
            if reason in ("empty", "redundant", "contrast_failed", "indistinguishable") or (counts and reason != "ok"):
                excluded[reason] += 1
            elif counts[info["template"]] >= (5 if info["level"] == 0 else 3):
                excluded["template_cap"] += 1
            else:
                counts[info["template"]] += 1
                selected.append(row)
    # 每库每级最多生成三对。复用已执行的标准答案，任一题失效则整对跳过。
    for pair in pairs.values():
        if len(pair) != 2 or any(r["extra_info"]["quality"] not in ("ok", "unchecked") for r in pair):
            excluded["incomplete_pair"] += len(pair)
            continue
        counts = [len(unpack_gold(r["extra_info"]["gold"])["rows"]) for r in pair]
        if counts[0] == counts[1]:
            excluded["indistinguishable"] += 2
            continue
        selected.extend(pair)
    return bird + selected


def validation_question(question):
    # 只改写指令，保留引号内的库值、排序方向和边界条件。
    changes = {
        "How many ": "Can you tell me how many ", "What is the average ": "Find the mean ",
        "What percentage of ": "What proportion (in percent) of ",
        "Use all ": "Consider the full set of ", "List ": "Show me ", "Return ": "Provide ",
        "in ascending order": "from lowest to highest", "in descending order": "from highest to lowest",
        "Omit duplicates": "Show each value only once", "Ignore rows with null": "Skip rows with null",
        "at least": "no fewer than", "breaking ties by": "resolving ties by",
        "What is the ratio of": "Calculate the ratio of",
    }
    parts = question.split('"')
    for i in range(0, len(parts), 2):
        for old, new in changes.items():
            parts[i] = parts[i].replace(old, new)
    return '"'.join(parts)


def separate(rows):
    from sql_curriculum import ENVIRONMENTS
    rng = random.Random(42)
    bird = {key(r) for r in rows if r["extra_info"]["env"] == "bird"}
    held, reserved = [], set()
    for env in ENVIRONMENTS:
        for level in range(5):
            pool = [r for r in rows if (r["extra_info"]["env"], r["extra_info"]["level"]) == (env, level)
                    and key(r) not in bird and result_pair_key(r) is None]
            rng.shuffle(pool)
            sizes = Counter(r["extra_info"]["db_id"] for r in pool)
            pool.sort(key=lambda r: (r["extra_info"].get("quality", "ok") != "ok",
                                     sizes[r["extra_info"]["db_id"]] == 1))
            used = set()
            for r in pool:
                db = r["extra_info"]["db_id"]
                if db in used:
                    continue
                used.add(db)
                reserved.add(key(r))
                question = validation_question(r["prompt"][0]["content"])
                if question == r["prompt"][0]["content"]:
                    question = "Use the database to answer this request. " + question
                held.append({**r, "prompt": [{"role": "user", "content": question}]})
                if len(used) == 3:
                    break
            if len(used) != 3:
                raise ValueError(f"{env} L{level} 专项验证题不足")
    return [r for r in rows if key(r) not in reserved], held


def key(row):
    return row["extra_info"]["db_id"], row["reward_model"]["ground_truth"].strip().rstrip(";")


def fingerprint(args, root):
    digest = hashlib.sha256(str((args.rlve, args.rlve_seed, args.val_samples, args.max_prompt_tokens)).encode())
    base = Path(__file__).parent
    for p in [args.train_file, args.val_file, base / "configs/agent.yaml",
              *(base / (f + ".py") for f in ("sql_domains", "sql_exercises", "sql_curriculum",
                "agent/sql_agent", "train_agent_grpo", "sql_executor", "dapo_data", "lookup_reward"))]:
        digest.update(p.read_bytes())
    for p in sorted([*root.glob("*/*.sqlite*"), *args.model_dir.glob("*.json"), *args.model_dir.glob("*.jinja")]):
        digest.update(str((p, p.stat().st_size, p.stat().st_mtime_ns)).encode())
    return digest.hexdigest()


def prepare(args, tokenizer, report, root):
    from argparse import Namespace
    from train_agent_grpo import prepare_data
    signature = fingerprint(args, root)
    run = args.output_dir
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in {"resume", "refresh_cache"}}
    config["data_signature"] = signature
    manifest = run / "run_config.json"
    if args.resume:
        if json.loads(manifest.read_text(encoding="utf8")) != config:
            raise ValueError("恢复训练需使用原参数、模型和数据")
        return
    cache = Path(__file__).parent / "outputs" / "dapo_cache" / signature
    names = ["train_filtered.parquet", "val_filtered.parquet"]
    if args.rlve:
        names.append("special.parquet")
    if not args.refresh_cache and all((cache / name).is_file() for name in names):
        report("复用题库和标准答案缓存 " + signature[:12])
        for name in names:
            shutil.copyfile(cache / name, run / name)
    else:
        report(prepare_data(args.train_file, run / names[0], tokenizer,
                            Namespace(**{**vars(args), "steps": None}), rlve=args.rlve, cache_gold=True))
        report(prepare_data(args.val_file, run / names[1], tokenizer, args, validation=True, cache_gold=True))
        cache.mkdir(parents=True, exist_ok=True)
        for name in names:
            temp = cache / uuid4().hex
            shutil.copyfile(run / name, temp)
            os.replace(temp, cache / name)
    manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8")
