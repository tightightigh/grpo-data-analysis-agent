"""从 BIRD 训练库出题，并在 DAPO 筛组前按环境统计正确率。"""

import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from sql_exercises import frequency_cut, generate

ENVIRONMENTS = ("lookup", "counting", "relations", "result")
LEVEL_WEIGHTS = (
    (85, 15),
    (25, 60, 15),
    (10, 20, 55, 15),
    (5, 10, 20, 50, 15),
    (0, 5, 10, 25, 60),
)


def counting_questions(db):
    # 同一个月份分别问付款笔数、付款人数、重复付款人数。
    months = db.execute("SELECT DISTINCT substr(payment_date, 1, 7) FROM payment ORDER BY 1")
    for (month,) in months:
        # 每名员工单独统计，同一客户可以出现在两名员工各自的分母中。
        grouped = (f"SELECT staff_id, customer_id, COUNT(*) AS n FROM payment "
                   f"WHERE substr(payment_date, 1, 7) = '{month}' GROUP BY staff_id, customer_id")
        hist = db.execute(f"SELECT n, COUNT(*) FROM ({grouped}) GROUP BY n ORDER BY n").fetchall()
        k = frequency_cut(hist, 50)
        if k:
            scope = f"In {month}, for each staff member, return their ID and "
            repeated = f"SUM(CASE WHEN n >= {k} THEN 1 ELSE 0 END)"
            yield (3, scope + f"the number of customers who paid through that employee at least {k} times.",
                   f"SELECT staff_id, {repeated} FROM ({grouped}) GROUP BY staff_id")
            yield (4, scope + f"the percentage of their paying customers who paid through them at least {k} times.",
                   f"SELECT staff_id, 100.0 * {repeated} / COUNT(*) FROM ({grouped}) GROUP BY staff_id")
        for staff in (None, 1, 2):
            period = f"in {month}"
            source = f"FROM payment WHERE substr(payment_date, 1, 7) = '{month}'"
            if staff is not None:
                period += f" through staff member ID {staff}"
                source += f" AND staff_id = {staff}"
            grouped = source + " GROUP BY customer_id"
            counts = [n for n, in db.execute("SELECT COUNT(*) " + grouped)]
            hist = sorted(Counter(counts).items())
            if len(hist) < 2:
                continue
            yield 0, f"How many payment records were made {period}?", "SELECT COUNT(*) " + source
            yield 1, f"How many different customers made a payment {period}?", "SELECT COUNT(DISTINCT customer_id) " + source
            for k in dict.fromkeys(frequency_cut(hist, p) for p in (25, 50, 75)):
                yield (2, f"How many customers made at least {k} payments {period}?",
                       f"SELECT COUNT(*) FROM (SELECT customer_id {grouped} HAVING COUNT(*) >= {k})")


def exercises(db, name, seed):
    yield from generate(db, name, seed)
    # 保留少量付款统计题。
    if name == "movie_3":
        env, generator = "counting", counting_questions
    else:
        return
    rng = random.Random(seed)
    by_level = defaultdict(list)
    for level, question, sql in generator(db):
        if env == "counting" and level >= 2:
            level = 4
        by_level[level].append((question, sql))
    for level, pool in by_level.items():
        for question, sql in rng.sample(pool, min(4, len(pool))):
            yield env, level, question, sql


def add_exercises(rows, root, seed=42):
    for row in rows:
        row["extra_info"].update(env="bird", level=0, lookup_targets="[]")
    index = max(row["extra_info"]["index"] for row in rows)
    names = sorted({row["extra_info"]["db_id"] for row in rows})
    for name in names:
        path = root / name / f"{name}.sqlite"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            seen = set()
            for env, level, question, sql, *extra in exercises(db, name, seed):
                if sql in seen:
                    continue
                seen.add(sql)
                index += 1
                rows.append({
                    "data_source": "text2sql", "agent_name": "sql_agent",
                    "prompt": [{"role": "user", "content": question}],
                    "reward_model": {"style": "rule", "ground_truth": sql},
                    "extra_info": {"db_id": name, "index": index, "env": env, "level": level, "lookup_targets": json.dumps(extra[0] if extra else [])},
                })


class Curriculum:
    def __init__(self, dataset, seed, rollouts):
        self.rng = random.Random(seed)
        self.pool = defaultdict(list)
        self.db_ids = {}
        self.templates = {}
        self.remaining = defaultdict(list)
        self.level = dict.fromkeys(ENVIRONMENTS, 0)
        self.scores = {env: [] for env in ENVIRONMENTS}
        self.window = {env: [] for env in ENVIRONMENTS}
        self.cursor = 0
        self.sources = []
        self.history = []
        self.weak = set()
        self.low = Counter()
        self.template_counts = {}
        self.minimum = 16 * rollouts
        # 直接读取已过滤的元数据，避免启动时重复编码整个题库。
        infos = (dataset.dataframe["extra_info"] if hasattr(dataset, "dataframe")
                 else (row["extra_info"] for row in dataset))
        for i, info in enumerate(infos):
            self.db_ids[i] = info["db_id"]
            self.templates[i] = info.get("template", "unknown")
            self.pool[info["env"], info["level"]].append(i)
        for env in ("bird", *ENVIRONMENTS):
            for level in range(1 if env == "bird" else len(LEVEL_WEIGHTS)):
                size = len(self.pool[env, level])
                if not size:
                    raise ValueError(f"RLVE {env} L{level} 缺少可用题目")
                databases = {self.db_ids[i] for i in self.pool[env, level]}
                print(f"RLVE {env} L{level} questions={size} databases={len(databases)}", flush=True)

    def shuffled_pool(self, key):
        indices = self.pool[key].copy()
        self.rng.shuffle(indices)
        if key[0] == "bird":
            return indices
        # 每轮从仍有未用题的库各抽一道，整个题池用完再重复。
        by_db = defaultdict(list)
        for i in indices:
            by_db[self.db_ids[i]].append(i)
        order = []
        usage = Counter()
        last = None
        while by_db:
            names = list(by_db)
            self.rng.shuffle(names)
            for name in names:
                # 保留按库轮转，同库中优先不连续、使用次数少的结构。
                pool = by_db[name]
                chosen = min(pool, key=lambda j: (self.templates[j] == last, usage[self.templates[j]]))
                pool.remove(chosen)
                last = self.templates[chosen]
                usage[last] += 1
                order.append(chosen)
                if not by_db[name]:
                    del by_db[name]
        return order[::-1]

    def batches(self, loader, batch_size):
        # 每轮的总采样预算按原 BIRD 题数算，避免题库大小改变训练成本。
        sources = self.sources
        while self.cursor < len(self.pool["bird", 0]) // batch_size:
            self.cursor += 1
            indices = []
            for _ in range(batch_size):
                if not sources:
                    sources.extend(["bird"]*24 + ["lookup"]*6 + ["relations"]*4 + ["counting"]*4 + ["result"]*2)
                    self.rng.shuffle(sources)
                env = sources.pop()
                level = 0
                if env != "bird":
                    weights = LEVEL_WEIGHTS[self.level[env]]
                    level = self.rng.choices(range(len(weights)), weights=weights)[0]
                key = env, level
                if not self.remaining[key]:
                    self.remaining[key] = self.shuffled_pool(key)
                pool = self.remaining[key]
                # 全对或全错模板降频，仍保留一定复习机会。
                if env != "bird" and self.templates[pool[-1]] in self.weak and self.rng.random()<0.75:
                    for pos in range(len(pool)-2,-1,-1):
                        if self.templates[pool[pos]] not in self.weak:
                            pool[pos],pool[-1] = pool[-1],pool[pos]
                            break
                indices.append(pool.pop())
            self.rng.shuffle(indices)
            yield loader.collate_fn([loader.dataset[i] for i in indices])

        self.cursor = 0

    def reserve(self, pending, template, process):
        # 只有成功更新才提交 pending，跳过的批次不占用额度。
        recent = (self.history + pending)[-99:]
        if template and sum(t == template for t,_ in recent) >= 5:
            return "template_cap"
        if process and sum(p == process for _,p in recent) >= (len(recent)+1)//(20 if process=="correct" else 10):
            return "process_cap"
        pending.append((template, process))
        return None

    def state(self):
        return dict(level=self.level, scores=self.scores, window=self.window,
                    cursor=self.cursor, sources=self.sources, history=self.history, weak=sorted(self.weak), low=self.low, template_counts=self.template_counts, rng=self.rng.getstate(),
                    remaining=[[env, level, ids] for (env, level), ids in self.remaining.items()])

    def restore(self, state):
        for k in ("level", "scores", "window", "cursor", "sources"):
            setattr(self, k, state[k])
        self.history = state["history"]
        self.weak = set(state["weak"])
        self.low = Counter(state["low"])
        self.template_counts = state["template_counts"]
        version, seq, gauss = state["rng"]
        self.rng.setstate((version, tuple(seq), gauss))
        self.remaining = defaultdict(list, {(e, l): ids for e, l, ids in state["remaining"]})

    def snapshot(self):
        return {env: dict(level=l, correct=int(sum(self.scores[env])), total=len(self.scores[env]))
                for env, l in self.level.items()}

    def observe(self, infos, rewards, lookup=None):
        events = []
        n = self.minimum // 16
        for i in range(0, len(infos), n):
            info = infos[i]
            env = info["env"]
            if env in self.level:
                t = info["template"]
                recent = self.template_counts.setdefault(t, [])
                effective = len(set(rewards[i:i+n]))>1 or (lookup is not None and len(set(lookup[i:i+n]))>1)
                recent.append(int(effective))
                del recent[:-16]
                if len(recent)>=8 and sum(recent)/len(recent)<0.1:
                    self.weak.add(t)
                elif sum(recent)/len(recent)>=0.25:
                    self.weak.discard(t)
            if env in self.level and info["level"] == self.level[env]:
                self.window[env].append((info["db_id"], info.get("template"), int(sum(rewards[i:i+n]))))
        for info, reward in zip(infos, rewards, strict=True):
            env = info["env"]
            if env in self.scores and info["level"] == self.level[env]:
                self.scores[env].append(reward)
        for env, scores in self.scores.items():
            if len(scores) < self.minimum:
                continue
            level = self.level[env]
            accuracy = sum(scores) / len(scores)
            window = self.window[env]
            buckets = defaultdict(list)
            for _, template, correct in window:
                buckets[template].append(correct/n)
            rates = {t:sum(x)/len(x) for t,x in buckets.items()}
            for t,x in buckets.items():
                if len(x)>=3:
                    if x.count(0)/len(x)>=0.8 or x.count(1)/len(x)>=0.9:
                        self.weak.add(t)
                    elif sum(self.template_counts[t])/len(self.template_counts[t]) >= 0.25:
                        self.weak.discard(t)
            # 每个模板最多按四组加权，防止单一模板支配升级。
            weights = {t:min(4,len(x)) for t,x in buckets.items()}
            balanced = sum(rates[t]*w for t,w in weights.items())/sum(weights.values())
            wrong_ratio = sum(x[2]==0 for x in window)/len(window)
            self.low[env] = self.low[env]+1 if accuracy < .3 and wrong_ratio > .6 else 0
            if level and self.low[env] >= 2:
                self.level[env] -= 1
                self.low[env] = 0
            elif balanced >= 0.8 and accuracy >= 0.7 and level + 1 < len(LEVEL_WEIGHTS):
                self.level[env] += 1
            events.append(dict(env=env, level=level, next_level=self.level[env], threshold=0.8,
                               accuracy=accuracy, balanced=balanced, template_rates=rates,
                               template_effective={t:sum(self.template_counts[t])/len(self.template_counts[t]) for t in buckets}, downweighted=sorted(self.weak.intersection(buckets)), correct=int(sum(scores)), total=len(scores),
                               databases=len({q[0] for q in window}), templates=len({q[1] for q in window}),
                               all_correct=sum(q[2] == n for q in window), all_wrong=sum(q[2] == 0 for q in window),
                               questions=len(window), effective_ratio=sum(0<x[2]<n for x in window)/len(window),
                               decision="downgrade" if self.level[env]<level else "upgrade" if self.level[env] > level else
                               "max" if level == len(LEVEL_WEIGHTS)-1 else "stay"))
            window.clear()
            scores.clear()
        return events
