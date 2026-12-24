"""单卡 DAPO 的采样记录、更新记录与断点。"""
from collections import defaultdict, Counter
import json
from pathlib import Path
import shutil
from time import perf_counter


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def metrics(groups):
    if not groups:
        return {}
    rows = [r for q in groups for r in q["runs"]]
    def avg(k):
        return sum(r[k] for r in rows) / len(rows)
    def ratio(a,b):
        return a/b if b else None
    found = sum(q["verified"] for q in groups)
    return dict(run_sql_rate=avg("run_sql_used"), first_execution_rate=ratio(avg("first_ok"),avg("attempted")),
                repairs=sum(q["repair"] for q in groups),
                repair_execution_rate=ratio(avg("repair_ok"),avg("repair")),
                repair_accuracy=ratio(avg("repair_correct"),avg("repair")),
                lookup_rate=ratio(found,sum(len(q["runs"]) for q in groups if q["lookup_task"])),
                lookup_use_rate=ratio(sum(q["lookup_used"] for q in groups),found),
                process_groups=sum(q["process_effective"] for q in groups),
                questions=len(groups), effective_ratio=sum(q["kind"] == "mixed" or q["process_effective"] for q in groups)/len(groups),
                accuracy=avg("reward"), submitted=avg("submitted"), executed=avg("executed")/avg("submitted")
                if avg("submitted") else 0, calls=avg("calls"), tokens=avg("tokens"), feedback=avg("feedback"),
                truncated=sum(bool(r["truncated"]) for r in rows)/len(rows),
                **{k: avg(k) for k in ("generation_s", "tools_s", "reward_s")})


def grouped(groups):
    buckets = defaultdict(list)
    for q in groups:
        buckets[q["env"]].append(q)
        if q["env"] != "bird":
            buckets[f"{q['env']}/L{q['level']}"].append(q)
    return {k: metrics(v) for k, v in buckets.items()}


class Log:
    files = ("batches", "updates", "trajectories", "validation", "curriculum", "checkpoints")

    def __init__(self, directory):
        self.root = Path(directory).parent
        self.state_file = self.root / "curriculum_state.json"
        self.batch_id = self.attempt = 0
        self.baseline = {}
        self.best = {}
        self.stalls = Counter()
        self.previous = set()

    def emit(self, name, **data):
        with (self.root / (name + ".jsonl")).open("a", encoding="utf8") as f:
            print(json.dumps(data, ensure_ascii=False, allow_nan=False), file=f)

    def record(self, batch, rewards, n, curriculum, selected, epoch, step, elapsed, exclusions=None):
        self.batch_id += 1
        meta = dict(batch_id=self.batch_id, epoch=epoch, step_before=step, attempt=self.attempt)
        fields = batch.non_tensor_batch
        infos = fields["extra_info"]
        before = curriculum.snapshot() if curriculum else {}
        events = curriculum.observe(infos, rewards, fields["lookup_score"].tolist()) if curriculum else []
        for event in events:
            env = event["env"]
            self.stalls[env] = self.stalls[env]+1 if event["decision"] == "stay" else 0
            self.emit("curriculum", **meta, **event, consecutive_failures=self.stalls[env])
            print(f"RLVE batch={self.batch_id} {env} L{event['level']} → L{event['next_level']} "
                  f"{event['correct']}/{event['total']} ({event['accuracy']:.1%})", flush=True)
        after = curriculum.snapshot() if curriculum else {}
        tok = batch.batch["response_mask"].sum(-1).tolist()
        lengths = batch.batch["attention_mask"].sum(-1).tolist()
        prompts = batch.batch["prompts"].shape[1]
        prompt_lens = batch.batch["attention_mask"][:, :prompts].sum(-1).tolist()
        groups, candidates = [], {}
        for i in range(0, len(infos), n):
            info = infos[i]
            env, level = info["env"], int(info["level"])
            frontier = before.get(env, {}).get("level")
            scores = list(map(int, rewards[i:i+n]))
            kind = "mixed" if len(set(scores)) > 1 else "correct" if scores[0] else "wrong"
            q = dict(uid=str(fields["uid"][i]), sample_id=int(info["index"]), db=info["db_id"], env=env,
                     level=level, template=info["template"], quality=info.get("quality", "original"),
                     lookup_task=bool(info.get("lookup_targets") not in (None,"","[]")),
                     rejected=(exclusions or {}).get(i), frontier=frontier, counted=frontier == level,
                     rewards=scores, kind=kind, selected=i in selected, runs=[])
            groups.append(q)
            for j in range(i, i+n):
                trace = json.loads(fields["trajectory"][j])
                q["question"] = trace.pop("question")
                turns, sql = trace.pop("turns"), trace.pop("final_sql")
                row = dict(**trace, tokens=int(tok[j]), feedback=int(lengths[j]-prompt_lens[j]-tok[j]),
                           reward=int(rewards[j]), calls=int(fields["sql_tool_calls"][j]),
                           submitted=int(fields["sql_submitted"][j]), executed=int(fields["sql_executed"][j]))
                q["runs"].append(row)
                reasons = []
                if row.get("lookup_reward"):
                    reasons.append("verified_lookup")
                if kind == "wrong":
                    reasons.append("all_wrong")
                if kind == "mixed":
                    reasons.append("pair_" + str(row["reward"]))
                if not row["reward"] and row["executed"]:
                    reasons.append("mismatch")
                if row["limit"] or row["truncated"]:
                    reasons.append("limit")
                if row["tokens"] > 6144:
                    reasons.append("long")
                for reason in reasons:
                    candidates.setdefault(reason, (i, j, turns, sql))
        for q in groups:
            q["verified"] = sum(r.get("lookup_reward",0)>0 for r in q["runs"])
            q["lookup_used"] = sum(r["lookup_reward"] == 1 for r in q["runs"])
            q["process_effective"] = len({r["lookup_reward"] for r in q["runs"]}) > 1
            q["process_only"] = q["kind"]!="mixed" and q["process_effective"]
            for k in ("run_sql_used","attempted","first_ok","repair","repair_ok","repair_correct"):
                q[k] = sum(r[k] for r in q["runs"])
        seen = set()
        for reason, (i, j, turns, sql) in candidates.items():
            if j in seen:
                continue
            seen.add(j)
            q = groups[i//n]
            self.emit("trajectories", **meta, **{k:v for k,v in q.items() if k!="runs"},
                      rollout=j-i, reason=reason, turns=turns, sql=sql, result=q["runs"][j-i],
                      gold=fields["reward_model"][i]["ground_truth"])
        self.emit("batches", **meta, before=before, after=after, seconds=elapsed,
                  metrics=metrics(groups), by_env=grouped(groups), groups=groups)
        return groups

    def validation(self, step, rows, seconds):
        scores = {str(r["id"]): r["reward"] for r in rows if r["env"]=="bird"}
        if not self.baseline:
            self.baseline = scores
        buckets = defaultdict(list)
        for r in rows:
            k = r["db"] if r["env"] == "bird" else f"{r['env']}/L{r['level']}"
            buckets[k].append(r["reward"])
        ex = sum(scores.values())/len(scores)
        self.emit("validation", batch_id=self.batch_id, step=step, seconds=seconds, ex=ex,
                  breakdown={k:sum(v)/len(v) for k,v in buckets.items()}, rows=rows,
                  improved=[k for k,v in scores.items() if v > self.baseline[k]],
                  regressed=[k for k,v in scores.items() if v < self.baseline[k]])
        print(f"DAPO validation step={step} EX={ex:.6f}", flush=True)
        return ex

    def checkpoint(self, trainer, curriculum, epoch, ex, *, reuse_model=False):
        start = perf_counter()
        step = trainer.global_steps
        directory = self.root / "checkpoints" / f"global_step_{step}"
        if not reuse_model:
            trainer._save_checkpoint()
        if not (directory / "data.pt").is_file() or not (directory / "actor").is_dir():
            raise RuntimeError(f"检查点不完整，未更新课程进度：{directory}")
        if ex is not None and ex > self.best.get("execution_accuracy", -1):
            self.best = dict(step=step, execution_accuracy=ex, checkpoint=str(directory),
                             levels=curriculum.snapshot() if curriculum else {})
        self.emit("checkpoints", step=step, batch_id=self.batch_id, seconds=perf_counter()-start,
                  best_step=self.best.get("step"), resume_epoch=epoch)
        files = [self.root / (k+".jsonl") for k in self.files]
        state = dict(epoch=epoch, step=step, batch_id=self.batch_id, attempt=self.attempt,
                     curriculum=curriculum.state() if curriculum else None, stalls=self.stalls,
                     baseline=self.baseline, best=self.best,
                     offsets={p.name:p.stat().st_size if p.exists() else 0 for p in files})
        atomic(self.state_file, state)
        if self.best:
            atomic(self.root/"best_checkpoint.json", self.best)
        # 仅清理由本次运行创建且已被完整新断点取代的目录。
        current = {directory}
        if self.best:
            current.add(Path(self.best["checkpoint"]))
        for old in self.previous-current:
            if old.parent == directory.parent and old.name.startswith("global_step_") and old.is_dir() and not old.is_symlink():
                shutil.rmtree(old)
        self.previous = current

    def restore(self, curriculum):
        state = json.loads(self.state_file.read_text(encoding="utf8"))
        step = int(state["step"])
        directory = self.root/"checkpoints"/f"global_step_{step}"
        if not (directory/"data.pt").exists() or not (directory/"actor").is_dir():
            raise ValueError("模型检查点不完整")
        (directory.parent/"latest_checkpointed_iteration.txt").write_text(str(step), encoding="utf8")
        self.previous.add(directory)
        if state["best"]:
            best = self.root / "checkpoints" / f"global_step_{int(state['best']['step'])}"
            self.previous.add(best)
        self.batch_id, self.attempt = state["batch_id"], state["attempt"]
        self.baseline, self.best = state["baseline"], state["best"]
        self.stalls.update(state["stalls"])
        if curriculum:
            curriculum.restore(state["curriculum"])
        # 回滚未完成检查点之后的日志，避免重放时重复计数。
        for k in self.files:
            p = self.root/(k+".jsonl")
            offset = state["offsets"][p.name]
            if offset and (not p.exists() or p.stat().st_size < offset):
                raise ValueError(f"缺少断点日志 {p}")
            if p.exists() and p.stat().st_size > offset:
                with p.open("r+b") as f:
                    f.truncate(offset)
        return state["epoch"], step
