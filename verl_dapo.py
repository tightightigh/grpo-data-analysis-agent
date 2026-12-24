"""DAPO 训练循环，沿用 verl v0.6.1 的 Agent、GRPO 优势和 FSDP Actor。"""

from collections import defaultdict
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np


def select_effective_groups(uids, rewards, rollouts):
    groups = defaultdict(list)
    for index, (uid, score) in enumerate(zip(uids, rewards, strict=True)):
        groups[uid].append((index, score))
    effective = []
    for rows in groups.values():
        if len(rows) != rollouts:
            raise RuntimeError("动态采样收到不完整的问题组")
        if len({score for _, score in rows}) > 1:
            effective.append([index for index, _ in rows])
    return effective


def combine_advantages(final, mask, lookup, rollouts):
    # 每组在采样后完整保留，按原顺序拼接。过程优势只中心化。
    raw = final.new_tensor(list(lookup)).reshape(-1, rollouts)
    centered = raw - raw.mean(dim=1, keepdim=True)
    process = 0.15 * centered.reshape(-1, 1) * mask
    lengths = mask.sum(-1).clamp_min(1)
    stats = {"sql/final_abs_adv": (final.abs().sum(-1)/lengths).mean().item(),
             "sql/process_abs_adv": (process.abs().sum(-1)/lengths).mean().item(),
             "sql/process_groups": (raw.amax(1) != raw.amin(1)).sum().item()}
    return final + process, stats


def token_weights(response_mask, mini_batch_rows):
    """抵消 micro-batch=1 的逐轨迹平均，让每个 PPO mini-batch 按有效 token 归一化。"""
    lengths = response_mask.sum(dim=-1).float()
    if len(lengths) % mini_batch_rows or (lengths == 0).any():
        raise RuntimeError("DAPO token 归一化需要完整的 mini-batch 和非空模型响应")
    lengths = lengths.reshape(-1, mini_batch_rows)
    return (mini_batch_rows * lengths / lengths.sum(dim=1, keepdim=True)).reshape(-1, 1)


def launch():
    import ray
    from verl import DataProto
    from verl.experimental import agent_loop
    from verl.trainer import main_ppo
    from verl.trainer.ppo.core_algos import agg_loss
    from verl.trainer.ppo.ray_trainer import compute_advantage
    from verl.utils.metric import reduce_metrics

    from dapo_log import Log, metrics, grouped
    from dapo_report import render
    from verl_loop import training_batch_stats
    from verl_vllm import SQLAgentLoopManager

    class DAPOTrainer(main_ppo.RayPPOTrainer):
        def sample(self, batch_dict, rollouts, validate=False):
            batch = DataProto.from_single_dict(batch_dict)
            batch.non_tensor_batch["uid"] = np.array([uuid4().hex for _ in range(len(batch))], dtype=object)
            prompts = self._get_gen_batch(batch)
            prompts.meta_info["global_steps"] = self.global_steps + 1
            prompts.meta_info["validate"] = validate
            output = self.async_rollout_manager.generate_sequences(prompts.repeat(rollouts, interleave=True))
            output.meta_info.pop("timing", None)
            return batch.repeat(rollouts, interleave=True).union(output)

        def update(self, batch, rollouts):
            rollout = self.config.actor_rollout_ref.rollout
            actor = self.config.actor_rollout_ref.actor
            algorithm = self.config.algorithm
            batch.meta_info["global_token_num"] = batch.batch["attention_mask"].sum(dim=-1).tolist()
            batch.meta_info["temperature"] = rollout.temperature
            batch.meta_info["multi_turn"] = rollout.multi_turn.enable
            start = perf_counter()
            old = self.actor_rollout_wg.compute_log_prob(batch)
            mask = batch.batch["response_mask"]
            entropy = agg_loss(old.batch.pop("entropys"), mask, actor.loss_agg_mode).item()
            batch = batch.union(old)
            old_done = perf_counter()
            if self.use_reference_policy:
                reference = self.actor_rollout_wg if self.ref_in_actor else self.ref_policy_wg
                batch = batch.union(reference.compute_ref_log_prob(batch))
            ref_done = perf_counter()
            batch.batch["token_level_rewards"] = batch.batch["rm_scores"]
            batch = compute_advantage(
                batch, adv_estimator=algorithm.adv_estimator, gamma=algorithm.gamma, lam=algorithm.lam,
                num_repeat=rollouts, norm_adv_by_std_in_grpo=algorithm.norm_adv_by_std_in_grpo,
                config=algorithm,
            )
            combined, adv_stats = combine_advantages(
                batch.batch["advantages"], mask, batch.non_tensor_batch["lookup_score"], rollouts)
            # 正比例缩放 advantage 不改变裁剪的比较结果，且不改变参考 KL 项。
            batch.batch["advantages"] = combined * token_weights(
                mask, actor.ppo_mini_batch_size * rollouts,
            )
            actor_start = perf_counter()
            output = self.actor_rollout_wg.update_actor(batch)
            return {**adv_stats, "old_s": old_done-start, "ref_s": ref_done-old_done, "actor_s": perf_counter()-actor_start,
                    "actor/entropy": entropy, **reduce_metrics(output.meta_info["metrics"])}

        def validate(self):
            started = perf_counter()
            rows = []
            for data in self.val_dataloader:
                batch = self.sample(data, 1, validate=True)
                scores = batch.non_tensor_batch["sql_correct"].tolist()
                for info, reward in zip(batch.non_tensor_batch["extra_info"], scores, strict=True):
                    rows.append(dict(id=int(info["index"]), env=info["env"], level=int(info["level"]),
                                     db=info["db_id"], reward=int(reward)))
            return self.log.validation(self.global_steps, rows, perf_counter()-started)

        def fit(self):
            config = self.config.trainer
            rollouts = self.config.actor_rollout_ref.rollout.n
            target = config.dapo_target_groups
            self.global_steps = 0
            self.log = Log(config.default_local_dir)
            curriculum = None
            if config.get("rlve", False):
                from sql_curriculum import Curriculum
                curriculum = Curriculum(self.train_dataloader.dataset, config.rlve_seed, rollouts)
            epoch_start, saved = 1, 0
            if config.resume_mode == "auto":
                epoch_start, saved = self.log.restore(curriculum)
                self._load_checkpoint()
                if saved != self.global_steps:
                    raise RuntimeError("模型与课程断点不匹配")
                print(f"DAPO 恢复 Epoch {epoch_start}，已完成 Step {saved}，"
                      f"累计 Batch {self.log.batch_id}", flush=True)
            elif config.test_freq > 0:
                self.validate()
            for epoch in range(epoch_start, config.total_epochs + 1):
                review = epoch == 2 and epoch < config.total_epochs
                remaining = (len(curriculum.pool["bird", 0]) // self.config.data.train_batch_size
                             - curriculum.cursor if curriculum else len(self.train_dataloader))
                pending = (curriculum.batches(self.train_dataloader, self.config.data.train_batch_size)
                           if curriculum else iter(self.train_dataloader))
                while self.global_steps < self.total_training_steps:
                    started = perf_counter()
                    kept, questions, batches = [], [], []
                    self.log.attempt += 1
                    pending_history = []
                    rejected = defaultdict(int)
                    sampled = effective = rollout_batches = 0
                    for batch_dict in take_batches(pending, config.dapo_max_sampling_batches):
                        remaining -= 1
                        sample_start = perf_counter()
                        batch = self.sample(batch_dict, rollouts)
                        elapsed = perf_counter()-sample_start
                        lookup = batch.non_tensor_batch["lookup_score"].tolist()
                        rewards = batch.non_tensor_batch["sql_correct"].tolist()
                        groups = select_effective_groups(batch.non_tensor_batch["uid"], zip(rewards, lookup), rollouts)
                        rollout_batches += 1
                        sampled += len(batch) // rollouts
                        effective += len(groups)
                        selected, reasons = [], {}
                        for group in groups:
                            i = group[0]
                            if len(selected)+len(kept) >= target:
                                break
                            if curriculum:
                                info = batch.non_tensor_batch["extra_info"][i]
                                process = None
                                if len({rewards[j] for j in group}) == 1:
                                    process = "correct" if rewards[i] else "wrong"
                                template = info["template"] if info["env"]!="bird" else None
                                reason = curriculum.reserve(pending_history, template, process)
                                if reason:
                                    rejected[reason] += 1
                                    reasons[i] = reason
                                    continue
                            selected.append(group)
                        questions.extend(self.log.record(batch, rewards, rollouts, curriculum,
                                                         {g[0] for g in selected}, epoch, self.global_steps, elapsed, reasons))
                        batches.append(self.log.batch_id)
                        for k in ("trajectory", "reward_extra_info"):
                            batch.non_tensor_batch.pop(k, None)
                        if selected:
                            # 立即复制出保留行，避免保留整个采样批次的轨迹张量。
                            selected_batch = batch.select_idxs([i for group in selected for i in group])
                            kept.extend(selected_batch.split(rollouts))
                        if len(kept) == target:
                            break
                    if not sampled:
                        remaining = 0
                        break
                    stats = {
                        "epoch": epoch, "step": self.global_steps + 1, "rollout_batches": rollout_batches,
                        "sampled_questions": sampled, "sampled_trajectories": sampled * rollouts,
                        "effective_groups": effective, "sampling_effective_ratio": effective / sampled,
                        "retained_groups": len(kept), "rollout_seconds": perf_counter() - started,
                    }
                    stats.update(rejected=dict(rejected), attempt=self.log.attempt, batches=batches, raw=metrics(questions),
                                 by_env=grouped(questions), overflow=effective-len(kept))
                    if len(kept) < target:
                        stats.update(skipped=True, step=self.global_steps, used=[], dropped=sampled)
                        self.log.emit("updates", **stats)
                        print(f"DAPO skipped batch={self.log.batch_id} effective={effective}/{sampled}", flush=True)
                        continue
                    batch = DataProto.concat(kept)
                    _, sql_metrics = training_batch_stats(batch)
                    start_update = perf_counter()
                    actor_metrics = self.update(batch, rollouts)
                    if curriculum:
                        curriculum.history = (curriculum.history + pending_history)[-99:]
                    used = [q for q in questions if q["selected"]]
                    seconds = perf_counter()-started
                    stats.update(skipped=False, step_seconds=seconds, update_seconds=perf_counter()-start_update,
                                 used=[q["uid"] for q in used], dropped=sampled-len(used),
                                 retained=metrics(used), retained_by_env=grouped(used),
                                 tokens_per_second=sum(r["tokens"] for q in questions for r in q["runs"])/seconds,
                                 groups_per_hour=len(used)*3600/seconds)
                    self.log.emit("updates", **stats, **sql_metrics,
                                  **{k:float(v) for k,v in actor_metrics.items()})
                    self.global_steps += 1
                    print(f"DAPO update step={self.global_steps} batch={self.log.batch_id} "
                          f"effective={effective}/{sampled} seconds={seconds:.1f}", flush=True)
                    if (not review or remaining) and self.global_steps % (
                            config.test_freq if config.test_freq > 0 else 10) == 0:
                        ex = self.validate() if config.test_freq > 0 else None
                        self.log.checkpoint(self, curriculum, epoch, ex)
                        saved = self.global_steps
                stopped = self.global_steps >= self.total_training_steps
                pause = review and not remaining and not stopped
                if pause:
                    # 最后一批可能被 DAPO 跳过，模型步数没变，课程和日志仍要推进到第 3 轮。
                    ex = self.validate() if config.test_freq > 0 and saved != self.global_steps else None
                    self.log.checkpoint(self, curriculum, epoch + 1, ex,
                                        reuse_model=bool(curriculum and saved and saved == self.global_steps))
                elif (stopped or epoch == config.total_epochs) and saved != self.global_steps:
                    ex = self.validate() if config.test_freq > 0 else None
                    self.log.checkpoint(self, curriculum, epoch + int(not remaining), ex)
                    saved = self.global_steps
                if not remaining:
                    path = render(self.log.root, epoch)
                    print(f"DAPO Epoch {epoch}/{config.total_epochs} 完成，累计 Batch {self.log.batch_id}，"
                          f"报告已生成 {path}", flush=True)
                if pause:
                    print(f"DAPO 已暂停，已保存 Step {self.global_steps}。请查看 {path.name}，"
                          "在原命令后加 --resume 从 Epoch 3 继续。", flush=True)
                    return
                if stopped:
                    break
            if not self.global_steps:
                raise RuntimeError("采样结束，没有凑齐一个完整的有效组更新批次")
            print(f"DAPO finished updates={self.global_steps}", flush=True)

    class DAPOTaskRunner(main_ppo.TaskRunner):
        def run(self, config):
            original_manager = agent_loop.AgentLoopManager
            original_trainer = main_ppo.RayPPOTrainer
            agent_loop.AgentLoopManager = SQLAgentLoopManager
            main_ppo.RayPPOTrainer = DAPOTrainer
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = original_trainer
                agent_loop.AgentLoopManager = original_manager

    run_ppo = main_ppo.run_ppo
    main_ppo.run_ppo = partial(run_ppo, task_runner_class=ray.remote(num_cpus=1)(DAPOTaskRunner))
    try:
        main_ppo.main()
    finally:
        main_ppo.run_ppo = run_ppo


def take_batches(iterator, count):
    for _ in range(count):
        batch = next(iterator, None)
        if batch is None:
            break
        yield batch
