"""verl 0.6.1 的多轮 SQL 轨迹与最终执行奖励。"""

import asyncio
import json
from dapo_data import unpack_gold
import json
from functools import partial
from time import perf_counter
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput

from agent.sql_agent import agent_session, behavior
from agent.tools import SQLTools
from lookup_reward import lookup_bonus
from reward import database_path, score_generation


def advance(session, output):
    # StopIteration 不能跨 asyncio Future 传递。
    try:
        return session.send(output), None
    except StopIteration as finished:
        return None, finished.value


class SQLAgentLoop(AgentLoopBase):
    def __init__(self, *args, max_explorations, max_turn_tokens, max_feedback_tokens, **kwargs):
        super().__init__(*args, **kwargs)
        self.session_options = dict(
            max_explorations=max_explorations, max_turn_tokens=max_turn_tokens,
            max_feedback_tokens=max_feedback_tokens, max_prompt_tokens=self.config.data.max_prompt_length,
            max_response_tokens=self.config.data.max_response_length,
        )

    async def run(self, sampling_params, **kwargs):
        [message] = kwargs["raw_prompt"]
        if message["role"] != "user" or not message["content"].strip():
            raise ValueError("SQL Agent 需要一条用户问题")
        info = kwargs["extra_info"]
        db_path = database_path(info["db_id"])
        session = agent_session(message["content"], SQLTools(db_path), self.tokenizer, **self.session_options)
        request_id = uuid4().hex
        metrics = AgentLoopMetrics()
        try:
            request = next(session)
            while request:
                prompt_ids, limit, _ = request
                started = perf_counter()
                output = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=prompt_ids,
                    sampling_params={**sampling_params, "max_tokens": limit},
                )
                metrics.generate_sequences += perf_counter() - started
                started = perf_counter()
                # 等待线程结束再关闭轨迹，取消时也不会并发操作同一个 generator。
                step = asyncio.create_task(asyncio.to_thread(advance, session, output.token_ids))
                try:
                    request, result = await asyncio.shield(step)
                except asyncio.CancelledError:
                    await step
                    raise
                metrics.tool_calls += perf_counter() - started
        finally:
            session.close()
        if not any(result["response_mask"]):
            raise RuntimeError(f"样本 {info['index']} 没有生成可训练的 token")
        final_sql = result["final_sql"]
        started = perf_counter()
        score = await asyncio.to_thread(
            score_generation, db_path,
            {"content": final_sql or "", "thinking_complete": True, "finish_reason": None},
            kwargs["reward_model"]["ground_truth"], gold_result=unpack_gold(info.get("gold")),
        )
        if score["reward"] is None:
            raise RuntimeError(f"样本 {info['index']} 无法判分：{score['status']} / {score['gold_status']}")
        turns = result["turns"]
        bonus = lookup_bonus(info, turns, final_sql, score)
        detail = {}
        if "gold" in info:
            trace = dict(**behavior(turns, score), lookup_reward=bonus, execution_reward=score["reward"], question=message["content"], final_sql=final_sql, status=score["sql_status"], stop=result["stop_reason"],
                         limit=result["submission_limit"], generation_s=metrics.generate_sequences,
                         tools_s=metrics.tool_calls, reward_s=perf_counter() - started,
                         truncated=sum(t["finish_reason"] == "length_limit" for t in turns),
                         turns=[dict(action=t["action"], tokens=t["generated_tokens"],
                                     feedback=str(t["feedback"])[:300]) for t in turns])
            detail["trajectory"] = json.dumps(trace, ensure_ascii=False)
        return AgentLoopOutput(
            prompt_ids=result["prompt_ids"], response_ids=result["response_ids"],
            response_mask=result["response_mask"], reward_score=float(score["reward"]),
            num_turns=1 + len(turns) + sum(turn["feedback_added"] for turn in turns),
            metrics=metrics,
            extra_fields={"reward_extra_info": {
                **detail, "lookup_score": bonus,
                "sql_correct": score["reward"], "sql_submitted": int(final_sql is not None),
                "sql_executed": int(score["sql_status"] == "ok"),
                "sql_tool_calls": sum(turn["action"] is not None for turn in turns),
            }},
        )


def training_batch_stats(batch):
    fields = batch.non_tensor_batch
    tensors = batch.batch
    scores = tensors["rm_scores"].sum(dim=-1).tolist()
    groups = {}
    for uid, info, score in zip(fields["uid"], fields["extra_info"], scores, strict=True):
        group = groups.setdefault(uid, {"sample_id": int(info["index"]), "rewards": []})
        group["rewards"].append(int(score))
    pairs = {}
    for uid,score,lookup in zip(fields["uid"], scores, fields["lookup_score"], strict=True):
        pairs.setdefault(uid,set()).add((score,lookup))
    effective = sum(len(values)>1 for values in pairs.values())
    submitted = int(fields["sql_submitted"].sum())
    executed = int(fields["sql_executed"].sum())
    generated = int(tensors["response_mask"].sum().item())
    prompt_length = tensors["prompts"].shape[-1]
    response_tokens = int(tensors["attention_mask"][:, prompt_length:].sum().item())
    total = len(scores)
    metrics = {
        "sql/effective_group_ratio": effective / len(groups),
        "sql/submission_rate": submitted / total,
        "sql/execution_success_rate": executed / submitted if submitted else 0.0,
        "sql/average_tool_calls": float(fields["sql_tool_calls"].mean()),
        "sql/generated_tokens": generated,
        "sql/tool_feedback_tokens": response_tokens - generated,
        "sql/average_generated_tokens": generated / total,
        "sql/average_tool_feedback_tokens": (response_tokens - generated) / total,
    }
    return list(groups.values()), metrics


def launch_verl():
    import ray
    from verl.experimental import agent_loop
    from verl.trainer import main_ppo
    from verl_vllm import SQLAgentLoopManager

    class SQLTaskRunner(main_ppo.TaskRunner):
        def run(self, config):
            original = agent_loop.AgentLoopManager
            original_trainer = main_ppo.RayPPOTrainer

            class SQLTrainer(original_trainer):
                def _balance_batch(self, batch, metrics, *args, **kwargs):
                    groups, sql_metrics = training_batch_stats(batch)
                    metrics.update(sql_metrics)
                    print("SQL rollout rewards " + json.dumps({
                        "step": self.global_steps, "questions": groups,
                    }), flush=True)
                    return super()._balance_batch(batch, metrics, *args, **kwargs)

            agent_loop.AgentLoopManager = SQLAgentLoopManager
            main_ppo.RayPPOTrainer = SQLTrainer
            try:
                return super().run(config)
            finally:
                main_ppo.RayPPOTrainer = original_trainer
                agent_loop.AgentLoopManager = original

    run_ppo = main_ppo.run_ppo
    main_ppo.run_ppo = partial(run_ppo, task_runner_class=ray.remote(num_cpus=1)(SQLTaskRunner))
    try:
        main_ppo.main()
    finally:
        main_ppo.run_ppo = run_ppo
