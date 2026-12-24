"""为 verl 0.6.1 的异步 vLLM server 增加单轮生成预算。"""

import ray
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.sampling_params import RequestOutputKind

from verl.experimental.agent_loop import AgentLoopManager
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm_rollout import vllm_async_server as backend


@ray.remote(num_cpus=1)
class SQLVLLMServer(backend.vLLMHttpServerBase):
    async def generate(self, prompt_ids, sampling_params, request_id, image_data=None):
        settings = dict(sampling_params)
        remaining = self.config.max_model_len - len(prompt_ids)
        limit = min(settings.pop("max_tokens", remaining), remaining)
        if limit < 1:
            raise ValueError("vLLM 上下文已无生成空间")
        settings["logprobs"] = 0 if settings.pop("logprobs", False) else None
        settings.setdefault("repetition_penalty", self.config.get("repetition_penalty", 1.0))
        params = SamplingParams(max_tokens=limit, output_kind=RequestOutputKind.FINAL_ONLY, **settings)
        if image_data is not None:
            raise ValueError("SQL Agent 只支持文本")
        prompt = TokensPrompt(prompt_token_ids=prompt_ids)
        lora = None
        if self.model_config.lora_rank > 0 and backend.VLLM_LORA_INT_ID in await self.engine.list_loras():
            lora = LoRARequest(backend.VLLM_LORA_NAME, backend.VLLM_LORA_INT_ID, backend.VLLM_LORA_PATH)
        final = None
        async for output in self.engine.generate(prompt, params, request_id, lora_request=lora):
            final = output
        if final is None or final.outputs[0].finish_reason not in {"stop", "length"}:
            raise RuntimeError(f"vLLM 请求异常结束：{request_id}")
        candidate = final.outputs[0]
        token_ids = list(candidate.token_ids)
        log_probs = None
        if params.logprobs is not None:
            log_probs = [probs[token].logprob for token, probs in zip(token_ids, candidate.logprobs, strict=True)]
        return TokenOutput(token_ids=token_ids, log_probs=log_probs)


class SQLVLLMReplica(backend.vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = SQLVLLMServer


class SQLAgentLoopManager(AgentLoopManager):
    rollout_replica_class = SQLVLLMReplica
