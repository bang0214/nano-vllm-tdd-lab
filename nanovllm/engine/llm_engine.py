"""
Level 6: LLMEngine 端到端推理编排器 (add_request / step / generate)
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/llm_engine.py
职责:
  - 编排层不知道模型内部有几层 Attention，只负责将用户 Prompt 封装为 `Sequence`，
    驱动 `Scheduler.schedule() -> Execution -> Scheduler.postprocess()` 的事件循环，
    直到所有序列完成生成并解码输出。
"""
from typing import Callable
from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler


class DummyTokenizer:
    """轻量分词器（支持无外部模型权重时进行端到端闭环单元测试）"""
    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text] if text else [0]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(tid) if 32 <= tid < 127 else f"<{tid}>" for tid in token_ids)


class LLMEngine:
    def __init__(
        self,
        config: Config,
        step_executor: Callable[[list[Sequence], bool], list[int]] | None = None,
        tokenizer=None,
    ):
        self.config = config
        self.scheduler = Scheduler(config)
        self.tokenizer = tokenizer or DummyTokenizer()
        self.step_executor = step_executor or (lambda seqs, is_prefill: [seq.last_token + 1 for seq in seqs])

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
        # =====================================================================
        # TODO [Level 6 - Task 6.1]: 编码用户请求并加入调度器的 waiting 队列
        # 提示:
        # 1. 若 isinstance(prompt, str)，调用 prompt = self.tokenizer.encode(prompt)
        # 2. 构造 seq = Sequence(prompt, sampling_params)
        # 3. 调用 self.scheduler.add(seq)
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 LLMEngine.add_request")

    def is_finished(self) -> bool:
        return self.scheduler.is_finished()

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        # =====================================================================
        # TODO [Level 6 - Task 6.2]: 执行单步推理循环 (Schedule -> Execute -> Postprocess)
        # 提示:
        # 1. 调用 seqs, is_prefill = self.scheduler.schedule()
        # 2. 调用 token_ids = self.step_executor(seqs, is_prefill)
        # 3. 调用 self.scheduler.postprocess(seqs, token_ids)
        # 4. 收集本步刚刚完成的序列输出:
        #    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 5. 计算本步吞吐统计 token 数:
        #    若 is_prefill 为 True，num_tokens = sum(len(seq) for seq in seqs)
        #    否则为 -len(seqs) (负数用于区分 decode 步)
        # 6. 返回 outputs, num_tokens
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 LLMEngine.step")

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
    ) -> list[dict]:
        # =====================================================================
        # TODO [Level 6 - Task 6.3]: 批量生成主循环，按请求原始顺序返回结果字典列表
        # 提示:
        # 1. 若 not isinstance(sampling_params, list)，将其扩展为 [sampling_params] * len(prompts)
        # 2. 遍历 zip(prompts, sampling_params) 调用 self.add_request(prompt, sp)
        # 3. 初始化字典 outputs = {}
        # 4. 当 not self.is_finished() 时循环调用 step_outputs, _ = self.step():
        #    将 step_outputs 中的 (seq_id, token_ids) 存入 outputs[seq_id] = token_ids
        # 5. 按 sorted(outputs.keys()) 顺序构造返回列表:
        #    [{"text": self.tokenizer.decode(outputs[seq_id]), "token_ids": outputs[seq_id]} for seq_id in sorted(outputs.keys())]
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 LLMEngine.generate")
