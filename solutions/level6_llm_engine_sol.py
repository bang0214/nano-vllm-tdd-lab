"""Level 6 参考答案: nanovllm/engine/llm_engine.py"""
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence


def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
    if isinstance(prompt, str):
        prompt = self.tokenizer.encode(prompt)
    seq = Sequence(prompt, sampling_params)
    self.scheduler.add(seq)


def step(self) -> tuple[list[tuple[int, list[int]]], int]:
    seqs, is_prefill = self.scheduler.schedule()
    token_ids = self.step_executor(seqs, is_prefill)
    self.scheduler.postprocess(seqs, token_ids)
    outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
    num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
    return outputs, num_tokens


def generate(
    self,
    prompts: list[str] | list[list[int]],
    sampling_params: SamplingParams | list[SamplingParams],
) -> list[dict]:
    if not isinstance(sampling_params, list):
        sampling_params = [sampling_params] * len(prompts)
    for prompt, sp in zip(prompts, sampling_params):
        self.add_request(prompt, sp)
    outputs = {}
    while not self.is_finished():
        step_outputs, _ = self.step()
        for seq_id, token_ids in step_outputs:
            outputs[seq_id] = token_ids
    return [
        {"text": self.tokenizer.decode(outputs[seq_id]), "token_ids": outputs[seq_id]}
        for seq_id in sorted(outputs.keys())
    ]
