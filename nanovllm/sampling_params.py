from dataclasses import dataclass


@dataclass
class SamplingParams:
    """
    采样参数配置类 (参考 https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/sampling_params.py)
    """
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
