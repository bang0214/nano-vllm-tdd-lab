from dataclasses import dataclass
from typing import Any


@dataclass
class Config:
    """
    Nano-vLLM 全局配置类 (参考 https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/config.py)
    定义了推理引擎的批处理上限、KV Cache 物理块大小与数量、张量并行度以及硬件执行模式。
    """
    model: str = "dummy-qwen3-0.6B"
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: Any = None
    eos: int = 151645
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = 64

    def __post_init__(self):
        assert self.kvcache_block_size > 0, "kvcache_block_size 必须为正整数"
        assert 1 <= self.tensor_parallel_size <= 8, "tensor_parallel_size 必须在 [1, 8] 之间"
        assert self.max_num_batched_tokens >= self.max_model_len or self.max_num_batched_tokens > 0
