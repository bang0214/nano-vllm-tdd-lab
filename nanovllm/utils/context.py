"""
全局执行上下文 Context (参考 https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/utils/context.py)
作用: 避免在 Qwen3Model -> DecoderLayer -> Attention 的每一层 forward 函数签名中透传
`slot_mapping`、`cu_seqlens_q`、`block_tables` 等底层调度张量（这与你在 vLLM Ascend 中研究的
ModelRunner Context / AttentionMetadata 旁路传递机制完全同源）。
"""
from dataclasses import dataclass
from typing import Any


@dataclass
class Context:
    is_prefill: bool = False
    cu_seqlens_q: Any = None
    cu_seqlens_k: Any = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: Any = None
    context_lens: Any = None
    block_tables: Any = None


_CONTEXT = Context()


def get_context() -> Context:
    return _CONTEXT


def set_context(
    is_prefill: bool,
    cu_seqlens_q: Any = None,
    cu_seqlens_k: Any = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    slot_mapping: Any = None,
    context_lens: Any = None,
    block_tables: Any = None,
) -> None:
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
    )


def reset_context() -> None:
    global _CONTEXT
    _CONTEXT = Context()
