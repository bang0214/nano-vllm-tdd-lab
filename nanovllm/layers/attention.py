"""
Level 5A: Paged KV Cache 写入与 PagedAttention 算子实现
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/attention.py
说明:
  - 原版 nano-vllm 使用 Triton 编写 `store_kvcache_kernel`，并调用 `flash_attn_varlen_func` / `flash_attn_with_kvcache`。
  - 为了让你在任何环境（CPU / 单卡 GPU / Ascend NPU 容器）下都能跑通单元测试并彻悟底层访存布局，
    本模块采用与 Triton / FlashAttention 内存布局 100% 等价的张量参考实现。
  - 物理 KV Cache 形状（每层）: `[num_blocks, block_size, num_kv_heads, head_dim]`
    展平前两维后即为 `[num_blocks * block_size, num_kv_heads, head_dim]`，通过 `slot_mapping` 直接按槽位索引写入！
"""
from nanovllm.utils.tensor_compat import torch, nn, F
from nanovllm.utils.context import get_context


def store_kvcache(
    key,
    value,
    k_cache,
    v_cache,
    slot_mapping,
) -> None:
    """
    将当前步计算出的 key, value 按照 slot_mapping 写入物理分页缓存 k_cache, v_cache。
    参数形状:
      - key, value: [N, num_kv_heads, head_dim]
      - k_cache, v_cache: [num_blocks, block_size, num_kv_heads, head_dim]
      - slot_mapping: [N] (int32，值为 0 ~ num_blocks * block_size - 1；若为 -1 则跳过)
    """
    # =========================================================================
    # TODO [Level 5 - Task 5.1]: 将 key 和 value 写入 k_cache 和 v_cache 对应的物理槽位
    # 提示:
    # 1. 若 slot_mapping is None，直接 return
    # 2. 将 k_cache 和 v_cache 的前两维 (num_blocks, block_size) 展平为视图:
    #    flat_k = k_cache.view(-1, k_cache.size(-2), k_cache.size(-1))
    #    flat_v = v_cache.view(-1, v_cache.size(-2), v_cache.size(-1))
    # 3. 过滤有效槽位 valid_mask = slot_mapping >= 0，将对应的 key[valid_mask] 和 value[valid_mask]
    #    写入 flat_k[slots] 和 flat_v[slots] (注意将 slots 转为 long 类型用于张量索引)
    # =========================================================================
    raise NotImplementedError("TODO: 请实现 store_kvcache")


class Attention(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, scale: float, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.k_cache = torch.tensor([])
        self.v_cache = torch.tensor([])

    def _repeat_kv(self, x):
        """GQA 扩展: 将 [seq_len, num_kv_heads, head_dim] 扩展为 [seq_len, num_heads, head_dim]"""
        if self.num_queries_per_kv == 1:
            return x
        return x.repeat_interleave(self.num_queries_per_kv, dim=1)

    def _gather_paged_kv(self, block_table, context_len: int):
        """
        根据单个序列的 block_table 和有效上下文长度 context_len，从分页物理缓存中收集连续的历史 K, V。
        返回形状: (k_seq, v_seq)，均为 [context_len, num_kv_heads, head_dim]
        """
        # =====================================================================
        # TODO [Level 5 - Task 5.2]: 从分页 k_cache / v_cache 中按页表逆向收集单个序列的完整 KV
        # 提示:
        # 1. block_size = self.k_cache.size(1)
        # 2. 遍历 token 位置 pos in range(context_len):
        #      block_idx = pos // block_size
        #      block_offset = pos % block_size
        #      physical_block_id = int(block_table[block_idx].item())
        #      从 self.k_cache[physical_block_id, block_offset] 取出对应的 KV 向量
        # 3. 使用 torch.stack(..., dim=0) 拼接为 [context_len, num_kv_heads, head_dim] 的张量返回
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Attention._gather_paged_kv")

    def forward(self, q, k, v):
        """
        前向传播:
          q: [N, num_heads, head_dim]
          k, v: [N, num_kv_heads, head_dim]
          返回 output: [N, num_heads, head_dim]
        """
        context = get_context()
        if self.k_cache.numel() > 0 and self.v_cache.numel() > 0 and context.slot_mapping is not None:
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)

        outputs = []
        if context.is_prefill:
            num_seqs = len(context.cu_seqlens_q) - 1
            for i in range(num_seqs):
                q_start = int(context.cu_seqlens_q[i].item())
                q_end = int(context.cu_seqlens_q[i + 1].item())
                q_seq = q[q_start:q_end]  # [Lq, Hq, D]

                if context.block_tables is not None and self.k_cache.numel() > 0:
                    k_len = int(context.cu_seqlens_k[i + 1].item() - context.cu_seqlens_k[i].item())
                    k_seq, v_seq = self._gather_paged_kv(context.block_tables[i], k_len)
                else:
                    k_seq = k[q_start:q_end]
                    v_seq = v[q_start:q_end]

                k_seq = self._repeat_kv(k_seq)  # [Lk, Hq, D]
                v_seq = self._repeat_kv(v_seq)  # [Lk, Hq, D]

                Lq, Lk = q_seq.size(0), k_seq.size(0)
                scores = torch.matmul(q_seq.transpose(0, 1), k_seq.transpose(0, 1).transpose(1, 2)) * self.scale
                cached_offset = Lk - Lq
                row_idx = torch.arange(Lq, device=q.device).unsqueeze(1) + cached_offset
                col_idx = torch.arange(Lk, device=q.device).unsqueeze(0)
                causal_mask = col_idx > row_idx
                scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
                probs = F.softmax(scores, dim=-1)
                out_seq = torch.matmul(probs, v_seq.transpose(0, 1)).transpose(0, 1)  # [Lq, Hq, D]
                outputs.append(out_seq)
            return torch.cat(outputs, dim=0)
        else:
            batch_size = q.size(0)
            for i in range(batch_size):
                q_i = q[i : i + 1]  # [1, Hq, D]
                ctx_len = int(context.context_lens[i].item())
                k_seq, v_seq = self._gather_paged_kv(context.block_tables[i], ctx_len)
                k_seq = self._repeat_kv(k_seq)
                v_seq = self._repeat_kv(v_seq)
                scores = torch.matmul(q_i.transpose(0, 1), k_seq.transpose(0, 1).transpose(1, 2)) * self.scale
                probs = F.softmax(scores, dim=-1)
                out_i = torch.matmul(probs, v_seq.transpose(0, 1)).transpose(0, 1)  # [1, Hq, D]
                outputs.append(out_i)
            return torch.cat(outputs, dim=0)
