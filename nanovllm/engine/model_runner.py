"""
Level 4: ModelRunner 输入张量准备与逻辑->物理地址映射 (slot_mapping / block_tables)
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/model_runner.py
底层类比 (MMU 虚拟内存地址转换 & DMA Scatter-Gather 视角):
  - `BlockManager` 在 CPU 上分配了逻辑块到物理块 ID 的映射 (`seq.block_table`)。
  - `ModelRunner` 则是连接控制面与 NPU/GPU 数据面的 MMU 硬件地址翻译器：
    * `slot_mapping`: 将每个待写入 KV Cache 的 token 翻译成一维物理槽位绝对地址：
      `physical_slot = block_table[logical_block_idx] * block_size + block_offset`
    * `cu_seqlens_q` / `cu_seqlens_k`: 变长序列前缀和偏移数组（类似 CSR 稀疏矩阵的 row_ptr），
      支持将不同长度的序列展平为一维无 Padding 张量送入 FlashAttention Varlen 算子。
"""
from nanovllm.utils.tensor_compat import torch
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.utils.context import set_context


class ModelRunner:
    def __init__(self, config: Config, device: str = "cpu"):
        self.config = config
        self.block_size = config.kvcache_block_size
        self.device = torch.device(device)

    def prepare_block_tables(self, seqs: list[Sequence]):
        """将一批序列不等长的 block_table 右侧补 -1 对齐为二维 int32 张量 [batch_size, max_num_blocks]"""
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [
            seq.block_table + [-1] * (max_len - len(seq.block_table))
            for seq in seqs
        ]
        return torch.tensor(block_tables, dtype=torch.int32, device=self.device)

    def prepare_prefill(self, seqs: list[Sequence]):
        # =====================================================================
        # TODO [Level 4 - Task 4.1]: 构建 Prefill 阶段展平的一维输入与 FlashAttention / Paged KV 元数据
        # 提示:
        # 1. 初始化列表:
        #    input_ids = [], positions = [], cu_seqlens_q = [0], cu_seqlens_k = [0]
        #    max_seqlen_q = 0, max_seqlen_k = 0, slot_mapping = []
        # 2. 遍历 seqs 中的每个 seq:
        #    a. seqlen = len(seq)
        #    b. 仅提取未命中 Prefix Cache 的后缀 token 送入模型计算:
        #       input_ids.extend(seq[seq.num_cached_tokens:])
        #       positions.extend(range(seq.num_cached_tokens, seqlen))
        #    c. 计算当前序列的 query 长度与 key 长度:
        #       seqlen_q = seqlen - seq.num_cached_tokens
        #       seqlen_k = seqlen
        #       更新前缀和: cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
        #                   cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
        #       更新最大值: max_seqlen_q = max(seqlen_q, max_seqlen_q)
        #                   max_seqlen_k = max(seqlen_k, max_seqlen_k)
        #    d. 构建 slot_mapping (若 not seq.block_table 则跳过，用于 warmup):
        #       遍历未缓存的逻辑块 i in range(seq.num_cached_blocks, seq.num_blocks):
        #         start = seq.block_table[i] * self.block_size
        #         若是最后一个块 (i == seq.num_blocks - 1)，有效长度为 seq.last_block_num_tokens，否则为 self.block_size
        #         end = start + 有效长度
        #         slot_mapping.extend(range(start, end))
        # 3. 若 cu_seqlens_k[-1] > cu_seqlens_q[-1] (说明存在 Prefix Cache 命中):
        #    调用 block_tables = self.prepare_block_tables(seqs)，否则 block_tables = None
        # 4. 将列表转为 self.device 上的 Tensor:
        #    - input_ids, positions: dtype=torch.int64
        #    - cu_seqlens_q, cu_seqlens_k, slot_mapping: dtype=torch.int32
        # 5. 调用 set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        # 6. 返回 input_ids, positions
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 ModelRunner.prepare_prefill")

    def prepare_decode(self, seqs: list[Sequence]):
        # =====================================================================
        # TODO [Level 4 - Task 4.2]: 构建 Decode 阶段的输入张量与单步 Paged KV 寻址元数据
        # 提示:
        # Decode 阶段每个序列只输入最新的 1 个 token (seq.last_token):
        # 1. 初始化 input_ids = [], positions = [], slot_mapping = [], context_lens = []
        # 2. 遍历 seqs 中的每个 seq:
        #    - input_ids.append(seq.last_token)
        #    - positions.append(len(seq) - 1)
        #    - context_lens.append(len(seq))
        #    - 计算最新 token 在物理 KV 池中的绝对槽位:
        #      slot = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        #      slot_mapping.append(slot)
        # 3. 将列表转为 self.device 上的 Tensor:
        #    - input_ids, positions: dtype=torch.int64
        #    - slot_mapping, context_lens: dtype=torch.int32
        #    - block_tables = self.prepare_block_tables(seqs)
        # 4. 调用 set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        # 5. 返回 input_ids, positions
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 ModelRunner.prepare_decode")
