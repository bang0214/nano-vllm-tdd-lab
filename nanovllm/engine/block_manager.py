"""
Level 2: BlockManager 物理块管理与 Prefix Caching (链式哈希)
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/block_manager.py
底层类比 (Embedded C / OS Memory Pool 视角):
  - `BlockManager` 是运行在 CPU 控制面的固定大小内存池分配器 (Slab / Page Frame Allocator)。
  - 它完全不触碰 GPU 显存数据面，只维护物理块描述符数组 `self.blocks`、空闲链表 `free_block_ids`、
    引用计数 `ref_count` 和全局哈希表 `hash_to_block_id`（类似 OS 的 Page Cache 哈希表）。
  - 链式哈希 (`compute_hash`) 将前序块的 hash 作为盐值混入当前块，确保只有从第 0 个 token 开始完全一致的前缀才会命中缓存。
"""
from collections import deque
import hashlib
from nanovllm.engine.sequence import Sequence


class Block:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash = -1
        self.token_ids: list[int] = []

    def update(self, h: int, token_ids: list[int]):
        self.hash = h
        self.token_ids = list(token_ids)

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        assert num_blocks > 0 and block_size > 0
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1) -> int:
        """计算当前满块的链式哈希值（结合父块 prefix hash 防止中间块伪命中）"""
        h = hashlib.sha256()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little", signed=True))
        for tid in token_ids:
            h.update(int(tid).to_bytes(4, "little", signed=True))
        return int.from_bytes(h.digest()[:8], "little", signed=False)

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int) -> None:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence) -> None:
        # =====================================================================
        # TODO [Level 2 - Task 2.1]: 为进入 Prefill 的 Sequence 分配物理块（支持 Prefix Caching 复用）
        # 提示:
        # 1. assert not seq.block_table (确保分配前页表为空)
        # 2. 初始化 h = -1, cache_miss = False
        # 3. 遍历 i in range(seq.num_blocks):
        #    a. 获取第 i 块的 token_ids = seq.block(i)
        #    b. 只有当 len(token_ids) == self.block_size (即满块) 时，才计算 h = self.compute_hash(token_ids, h)，否则 h = -1
        #    c. 在 self.hash_to_block_id 中查找 block_id = self.hash_to_block_id.get(h, -1)
        #    d. 若 block_id == -1 或 self.blocks[block_id].token_ids != token_ids，则将 cache_miss 设为 True
        #    e. 若 cache_miss 为 True:
        #         从 self.free_block_ids[0] 取出空闲块 ID，调用 self._allocate_block(block_id)
        #       否则 (命中 Prefix Cache):
        #         seq.num_cached_tokens += self.block_size
        #         若 block_id 已在 self.used_block_ids 中，则 block = self.blocks[block_id] 并令 block.ref_count += 1
        #         否则（该缓存块在 free 队列中尚未被覆写），调用 block = self._allocate_block(block_id)
        #    f. 若 h != -1 (说明是满块):
        #         调用 block.update(h, token_ids) 并更新 self.hash_to_block_id[h] = block_id
        #    g. 将 block_id 追加到 seq.block_table
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 BlockManager.allocate")

    def deallocate(self, seq: Sequence) -> None:
        # =====================================================================
        # TODO [Level 2 - Task 2.2]: 释放 Sequence 占用的所有物理块（引用计数递减，归零则回收）
        # 提示:
        # 1. 逆序遍历 reversed(seq.block_table) 中的 block_id:
        #    - block = self.blocks[block_id]
        #    - block.ref_count -= 1
        #    - 若 block.ref_count == 0，调用 self._deallocate_block(block_id)
        # 2. 重置 seq.num_cached_tokens = 0，并清空 seq.block_table.clear()
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 BlockManager.deallocate")

    def can_append(self, seq: Sequence) -> bool:
        # =====================================================================
        # TODO [Level 2 - Task 2.3]: 判断 Decode 阶段追加新 token 时是否有足够的空闲块
        # 提示:
        # 当 seq 追加了 1 个新 token 后，何时才需要申请 1 个新的物理块？
        # 只有当 len(seq) % self.block_size == 1 (即刚跨过块边界的第 1 个 token) 时，才需要 1 个空闲块；
        # 其余情况需要 0 个空闲块。因此检查 len(self.free_block_ids) >= (len(seq) % self.block_size == 1)
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 BlockManager.can_append")

    def may_append(self, seq: Sequence) -> None:
        # =====================================================================
        # TODO [Level 2 - Task 2.4]: Decode 阶段为新 token 维护块表与满块哈希索引
        # 提示:
        # 取出最后一个物理块 last_block = self.blocks[seq.block_table[-1]]
        # 情况 1: len(seq) % self.block_size == 1 (刚跨入新逻辑块的第 1 个 token)
        #   - 此时上一个块刚刚填满 (assert last_block.hash != -1)
        #   - 从 self.free_block_ids[0] 分配一个新块 self._allocate_block(block_id)
        #   - 将新 block_id 追加到 seq.block_table
        # 情况 2: len(seq) % self.block_size == 0 (当前 token 刚好把最后一个块填满)
        #   - assert last_block.hash == -1
        #   - 取出最后一个逻辑块切片 token_ids = seq.block(seq.num_blocks - 1)
        #   - 获取前一个块的 hash: prefix = self.blocks[seq.block_table[-2]].hash if len(seq.block_table) > 1 else -1
        #   - 计算 h = self.compute_hash(token_ids, prefix)
        #   - 调用 last_block.update(h, token_ids) 并记录 self.hash_to_block_id[h] = last_block.block_id
        # 情况 3: 其他情况
        #   - 块既未满也未跨界，assert last_block.hash == -1，无需操作
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 BlockManager.may_append")
