"""
Level 1: Sequence 状态机与逻辑块切片管理
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/sequence.py
底层类比 (Embedded C / TCP/IP 视角):
  - `Sequence` 相当于 Linux 内核网络栈中的 `struct sk_buff` (skb) 或进程控制块 `task_struct`。
  - 它同时扮演三重角色：
    1. 用户请求载体（保存 prompt_token_ids 与生成的 completion_token_ids）
    2. 调度器基本单元（维护 WAITING -> RUNNING -> FINISHED 状态机）
    3. 虚拟内存页表持有者（`self.block_table` 相当于进程的页表 Page Table，记录逻辑块号 -> 物理块 ID 的映射）
"""
from copy import copy
from enum import Enum, auto
from itertools import count
from nanovllm.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params: SamplingParams = SamplingParams()):
        if not token_ids:
            raise ValueError("token_ids 不能为空")
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.block_table: list[int] = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self) -> int:
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        # =====================================================================
        # TODO [Level 1 - Task 1.1]: 计算当前已生成的 completion token 数量
        # 提示: 总 token 数 (self.num_tokens) 减去输入的 prompt token 数 (self.num_prompt_tokens)
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Sequence.num_completion_tokens")

    @property
    def prompt_token_ids(self) -> list[int]:
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self) -> list[int]:
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_cached_blocks(self) -> int:
        return self.num_cached_tokens // self.block_size

    @property
    def num_blocks(self) -> int:
        # =====================================================================
        # TODO [Level 1 - Task 1.2]: 利用向上取整计算当前序列需要的逻辑块总数
        # 提示: C 语言中经典的向上取整公式为 (N + B - 1) // B，其中 N = self.num_tokens, B = self.block_size
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Sequence.num_blocks")

    @property
    def last_block_num_tokens(self) -> int:
        # =====================================================================
        # TODO [Level 1 - Task 1.3]: 计算最后一个逻辑块中实际包含的 token 数量 (范围 1 ~ block_size)
        # 提示: 注意当 num_tokens 恰好是 block_size 的整数倍时，最后一个块是满的，应当返回 block_size 而不是 0！
        # 可利用公式: self.num_tokens - (self.num_blocks - 1) * self.block_size
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Sequence.last_block_num_tokens")

    def block(self, i: int) -> list[int]:
        # =====================================================================
        # TODO [Level 1 - Task 1.4]: 提取第 i 个逻辑块的 token_ids 切片
        # 提示:
        # 1. 先用 assert 0 <= i < self.num_blocks 校验下标合法性
        # 2. 返回 self.token_ids 从 i * self.block_size 到 (i + 1) * self.block_size 的切片
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Sequence.block(i)")

    def append_token(self, token_id: int) -> None:
        # =====================================================================
        # TODO [Level 1 - Task 1.5]: Decode 步采样出新 token 后，追加更新序列元数据
        # 提示:
        # 1. 将 token_id 追加到 self.token_ids
        # 2. 更新 self.last_token 为 token_id
        # 3. 将 self.num_tokens 加 1
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Sequence.append_token")
