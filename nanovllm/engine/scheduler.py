"""
Level 3: Scheduler 连续批处理 (Continuous Batching) 与抢占 (Preemption)
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/engine/scheduler.py
底层类比 (RTOS / Linux CFS 调度器视角):
  - `waiting` 队列相当于就绪但尚未分配页表的进程队列；`running` 队列相当于驻留内存的活跃并发队列。
  - `schedule()` 采用 Prefill-First 策略：优先把 `waiting` 里的请求接纳进来做批量 Prefill（计算密集型）；
    若没有可接纳的 Prefill 请求，则将 `running` 中的所有请求合并做一次批量 Decode（访存带宽密集型）。
  - 当 Decode 步发现空闲 KV 块不足以支撑某个序列跨块增长 (`not can_append(seq)`) 时，触发尾部抢占 (`preempt`)，
    剥夺队尾序列的物理块并退回 `waiting` 队列（类似 OS 的 Swap-out / OOM 回收）。
"""
from collections import deque
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        # =====================================================================
        # TODO [Level 3 - Task 3.1]: 实现 Prefill 优先、Decode 次之的两阶段调度与显存不足抢占
        # 提示:
        # 阶段 A (Prefill 调度):
        #   1. 初始化 scheduled_seqs = [], num_seqs = 0, num_batched_tokens = 0
        #   2. 当 self.waiting 非空 且 num_seqs < self.max_num_seqs 时循环:
        #      - 查看队首 seq = self.waiting[0]
        #      - 若 num_batched_tokens + len(seq) > self.max_num_batched_tokens 或 not self.block_manager.can_allocate(seq):
        #          跳出循环 (break)
        #      - num_seqs += 1
        #      - 调用 self.block_manager.allocate(seq)
        #      - num_batched_tokens += len(seq) - seq.num_cached_tokens
        #      - seq.status = SequenceStatus.RUNNING
        #      - 从 self.waiting.popleft() 移出，加入 self.running.append(seq) 和 scheduled_seqs.append(seq)
        #   3. 若 scheduled_seqs 非空，直接返回 (scheduled_seqs, True)
        #
        # 阶段 B (Decode 调度):
        #   1. 当 self.running 非空 且 num_seqs < self.max_num_seqs 时循环:
        #      - 弹出队首 seq = self.running.popleft()
        #      - 当 not self.block_manager.can_append(seq) 时循环抢占:
        #          * 若 self.running 非空，抢占队尾: self.preempt(self.running.pop())
        #          * 否则只能抢占自己: self.preempt(seq) 并 break 跳出内层 while
        #      - 若内层 while 正常结束 (即未被 break，Python 的 while...else 语法):
        #          * num_seqs += 1
        #          * self.block_manager.may_append(seq)
        #          * scheduled_seqs.append(seq)
        #   2. 将 scheduled_seqs 重新放回 self.running 队首（保持原有顺序）:
        #      running = deque(scheduled_seqs); running.extend(self.running); self.running = running
        #   3. assert scheduled_seqs 并返回 (scheduled_seqs, False)
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Scheduler.schedule")

    def preempt(self, seq: Sequence) -> None:
        # =====================================================================
        # TODO [Level 3 - Task 3.2]: 抢占序列并回收其 KV Cache 物理块
        # 提示:
        # 1. 将 seq.status 置回 SequenceStatus.WAITING
        # 2. 调用 self.block_manager.deallocate(seq) 释放所有物理块
        # 3. 将 seq 插入 self.waiting 队列头部 (self.waiting.appendleft(seq))，保证下次优先恢复
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Scheduler.preempt")

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
        # =====================================================================
        # TODO [Level 3 - Task 3.3]: 前向+采样完成后，追加新 token 并处理终止条件 (EOS / max_tokens)
        # 提示:
        # 遍历 zip(seqs, token_ids) 中的 (seq, token_id):
        # 1. 调用 seq.append_token(token_id)
        # 2. 判断是否结束:
        #    - (not seq.ignore_eos and token_id == self.eos) 或者 (seq.num_completion_tokens == seq.max_tokens)
        # 3. 若结束:
        #    - seq.status = SequenceStatus.FINISHED
        #    - self.block_manager.deallocate(seq)
        #    - self.running.remove(seq)
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Scheduler.postprocess")
