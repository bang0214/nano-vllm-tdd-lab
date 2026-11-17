"""
Level 3 单元测试: Scheduler 连续批处理、Prefill/Decode 切换与显存不足抢占
运行指令: python3 run_tests.py --level 3  或  pytest tests/test_level3_scheduler.py
"""
import unittest
from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.scheduler import Scheduler


class TestLevel3Scheduler(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = 256

    def test_scheduler_prefill_decode_and_preemption(self):
        # 总共只有 3 个物理块 (每块 4 tokens)
        cfg = Config(kvcache_block_size=4, num_kvcache_blocks=3, max_num_seqs=4, max_num_batched_tokens=64, eos=999)
        sched = Scheduler(cfg)

        # seq1 和 seq2 各有 4 个 token (刚好各占 1 个满块，共占 2 个块，剩 1 个空闲块)
        seq1 = Sequence([1, 2, 3, 4], SamplingParams(max_tokens=4))
        seq2 = Sequence([5, 6, 7, 8], SamplingParams(max_tokens=4))
        sched.add(seq1)
        sched.add(seq2)

        # Step 1: Prefill 阶段，两个序列同时被调度
        scheduled, is_prefill = sched.schedule()
        self.assertTrue(is_prefill)
        self.assertEqual(len(scheduled), 2)
        self.assertEqual(seq1.status, SequenceStatus.RUNNING)
        self.assertEqual(seq2.status, SequenceStatus.RUNNING)

        # 模拟 Prefill 产出第 1 个新 token -> 两个序列长度都变为 5 (5 % 4 == 1，下一步 Decode 都需要申请新块!)
        sched.postprocess(scheduled, [101, 201])
        self.assertEqual(len(seq1), 5)
        self.assertEqual(len(seq2), 5)

        # Step 2: Decode 阶段，但空闲块只有 1 个，不够 2 个序列同时跨块 -> 必须触发抢占 seq2!
        scheduled_decode, is_prefill = sched.schedule()
        self.assertFalse(is_prefill)
        self.assertEqual(scheduled_decode, [seq1])
        self.assertEqual(seq2.status, SequenceStatus.WAITING)
        self.assertEqual(len(seq2.block_table), 0)
        self.assertIn(seq2, sched.waiting)

        # 触发 EOS 终止 seq1，释放块后 seq2 即可重新恢复调度
        sched.postprocess(scheduled_decode, [999])
        self.assertEqual(seq1.status, SequenceStatus.FINISHED)
        self.assertEqual(len(sched.running), 0)


if __name__ == "__main__":
    unittest.main()
