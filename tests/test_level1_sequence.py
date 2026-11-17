"""
Level 1 单元测试: Sequence 状态机与逻辑块切片管理
运行指令: python3 run_tests.py --level 1  或  pytest tests/test_level1_sequence.py
"""
import unittest
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence, SequenceStatus


class TestLevel1Sequence(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = 256

    def test_sequence_block_math_and_slicing(self):
        # 10 个 token，block_size=4 -> 应占 3 个逻辑块: [0..3], [4..7], [8..9]
        seq = Sequence(list(range(10)), SamplingParams(max_tokens=5))
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.num_blocks, 3)
        self.assertEqual(seq.last_block_num_tokens, 2)
        self.assertEqual(seq.num_completion_tokens, 0)
        self.assertEqual(seq.block(0), [0, 1, 2, 3])
        self.assertEqual(seq.block(1), [4, 5, 6, 7])
        self.assertEqual(seq.block(2), [8, 9])
        with self.assertRaises(AssertionError):
            seq.block(3)

    def test_sequence_exact_block_boundary_and_append(self):
        # 8 个 token 恰好填满 2 个块 -> last_block_num_tokens 必须为 4 而不是 0
        seq = Sequence([10, 11, 12, 13, 14, 15, 16, 17])
        self.assertEqual(seq.num_blocks, 2)
        self.assertEqual(seq.last_block_num_tokens, 4)

        # 追加 1 个新 token 跨过块边界 -> 变为 3 个块，最后一个块含 1 个 token
        seq.append_token(99)
        self.assertEqual(len(seq), 9)
        self.assertEqual(seq.last_token, 99)
        self.assertEqual(seq.num_completion_tokens, 1)
        self.assertEqual(seq.completion_token_ids, [99])
        self.assertEqual(seq.num_blocks, 3)
        self.assertEqual(seq.last_block_num_tokens, 1)


if __name__ == "__main__":
    unittest.main()
