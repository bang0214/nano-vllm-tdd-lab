"""
Level 2 单元测试: BlockManager 物理块分配、Prefix Caching 与 Decode 跨块追加
运行指令: python3 run_tests.py --level 2  或  pytest tests/test_level2_block_manager.py
"""
import unittest
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.block_manager import BlockManager


class TestLevel2BlockManager(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = 256

    def test_allocate_and_prefix_cache_hit(self):
        bm = BlockManager(num_blocks=8, block_size=4)

        # seq1: 6 个 token -> 第 0 块 [1,2,3,4] 满块可哈希，第 1 块 [5,6] 未满不哈希
        seq1 = Sequence([1, 2, 3, 4, 5, 6])
        self.assertTrue(bm.can_allocate(seq1))
        bm.allocate(seq1)
        self.assertEqual(len(seq1.block_table), 2)
        self.assertEqual(seq1.num_cached_tokens, 0)
        self.assertEqual(bm.blocks[seq1.block_table[0]].ref_count, 1)
        self.assertNotEqual(bm.blocks[seq1.block_table[0]].hash, -1)
        self.assertEqual(bm.blocks[seq1.block_table[1]].hash, -1)

        # seq2: 共享前缀 [1,2,3,4]，后跟 [7,8] -> 第 0 块必须命中 Prefix Cache!
        seq2 = Sequence([1, 2, 3, 4, 7, 8])
        bm.allocate(seq2)
        self.assertEqual(seq2.block_table[0], seq1.block_table[0])
        self.assertEqual(seq2.num_cached_tokens, 4)
        self.assertEqual(bm.blocks[seq1.block_table[0]].ref_count, 2)

        # 释放 seq1 后，共享块引用计数降为 1，不能被回收到 free_block_ids
        bm.deallocate(seq1)
        self.assertEqual(bm.blocks[seq2.block_table[0]].ref_count, 1)
        self.assertIn(seq2.block_table[0], bm.used_block_ids)

        # 释放 seq2 后，所有块彻底回收
        bm.deallocate(seq2)
        self.assertEqual(len(bm.used_block_ids), 0)
        self.assertEqual(len(bm.free_block_ids), 8)

    def test_decode_can_append_and_may_append(self):
        bm = BlockManager(num_blocks=2, block_size=4)
        seq = Sequence([10, 20, 30])  # 3 tokens -> 1 block (未满)
        bm.allocate(seq)
        self.assertEqual(len(bm.free_block_ids), 1)

        # 追加第 4 个 token -> 刚好填满第 0 块 (len % 4 == 0)，不需要新块，但应触发满块 hash 计算
        seq.append_token(40)
        self.assertTrue(bm.can_append(seq))
        bm.may_append(seq)
        self.assertEqual(len(seq.block_table), 1)
        self.assertNotEqual(bm.blocks[seq.block_table[-1]].hash, -1)

        # 追加第 5 个 token -> 跨过块边界 (len % 4 == 1)，需要分配 1 个新物理块
        seq.append_token(50)
        self.assertTrue(bm.can_append(seq))
        bm.may_append(seq)
        self.assertEqual(len(seq.block_table), 2)
        self.assertEqual(len(bm.free_block_ids), 0)


if __name__ == "__main__":
    unittest.main()
