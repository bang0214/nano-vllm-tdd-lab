"""
Level 4 单元测试: ModelRunner 输入张量打包与 slot_mapping 物理槽位映射
运行指令: python3 run_tests.py --level 4  或  pytest tests/test_level4_model_runner.py
"""
import unittest
from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.utils.context import get_context, reset_context


class TestLevel4ModelRunner(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = 256
        reset_context()

    def test_prepare_prefill_with_prefix_cache(self):
        cfg = Config(kvcache_block_size=4, num_kvcache_blocks=8)
        bm = BlockManager(num_blocks=8, block_size=4)
        runner = ModelRunner(cfg, device="cpu")

        # 先让 seq1 填充缓存块 [1, 2, 3, 4] (分配在物理块 0)
        seq1 = Sequence([1, 2, 3, 4, 5, 6])
        bm.allocate(seq1)
        self.assertEqual(seq1.block_table, [0, 1])

        # seq2 命中前 4 个缓存 token，只需计算后 2 个 token [7, 8] (分配在物理块 2)
        seq2 = Sequence([1, 2, 3, 4, 7, 8])
        bm.allocate(seq2)
        self.assertEqual(seq2.num_cached_tokens, 4)
        self.assertEqual(seq2.block_table, [0, 2])

        input_ids, positions = runner.prepare_prefill([seq2])
        ctx = get_context()
        self.assertTrue(ctx.is_prefill)
        # 只将未缓存的 [7, 8] 送入模型，位置编码为 [4, 5]
        self.assertEqual(input_ids.tolist(), [7, 8])
        self.assertEqual(positions.tolist(), [4, 5])
        # 物理块 2 的起始槽位是 2 * 4 = 8，因此 2 个 token 映射到槽位 [8, 9]
        self.assertEqual(ctx.slot_mapping.tolist(), [8, 9])
        self.assertEqual(ctx.cu_seqlens_q.tolist(), [0, 2])
        self.assertEqual(ctx.cu_seqlens_k.tolist(), [0, 6])
        self.assertIsNotNone(ctx.block_tables)

    def test_prepare_decode_slot_mapping(self):
        cfg = Config(kvcache_block_size=4, num_kvcache_blocks=8)
        runner = ModelRunner(cfg, device="cpu")

        seq = Sequence([10, 20, 30, 40, 50, 60])  # 6 tokens -> 2 blocks, last_block_num_tokens = 2
        seq.block_table = [3, 5]  # 第 0 块在物理块 3，第 1 块在物理块 5

        input_ids, positions = runner.prepare_decode([seq])
        ctx = get_context()
        self.assertFalse(ctx.is_prefill)
        self.assertEqual(input_ids.tolist(), [60])
        self.assertEqual(positions.tolist(), [5])
        # 最新 token 位于物理块 5 的第 2 个位置 (下标 1): 5 * 4 + 2 - 1 = 21
        self.assertEqual(ctx.slot_mapping.tolist(), [21])
        self.assertEqual(ctx.context_lens.tolist(), [6])


if __name__ == "__main__":
    unittest.main()
