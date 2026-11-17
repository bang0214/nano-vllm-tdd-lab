"""
Level 5 单元测试: Paged KV Cache 写入、PagedAttention、TP 权重分片与 Sampler
运行指令: python3 run_tests.py --level 5  或  pytest tests/test_level5_layers.py
"""
import unittest
from nanovllm.utils.tensor_compat import torch
from nanovllm.layers.attention import Attention, store_kvcache
from nanovllm.layers.linear import ColumnParallelLinear, QKVParallelLinear
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, reset_context


class TestLevel5Layers(unittest.TestCase):
    def tearDown(self):
        reset_context()

    def test_store_kvcache_and_paged_attention(self):
        # 4 个物理块，每块大小 4，2 个 KV 头，head_dim=8
        k_cache = torch.zeros(4, 4, 2, 8)
        v_cache = torch.zeros(4, 4, 2, 8)
        attn = Attention(num_heads=4, head_dim=8, scale=8 ** -0.5, num_kv_heads=2)
        attn.k_cache = k_cache
        attn.v_cache = v_cache

        # 写入 3 个 token 到物理块 2 的前 3 个槽位 (槽位 8, 9, 10)
        k = torch.randn(3, 2, 8)
        v = torch.randn(3, 2, 8)
        slots = torch.tensor([8, 9, 10], dtype=torch.int32)
        store_kvcache(k, v, k_cache, v_cache, slots)
        self.assertTrue(torch.allclose(k_cache[2, :3], k))
        self.assertTrue(torch.allclose(v_cache[2, :3], v))

        # 测试 Decode 阶段从物理块 2 收集历史 KV 并计算 Attention
        q_decode = torch.randn(1, 4, 8)
        k_decode = torch.randn(1, 2, 8)
        v_decode = torch.randn(1, 2, 8)
        set_context(
            False,
            slot_mapping=torch.tensor([11], dtype=torch.int32),
            context_lens=torch.tensor([4], dtype=torch.int32),
            block_tables=torch.tensor([[2]], dtype=torch.int32),
        )
        out = attn(q_decode, k_decode, v_decode)
        self.assertEqual(out.shape, (1, 4, 8))

    def test_tp_linear_weight_loaders(self):
        # 测试 TP=2 下的 ColumnParallelLinear 权重切分
        full_w = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        col_rank0 = ColumnParallelLinear(4, 4, tp_rank=0, tp_size=2)
        col_rank1 = ColumnParallelLinear(4, 4, tp_rank=1, tp_size=2)
        col_rank0.weight_loader(col_rank0.weight, full_w)
        col_rank1.weight_loader(col_rank1.weight, full_w)
        self.assertTrue(torch.equal(col_rank0.weight.data, full_w[:2]))
        self.assertTrue(torch.equal(col_rank1.weight.data, full_w[2:]))

        # 测试 TP=2 下的 QKVParallelLinear (total_heads=4, total_kv_heads=2, head_size=2)
        qkv_rank1 = QKVParallelLinear(hidden_size=4, head_size=2, total_num_heads=4, total_num_kv_heads=2, tp_rank=1, tp_size=2)
        q_weight = torch.ones(8, 4) * 1.0
        k_weight = torch.ones(4, 4) * 2.0
        v_weight = torch.ones(4, 4) * 3.0
        qkv_rank1.weight_loader(qkv_rank1.weight, q_weight, "q")
        qkv_rank1.weight_loader(qkv_rank1.weight, k_weight, "k")
        qkv_rank1.weight_loader(qkv_rank1.weight, v_weight, "v")
        # 每个 rank 分配 2 个 Q head (维数 4), 1 个 K head (维数 2), 1 个 V head (维数 2) -> 总输出维数 8
        self.assertEqual(qkv_rank1.weight.shape, (8, 4))
        self.assertTrue(torch.all(qkv_rank1.weight[:4] == 1.0))
        self.assertTrue(torch.all(qkv_rank1.weight[4:6] == 2.0))
        self.assertTrue(torch.all(qkv_rank1.weight[6:8] == 3.0))

    def test_sampler_greedy_and_temperature(self):
        sampler = Sampler()
        logits = torch.tensor([[0.1, 5.0, 0.2], [10.0, -5.0, -5.0]])
        temps = torch.tensor([0.0, 0.5])
        tokens = sampler(logits, temps)
        self.assertEqual(tokens.shape, (2,))
        self.assertEqual(int(tokens[0].item()), 1)  # temp=0 严格走 argmax


if __name__ == "__main__":
    unittest.main()
