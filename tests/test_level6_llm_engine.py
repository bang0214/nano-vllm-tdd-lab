"""
Level 6 单元测试: LLMEngine 端到端离线推理闭环验证
运行指令: python3 run_tests.py --level 6  或  pytest tests/test_level6_llm_engine.py
"""
import unittest
from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.llm_engine import LLMEngine


class TestLevel6LLMEngine(unittest.TestCase):
    def setUp(self):
        Sequence.block_size = 4

    def tearDown(self):
        Sequence.block_size = 256

    def test_llm_engine_end_to_end_generation(self):
        cfg = Config(kvcache_block_size=4, num_kvcache_blocks=16, max_num_seqs=4, eos=999)

        # 自定义确定性 step_executor: 每次返回序列最后一个 token + 1
        engine = LLMEngine(cfg, step_executor=lambda seqs, is_prefill: [s.last_token + 1 for s in seqs])
        prompts = [[10, 11], [20, 21, 22]]
        params = [SamplingParams(max_tokens=3), SamplingParams(max_tokens=2)]

        outputs = engine.generate(prompts, params)
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0]["token_ids"], [12, 13, 14])
        self.assertEqual(outputs[1]["token_ids"], [23, 24])
        self.assertTrue(engine.is_finished())


if __name__ == "__main__":
    unittest.main()
