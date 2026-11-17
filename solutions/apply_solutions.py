"""
辅助工具: 动态将 solutions/ 中的参考实现挂载到 nanovllm 各模块，
用于验证测试集完整性，或在你卡壳时对照排查。
用法:
  python3 run_tests.py                           # 默认测试你自己的代码
  python3 run_tests.py --use-solutions           # 使用参考答案跑通全部 6 关测试
  USE_REFERENCE_SOLUTIONS=1 python3 -m unittest  # 使用 unittest 运行
"""
import nanovllm.engine.sequence as seq_mod
import nanovllm.engine.block_manager as bm_mod
import nanovllm.engine.scheduler as sched_mod
import nanovllm.engine.model_runner as mr_mod
import nanovllm.layers.attention as attn_mod
import nanovllm.layers.linear as lin_mod
import nanovllm.layers.sampler as samp_mod
import nanovllm.engine.llm_engine as eng_mod

from solutions import (
    level1_sequence_sol,
    level2_block_manager_sol,
    level3_scheduler_sol,
    level4_model_runner_sol,
    level5_layers_sol,
    level6_llm_engine_sol,
)


def patch_all():
    # Level 1
    seq_mod.Sequence.num_completion_tokens = level1_sequence_sol.Sequence.num_completion_tokens
    seq_mod.Sequence.num_blocks = level1_sequence_sol.Sequence.num_blocks
    seq_mod.Sequence.last_block_num_tokens = level1_sequence_sol.Sequence.last_block_num_tokens
    seq_mod.Sequence.block = level1_sequence_sol.Sequence.block
    seq_mod.Sequence.append_token = level1_sequence_sol.Sequence.append_token

    # Level 2
    bm_mod.BlockManager.allocate = level2_block_manager_sol.BlockManager.allocate
    bm_mod.BlockManager.deallocate = level2_block_manager_sol.BlockManager.deallocate
    bm_mod.BlockManager.can_append = level2_block_manager_sol.BlockManager.can_append
    bm_mod.BlockManager.may_append = level2_block_manager_sol.BlockManager.may_append

    # Level 3
    sched_mod.Scheduler.schedule = level3_scheduler_sol.Scheduler.schedule
    sched_mod.Scheduler.preempt = level3_scheduler_sol.Scheduler.preempt
    sched_mod.Scheduler.postprocess = level3_scheduler_sol.Scheduler.postprocess

    # Level 4
    mr_mod.ModelRunner.prepare_prefill = level4_model_runner_sol.ModelRunner.prepare_prefill
    mr_mod.ModelRunner.prepare_decode = level4_model_runner_sol.ModelRunner.prepare_decode

    # Level 5
    attn_mod.store_kvcache = level5_layers_sol.store_kvcache
    attn_mod.Attention._gather_paged_kv = level5_layers_sol.gather_paged_kv
    lin_mod.ColumnParallelLinear.weight_loader = level5_layers_sol.column_parallel_weight_loader
    lin_mod.QKVParallelLinear.weight_loader = level5_layers_sol.qkv_parallel_weight_loader
    samp_mod.Sampler.forward = level5_layers_sol.sampler_forward

    # Level 6
    eng_mod.LLMEngine.add_request = level6_llm_engine_sol.add_request
    eng_mod.LLMEngine.step = level6_llm_engine_sol.step
    eng_mod.LLMEngine.generate = level6_llm_engine_sol.generate
