#!/usr/bin/env python3
"""
Nano-vLLM TDD 闯关测试运行器 (支持零第三方依赖直接运行，也兼容 pytest)
用法:
  python3 run_tests.py                  # 运行全部 6 个关卡的单元测试
  python3 run_tests.py --level 1        # 仅运行第 1 关 (Level 1: Sequence)
  python3 run_tests.py --use-solutions  # 挂载 solutions/ 参考答案运行全部测试
"""
import argparse
import os
import sys
import unittest

LEVEL_FILES = {
    1: "test_level1_sequence.py",
    2: "test_level2_block_manager.py",
    3: "test_level3_scheduler.py",
    4: "test_level4_model_runner.py",
    5: "test_level5_layers.py",
    6: "test_level6_llm_engine.py",
}


def main():
    parser = argparse.ArgumentParser(description="Nano-vLLM TDD 闯关测试运行器")
    parser.add_argument("--level", type=int, choices=[1, 2, 3, 4, 5, 6], help="指定运行第几关 (1-6)")
    parser.add_argument("--use-solutions", action="store_true", help="使用 solutions/ 目录下的参考答案进行验证")
    args = parser.parse_args()

    if args.use_solutions or os.environ.get("USE_REFERENCE_SOLUTIONS") == "1":
        from solutions.apply_solutions import patch_all
        patch_all()
        print("[INFO] 已加载 solutions/ 参考答案进行验证")

    loader = unittest.TestLoader()
    if args.level:
        pattern = LEVEL_FILES[args.level]
    else:
        pattern = "test_level*.py"

    suite = loader.discover(start_dir="tests", pattern=pattern)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
