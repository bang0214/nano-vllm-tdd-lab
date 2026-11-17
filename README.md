# Nano-vLLM 闯关式 TDD 挖空实战代码仓与打卡指南

本学习代码仓对照 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)（约 1,200 行 Python 从零复刻 vLLM 核心架构）、[TuNaiChao/learn-nano-vllm](https://github.com/TuNaiChao/learn-nano-vllm)、[InfiniTensor/llaisys](https://github.com/InfiniTensor/llaisys) 的作业式挖空设计以及 [caomaolufei/AIInfraGuide](https://github.com/caomaolufei/AIInfraGuide) 的推理系统知识体系构建。

结合你从 **嵌入式 C/C++ 网络协议栈转向 AI Infra（vLLM / vLLM Ascend 插件优化）** 的技术背景，我们将 `nano-vllm` 拆解为 **6 个渐进式 TDD 关卡（共 17 个核心函数 TODO 填空）**，每个模块均附带 **Linux 内核 / C 语言指针与内存池底层类比**、**源码挖空骨架**、**自动化验收测试 (`run_tests.py` & `pytest`)** 与 **完整参考答案 (`solutions/`)**。

## 一、 仓库目录结构与快速启动

```text
nano-vllm-tdd-lab/
├── pyproject.toml                        # 项目与测试配置
├── run_tests.py                          # 一键闯关验收脚本 (支持 --level 1..6 与 --use-solutions)
├── README.md                             # 完整闯关学习计划与打卡手册
├── nanovllm/                             # 核心推理引擎目录（含 17 处核心 TODO 挖空）
│   ├── config.py                         # 全局引擎配置 (完整提供)
│   ├── sampling_params.py                # 采样参数 dataclass (完整提供)
│   ├── engine/
│   │   ├── sequence.py                   # [Level 1 挖空] 请求状态机与逻辑块切片 (5 个 TODO)
│   │   ├── block_manager.py              # [Level 2 挖空] 物理块分配器与 Prefix Cache 链式哈希 (4 个 TODO)
│   │   ├── scheduler.py                  # [Level 3 挖空] Continuous Batching 调度与抢占 (3 个 TODO)
│   │   ├── model_runner.py               # [Level 4 挖空] Prefill/Decode 张量打包与 slot_mapping (2 个 TODO)
│   │   └── llm_engine.py                 # [Level 6 挖空] 端到端推理事件循环编排 (3 个 TODO)
│   ├── layers/
│   │   ├── attention.py                  # [Level 5A 挖空] Paged KV Cache 写入与 PagedAttention (2 个 TODO)
│   │   ├── linear.py                     # [Level 5B 挖空] TP 列并行/行并行/QKV 合并权重切分 (2 个 TODO)
│   │   ├── sampler.py                    # [Level 5C 挖空] Greedy 与 Gumbel-Max 温度采样 (1 个 TODO)
│   │   ├── layernorm.py                  # RMSNorm 融合残差实现 (完整提供)
│   │   └── rotary_embedding.py           # RoPE 旋转位置编码实现 (完整提供)
│   └── utils/
│       ├── context.py                    # 跨层元数据旁路传递 Context (完整提供)
│       └── tensor_compat.py              # PyTorch / NumPy 自动兼容层 (无 GPU 亦可跑通测试)
├── tests/                                # 6 大关卡 TDD 自动化验收单元测试
│   ├── test_level1_sequence.py
│   ├── test_level2_block_manager.py
│   ├── test_level3_scheduler.py
│   ├── test_level4_model_runner.py
│   ├── test_level5_layers.py
│   └── test_level6_llm_engine.py
└── solutions/                            # 完整参考答案与一键对比验证脚本
    ├── apply_solutions.py
    ├── level1_sequence_sol.py
    ├── level2_block_manager_sol.py
    ├── level3_scheduler_sol.py
    ├── level4_model_runner_sol.py
    ├── level5_layers_sol.py
    └── level6_llm_engine_sol.py
```

### 本地运行与 TDD 打卡方式

1. **解压代码仓并进入目录**：
   ```bash
   unzip nano-vllm-tdd-lab.zip
   cd nano-vllm-tdd-lab
   ```
2. **按关卡运行单元测试（初始状态下会抛出 `NotImplementedError` 提示你填空）**：
   ```bash
   python3 run_tests.py --level 1
   # 或者使用 pytest:
   PYTHONPATH=. pytest tests/test_level1_sequence.py
   ```
3. **验证参考答案（随时用 `--use-solutions` 一键跑通全部 6 关测试对照行为）**：
   ```bash
   python3 run_tests.py --use-solutions
   ```

## 二、 六大关卡全景学习路线与打卡表

| 关卡 | 对应模块文件 | 核心学习目标（嵌入式 C / OS 映射） | 待完成编码任务 | 验收指令与通关标准 |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1** | `nanovllm/engine/sequence.py` | 理解 `Sequence` 如何像 `struct sk_buff` + 进程页表一样管理生命周期与逻辑块切片 | 完成 `num_completion_tokens`、`num_blocks`、`last_block_num_tokens`、`block(i)`、`append_token` | `python3 run_tests.py --level 1` 全绿 |
| **Level 2** | `nanovllm/engine/block_manager.py` | 掌握 CPU 控制面 Slab 页框分配器、引用计数与 SHA-256 链式哈希 Prefix Caching | 完成 `allocate`、`deallocate`、`can_append`、`may_append` | `python3 run_tests.py --level 2` 全绿 |
| **Level 3** | `nanovllm/engine/scheduler.py` | 掌握 Continuous Batching（Prefill 优先、Decode 合并）与显存不足时的队尾抢占 (`preempt`) | 完成 `schedule`、`preempt`、`postprocess` | `python3 run_tests.py --level 3` 全绿 |
| **Level 4** | `nanovllm/engine/model_runner.py` | 掌握 MMU 虚拟地址翻译：`slot_mapping` 一维物理槽位计算与 `cu_seqlens` 变长展平 | 完成 `prepare_prefill`、`prepare_decode` | `python3 run_tests.py --level 4` 全绿 |
| **Level 5** | `nanovllm/layers/attention.py`、`linear.py`、`sampler.py` | 掌握数据面 Paged KV 散列写入、按页表收集历史 KV、TP 权重切分与 Gumbel-Max 采样 | 完成 `store_kvcache`、`_gather_paged_kv`、`weight_loader`、`Sampler.forward` | `python3 run_tests.py --level 5` 全绿 |
| **Level 6** | `nanovllm/engine/llm_engine.py` | 串联 `LLMEngine -> Scheduler -> ModelRunner` 完整离线推理主循环 | 完成 `add_request`、`step`、`generate` | `python3 run_tests.py --level 6` 全绿 |

## 三、 各模块挖空代码详解、学习要点与通关指南

### Level 1：`Sequence` 状态机与逻辑块管理 (`nanovllm/engine/sequence.py`)

* **你要学习什么**：
  * 在 [Nano-vLLM Sequence 设计](https://languisher.top/posts/nano-vllm-sequence/) 中，`Sequence` 同时承担**请求数据载体**、**调度状态机 (`WAITING` / `RUNNING` / `FINISHED`)** 和 **KV 块页表持有者 (`block_table`)** 三重职责。
  * **嵌入式 C 类比**：`Sequence` 就像 TCP/IP 协议栈里的 `sk_buff` 控制头，而 `block_table: list[int]` 就是虚拟内存页表（数组下标是逻辑块号 `0, 1, 2...`，元素值是物理显存池里的 `block_id`）。
* **模块挖空后的代码结构**：
  ```python
  @property
  def num_completion_tokens(self) -> int:
      # TODO [Level 1 - Task 1.1]: 总 token 数减去 prompt token 数
      raise NotImplementedError("TODO: 请实现 Sequence.num_completion_tokens")

  @property
  def num_blocks(self) -> int:
      # TODO [Level 1 - Task 1.2]: 向上取整计算逻辑块总数 (num_tokens + block_size - 1) // block_size
      raise NotImplementedError("TODO: 请实现 Sequence.num_blocks")

  @property
  def last_block_num_tokens(self) -> int:
      # TODO [Level 1 - Task 1.3]: 计算最后一个逻辑块中的有效 token 数 (注意整除边界返回 block_size 而非 0)
      raise NotImplementedError("TODO: 请实现 Sequence.last_block_num_tokens")

  def block(self, i: int) -> list[int]:
      # TODO [Level 1 - Task 1.4]: 校验 0 <= i < self.num_blocks 并返回第 i 个逻辑块的 token 切片
      raise NotImplementedError("TODO: 请实现 Sequence.block(i)")

  def append_token(self, token_id: int) -> None:
      # TODO [Level 1 - Task 1.5]: 追加采样出的新 token，同步更新 last_token 与 num_tokens
      raise NotImplementedError("TODO: 请实现 Sequence.append_token")
  ```
* **你应该掌握什么（通关检验）**：
  * 为什么当 `num_tokens = 256, block_size = 256` 时，`last_block_num_tokens` 必须等于 `256` 而不是 `0`？（因为此时第 0 块刚好填满，后续 `ModelRunner.prepare_decode` 需要用 `last_block_num_tokens - 1` 计算槽位偏移）。

### Level 2：`BlockManager` 物理块池与 Prefix Caching (`nanovllm/engine/block_manager.py`)

* **你要学习什么**：
  * 参考 [Nano-vLLM BlockManager 解析](https://www.cnblogs.com/llm-inference/articles/20019266) 与 [GeeeekExplorer Issue #30 讨论](https://github.com/GeeeekExplorer/nano-vllm/issues/30)，理解 **控制面与数据面分离**：`BlockManager` 纯粹在 CPU 上操作整数 ID、引用计数 `ref_count` 和哈希表 `hash_to_block_id`，不碰任何 GPU Tensor。
  * **链式哈希 (Chained Hash)**：计算第 `i` 个满块的哈希时，必须把第 `i-1` 块的 `hash` 作为前缀混入 `compute_hash(token_ids, prefix=h)`。这样即使两个请求在序列中间碰巧出现相同的 256 个 token，只要前面的上下文不同，哈希值就不同，绝不会错误复用 KV Cache。
* **模块挖空后的代码结构**：
  ```python
  def allocate(self, seq: Sequence) -> None:
      # TODO [Level 2 - Task 2.1]: 遍历 seq 的每个逻辑块，满块计算链式 hash 并查询 hash_to_block_id；
      # 若命中则递增 ref_count 并累加 seq.num_cached_tokens，若未命中则从 free_block_ids 分配新块。
      raise NotImplementedError("TODO: 请实现 BlockManager.allocate")

  def deallocate(self, seq: Sequence) -> None:
      # TODO [Level 2 - Task 2.2]: 逆序遍历 seq.block_table 递减 ref_count，归零时回收到 free_block_ids。
      raise NotImplementedError("TODO: 请实现 BlockManager.deallocate")

  def can_append(self, seq: Sequence) -> bool:
      # TODO [Level 2 - Task 2.3]: 判断空闲块数是否满足 (len(seq) % self.block_size == 1)
      raise NotImplementedError("TODO: 请实现 BlockManager.can_append")

  def may_append(self, seq: Sequence) -> None:
      # TODO [Level 2 - Task 2.4]:
      # - 当 len(seq) % block_size == 1 时：刚跨过块边界，分配 1 个新物理块追加到 block_table；
      # - 当 len(seq) % block_size == 0 时：当前块刚好填满，计算链式 hash 并注册到 hash_to_block_id。
      raise NotImplementedError("TODO: 请实现 BlockManager.may_append")
  ```
* **你应该掌握什么（通关检验）**：
  * 彻底理清为什么 `can_append` 判断的是 `len(seq) % block_size == 1` 而不是 `== 0`：因为 `postprocess` 在上一轮末尾已经调用了 `seq.append_token(new_token)`，当进入下一轮 `schedule()` 时，新 token 已经在 `seq` 里了！如果此时 `len(seq) % block_size == 1`，说明这个新 token 是新逻辑块的第 1 个元素，急需 1 个新物理块来存放它的 KV。

### Level 3：`Scheduler` 连续批处理与抢占机制 (`nanovllm/engine/scheduler.py`)

* **你要学习什么**：
  * 参考 [Deep Dive into Efficient LLM Inference with nano-vLLM](https://cefboud.com/posts/inside-llm-inference-engine-nano-vllm-explanation/)，理解 `waiting` 与 `running` 双端队列如何协同工作。
  * **Prefill 与 Decode 分离调度**：每个 `step()` 优先检查 `waiting` 队列做 Prefill；只有当没有新序列可做 Prefill 时，才把 `running` 队列里的所有序列打包做一次批量 Decode。
* **模块挖空后的代码结构**：
  ```python
  def schedule(self) -> tuple[list[Sequence], bool]:
      # TODO [Level 3 - Task 3.1]:
      # 1. Prefill 分支: 检查 max_num_batched_tokens 与 block_manager.can_allocate(seq)，分配块并移入 running
      # 2. Decode 分支: 检查 block_manager.can_append(seq)，若空间不足则循环调用 self.preempt(self.running.pop()) 抢占队尾
      raise NotImplementedError("TODO: 请实现 Scheduler.schedule")

  def preempt(self, seq: Sequence) -> None:
      # TODO [Level 3 - Task 3.2]: 状态置回 WAITING，释放物理块，并 appendleft 回 waiting 队首
      raise NotImplementedError("TODO: 请实现 Scheduler.preempt")

  def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> None:
      # TODO [Level 3 - Task 3.3]: 追加 token，若遇到 EOS 或达到 max_tokens 则标记 FINISHED 并释放物理块
      raise NotImplementedError("TODO: 请实现 Scheduler.postprocess")
  ```
* **你应该掌握什么（通关检验）**：
  * 理解 Python `while not self.block_manager.can_append(seq): ... else:` 结构在抢占逻辑中的精妙作用：当 `self.running` 队列里已经没有其他序列可供牺牲时，只能抢占 `seq` 自己并 `break`，此时不会执行 `else` 分支里的 `may_append(seq)`。

### Level 4：`ModelRunner` 物理槽位映射与变长输入准备 (`nanovllm/engine/model_runner.py`)

* **你要学习什么**：
  * 参考 [Nano vLLM 解读（5）：解析 ModelRunner](https://languisher.top/posts/nano-vllm-model-runner/)，掌握 CPU 页表是如何翻译成 GPU/NPU 核函数可直接寻址的 `slot_mapping` 张量的。这也直接对应你在 **vLLM Ascend 插件中优化 `ModelRunner` 输入准备与 `slot_mapping`** 的核心工作。
* **模块挖空后的代码结构**：
  ```python
  def prepare_prefill(self, seqs: list[Sequence]):
      # TODO [Level 4 - Task 4.1]:
      # 1. 仅截取未命中缓存的 seq[seq.num_cached_tokens:] 拼入一维 input_ids
      # 2. 构建前缀和数组 cu_seqlens_q 与 cu_seqlens_k
      # 3. 遍历未缓存逻辑块 i in range(seq.num_cached_blocks, seq.num_blocks)，
      #    计算物理槽位区间 start = block_table[i] * block_size 到 end，展平写入 slot_mapping
      raise NotImplementedError("TODO: 请实现 ModelRunner.prepare_prefill")

  def prepare_decode(self, seqs: list[Sequence]):
      # TODO [Level 4 - Task 4.2]:
      # 每个序列仅取 seq.last_token，位置为 len(seq) - 1，
      # 物理槽位为 seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
      raise NotImplementedError("TODO: 请实现 ModelRunner.prepare_decode")
  ```
* **你应该掌握什么（通关检验）**：
  * 清楚区分 Prefill 阶段何时需要传 `block_tables`：当没有命中 Prefix Cache（`cu_seqlens_k[-1] == cu_seqlens_q[-1]`）时，所有 token 的 K/V 都是当场现算的，不需要从分页缓存里读历史块，因此 `block_tables` 为 `None`；一旦命中了 Prefix Cache（`cu_seqlens_k[-1] > cu_seqlens_q[-1]`），Attention 算子就必须通过 `block_tables` 去物理缓存池里捞取缓存的前缀 K/V。

### Level 5：数据面算子层 `Attention`、`Linear (TP)` 与 `Sampler` (`nanovllm/layers/`)

* **你要学习什么**：
  * 参考 [Nano-vLLM 教程第 14-15 节](https://docs.d.run/en/blogs/2026/nano-vllm) 与 [THUSZCS nanovllm 详解](https://xcrh.top/2026/05/01/thuszcs/nanovllm/nanovllm/)，亲手实现：
    1. `store_kvcache`：利用 `slot_mapping` 将当前步算出的 `K, V` 散列写入四维物理缓存 `[num_blocks, block_size, num_kv_heads, head_dim]`。
    2. `_gather_paged_kv`：模拟 FlashAttention with KV Cache 的页表寻址过程，根据 `block_table` 把非连续物理块里的历史 KV 拼回连续序列。
    3. `ColumnParallelLinear` 与 `QKVParallelLinear` 的 `weight_loader`：理解 GQA（如 Qwen3-0.6B 的 16 Q heads / 8 KV heads）在多卡 Tensor Parallel 下如何按 `q` / `k` / `v` 偏移切分权重。
    4. `Sampler`：使用 `probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)` 实现 Gumbel-Max Trick 采样。
* **模块挖空后的代码结构**：
  * 详见 `nanovllm/layers/attention.py`（Task 5.1 ~ 5.2）、`nanovllm/layers/linear.py`（Task 5.3 ~ 5.4）及 `nanovllm/layers/sampler.py`（Task 5.5）。

### Level 6：`LLMEngine` 端到端离线推理闭环 (`nanovllm/engine/llm_engine.py`)

* **你要学习什么**：
  * 参考 [Context7 nano-vllm API 文档](https://context7.com/geeeekexplorer/nano-vllm)，将前面 5 关实现的组件组装为完整的 `LLMEngine`，理解 `add_request -> while not is_finished(): step() -> decode` 的完整生命周期。
* **模块挖空后的代码结构**：
  ```python
  def add_request(self, prompt: str | list[int], sampling_params: SamplingParams) -> None:
      # TODO [Level 6 - Task 6.1]: 编码字符串 prompt，封装为 Sequence 并加入 scheduler
      raise NotImplementedError("TODO: 请实现 LLMEngine.add_request")

  def step(self) -> tuple[list[tuple[int, list[int]]], int]:
      # TODO [Level 6 - Task 6.2]: 依次调用 scheduler.schedule() -> step_executor -> scheduler.postprocess()
      raise NotImplementedError("TODO: 请实现 LLMEngine.step")

  def generate(self, prompts, sampling_params) -> list[dict]:
      # TODO [Level 6 - Task 6.3]: 驱动主循环直至所有请求完成，按 seq_id 排序返回解码结果
      raise NotImplementedError("TODO: 请实现 LLMEngine.generate")
  ```

## 四、 进阶拓展（结合 InfiniTensor/llaisys 与 vLLM Ascend 实战）

当你跑通全部 6 个关卡的单元测试后，可以继续在当前代码仓上完成以下 2 个与你日常工作直接挂钩的进阶实验：

1. **对接真实 Qwen3-0.6B 权重或 Ascend NPU**：在 `LLMEngine` 中将 `step_executor` 切换为真实的 `ModelRunner.run`，加载 HuggingFace `Qwen/Qwen3-0.6B` 权重（参考 [GeeeekExplorer/nano-vllm README](https://github.com/GeeeekExplorer/nano-vllm)），对比 `enforce_eager=True` 与 `CUDAGraph` / `ACLGraph` 捕获模式下的单步延迟。
2. **对照 [InfiniTensor/llaisys](https://github.com/InfiniTensor/llaisys) 与 [caomaolufei/AIInfraGuide](https://github.com/caomaolufei/AIInfraGuide) 下沉算子层**：将 `nanovllm/layers/attention.py` 中的 `store_kvcache` 替换为 Triton Kernel 或 Ascend C / PyTorch Custom Op，体会 Python 控制面零拷贝传递 `slot_mapping` 指针给底层算子的完整链路。
