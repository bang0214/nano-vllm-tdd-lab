"""
Level 5B: 张量并行线性层 (ColumnParallelLinear / RowParallelLinear / QKVParallelLinear)
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/linear.py
核心原理:
  - ColumnParallelLinear: 沿输出维度 (dim=0) 切分权重矩阵 Y = X @ [W_0, W_1]，各卡独立计算无需通信。
  - RowParallelLinear: 沿输入维度 (dim=1) 切分权重矩阵 Y = X_0 @ W_0 + X_1 @ W_1，前向后通过 all_reduce 求和。
  - QKVParallelLinear: 将 Q, K, V 三个投影矩阵拼接为一个大矩阵，支持 GQA 下按 rank 切分各自的 head 分片。
"""
from nanovllm.utils.tensor_compat import torch, nn, F


def divide(numerator: int, denominator: int) -> int:
    assert numerator % denominator == 0, f"{numerator} 无法被 {denominator} 整除"
    return numerator // denominator


def get_tp_rank_and_size(tp_rank: int | None = None, tp_size: int | None = None) -> tuple[int, int]:
    if tp_rank is not None and tp_size is not None:
        return tp_rank, tp_size
    return 0, 1


class LinearBase(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        tp_dim: int | None = None,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.tp_dim = tp_dim
        self.tp_rank, self.tp_size = get_tp_rank_and_size(tp_rank, tp_size)
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        self.weight.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_size))
            self.bias.weight_loader = self.weight_loader
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param, loaded_weight, *args):
        raise NotImplementedError


class ColumnParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        _, size = get_tp_rank_and_size(tp_rank, tp_size)
        super().__init__(input_size, divide(output_size, size), tp_dim=0, bias=bias, tp_rank=tp_rank, tp_size=tp_size)

    def weight_loader(self, param, loaded_weight):
        # =====================================================================
        # TODO [Level 5 - Task 5.3]: 实现列并行权重的分片加载 (沿 dim=0 切分)
        # 提示:
        # 1. param_data = param.data
        # 2. shard_size = param_data.size(self.tp_dim) (即当前 rank 分片在 tp_dim 上的大小)
        # 3. start_idx = self.tp_rank * shard_size
        # 4. 使用 loaded_weight.narrow(self.tp_dim, start_idx, shard_size) 切出当前 rank 的权重切片
        # 5. 将切出的权重复制到 param_data.copy_(...)
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 ColumnParallelLinear.weight_loader")

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        _, size = get_tp_rank_and_size(tp_rank, tp_size)
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, size)
        self.num_kv_heads = divide(total_num_kv_heads, size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias=bias, tp_rank=tp_rank, tp_size=tp_size)

    def weight_loader(self, param, loaded_weight, loaded_shard_id: str):
        # =====================================================================
        # TODO [Level 5 - Task 5.4]: 实现 QKV 合并权重按 'q' / 'k' / 'v' 偏移与 TP 分片加载
        # 提示:
        # 1. assert loaded_shard_id in ["q", "k", "v"]
        # 2. 计算当前 rank 中目标区域的大小 shard_size 与起始偏移 shard_offset:
        #    - 若 loaded_shard_id == "q":
        #        shard_size = self.num_heads * self.head_size
        #        shard_offset = 0
        #    - 若 loaded_shard_id == "k":
        #        shard_size = self.num_kv_heads * self.head_size
        #        shard_offset = self.num_heads * self.head_size
        #    - 若 loaded_shard_id == "v":
        #        shard_size = self.num_kv_heads * self.head_size
        #        shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
        # 3. 定位目标参数区域: param_slice = param.data.narrow(self.tp_dim, shard_offset, shard_size)
        # 4. 将完整 loaded_weight 沿 self.tp_dim 均分为 self.tp_size 份 (loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank])
        # 5. 将分片 copy_ 到 param_slice
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 QKVParallelLinear.weight_loader")


class RowParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ):
        _, size = get_tp_rank_and_size(tp_rank, tp_size)
        super().__init__(divide(input_size, size), output_size, tp_dim=1, bias=bias, tp_rank=tp_rank, tp_size=tp_size)

    def weight_loader(self, param, loaded_weight):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_shard = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        assert param_data.size() == loaded_shard.size()
        param_data.copy_(loaded_shard)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
