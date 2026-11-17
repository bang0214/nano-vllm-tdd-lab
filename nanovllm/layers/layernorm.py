from nanovllm.utils.tensor_compat import torch, nn


class RMSNorm(nn.Module):
    """RMSNorm 归一化层 (参考 https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/layernorm.py)"""
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x, residual=None):
        orig_dtype = x.dtype
        if residual is not None:
            x = x.float() + residual.float()
            residual = x.to(orig_dtype)
        else:
            x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        x = x.to(orig_dtype) * self.weight
        return (x, residual) if residual is not None else x
