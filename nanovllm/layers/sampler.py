"""
Level 5C: Sampler 温度缩放与 Gumbel-Max Trick 采样器
参考实现: https://github.com/GeeeekExplorer/nano-vllm/blob/main/nanovllm/layers/sampler.py
核心数学原理:
  - 当 temperature == 0 时退化为贪心采样 (argmax)。
  - 当 temperature > 0 时，先计算概率 probs = softmax(logits / temperature)，
    再利用指数分布随机变量 exponential_(1) 实现无偏多项式采样：
    argmax(probs / Exp(1)) 等价于以 probs 为概率分布进行随机抽样（即 Gumbel-Max Trick 的等价形式）。
"""
from nanovllm.utils.tensor_compat import torch, nn


class Sampler(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, temperatures):
        # =====================================================================
        # TODO [Level 5 - Task 5.5]: 实现支持 Greedy (temp=0) 与温度采样的 Sampler
        # 提示:
        # 1. logits 形状为 [batch_size, vocab_size]，temperatures 形状为 [batch_size]
        # 2. 计算贪心结果: greedy_tokens = logits.argmax(dim=-1)
        # 3. 若所有 temperatures 均为 0 (torch.all(temperatures == 0))，直接返回 greedy_tokens
        # 4. 对于温度采样:
        #    - 将 temperatures 限制一个最小正数防止除零 (如 safe_temp = torch.clamp(temperatures, min=1e-5).unsqueeze(1))
        #    - scaled_logits = logits.float() / safe_temp
        #    - probs = torch.softmax(scaled_logits, dim=-1)
        #    - 生成指数分布噪声: q = torch.empty_like(probs).exponential_(1)
        #    - sampled_tokens = probs.div_(q).argmax(dim=-1)
        # 5. 使用 torch.where(temperatures == 0, greedy_tokens, sampled_tokens) 兼容混合 batch 并返回
        # =====================================================================
        raise NotImplementedError("TODO: 请实现 Sampler.forward")
