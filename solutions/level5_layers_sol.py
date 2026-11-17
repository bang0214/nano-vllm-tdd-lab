"""Level 5 参考答案: store_kvcache, Attention._gather_paged_kv, Column/QKVParallelLinear, Sampler"""
from nanovllm.utils.tensor_compat import torch


def store_kvcache(
    key,
    value,
    k_cache,
    v_cache,
    slot_mapping,
) -> None:
    if slot_mapping is None:
        return
    flat_k = k_cache.view(-1, k_cache.size(-2), k_cache.size(-1))
    flat_v = v_cache.view(-1, v_cache.size(-2), v_cache.size(-1))
    valid_mask = slot_mapping >= 0
    slots = slot_mapping[valid_mask].long()
    flat_k[slots] = key[valid_mask]
    flat_v[slots] = value[valid_mask]


def gather_paged_kv(self, block_table, context_len: int):
    block_size = self.k_cache.size(1)
    k_list, v_list = [], []
    for pos in range(context_len):
        block_idx = pos // block_size
        block_offset = pos % block_size
        phys_block = int(block_table[block_idx].item())
        k_list.append(self.k_cache[phys_block, block_offset])
        v_list.append(self.v_cache[phys_block, block_offset])
    return torch.stack(k_list, dim=0), torch.stack(v_list, dim=0)


def column_parallel_weight_loader(self, param, loaded_weight):
    param_data = param.data
    shard_size = param_data.size(self.tp_dim)
    start_idx = self.tp_rank * shard_size
    loaded_shard = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
    assert param_data.size() == loaded_shard.size()
    param_data.copy_(loaded_shard)


def qkv_parallel_weight_loader(self, param, loaded_weight, loaded_shard_id: str):
    param_data = param.data
    assert loaded_shard_id in ["q", "k", "v"]
    if loaded_shard_id == "q":
        shard_size = self.num_heads * self.head_size
        shard_offset = 0
    elif loaded_shard_id == "k":
        shard_size = self.num_kv_heads * self.head_size
        shard_offset = self.num_heads * self.head_size
    else:
        shard_size = self.num_kv_heads * self.head_size
        shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
    param_slice = param_data.narrow(self.tp_dim, shard_offset, shard_size)
    loaded_shard = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
    assert param_slice.size() == loaded_shard.size()
    param_slice.copy_(loaded_shard)


def sampler_forward(self, logits, temperatures):
    greedy_tokens = logits.argmax(dim=-1)
    if torch.all(temperatures == 0):
        return greedy_tokens
    safe_temp = torch.clamp(temperatures, min=1e-5).unsqueeze(1)
    scaled_logits = logits.float() / safe_temp
    probs = torch.softmax(scaled_logits, dim=-1)
    q = torch.empty_like(probs).exponential_(1)
    sampled_tokens = probs.div_(q).argmax(dim=-1)
    return torch.where(temperatures == 0, greedy_tokens, sampled_tokens)
