"""Real CUDA regression check: padded paged FA2 vs unpadded FP32 attention.

Run inside the built container with its Python; this is not an inference fallback.
Tests two unequal requests, GQA, nontrivial page indices and captured index updates.
"""
import json
import math
import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper, BatchDecodeWithPagedKVCacheWrapper


def main():
    torch.manual_seed(81)
    device = 'cuda'
    lengths = [65, 129]
    nq, nk, dim = 8, 4, 32
    total = sum(lengths)
    indptr = torch.tensor([0, lengths[0], total], dtype=torch.int32)
    indices = torch.randperm(total, device=device).to(torch.int32)
    last = torch.ones(2, dtype=torch.int32)
    q = torch.randn(total, nq, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(total, nk, dim, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    kp, vp = (torch.nn.functional.pad(x, (0, 32)).unsqueeze(1) for x in (k, v))
    qp = torch.nn.functional.pad(q, (0, 32))
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    prefill = BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout='NHD', backend='fa2')
    prefill.plan(qo_indptr=indptr, paged_kv_indptr=indptr, paged_kv_indices=indices,
                 paged_kv_last_page_len=last, num_qo_heads=nq, num_kv_heads=nk,
                 head_dim_qk=64, page_size=1, causal=True, q_data_type=q.dtype,
                 kv_data_type=k.dtype, sm_scale=dim ** -0.5)

    def reference(query, decode=False):
        result = []
        start = 0
        for b, length in enumerate(lengths):
            pages = indices[start:start + length].long()
            keys = k[pages].float().repeat_interleave(nq // nk, dim=1)
            values = v[pages].float().repeat_interleave(nq // nk, dim=1)
            queries = query[b:b+1] if decode else query[start:start + length]
            logits = torch.einsum('qhd,khd->hqk', queries.float(), keys) / math.sqrt(dim)
            if not decode:
                mask = torch.ones(length, length, device=device, dtype=torch.bool).triu(1)
                logits.masked_fill_(mask, -torch.inf)
            result.append(torch.einsum('hqk,khd->qhd', logits.softmax(-1), values))
            start += length
        return torch.cat(result)

    errors = {}
    def check(name, actual, expected):
        error = (actual.float() - expected).abs().max().item()
        assert torch.allclose(actual.float(), expected, atol=0.02, rtol=0.02), (name, error)
        errors[name] = error

    check('prefill', prefill.run(qp, (kp, vp))[..., :dim], reference(q))
    # Same indices storage, new values: exactly the dynamic input prefill graphs use.
    captured_indices = torch.empty_like(indices)
    captured_indices.copy_(indices)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices.copy_(captured_indices)
        output = prefill.run(qp, (kp, vp))
    captured_indices.copy_(indices.roll(17))
    graph.replay()
    torch.cuda.synchronize()
    check('prefill_graph_dynamic_pages', output[..., :dim], reference(q))

    decode = BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout='NHD')
    decode.plan(indptr=indptr, indices=indices, last_page_len=last, num_qo_heads=nq,
                num_kv_heads=nk, head_dim=64, page_size=1, data_type=k.dtype,
                q_data_type=q.dtype, sm_scale=dim ** -0.5)
    query = q[[0, lengths[0]]].contiguous()
    check('decode', decode.run(torch.nn.functional.pad(query, (0, 32)), (kp, vp))[..., :dim],
          reference(query, decode=True))
    print(json.dumps({'gpu': torch.cuda.get_device_name(), 'max_abs_errors': errors}, indent=2))


if __name__ == '__main__':
    main()
