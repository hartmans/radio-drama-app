"""Build-time compatibility patch for pinned ZONOS3 on consumer Blackwell.

FlashInfer FA2 requires head dimensions divisible by 64. Zero-padding Q/K/V
preserves attention at the ORIGINAL softmax scale; trim the output afterwards.
Keep padded KV resident (not a per-forward cache copy), account for its bytes,
and retain upstream paged batching and CUDA graph capture. No SDPA fallback.
"""
from pathlib import Path

ROOT = Path('/opt/ZONOS3-Mini/servers/sgl/src/zonos3_sgl')


def replace(path, old, new):
    target = ROOT / path
    source = target.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f'Pinned upstream source changed: {path}: {old!r}')
    target.write_text(source.replace(old, new))


helper = '''\n\ndef attention_storage_dim(head_dim: int) -> int:
    # SM120 cannot execute upstream FA3; its FA2 prefill needs >=64 lanes.
    import torch
    return 64 if head_dim == 32 and torch.cuda.get_device_capability()[0] == 12 else head_dim
'''
with (ROOT / 'utils/arch.py').open('a') as stream:
    stream.write(helper)

for path in ['kvcache/__init__.py', 'engine/engine.py', 'attention/fi.py']:
    target = ROOT / path
    source = target.read_text()
    source = source.replace('from __future__ import annotations\n', 'from __future__ import annotations\n\nfrom zonos3_sgl.utils.arch import attention_storage_dim\n', 1)
    target.write_text(source)

replace('kvcache/__init__.py', 'head_dim=model_config.head_dim,', 'head_dim=attention_storage_dim(model_config.head_dim),')
replace('engine/engine.py', '* self.model_config.head_dim\n', '* attention_storage_dim(self.model_config.head_dim)\n')
replace('attention/fi.py', 'head_dim=self.config.head_dim,', 'head_dim=attention_storage_dim(self.config.head_dim),')
replace('attention/fi.py', '        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)', '''        original_dim = q.shape[-1]
        storage_dim = attention_storage_dim(original_dim)
        if storage_dim != original_dim:
            q = torch.nn.functional.pad(q, (0, storage_dim - original_dim))
            k = torch.nn.functional.pad(k.reshape(-1, self.kv_head_local, original_dim), (0, storage_dim - original_dim)).flatten(1)
            v = torch.nn.functional.pad(v.reshape(-1, self.kv_head_local, original_dim), (0, storage_dim - original_dim)).flatten(1)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)''')
replace('attention/fi.py', '        return output\n', '        return output[..., :original_dim].contiguous()\n')

# Upstream's GDN prefill graph unconditionally constructs FA3 metadata even
# when auto selected FI. Give each captured layout its own planned FA2 wrapper
# and persistent indices, updated by the graph from the dynamic page table.
replace('engine/prefill_graph.py', 'from zonos3_sgl.attention.fa import FAMetadata', '''from zonos3_sgl.attention.fa import FAMetadata
from zonos3_sgl.attention.fi import FlashInferBackend, FIMetadata
from zonos3_sgl.utils.arch import attention_storage_dim''')
replace('engine/prefill_graph.py', '    tensors: tuple[torch.Tensor, ...]', '''    tensors: tuple[torch.Tensor, ...]
    resources: tuple[object, ...] = ()''')
replace('engine/prefill_graph.py', '        b = len(key)\n', '''        b = len(key)
        fi_metadata = None
        backend = self.ctx.attn_backend
        if isinstance(backend, FlashInferBackend):
            from flashinfer import BatchPrefillWithPagedKVCacheWrapper
            cpu_indptr = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0).to(torch.int32)
            indices = torch.empty(rows, dtype=torch.int32, device=device)
            last_page_len = torch.ones(b, dtype=torch.int32)
            wrapper = BatchPrefillWithPagedKVCacheWrapper(
                backend.float_workspace_buffer, kv_layout="NHD", backend="fa2")
            wrapper.plan(
                qo_indptr=cpu_indptr, paged_kv_indptr=cpu_indptr,
                paged_kv_indices=indices, paged_kv_last_page_len=last_page_len,
                num_qo_heads=backend.qo_head_local, num_kv_heads=backend.kv_head_local,
                head_dim_qk=attention_storage_dim(backend.config.head_dim),
                page_size=1, pos_encoding_mode="NONE", causal=True,
                q_data_type=self.x.dtype, kv_data_type=backend.kvcache.dtype,
                sm_scale=backend.config.head_dim ** -0.5)
            fi_metadata = FIMetadata(
                positions=positions, cu_seqlens_q_cpu=cpu_indptr,
                cu_seqlens_k_cpu=cpu_indptr, cu_seqlens_q_gpu=cu_seqlens,
                indices=indices, last_page_len_cpu=last_page_len,
                num_qo_heads=backend.qo_head_local, num_kv_heads=backend.kv_head_local,
                head_dim=attention_storage_dim(backend.config.head_dim), page_size=1,
                pos_encoding_mode="NONE", seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32),
                dtype=backend.kvcache.dtype, wrapper=wrapper, initialized=True,
                sm_scale=backend.config.head_dim ** -0.5)
''')
replace('engine/prefill_graph.py', '            batch.gdn_prefill = PrefillInputs(layout=layout, slots=slots, lengths=real)', '''            if fi_metadata is not None:
                fi_metadata.indices.copy_(batch.out_loc)
                batch.attn_metadata = fi_metadata
            batch.gdn_prefill = PrefillInputs(layout=layout, slots=slots, lengths=real)''')
replace('engine/prefill_graph.py', '_Graph(graph=graph, layout=layout, tensors=static)', '_Graph(graph=graph, layout=layout, tensors=static, resources=(fi_metadata,))')
