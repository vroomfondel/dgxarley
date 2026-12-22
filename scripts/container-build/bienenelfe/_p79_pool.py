# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
# Modified: dgxarley p79 shipped as srt/mem_cache/bienenelfe_sparse_pool.py; pool layout after the plugin's
# kernels/vllm_backend.py (one record per page) and SGLang's minimax_m3_nvfp4_pool.py (page-row slab). License text:
# LICENSE.aleph-alpha next to this file.
# mypy: ignore-errors
"""Full-attention KV pool of the Bienenelfe indexed layers: 128-token page records of the SummaryCache kernels.

Page-granular allocation (SGLang `--page-size 128`): a token slot is `page * 128 + offset`, which is exactly the slot
the kernels' `append` takes, and a request's block table is `req_to_token[:, ::128] // 128`. Only the layers that
produce K/V (kv_source_layers[l] == l) own storage; the other full layers read their source's pages.
"""

import logging
import os
from typing import Dict, List, Optional, Sequence

import torch
from sglang.srt.layers.attention.bienenelfe_kernels.summary_cache import SummaryCache
from sglang.srt.layers.attention.bienenelfe_sparse_layout import (
    GROUP_HEADS,
    PAGE,
    SparseGeometry,
    record_bytes,
    record_fields,
)
from sglang.srt.mem_cache.memory_pool import KVCache, unwrap_write_loc

logger = logging.getLogger(__name__)


class BienenelfeSparseKVPool(KVCache):
    def __init__(
        self,
        size: int,
        page_size: int,
        dtype: torch.dtype,
        layer_num: int,
        device: str,
        enable_memory_saver: bool,
        head_num: int,
        head_dim: int,
        producer_indices: Sequence[int],
        geometry: SparseGeometry,
        max_decode_rows: int,
        max_prefill_rows: int,
        context_limit: int,
        start_layer: Optional[int] = None,
        end_layer: Optional[int] = None,
        allocation_label: Optional[str] = None,
        **_ignored,
    ) -> None:
        if page_size != PAGE:
            raise ValueError(f"Bienenelfe sparse KV pool requires --page-size {PAGE}, got {page_size}")
        # head_num is per attention TP rank, geometry.kv_heads the model's total.
        total_kv_heads = geometry.kv_heads
        if head_num not in (2, 4) or head_dim != 128 or total_kv_heads % head_num:
            raise ValueError(
                f"Bienenelfe sparse KV pool requires 2 or 4 of {total_kv_heads} KV heads of 128 per rank, "
                f"got {head_num}x{head_dim}"
            )
        self.routed = head_num != total_kv_heads
        if self.routed:
            geometry = geometry._replace(kv_heads=head_num, q_heads=GROUP_HEADS * head_num)
        super().__init__(
            size,
            page_size,
            torch.uint8,
            layer_num,
            device,
            enable_memory_saver,
            start_layer,
            end_layer,
            allocation_label=allocation_label or "Bienenelfe sparse NVFP4",
        )
        self.source_dtype = dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.v_head_dim = head_dim
        self.producer_indices = tuple(producer_indices)
        self.sparse_geometry = geometry
        self._sizing = (max_decode_rows, max_prefill_rows, context_limit)
        self._adapter = None
        self._slot = {index: n for n, index in enumerate(self.producer_indices)}
        self.num_pages = -(-(size + page_size) // page_size)
        self.record_bytes = record_bytes(PAGE, head_num)
        self.slab = torch.zeros(
            (len(self.producer_indices), self.num_pages, self.record_bytes), dtype=torch.uint8, device=device
        )
        cache_dir = os.environ.get("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR")
        if cache_dir:
            os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(cache_dir, "torch_extensions"))
        self.caches: List[SummaryCache] = []
        for layer_slab in self.slab.unbind(0):
            self.caches.append(
                SummaryCache(
                    *(layer_slab[:, start : start + width] for start, width in record_fields(PAGE, head_num)),
                    page=PAGE,
                    heads=head_num,
                )
            )
        self._finalize_allocation_log(size)
        self.adapter().reserve()
        try:
            from sglang.srt.layers.attention.bienenelfe_sparse_attn import warmup

            warmup(self.adapter(), self.caches[0], routed=self.routed)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bienenelfe sparse kernel warmup failed, kernels compile on first use: %s", exc)

    def adapter(self):
        if self._adapter is None:
            from sglang.srt.layers.attention.bienenelfe_sparse_attn import SparseAdapter

            decode_rows, prefill_rows, context = self._sizing
            self._adapter = SparseAdapter(
                self.sparse_geometry, torch.device(self.device), decode_rows, prefill_rows, context
            )
        return self._adapter

    def cache(self, layer_index: int) -> SummaryCache:
        return self.caches[self._slot[layer_index]]

    def owns(self, layer_index: int) -> bool:
        return layer_index in self._slot

    def write(
        self,
        layer_index: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slots: torch.Tensor,
        route_k: Optional[torch.Tensor] = None,
    ) -> None:
        if self.routed and route_k is None:
            raise ValueError("Bienenelfe sparse pool with per-rank KV heads needs the routing key of KV head 0")
        self.cache(layer_index).append(k, v, slots.reshape(-1).to(torch.int64), route_k=route_k)

    def set_kv_buffer(
        self,
        layer,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        layer_id_override: Optional[int] = None,
    ) -> None:
        loc, _, owner_loc = unwrap_write_loc(loc_info)
        index = layer_id_override if layer_id_override is not None else layer.layer_id
        heads, dim = self.head_num, self.head_dim
        self.write(
            index,
            cache_k.reshape(-1, heads, dim).contiguous(),
            cache_v.reshape(-1, heads, dim).contiguous(),
            owner_loc if owner_loc is not None else loc,
        )

    def get_key_buffer(self, layer_id: int):
        raise NotImplementedError("Bienenelfe sparse pool stores NVFP4 page records; use cache()")

    def get_value_buffer(self, layer_id: int):
        raise NotImplementedError("Bienenelfe sparse pool stores NVFP4 page records; use cache()")

    def get_kv_buffer(self, layer_id: int):
        raise NotImplementedError("Bienenelfe sparse pool stores NVFP4 page records; use cache()")

    def get_kv_size_bytes(self) -> int:
        return int(self.slab.numel())

    def get_contiguous_buf_infos(self):
        raise NotImplementedError("Bienenelfe sparse pool has no host-offload (HiCache) support")

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor) -> None:
        raise NotImplementedError("Bienenelfe sparse pool does not support speculative KV moves")

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError("Bienenelfe sparse pool has no CPU offload")

    def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError("Bienenelfe sparse pool has no CPU offload")


def make_full_pool_class(
    hf_config,
    full_attention_layer_ids: Sequence[int],
    max_decode_rows: int,
    max_prefill_rows: int,
    context_limit: int,
):
    """Class (a partial of the pool) for SWAKVPool's `full_kv_pool_class`, with producer indices and sizing bound."""
    import functools

    kv_source_layers = list(hf_config.kv_source_layers)
    max_decode_rows = int(max_decode_rows) if max_decode_rows and max_decode_rows > 0 else 64
    max_prefill_rows = int(max_prefill_rows) if max_prefill_rows and max_prefill_rows > 0 else 8192
    producers: Dict[int, int] = {}
    for full_index, layer_id in enumerate(full_attention_layer_ids):
        if kv_source_layers[layer_id] == layer_id:
            producers[layer_id] = full_index
    geometry = SparseGeometry(
        topk=hf_config.index_topk,
        pool_tokens=hf_config.index_pool_size,
        compression=hf_config.index_compression,
        num_local=hf_config.index_num_local_tokens,
        num_sink=hf_config.index_num_sink_tokens,
        q_heads=hf_config.num_attention_heads,
        kv_heads=hf_config.num_key_value_heads,
        head_dim=hf_config.head_dim,
    )
    return functools.partial(
        BienenelfeSparseKVPool,
        producer_indices=tuple(producers.values()),
        geometry=geometry,
        max_decode_rows=max_decode_rows,
        max_prefill_rows=max_prefill_rows,
        context_limit=context_limit,
    )
