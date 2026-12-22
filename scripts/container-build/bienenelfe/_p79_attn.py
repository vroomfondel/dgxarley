# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
# Modified: dgxarley p79 shipped as srt/layers/attention/bienenelfe_sparse_attn.py; the runtime/scratch handling follows
# the plugin's kernels/vllm_backend.py (Block8Impl._forward_compressed). License text: LICENSE.aleph-alpha next to this file.
# mypy: ignore-errors
"""SGLang adapter of the Bienenelfe sparse-attention kernels: scratch arena, runtime cache, batch-to-kernel metadata.

`SparseAdapter.attend` takes tensors only (no forward batch), so the GPU test drives it directly. `kernel_indexed_attend`
binds it to SGLang's forward batch (called from the model's `_indexed_attend`).

CUDA graphs: the plugin graph-captures only uniform single-token decode (`UNIFORM_SINGLE_TOKEN_DECODE`); prefill plans its
kernels from host-side query starts. Here too: decode is one device-only call chain (no host sync, arena views, runtimes
keyed by row count, metadata from device tensors) and can be captured; prefill must stay eager.
"""

import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import torch
from sglang.srt.layers.attention.bienenelfe_kernels import serving_compressed as sc
from sglang.srt.layers.attention.bienenelfe_kernels.sparse_decode import split_capacity, workspace_shapes
from sglang.srt.layers.attention.bienenelfe_sparse_layout import (
    GROUP_HEADS,
    SparseGeometry,
    block_table,
    check_geometry,
    num_pages,
    prefill_span,
    query_starts_from_counts,
)

logger = logging.getLogger(__name__)

OWNER = "sglang"
DECODE_RUNTIMES = 64
PREFILL_RUNTIMES = 4


class SparseStep:
    """Per-forward state: the first sparse layer fills `bounds`, the latest indexer's pool is carried to its consumers."""

    def __init__(self) -> None:
        self.bounds: List[torch.Tensor] = []
        self.pool: Optional[torch.Tensor] = None


class SparseAdapter:
    def __init__(
        self,
        geometry: SparseGeometry,
        device: torch.device,
        max_decode_rows: int,
        max_prefill_rows: int,
        context_limit: int,
    ) -> None:
        check_geometry(geometry)
        self.geometry = geometry
        self.device = device
        self.max_decode_rows = max_decode_rows
        self.max_prefill_rows = max_prefill_rows
        self.decode_span = context_limit
        self.prefill_span_limit = prefill_span(context_limit)
        self.runtimes: Dict[bool, "OrderedDict[tuple, sc.ServingCompressedLayer]"] = {
            True: OrderedDict(),
            False: OrderedDict(),
        }
        self._decode_workspace: Optional[Tuple[torch.Tensor, ...]] = None
        self._arenas: Dict[bool, Tuple[dict, torch.Tensor]] = {}

    def reserve(self) -> None:
        """Allocate both arenas, the decode attention scratch and build the CUDA extensions (before the first request)."""
        from sglang.srt.layers.attention.bienenelfe_kernels.nvfp4_attention import native

        self._arena(True)
        self._arena(False)
        self._attention_workspace()
        native()

    def _arena(self, decode: bool) -> Tuple[dict, torch.Tensor]:
        if decode not in self._arenas:
            rows, span = (
                (self.max_decode_rows, self.decode_span) if decode else (self.max_prefill_rows, self.prefill_span_limit)
            )
            g = self.geometry
            scratch = sc.routing_workspace(self.device, OWNER, rows, span, g.topk, decode, g.pool_tokens)
            pool = sc.source_pool(self.device, OWNER, decode, rows, g.pool_tokens)
            self._arenas[decode] = (scratch, pool)
        return self._arenas[decode]

    def _attention_workspace(self) -> Tuple[torch.Tensor, ...]:
        if self._decode_workspace is None:
            splits = split_capacity(sc.route_width(self.geometry.topk))
            self._decode_workspace = tuple(
                torch.empty(shape, device=self.device, dtype=torch.float32)
                for shape in workspace_shapes(self.max_decode_rows, splits, self.geometry.kv_heads)
            )
        return self._decode_workspace

    def runtime(
        self, cache, table: torch.Tensor, count: int, span: int, decode: bool, allow_staging: bool = False
    ) -> "sc.ServingCompressedLayer":
        limit = self.max_decode_rows if decode else self.max_prefill_rows
        if count > limit:
            raise ValueError(f"{count} {'decode' if decode else 'prefill'} rows exceed the arena of {limit} rows")
        span = self.decode_span if decode else max(prefill_span(span), 16384)
        key = (count, span, cache.storage.data_ptr())
        runtimes = self.runtimes[decode]
        runtime = runtimes.get(key)
        if runtime is None:
            scratch, source_pool = self._arena(decode)
            runtime = sc.ServingCompressedLayer(
                cache,
                table,
                count,
                span,
                self.geometry.topk,
                decode,
                scratch=scratch,
                source_pool=source_pool,
                allow_staging=allow_staging,
                pool_tokens=self.geometry.pool_tokens,
            )
            runtimes[key] = runtime
            while len(runtimes) > (DECODE_RUNTIMES if decode else PREFILL_RUNTIMES):
                runtimes.popitem(last=False)
        runtimes.move_to_end(key)
        runtime.table = table
        return runtime

    def attend(
        self,
        step: SparseStep,
        cache,
        q: torch.Tensor,
        table: torch.Tensor,
        cu: torch.Tensor,
        ends: torch.Tensor,
        out: torch.Tensor,
        *,
        decode: bool,
        is_pool_source: bool,
        query_starts: Tuple[int, ...] = (),
        min_context: int = 0,
        max_seq_len: int = 0,
        route_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Route every query row and attend; q and out are [rows, q_heads * 128] BF16, out is written.

        route_q [rows, 12 * 128] replaces the first 12 heads of q for routing (tensor parallelism).
        """
        rows = q.shape[0]
        g = self.geometry
        q4 = q.view(rows, 1, g.q_heads, g.head_dim)
        out4 = out.view(rows, 1, g.q_heads, g.head_dim)
        routed = {} if route_q is None else {"route_q": route_q.view(rows, 1, GROUP_HEADS, g.head_dim)}
        runtime = self.runtime(cache, table, rows, max_seq_len, decode)
        role = "source" if is_pool_source else "reindex"
        if not is_pool_source and step.pool is None:
            raise RuntimeError("reindexer layer ran before any indexer layer of this step")
        runtime.run(
            q4,
            cu,
            ends,
            role=role,
            pool=None if is_pool_source else step.pool,
            out=out4,
            attention_workspace=self._attention_workspace() if decode else None,
            bounds=step.bounds,
            query_starts=query_starts,
            min_context=min_context,
            **routed,
        )
        if is_pool_source:
            step.pool = runtime.pool
        return out


def warmup(adapter: SparseAdapter, cache, prefill_rows: int = 256, routed: bool = False) -> None:
    """Run decode and prefill steps on a scratch cache so every CuTe executable is compiled before serving."""
    device = adapter.device
    g = adapter.geometry
    width = num_pages(adapter.decode_span)
    spans = sorted({prefill_span(c) for c in (4096, 20000, 40000, 80000, 160000) if c <= adapter.decode_span} | {16384})
    for decode, rows, context in [(True, 1, 4096)] + [(False, prefill_rows, span) for span in spans]:
        pages = min(num_pages(context), cache.storage.shape[0] - 1)
        table = torch.zeros(1, width, device=device, dtype=torch.int32)
        table[0, :pages] = torch.arange(1, pages + 1, device=device, dtype=torch.int32)
        q = torch.randn(rows, g.q_heads * g.head_dim, device=device, dtype=torch.bfloat16)
        out = torch.empty_like(q)
        # The same contiguous layout as in serving: the CuTe executables are keyed by strides.
        route_q = torch.randn(rows, GROUP_HEADS * g.head_dim, device=device, dtype=torch.bfloat16) if routed else None
        cu = (
            torch.arange(rows + 1, device=device, dtype=torch.int32)
            if decode
            else torch.tensor([0, rows], device=device, dtype=torch.int32)
        )
        ends = torch.tensor([context], device=device, dtype=torch.int32)
        step = SparseStep()
        for is_source in (True, False):
            adapter.attend(
                step,
                cache,
                q,
                table,
                cu,
                ends,
                out,
                decode=decode,
                is_pool_source=is_source,
                query_starts=() if decode else (0, rows),
                max_seq_len=context,
                route_q=route_q,
            )
    torch.cuda.synchronize()


_STEPS: Dict[str, object] = {"layer": -1, "step": None, "meta": None}


def _step_for(layer_id: int) -> SparseStep:
    """Layer ids ascend inside one forward, so a non-ascending id starts a new step (graph replays reuse the batch object)."""
    if layer_id <= _STEPS["layer"] or _STEPS["step"] is None:
        _STEPS["step"] = SparseStep()
        _STEPS["meta"] = None
    _STEPS["layer"] = layer_id
    return _STEPS["step"]


def _batch_meta(batch, q: torch.Tensor, n: int, adapter):
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool

    decode = batch.forward_mode.is_decode()
    if decode:
        counts = [1] * n
    elif batch.forward_mode.is_extend():
        counts = [int(c) for c in batch.extend_seq_lens_cpu]
    else:
        raise NotImplementedError(f"Bienenelfe sparse kernels serve decode and extend, not {batch.forward_mode}")
    requests = len(counts)
    seq_lens = batch.seq_lens[:requests]
    seq_lens_cpu = [int(s) for s in seq_lens.tolist()]
    max_seq = max(seq_lens_cpu)
    table = block_table(
        get_req_to_token_pool().req_to_token,
        batch.req_pool_indices[:requests],
        num_pages(adapter.decode_span),
        seq_lens,
    )
    starts = query_starts_from_counts(counts)
    cu = torch.tensor(starts, device=q.device, dtype=torch.int32)
    ends = seq_lens.to(torch.int32)
    min_context = 0 if decode else min(s - c + 1 for s, c in zip(seq_lens_cpu, counts))
    return decode, table, cu, ends, starts, min_context, max_seq


def kernel_indexed_attend(
    attn,
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    out: torch.Tensor,
    batch,
    route_q: Optional[torch.Tensor] = None,
    route_k: Optional[torch.Tensor] = None,
) -> None:
    """Drop-in for the model's `_indexed_attend`: write K/V (producer layers), route, attend."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc, unwrap_write_loc
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    out.zero_()
    kv_pool = get_token_to_kv_pool()
    pool = getattr(kv_pool, "full_kv_pool", kv_pool)
    mapping = getattr(kv_pool, "layers_mapping", None)
    index_of = (lambda layer: mapping[layer][0]) if mapping is not None else (lambda layer: layer)
    if pool.routed != (route_q is not None):
        raise ValueError(f"Bienenelfe sparse pool routed={pool.routed} does not match the model's routing heads")
    non_padded = getattr(batch, "global_num_token_non_padded_cpu", None)
    n = q.shape[0] if non_padded is None else min(q.shape[0], int(non_padded))
    if n == 0:
        return
    if k is not None:
        loc, _, full_loc = unwrap_write_loc(KVWriteLoc.for_batch(batch))
        slots = (full_loc if full_loc is not None else loc)[:n]
        g = pool.sparse_geometry
        pool.write(
            index_of(attn.layer_id),
            k[:n].view(n, g.kv_heads, g.head_dim).contiguous(),
            v[:n].view(n, g.kv_heads, g.head_dim).contiguous(),
            slots,
            route_k=None if route_k is None else route_k[:n].contiguous(),
        )
    adapter = pool.adapter()
    step = _step_for(attn.layer_id)
    if _STEPS["meta"] is None:
        _STEPS["meta"] = _batch_meta(batch, q, n, adapter)
    decode, table, cu, ends, starts, min_context, max_seq = _STEPS["meta"]
    adapter.attend(
        step,
        pool.cache(index_of(attn.kv_source)),
        q[:n],
        table,
        cu,
        ends,
        out[:n],
        decode=decode,
        is_pool_source=attn.is_pool_source,
        query_starts=() if decode else starts,
        min_context=min_context,
        max_seq_len=max_seq,
        route_q=None if route_q is None else route_q[:n],
    )


__all__ = ["SparseAdapter", "SparseStep", "kernel_indexed_attend", "warmup", "GROUP_HEADS"]
