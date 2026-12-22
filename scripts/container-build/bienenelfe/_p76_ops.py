# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
# SPDX-FileCopyrightText: Copyright 2026 The HuggingFace Inc. team
# Modified: plain-torch SGLang port of the Bienenelfe 1.1 routing and sparse-attention selection (dgxarley p76).
# Derived from aleph_alpha_inference/routing.py (router semantics) and the Transformers modular_bienenelfe1_1.py
# (NVFP4 rounding, indexer, selector). License text: LICENSE.aleph-alpha next to this file.
# Shipped into SGLang as srt/models/bienenelfe1_1_ops.py; torch-only so the CPU tests import it directly.

from typing import NamedTuple

import torch
from torch import nn

ROUTER_BIAS_CKPT = ".moe.router.expert_bias"
ROUTER_BIAS_PARAM = ".mlp.gate.e_score_correction_bias"
NVFP4_BLOCK = 16
QUERY_BLOCK = 64


class SparseSpec(NamedTuple):
    topk: int
    pool_size: int
    compression: int
    num_local: int
    num_sink: int
    num_index_heads: int
    head_dim: int

    @property
    def budget(self) -> int:
        return self.topk + self.num_sink + self.num_local

    @property
    def head_weight(self) -> float:
        return float(self.head_dim**-0.5 / self.num_index_heads)


def checkpoint_param_name(name: str) -> str:
    return name.replace(ROUTER_BIAS_CKPT, ROUTER_BIAS_PARAM)


def tp_heads(num_heads: int, num_kv_heads: int, tp_size: int) -> tuple[int, int]:
    """Query and KV heads of one attention tensor-parallel rank."""
    if tp_size == 1:
        return num_heads, num_kv_heads
    if num_kv_heads % tp_size or num_heads % num_kv_heads or num_kv_heads // tp_size not in (2, 4):
        raise ValueError(
            f"Bienenelfe attention needs 2 or 4 KV heads per rank; {num_heads} query and {num_kv_heads} KV heads "
            f"do not split that way at tensor parallel size {tp_size}"
        )
    return num_heads // tp_size, num_kv_heads // tp_size


class RouteProjection(nn.Module):
    """Routing heads of KV head 0, projected by every tensor-parallel rank from a copy of the q/k_proj rows."""

    loaded: set[str]

    def __init__(self, hidden_size: int, query_rows: int, key_rows: int) -> None:
        super().__init__()
        self.query_rows = query_rows
        self.key_rows = key_rows
        self.weight = nn.Parameter(
            torch.empty(query_rows + key_rows, hidden_size, dtype=torch.get_default_dtype()), requires_grad=False
        )
        self.loaded = set()

    @property
    def expected(self) -> set[str]:
        return {"q", "k"} if self.key_rows else {"q"}

    def load(self, kind: str, weight: torch.Tensor) -> None:
        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"Bienenelfe routing heads need unquantized attention projections, got {weight.dtype}")
        start, rows = (0, self.query_rows) if kind == "q" else (self.query_rows, self.key_rows)
        if rows:
            self.weight.data[start : start + rows].copy_(weight[:rows])
            self.loaded.add(kind)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        route = torch.nn.functional.linear(hidden_states, self.weight)
        if not self.key_rows:
            return route, None
        return route[:, : self.query_rows].contiguous(), route[:, self.query_rows :].contiguous()


def nvfp4_fake_quantize(x: torch.Tensor) -> torch.Tensor:
    blocks = x.float().reshape(*x.shape[:-1], -1, NVFP4_BLOCK)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    scaled = blocks / scale
    magnitude = scaled.abs().clamp(max=6)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    rounded = torch.round(magnitude / step) * step
    result: torch.Tensor = (rounded.copysign(scaled) * scale).reshape(x.shape).to(x.dtype)
    return result


def sigmoid_logit_add_topk(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    topk: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = gating_output.float()
    scores = logits + e_score_correction_bias.float()
    ids = torch.sort(scores, dim=-1, descending=True, stable=True)[1][:, :topk]
    weights = torch.sigmoid(logits.gather(1, ids))
    if renormalize:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return weights, ids.to(torch.int32)


def bienenelfe_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    e_score_correction_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return sigmoid_logit_add_topk(gating_output, e_score_correction_bias, topk, renormalize)


def stable_topk_indices(scores: torch.Tensor, budget: int) -> torch.Tensor:
    k = min(budget, scores.shape[-1])
    top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
    return indices[..., :k].masked_fill(top_scores[..., :k] == float("-inf"), -1)


def head_scores(q: torch.Tensor, keys: torch.Tensor, head_weight: float) -> torch.Tensor:
    total = torch.zeros(q.shape[0], keys.shape[0], dtype=torch.float32, device=q.device)
    for head in range(q.shape[1]):
        total += (q[:, head] @ keys.T).relu_()
    return total * head_weight


def block_summaries(k0: torch.Tensor, compression: int) -> torch.Tensor:
    pad = (-k0.shape[0]) % compression
    groups = torch.nn.functional.pad(k0.float(), (0, 0, 0, pad))
    return nvfp4_fake_quantize(groups.reshape(-1, compression, k0.shape[1]).mean(dim=1))


def select_pool(q: torch.Tensor, summaries: torch.Tensor, lengths: torch.Tensor, spec: SparseSpec) -> torch.Tensor:
    group = spec.compression
    scores = head_scores(q, summaries, spec.head_weight)
    blocks = torch.arange(summaries.shape[0], device=q.device)
    scores = scores.masked_fill(blocks >= (lengths // group)[:, None], 0)
    scores = scores.masked_fill(blocks >= ((lengths + group - 1) // group)[:, None], float("-inf"))
    chosen = stable_topk_indices(scores, spec.pool_size // group)
    num_blocks = summaries.shape[0]
    mask = torch.zeros(q.shape[0], num_blocks + 1, dtype=torch.bool, device=q.device)
    mask.scatter_(1, chosen.masked_fill(chosen < 0, num_blocks), True)
    return mask[:, :num_blocks]


def select_tokens(
    q: torch.Tensor,
    keys: torch.Tensor,
    lengths: torch.Tensor,
    pool: torch.Tensor | None,
    spec: SparseSpec,
) -> torch.Tensor:
    total = keys.shape[0]
    scores = head_scores(q, keys, spec.head_weight)
    positions = torch.arange(total, device=q.device)
    if pool is not None:
        in_pool = pool.repeat_interleave(spec.compression, dim=1)[:, :total]
        scores = scores.masked_fill(~in_pool & (lengths > spec.budget)[:, None], float("-inf"))
    mandatory = (positions < spec.num_sink) | (positions >= (lengths - spec.num_local)[:, None])
    scores = scores.masked_fill(mandatory, float("inf"))
    scores = scores.masked_fill(positions >= lengths[:, None], float("-inf"))
    return stable_topk_indices(scores, spec.budget)


def dense_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, first_position: int, scaling: float
) -> torch.Tensor:
    num_q, num_heads, head_dim = q.shape
    num_kv = k.shape[1]
    groups = num_heads // num_kv
    positions = torch.arange(k.shape[0], device=q.device)
    out = torch.empty(num_q, num_heads * head_dim, dtype=q.dtype, device=q.device)
    for start in range(0, num_q, 4 * QUERY_BLOCK):
        stop = min(start + 4 * QUERY_BLOCK, num_q)
        qg = q[start:stop].view(stop - start, num_kv, groups, head_dim)
        scores = torch.einsum("qkgd,lkd->qkgl", qg, k) * scaling
        limit = first_position + torch.arange(start, stop, device=q.device)
        scores = scores.masked_fill(positions[None, None, None, :] > limit[:, None, None, None], float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out[start:stop] = torch.einsum("qkgl,lkd->qkgd", probs, v).reshape(stop - start, num_heads * head_dim)
    return out


def gathered_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, scaling: float
) -> torch.Tensor:
    num_q, num_heads, head_dim = q.shape
    num_kv = k.shape[1]
    groups = num_heads // num_kv
    safe = indices.clamp_min(0)
    kk = k[safe]
    vv = v[safe]
    qg = q.view(num_q, num_kv, groups, head_dim)
    scores = torch.einsum("qkgd,qbkd->qkgb", qg, kk) * scaling
    scores = scores.masked_fill((indices < 0)[:, None, None, :], float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.einsum("qkgb,qbkd->qkgd", probs, vv).reshape(num_q, num_heads * head_dim)


class Selection(NamedTuple):
    q_index: torch.Tensor
    k_index: torch.Tensor
    summaries: torch.Tensor | None
    carried: torch.Tensor | None
    pool_out: torch.Tensor | None


def prepare_selection(
    q: torch.Tensor,
    k_raw: torch.Tensor,
    spec: SparseSpec,
    is_pool_source: bool,
    pool_in: torch.Tensor | None,
    route_q: torch.Tensor | None = None,
    route_k: torch.Tensor | None = None,
) -> Selection:
    total = k_raw.shape[0]
    q_index = nvfp4_fake_quantize(q[:, : spec.num_index_heads] if route_q is None else route_q).float()
    k0 = k_raw[:, 0] if route_k is None else route_k
    k_index = nvfp4_fake_quantize(k0).float()
    summaries = block_summaries(k0, spec.compression) if is_pool_source and total > spec.pool_size else None
    carried = None if is_pool_source else pool_in
    pool_out = (
        torch.zeros(q.shape[0], summaries.shape[0], dtype=torch.bool, device=q.device)
        if summaries is not None
        else carried
    )
    return Selection(q_index, k_index, summaries, carried, pool_out)


def select_block(sel: Selection, start: int, stop: int, first_position: int, spec: SparseSpec) -> torch.Tensor:
    device = sel.q_index.device
    lengths = first_position + 1 + torch.arange(start, stop, device=device)
    q_block = sel.q_index[start:stop]
    if sel.summaries is not None:
        assert sel.pool_out is not None
        chosen = select_pool(q_block, sel.summaries, lengths, spec)
        sel.pool_out[start:stop] = chosen
        block_pool: torch.Tensor | None = chosen
    else:
        block_pool = None if sel.carried is None else sel.carried[start:stop]
    return select_tokens(q_block, sel.k_index, lengths, block_pool, spec)


def indexed_attention(
    q: torch.Tensor,
    k_raw: torch.Tensor,
    v_raw: torch.Tensor,
    first_position: int,
    spec: SparseSpec,
    scaling: float,
    is_pool_source: bool,
    pool_in: torch.Tensor | None,
    route_q: torch.Tensor | None = None,
    route_k: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """route_q [rows, index heads, D] and route_k [tokens, D] replace the first heads of q and k_raw when given."""
    num_q = q.shape[0]
    k_rounded = nvfp4_fake_quantize(k_raw)
    v_rounded = nvfp4_fake_quantize(v_raw)
    if k_raw.shape[0] <= spec.budget:
        return dense_attention(q, k_rounded, v_rounded, first_position, scaling), None

    sel = prepare_selection(q, k_raw, spec, is_pool_source, pool_in, route_q, route_k)
    out = torch.empty(num_q, q.shape[1] * q.shape[2], dtype=q.dtype, device=q.device)
    for start in range(0, num_q, QUERY_BLOCK):
        stop = min(start + QUERY_BLOCK, num_q)
        indices = select_block(sel, start, stop, first_position, spec)
        out[start:stop] = gathered_attention(q[start:stop], k_rounded, v_rounded, indices, scaling)
    return out, sel.pool_out
