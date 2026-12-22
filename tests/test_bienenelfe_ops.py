"""CPU tests for the Bienenelfe 1.1 SGLang port: routing, NVFP4 rounding, indexer/selector, reasoning switch.

The oracle classes below are transcribed from Transformers `modular_bienenelfe1_1.py` / `modeling_bienenelfe1_1.py`
(Apache-2.0, Copyright 2026 The HuggingFace Inc. team; HF masking helpers re-implemented from their documented
semantics for unpadded batch-1 sequences). The code under test is scripts/container-build/bienenelfe/_p76_ops.py.
"""

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
PATCHES = REPO / "scripts" / "container-build" / "bienenelfe"
PATCHLIB = REPO / "roles" / "k8s_dgx" / "files" / "sglang_patches"


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, PATCHES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ops = _load("_p76_ops")

SPEC = ops.SparseSpec(topk=8, pool_size=32, compression=4, num_local=4, num_sink=2, num_index_heads=4, head_dim=16)
NUM_HEADS, NUM_KV, HEAD_DIM = 8, 2, 16
SCALING = HEAD_DIM**-0.5


def o_nvfp4(hidden_states: torch.Tensor) -> torch.Tensor:
    blocks = hidden_states.float().reshape(*hidden_states.shape[:-1], -1, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    scaled = blocks / scale
    magnitude = scaled.abs().clamp(max=6)
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    rounded = torch.round(magnitude / step) * step
    result: torch.Tensor = (rounded.copysign(scaled) * scale).reshape(hidden_states.shape).to(hidden_states.dtype)
    return result


def o_select_topk_indices(scores: torch.Tensor, budget: int, deterministic: bool = False) -> torch.Tensor:
    k = min(budget, scores.shape[-1])
    if deterministic:
        top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
        top_scores, indices = top_scores[..., :k], indices[..., :k]
    else:
        top_scores, indices = scores.topk(k, dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def o_select_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int = 1,
    return_groups: bool = False,
) -> torch.Tensor:
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    group_end = (query_counts + group_size - 1) // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    scores = scores.masked_fill(candidates >= group_end, float("-inf"))
    group_budget = budget if return_groups else budget // group_size
    groups = o_select_topk_indices(scores, group_budget, deterministic=True)
    if return_groups:
        return groups
    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    indices = indices.masked_fill(indices >= query_counts, -1)
    if indices.shape[-1] < budget:
        indices = torch.nn.functional.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    return (
        torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
        - 1
        + attention_mask[0, 0]
    )


def o_build_selection_mask(indices: torch.Tensor, size: int) -> torch.Tensor:
    mask = torch.zeros(*indices.shape[:-1], size + 1, dtype=torch.bool)
    mask.scatter_(-1, indices.masked_fill(indices < 0, size), True)
    return mask[..., :size]


class OracleSelector:
    def __init__(self, spec: Any) -> None:
        self.topk, self.pool_size, self.compression = spec.topk, spec.pool_size, spec.compression
        self.num_local_tokens, self.num_sink_tokens = spec.num_local, spec.num_sink
        self.head_weight = spec.head_dim**-0.5 / spec.num_index_heads

    def forward(self, q: Any, k: Any, summaries: Any, attention_mask: Any, index_pool: Any = None) -> Any:
        kv_length = k.shape[1]
        group_size = self.compression
        budget = self.topk + self.num_sink_tokens + self.num_local_tokens
        positions = torch.arange(kv_length)
        lengths = attention_mask[:, -q.shape[1] :].unsqueeze(-1)
        if summaries is not None:
            scores = torch.einsum("bqhd,bkd->bqhk", q, summaries)
            scores = scores.relu().sum(dim=-2) * self.head_weight
            blocks = torch.arange(summaries.shape[1])
            scores = scores.masked_fill(blocks >= lengths // group_size, 0)
            pool_indices = o_select_compression_indices(
                scores, attention_mask, self.pool_size // group_size, group_size=group_size, return_groups=True
            )
            index_pool = o_build_selection_mask(pool_indices, summaries.shape[1])
        scores = torch.einsum("bqhd,bkd->bqhk", q, k)
        scores = scores.relu().sum(dim=-2) * self.head_weight
        if index_pool is not None:
            pool = index_pool.repeat_interleave(group_size, dim=-1)[..., :kv_length]
            scores = scores.masked_fill(~pool & (lengths > budget), float("-inf"))
        mandatory = (positions < self.num_sink_tokens) | (positions >= lengths - self.num_local_tokens)
        scores = scores.masked_fill(mandatory, float("inf"))
        return o_select_compression_indices(scores, attention_mask, budget), index_pool


class OracleIndexer:
    def __init__(self, spec: Any, is_pool_source: bool) -> None:
        self.is_pool_source = is_pool_source
        self.num_heads = spec.num_index_heads
        self.budget = spec.budget
        self.pool_size = spec.pool_size
        self.compression = spec.compression
        self.selector = OracleSelector(spec)

    def forward(self, query_states: Any, key_states: Any, attention_mask: Any, index_pool: Any = None) -> Any:
        seq_length = query_states.shape[-2]
        kv_length = key_states.shape[-2]
        positions = torch.arange(kv_length)
        start = kv_length + attention_mask[:, :1] - attention_mask[:, -1:]
        if kv_length <= self.budget:
            lengths = attention_mask[:, -seq_length:].unsqueeze(-1)
            indices = start.unsqueeze(1) + positions
            return indices.expand(-1, seq_length, -1).masked_fill(positions >= lengths, -1), None
        q = o_nvfp4(query_states[:, : self.num_heads]).transpose(1, 2).float()
        k = key_states[:, 0]
        k = k.gather(1, (start + positions).clamp_max(kv_length - 1).unsqueeze(-1).expand_as(k))
        summaries = None
        if self.is_pool_source and kv_length > self.pool_size:
            groups = torch.nn.functional.pad(k.float(), (0, 0, 0, (-kv_length) % self.compression))
            summaries = o_nvfp4(groups.reshape(groups.shape[0], -1, self.compression, groups.shape[-1]).mean(dim=2))
        return self.selector.forward(q, o_nvfp4(k).float(), summaries, attention_mask, index_pool)


def oracle_attention(q: Any, k_raw: Any, v_raw: Any, indices: Any) -> Any:
    num_q, num_kv = q.shape[0], k_raw.shape[1]
    keep = torch.zeros(num_q, k_raw.shape[0] + 1, dtype=torch.bool)
    keep.scatter_(1, indices[0].masked_fill(indices[0] < 0, k_raw.shape[0]).long(), True)
    keep = keep[:, : k_raw.shape[0]]
    kr, vr = o_nvfp4(k_raw), o_nvfp4(v_raw)
    qg = q.view(num_q, num_kv, -1, q.shape[-1])
    scores = torch.einsum("qkgd,lkd->qkgl", qg, kr) * SCALING
    scores = scores.masked_fill(~keep[:, None, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("qkgl,lkd->qkgd", probs, vr).reshape(num_q, -1)


def make_inputs(total: int, num_q: int, seed: int = 0, ties: bool = False) -> Any:
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(num_q, NUM_HEADS, HEAD_DIM, generator=gen)
    k = torch.randn(total, NUM_KV, HEAD_DIM, generator=gen)
    v = torch.randn(total, NUM_KV, HEAD_DIM, generator=gen)
    if ties and total >= 30:
        k[20:30] = k[10:20]
    return q, k, v


def oracle_run(q: Any, k: Any, v: Any, spec: Any, is_pool_source: bool, index_pool: Any = None) -> Any:
    total, num_q = k.shape[0], q.shape[0]
    mask = torch.arange(total + 1)[None]
    indexer = OracleIndexer(spec, is_pool_source)
    indices, pool = indexer.forward(q.permute(1, 0, 2)[None], k.permute(1, 0, 2)[None], mask, index_pool=index_pool)
    return indices, pool, oracle_attention(q, k, v, indices)


def my_indices(q: Any, k: Any, spec: Any, is_pool_source: bool, pool_in: Any = None) -> Any:
    total, num_q = k.shape[0], q.shape[0]
    first = total - num_q
    sel = ops.prepare_selection(q, k, spec, is_pool_source, pool_in)
    rows = [ops.select_block(sel, s, min(s + 3, num_q), first, spec) for s in range(0, num_q, 3)]
    return torch.cat(rows), sel.pool_out


def valid_rows(indices: torch.Tensor) -> list[list[int]]:
    return [[int(i) for i in row if i >= 0] for row in indices]


ROUTING_E, ROUTING_K = 16, 3


def reference_routing(logits: Any, bias: Any, topk: int, renormalize: bool) -> Any:
    ids, weights = [], []
    for row in logits.tolist():
        order = sorted(range(len(row)), key=lambda e: (-(row[e] + float(bias[e])), e))[:topk]
        w = [torch.sigmoid(torch.tensor(row[e])).item() for e in order]
        if renormalize:
            total = sum(w) + 1e-20
            w = [x / total for x in w]
        ids.append(order)
        weights.append(w)
    return torch.tensor(weights), torch.tensor(ids, dtype=torch.int32)


@pytest.mark.parametrize("renormalize", [False, True])
def test_routing_matches_reference(renormalize: bool) -> None:
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(32, ROUTING_E, generator=gen) * 3
    bias = torch.randn(ROUTING_E, generator=gen) * 20
    weights, ids = ops.sigmoid_logit_add_topk(logits, bias, ROUTING_K, renormalize)
    ref_w, ref_ids = reference_routing(logits, bias, ROUTING_K, renormalize)
    assert ids.dtype == torch.int32 and weights.dtype == torch.float32
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(weights, ref_w, atol=1e-6)


def test_routing_weight_ignores_bias_and_is_not_renormalised() -> None:
    logits = torch.tensor([[0.0, 1.0, -1.0, 2.0]])
    bias = torch.tensor([30.0, 0.0, 0.0, 0.0])
    weights, ids = ops.sigmoid_logit_add_topk(logits, bias, 2, False)
    assert ids[0].tolist() == [0, 3]
    assert torch.allclose(weights[0], torch.sigmoid(torch.tensor([0.0, 2.0])))
    assert weights[0].sum().item() != pytest.approx(1.0)


def test_routing_ties_pick_lowest_index_and_entry_point_signature() -> None:
    logits = torch.zeros(2, 8)
    bias = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    hidden = torch.zeros(2, 4)
    weights, ids = ops.bienenelfe_routing(
        hidden_states=hidden, gating_output=logits, topk=3, renormalize=False, e_score_correction_bias=bias
    )
    assert ids[0].tolist() == [1, 2, 3] and ids[1].tolist() == [1, 2, 3]
    assert torch.allclose(weights, torch.full((2, 3), 0.5))


def test_nvfp4_hand_computed_block() -> None:
    values = [0.25, 0.75, 2.5, 5.0, 6.0, 0.2, -0.3, -2.5, 3.5] + [0.0] * 7
    out = ops.nvfp4_fake_quantize(torch.tensor([values]))
    assert out[0, :9].tolist() == [0.0, 1.0, 2.0, 4.0, 6.0, 0.0, -0.5, -2.0, 4.0]


def test_nvfp4_grid_idempotent_dtype_and_oracle() -> None:
    x = torch.randn(4, 3, 32) * 5
    out = ops.nvfp4_fake_quantize(x)
    assert torch.equal(out, o_nvfp4(x))
    assert torch.equal(ops.nvfp4_fake_quantize(out), out)
    blocks = x.reshape(-1, 16)
    scale = (blocks.abs().amax(-1, keepdim=True) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    normalised = (out.reshape(-1, 16) / scale).abs()
    assert torch.isin(normalised.round(decimals=5), grid).all()
    half = ops.nvfp4_fake_quantize(x.bfloat16())
    assert half.dtype == torch.bfloat16 and half.shape == x.shape


def test_nvfp4_zero_block_stays_zero() -> None:
    assert not ops.nvfp4_fake_quantize(torch.zeros(2, 16)).any()


@pytest.mark.parametrize("total", [10, 14])
def test_short_context_selects_everything(total: int) -> None:
    q, k, v = make_inputs(total, total)
    out, pool = ops.indexed_attention(q, k, v, 0, SPEC, SCALING, True, None)
    assert pool is None
    full = torch.arange(total)
    ref = oracle_attention(q, k, v, torch.where(full[None, None, :] <= torch.arange(total)[None, :, None], full, -1))
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("total", [24, 40, 64])
@pytest.mark.parametrize("ties", [False, True])
def test_prefill_selection_and_output_match_oracle(total: int, ties: bool) -> None:
    q, k, v = make_inputs(total, total, seed=total, ties=ties)
    o_idx, o_pool, o_out = oracle_run(q, k, v, SPEC, True)
    m_idx, m_pool = my_indices(q, k, SPEC, True)
    assert valid_rows(m_idx) == valid_rows(o_idx[0])
    if o_pool is None:
        assert m_pool is None
    else:
        assert torch.equal(m_pool, o_pool[0])
    out, _ = ops.indexed_attention(q, k, v, 0, SPEC, SCALING, True, None)
    assert torch.allclose(out, o_out, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("num_q", [1, 5])
@pytest.mark.parametrize("total", [24, 40, 64])
def test_chunk_and_decode_queries_match_oracle(total: int, num_q: int) -> None:
    q, k, v = make_inputs(total, num_q, seed=7 + total)
    o_idx, o_pool, o_out = oracle_run(q, k, v, SPEC, True)
    out, pool = ops.indexed_attention(q, k, v, total - num_q, SPEC, SCALING, True, None)
    assert torch.allclose(out, o_out, atol=1e-5, rtol=1e-4)
    if o_pool is not None:
        assert torch.equal(pool, o_pool[0])


def test_selection_structure_sinks_recent_and_budget() -> None:
    total = 64
    q, k, _ = make_inputs(total, 1, seed=3)
    idx, _ = my_indices(q, k, SPEC, True)
    chosen = idx[0].tolist()
    assert len(chosen) == SPEC.budget and -1 not in chosen
    assert len(set(chosen)) == len(chosen)
    assert {0, 1}.issubset(chosen)
    assert set(range(total - SPEC.num_local, total)).issubset(chosen)


def test_pool_limits_candidates_beyond_sinks_and_recent() -> None:
    total = 64
    q, k, _ = make_inputs(total, 1, seed=11)
    idx, pool = my_indices(q, k, SPEC, True)
    assert pool is not None and int(pool.sum()) <= SPEC.pool_size // SPEC.compression
    pool_tokens = set(torch.nonzero(pool[0].repeat_interleave(SPEC.compression)).flatten().tolist())
    free = set(range(SPEC.num_sink)) | set(range(total - SPEC.num_local, total))
    assert set(idx[0].tolist()) <= pool_tokens | free


def test_early_queries_of_a_long_prefill_attend_all_visible_tokens() -> None:
    total = 64
    q, k, _ = make_inputs(total, total, seed=5)
    idx, _ = my_indices(q, k, SPEC, True)
    for position in (0, 3, 9, 13):
        assert sorted(idx[position][idx[position] >= 0].tolist()) == list(range(position + 1))


def test_tie_break_prefers_earlier_index() -> None:
    total = 40
    k = torch.zeros(total, NUM_KV, HEAD_DIM)
    k[:, 0, 0] = 1.0
    q = torch.ones(1, NUM_HEADS, HEAD_DIM)
    o_idx, _, _ = oracle_run(q, k, k.clone(), SPEC, True)
    m_idx, _ = my_indices(q, k, SPEC, True)
    assert valid_rows(m_idx) == valid_rows(o_idx[0])
    middle = [i for i in m_idx[0].tolist() if SPEC.num_sink <= i < total - SPEC.num_local]
    assert middle == sorted(middle)[: len(middle)] and middle == list(range(SPEC.num_sink, SPEC.num_sink + len(middle)))


def test_reindexer_reuses_pool_of_previous_indexer() -> None:
    total = 64
    q1, k, v = make_inputs(total, 4, seed=21)
    q2, _, _ = make_inputs(total, 4, seed=22)
    _, o_pool, _ = oracle_run(q1, k, v, SPEC, True)
    o_idx, o_pool2, o_out = oracle_run(q2, k, v, SPEC, False, index_pool=o_pool)
    _, pool = ops.indexed_attention(q1, k, v, total - 4, SPEC, SCALING, True, None)
    out, pool2 = ops.indexed_attention(q2, k, v, total - 4, SPEC, SCALING, False, pool)
    m_idx, _ = my_indices(q2, k, SPEC, False, pool)
    assert valid_rows(m_idx) == valid_rows(o_idx[0])
    assert torch.allclose(out, o_out, atol=1e-5, rtol=1e-4)
    assert torch.equal(pool2, pool)
    assert torch.equal(pool, o_pool[0])


def test_raw_keys_feed_summaries_but_rounded_keys_feed_scores() -> None:
    total = 64
    q, k, _ = make_inputs(total, 1, seed=9)
    sel = ops.prepare_selection(q, k, SPEC, True, None)
    expected = ops.nvfp4_fake_quantize(
        torch.nn.functional.pad(k[:, 0], (0, 0, 0, (-total) % SPEC.compression))
        .reshape(-1, SPEC.compression, HEAD_DIM)
        .mean(1)
    )
    assert torch.equal(sel.summaries, expected)
    assert torch.equal(sel.k_index, ops.nvfp4_fake_quantize(k[:, 0]))


def test_attention_in_bf16_is_finite_and_on_the_scale_of_float() -> None:
    q, k, v = make_inputs(40, 3, seed=2)
    ref, _ = ops.indexed_attention(q, k, v, 37, SPEC, SCALING, True, None)
    out, _ = ops.indexed_attention(q.bfloat16(), k.bfloat16(), v.bfloat16(), 37, SPEC, SCALING, True, None)
    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    assert (out.float() - ref).abs().mean() < 0.1


def test_sparse_spec_derived_values() -> None:
    real = ops.SparseSpec(2048, 16384, 16, 128, 8, 12, 128)
    assert real.budget == 2184
    assert real.head_weight == pytest.approx(128**-0.5 / 12)


def _reasoning_module() -> Any:
    sys.path.insert(0, str(PATCHLIB))
    try:
        import _patchlib

        saved = _patchlib.DIST_PACKAGES
        _patchlib.DIST_PACKAGES = str(REPO / "does-not-exist")
        try:
            return _load("p77_bienenelfe_reasoning")
        finally:
            _patchlib.DIST_PACKAGES = saved
    finally:
        sys.path.remove(str(PATCHLIB))


def _thinking_enabled_fn() -> Any:
    namespace: dict[str, object] = {"Qwen3Detector": object}
    exec(_reasoning_module().DETECTOR_NEW, namespace)
    return getattr(namespace["BienenelfeDetector"], "thinking_enabled")


@pytest.mark.parametrize(
    ("kwargs", "effort", "expected"),
    [
        (None, None, True),
        ({}, None, True),
        ({"enable_thinking": True}, None, True),
        ({"enable_thinking": False}, None, False),
        ({"enable_thinking": None}, None, True),
        ({"enable_thinking": 0}, None, True),
        ({"reasoning_effort": "none"}, None, False),
        ({"reasoning_effort": "low"}, None, True),
        ({"reasoning_effort": "high", "enable_thinking": False}, None, True),
        ({"reasoning_effort": "none", "enable_thinking": True}, None, False),
        (None, "none", False),
        (None, "medium", True),
        ({"enable_thinking": False}, "xhigh", True),
        ({"reasoning_effort": "none"}, "low", True),
    ],
)
def test_thinking_switch_decision_table(kwargs: Any, effort: Any, expected: bool) -> None:
    assert _thinking_enabled_fn()(kwargs, effort) is expected


def test_reasoning_edits_act_only_for_the_bienenelfe_parser() -> None:
    reasoning = _reasoning_module()
    assert reasoning.CHAT_NEW.lstrip().startswith('if self.reasoning_parser == "bienenelfe":')
    assert 'if self.reasoning_parser == "bienenelfe":' in reasoning.RESPONSES_NEW
    assert reasoning.MAP_NEW.startswith(reasoning.MAP_OLD)
