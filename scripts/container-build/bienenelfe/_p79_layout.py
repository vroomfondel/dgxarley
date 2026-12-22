# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
# Modified: dgxarley p79 shipped as srt/layers/attention/bienenelfe_sparse_layout.py; record layout and sizing derived
# from aleph_alpha_inference/kernels/vllm_backend.py (record_fields) and kernels/serving_compressed.py (arena sizes).
# License text: LICENSE.aleph-alpha next to this file.
# Pure torch/python (no SGLang, no CuTe) so the CPU tests import it directly.

import math
import os
from typing import NamedTuple, Optional

import torch

PAGE = 128
PAGE_ALIGNMENT = 512
KV_HEADS = 4
GROUP_HEADS = 12
BLOCK = 16
LOCAL_TOKENS = 128
SINK_TOKENS = 8
POOL_GROUP = 8
CHUNK_ROWS = 1024
SEGMENT_BLOCKS = 8192
SEGMENTED_ABOVE = 32768
MIN_SPLIT_TOKENS = 64
STORAGE_BYTES_PER_HEAD = 144
ROUTING_BYTES_PER_TOKEN = 72
SUMMARY_BYTES = 72
PARTIAL_BYTES = 512
MAX_PAGES = 8192


def sparse_kernels_enabled() -> bool:
    return os.environ.get("SGLANG_BIENENELFE_SPARSE_KERNELS", "") == "1"


def round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def page_bytes(page: int = PAGE, heads: int = KV_HEADS) -> tuple[int, int, int, int]:
    return (
        page * heads * STORAGE_BYTES_PER_HEAD,
        page * ROUTING_BYTES_PER_TOKEN,
        page // BLOCK * SUMMARY_BYTES,
        PARTIAL_BYTES,
    )


def record_fields(page: int = PAGE, heads: int = KV_HEADS) -> list[tuple[int, int]]:
    fields, start = [], 0
    for width in page_bytes(page, heads):
        fields.append((start, width))
        start += round_up(width, PAGE_ALIGNMENT)
    return fields


def record_bytes(page: int = PAGE, heads: int = KV_HEADS) -> int:
    start, width = record_fields(page, heads)[-1]
    return start + round_up(width, PAGE_ALIGNMENT)


def pool_bytes(num_tokens: int, producers: int, page: int = PAGE, heads: int = KV_HEADS) -> int:
    pages = -(-(num_tokens + page) // page)
    return producers * pages * record_bytes(page, heads)


class SparseGeometry(NamedTuple):
    topk: int = 2048
    pool_tokens: int = 16384
    compression: int = 16
    num_local: int = 128
    num_sink: int = 8
    q_heads: int = 48
    kv_heads: int = 4
    head_dim: int = 128

    @property
    def route_width(self) -> int:
        return self.topk + LOCAL_TOKENS + SINK_TOKENS


def check_geometry(geometry: SparseGeometry) -> None:
    if geometry.compression != BLOCK or geometry.num_local != LOCAL_TOKENS or geometry.num_sink != SINK_TOKENS:
        raise ValueError(
            f"kernels serve compression {BLOCK}, local {LOCAL_TOKENS}, sink {SINK_TOKENS}; got "
            f"{geometry.compression}/{geometry.num_local}/{geometry.num_sink}"
        )
    if (
        geometry.kv_heads not in (2, 4)
        or geometry.q_heads != GROUP_HEADS * geometry.kv_heads
        or geometry.head_dim != 128
    ):
        raise ValueError(f"kernels serve 12 query heads per KV head with 2 or 4 KV heads, head_dim 128: {geometry}")
    if geometry.pool_tokens % (BLOCK * POOL_GROUP) or geometry.pool_tokens < geometry.topk:
        raise ValueError(f"index_pool_size {geometry.pool_tokens} must be a multiple of 128 and cover topk")


def producer_layers(kv_source_layers: list[int], indexed_layers: list[int]) -> list[int]:
    return [layer for layer in sorted(indexed_layers) if kv_source_layers[layer] == layer]


def score_blocks(span: int, decode: bool) -> int:
    width = -(-span // (BLOCK * 128)) * 128
    if decode and width > SEGMENTED_ABOVE:
        width = -(-width // SEGMENT_BLOCKS) * SEGMENT_BLOCKS
    return width


def prefill_span(max_seq_len: int) -> int:
    return max(16384, 1 << (max(1, max_seq_len) - 1).bit_length())


def scratch_bytes(
    geometry: SparseGeometry, rows: int, span: int, decode: bool, indexers: int, max_decode_rows: int = 0
) -> int:
    chunk = min(rows, CHUNK_ROWS)
    topk = geometry.topk
    total = rows * (
        16 * 64 + 16 * 2 * 4 + 4 + 4 + 4 * (geometry.pool_tokens // BLOCK) + 4 * topk + 4 * geometry.route_width + 4
    )
    total += 4 * chunk * score_blocks(span, decode) + 4 * chunk * geometry.pool_tokens
    total += indexers * rows * (geometry.pool_tokens // POOL_GROUP) * 4
    if decode:
        splits = -(-geometry.route_width // MIN_SPLIT_TOKENS)
        n = max_decode_rows or rows
        total += 4 * (
            n * splits * GROUP_HEADS * geometry.kv_heads * 128 + n * splits * geometry.kv_heads * GROUP_HEADS * 2
        )
    return total


def num_pages(max_seq_len: int) -> int:
    pages = max(1, math.ceil(max_seq_len / PAGE))
    if pages > MAX_PAGES:
        raise ValueError(f"kernels serve at most {MAX_PAGES * PAGE} tokens, got {max_seq_len}")
    return pages


def block_table(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    pages: int,
    seq_lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if (pages - 1) * PAGE >= req_to_token.shape[1]:
        raise ValueError(f"block table needs column {(pages - 1) * PAGE}, req_to_token has {req_to_token.shape[1]}")
    columns = torch.arange(pages, device=req_to_token.device, dtype=torch.long) * PAGE
    slots = req_to_token[req_pool_indices.long()][:, columns]
    table = torch.div(slots, PAGE, rounding_mode="floor").to(torch.int32)
    if seq_lens is not None:
        used = torch.div(seq_lens.long() + PAGE - 1, PAGE, rounding_mode="floor")
        table = torch.where(torch.arange(pages, device=table.device)[None, :] < used[:, None], table, 0)
    return table.contiguous()


def query_starts_from_counts(counts: list[int]) -> tuple[int, ...]:
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + int(count))
    return tuple(starts)


def check_page_aligned(req_to_token_row: torch.Tensor, seq_len: int) -> bool:
    """True when the request's slots are whole pages: slot[p * PAGE + i] == slot[p * PAGE] + i and slot[p * PAGE] % PAGE == 0."""
    slots = req_to_token_row[:seq_len].long()
    if slots.numel() == 0:
        return True
    offsets = torch.arange(slots.numel(), device=slots.device) % PAGE
    base = slots - offsets
    first = base[::PAGE]
    return bool((first % PAGE == 0).all()) and bool((base == first.repeat_interleave(PAGE)[: slots.numel()]).all())
