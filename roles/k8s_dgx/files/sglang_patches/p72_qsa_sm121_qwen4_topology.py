"""[dgxarley] kda_kernels/qwen38_qsa_sm121/__init__.py: admit the Qwen4 QSA head topologies (TP1/TP2/TP4).

Qwen4-35B-A3B (16 q heads, 2 kv heads, 8:1 GQA, D=256) runs its QSA full-attention
layers through the same packed-varlen call as Qwen3.8-Flash-Next. On SM121 that call
resolves to `qwen38_qsa_sm121_varlen`, which hard-fails anything outside its
qualified contract `_SUPPORTED_HEAD_TOPOLOGIES = {(12, 1), (24, 2)}`:

    ValueError: unsupported SM121 QSA call: expected BF16 D=256, 12:1 GQA,
    TP1 24Q/2KV or TP2 12Q/1KV, bs<=128, and selected KV<=2055

seen at the first warmup forward on 1.0.0-sm121 (spark5, 2026-12-07). The Triton
kernel itself is generic in the topology: `queries_per_kv = NUM_Q_HEADS //
NUM_KV_HEADS` rows of a BLOCK_M=16 tile, masked, at most 2 kv heads. 8 q per kv
fits the same tile with the same masking that p66's TP4 (6, 1) widening already
relies on. This patch adds (16, 2) for TP1, (8, 1) for TP2 and (4, 1) for TP4.

Upstream (#55182, open) solves it differently: a dispatcher that keeps the KDA
kernel for the Qwen3.8 contract and falls back to the default flash_attn varlen
path for everything else. On this image that fallback is the vendored FA4 CuTe
kernel (no FA2 wheel installed), the path behind the Qwen3.8 "!" collapse on
SM121 (see p65/p66), so it is not taken here.

Numerics of the KDA kernel at 8:1 are NOT separately qualified; the model-level
check is the standalone smoke + GSM8K run.

Edit: one line appended after the frozenset definition (not a rewrite of it), so it
composes with p66's TP4 edit of the same literal regardless of order.

Gate: SGLANG_MODEL contains "Qwen4" (Qwen3.8 stays byte-identical) and the shipped
package exists. Delete when the pinned image carries #55182 or a native widening.
"""

from _patchlib import Patch, gate_model, target_contains

TARGET = "sglang/kernels/kda_kernels/qwen38_qsa_sm121/__init__.py"
ANCHOR = "\n# Largest batch qualified by the extended GB10 baseline sweep.\n"
MARKER = "# [dgxarley] p72 Qwen4"

patch = Patch(
    name="admit the Qwen4 QSA head topology (16, 2) / (8, 1) / (4, 1)",
    target=TARGET,
    when=gate_model("Qwen4") and target_contains(TARGET, "_SUPPORTED_HEAD_TOPOLOGIES"),
)


@patch.run
def apply(p: Patch) -> None:
    p.replace(
        ANCHOR,
        "\n_SUPPORTED_HEAD_TOPOLOGIES = _SUPPORTED_HEAD_TOPOLOGIES | {(16, 2), (8, 1), (4, 1)}  " + MARKER + ANCHOR,
        marker=MARKER,
        what="Qwen4 topology widening",
    )
