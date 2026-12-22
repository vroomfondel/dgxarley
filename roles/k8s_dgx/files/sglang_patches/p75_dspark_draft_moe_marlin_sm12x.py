"""[dgxarley] DSPARK draft MXFP4 experts: build marlin on SM12x instead of the SM100-only trtllm-gen method.

HybridFp8NvFp4Config.get_quant_method builds the MTP/draft MoE (`mtp.*`, excluded
from the NVFP4 config, MXFP4 experts) as Mxfp4FlashinferTrtllmMoEMethod unless the
active MoE runner backend is marlin. The DSPARK worker runs the draft outside
speculative_moe_backend_context (see draft_worker_common.py), so
--speculative-moe-runner-backend marlin never becomes the active backend while the
draft is built, and draft CUDA-graph capture dies on SM121:

    trtllm-gen batched GEMM cubin manifest contains no kernels runnable on sm121

Fix: also take the marlin branch when the device is SM12x. Gated on
SGLANG_DRAFT_MXFP4_MOE_MARLIN=1 at patch time; the injected condition re-checks the
device capability, so an SM100 node sharing the ConfigMap keeps trtllm-gen.

Upstream #55712 (v1.0.1) routes SM12x draft experts to flashinfer-cutlass MXFP4 unless the width is not 128-aligned, so on v1.0.1
the patch forces marlin there instead; delete only after a GPU test shows the cutlass path runs on SM121.
"""

from _patchlib import Patch, gate_env

patch = Patch(
    name="DSPARK draft MXFP4 MoE -> marlin on SM12x",
    target="sglang/srt/layers/quantization/modelopt_quant.py",
    when=gate_env("SGLANG_DRAFT_MXFP4_MOE_MARLIN", "1"),
)

OLD = """                if get_moe_runner_backend().is_marlin():
                    from sglang.srt.layers.quantization.mxfp4_marlin_moe import ("""

NEW = """                if (
                    get_moe_runner_backend().is_marlin()
                    or torch.cuda.get_device_capability()[0] == 12  # [patch dgxarley] p75
                ):
                    from sglang.srt.layers.quantization.mxfp4_marlin_moe import ("""

OLD_V101 = """                    if width % 128 != 0:
                        return Mxfp4MarlinMoEMethod(Fp8MoEMethod(self), prefix=prefix)"""

NEW_V101 = """                    if width % 128 != 0 or capability[0] == 12:  # [patch dgxarley] p75
                        return Mxfp4MarlinMoEMethod(Fp8MoEMethod(self), prefix=prefix)"""

MARKER = "# [patch dgxarley] p75"


@patch.run
def apply(p: Patch) -> None:
    p.replace_any([(OLD, NEW), (OLD_V101, NEW_V101)], marker=MARKER, what="draft MXFP4 MoE marlin branch")
