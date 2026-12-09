"""[dgxarley] mimo_v2_nextn.py: build the MTP layer under its checkpoint name so modelopt_mixed finds its quant algo.

MiMoV2ModelNextN builds the MTP decoder layer with prefix `model.decoder.*`, while
the checkpoint and its hf_quant_config.json name it `model.mtp.layers.<i>.*`.
ModelOptMixedPrecisionConfig resolves the quant algo per layer by that prefix, so
for nvidia/MiMo-V2.6-Flash-RL-NVFP4 (MTP qkv_proj / gate_up_proj / down_proj are
FP8_PB_WO block-FP8, o_proj and eh_proj excluded as BF16) no entry matches, the
linears are built unquantized and the loader dies on the first block scale:

    KeyError: 'model.mtp_block.mlp.gate_up_proj.weight_scale_inv'
    (mimo_v2_nextn.py load_weights, draft worker init, sglang 1.0.0)

Fix: build the layer with prefix `model.mtp.layers.0`. The prefix only feeds the
quant lookup; parameter names come from the attribute `mtp_block` and the
checkpoint mapping (map_model_name_to_mtp_param_name) is unchanged. All three MTP
layers of this export share the same per-module algos, so layer 0 stands for each
draft index. Gated on the NVIDIA export: the XiaomiMiMo FP8 checkpoints use a
different quant config and are left as they are.

Deletable once upstream builds the MiMo MTP layer under its checkpoint prefix.
"""

from _patchlib import Patch, gate_model

patch = Patch(
    name="MiMo-V2 NextN MTP layer prefix for modelopt_mixed",
    target="sglang/srt/models/mimo_v2_nextn.py",
    when=gate_model("nvidia/MiMo-V2"),
)

OLD = """            self.mtp_block = MiMoV2MTPLayer(
                config,
                0,
                quant_config=quant_config,
                prefix=add_prefix("decoder", prefix),
            )"""

NEW = """            self.mtp_block = MiMoV2MTPLayer(
                config,
                0,
                quant_config=quant_config,
                prefix=add_prefix("mtp.layers.0", prefix),  # [patch dgxarley] p73
            )"""


@patch.run
def apply(p: Patch) -> None:
    p.replace(OLD, NEW, what="MTP layer prefix model.decoder -> model.mtp.layers.0")
