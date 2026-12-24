"""[dgxarley] Data for p81_mistral5_pr59290.py: PR #59290 (head fefdb1a4) plus SM12x edits, against the
sglang files of xomoxcc/dgx-spark-sglang:1.0.1-sm121."""

EDITS: dict[str, list[tuple[str, str]]] = {
    "sglang/kernels/ops/attention/__init__.py": [
        (
            (
                "for _mod, _fn in [\n"
                '    ("dsa.triton_sparse_mla", "triton_sparse_mla_fwd"),\n'
                '    ("dsa.transform_index", "transform_index_page_table_prefill"),\n'
                '    ("dsa.transform_index", "transform_index_page_table_decode"),\n'
            ),
            (
                "for _mod, _fn in [\n"
                '    ("dsa.triton_sparse_mla", "triton_sparse_mla_fwd"),\n'
                '    ("dsa.triton_sparse_mqa", "triton_sparse_mqa_fwd"),\n'
                '    ("dsa.triton_sparse_mqa", "triton_sparse_mqa_fp8_fwd"),\n'
                '    ("dsa.transform_index", "transform_index_page_table_prefill"),\n'
                '    ("dsa.transform_index", "transform_index_page_table_decode"),\n'
            ),
        ),
    ],
    "sglang/kernels/ops/attention/flash_mla_interface.py": [
        (
            (
                "from flash_mla import fused_norm_rope_attn_rope_cast as _mega\n"
                "from flash_mla.flash_mla_interface import FlashMLASchedMeta\n"
                "\n"
                "# 512 fp8 values + 4 fp32 scales; the V4.1 formats have the same size, which is\n"
            ),
            (
                "from flash_mla import fused_norm_rope_attn_rope_cast as _mega\n"
                "from flash_mla.flash_mla_interface import FlashMLASchedMeta\n"
                "\n"
                "try:\n"
                "    from flash_mla import flash_mla_sparse_mqa_fp8_fwd as _sparse_mqa_fp8_fwd\n"
                "    from flash_mla import flash_mla_sparse_mqa_fwd as _sparse_mqa_fwd\n"
                "except ImportError:\n"
                "    # Wheels before the SM100 sparse-MQA kernels; the Triton kernels serve instead.\n"
                "    _sparse_mqa_fwd = _sparse_mqa_fp8_fwd = None\n"
                "\n"
                "# 512 fp8 values + 4 fp32 scales; the V4.1 formats have the same size, which is\n"
            ),
        ),
        (
            ("        q, kv, indices, sm_scale, active_heads, attn_sink, topk_length\n    )\n"),
            (
                "        q, kv, indices, sm_scale, active_heads, attn_sink, topk_length\n"
                "    )\n"
                "\n"
                "\n"
                "def has_sparse_mqa() -> bool:\n"
                '    """Whether the installed wheel carries the SM100 sparse-MQA kernels behind\n'
                '    the functions below."""\n'
                "    return _sparse_mqa_fwd is not None and _sparse_mqa_fp8_fwd is not None\n"
                "\n"
                "\n"
                "def flash_mla_sparse_mqa_fwd(\n"
                "    q, kv, indices, sm_scale, attn_sink=None, topk_length=None, out=None\n"
                "):\n"
                '    """Sparse MQA over bf16 ``[s_kv, 1, 512]`` ``[K | V]`` rows, SM100 only:\n'
                "    scores use K, the output sums V. q is ``[s_q, 1..128, 256]`` bf16 and\n"
                "    indices ``[s_q, 1, topk]`` int32 (``-1`` masked, topk a multiple of 128).\n"
                '    Returns (output, max_logits, lse), the statistics natural-log."""\n'
                "    return _sparse_mqa_fwd(q, kv, indices, sm_scale, attn_sink, topk_length, out)\n"
                "\n"
                "\n"
                "def flash_mla_sparse_mqa_fp8_fwd(\n"
                "    q, kv, indices, sm_scale, attn_sink=None, topk_length=None, out=None\n"
                "):\n"
                '    """``flash_mla_sparse_mqa_fwd`` over uint8 ``[s_kv, 1, 528]`` rows\n'
                '    ``[K e4m3 | V e4m3 | 4 fp32 power-of-two scales, one per 128 values]``."""\n'
                "    return _sparse_mqa_fp8_fwd(q, kv, indices, sm_scale, attn_sink, topk_length, out)\n"
            ),
        ),
    ],
    "sglang/srt/arg_groups/choices.py": [
        (
            (
                '    "modelslim",  # for NPU\n'
                '    "mxfp_w4a8",  # for NPU W4A8 (MXFP4 weights + MXFP8 activations)\n'
                '    "quark",  # AMD Quark quantizer (FP8 / MXFP4 / Int4FP8 etc.)\n'
                '    "quark_int4fp8_moe",\n'
            ),
            (
                '    "modelslim",  # for NPU\n'
                '    "mxfp_w4a8",  # for NPU W4A8 (MXFP4 weights + MXFP8 activations)\n'
                '    "mistral5_mx",  # Mistral 5: MXFP8 linears, MXFP4 W4A8 experts (checkpoint-native).\n'
                '    "quark",  # AMD Quark quantizer (FP8 / MXFP4 / Int4FP8 etc.)\n'
                '    "quark_int4fp8_moe",\n'
            ),
        ),
        (
            ('    "dsa",\n    "qsa",\n    "unlimited_ocr_v2",\n    "dsv4",\n'),
            ('    "dsa",\n    "qsa",\n    "sparse_mqa",\n    "unlimited_ocr_v2",\n    "dsv4",\n'),
        ),
    ],
    "sglang/srt/arg_groups/moe_hook.py": [
        (
            (
                '                "mxfp8",\n'
                '                "minimax_m3_nvfp4",\n'
                "            ]\n"
                "            or model_config_of(server_args).nvfp4_moe_meta is not None\n"
                "        ), (\n"
                "            f\"Invalid quantization '{view.quantization}'. \\nFlashInfer CuteDSL MOE currently supports only: 'modelopt_fp4', 'modelopt_mixed' (with NVFP4 MoE layers), 'nvfp4_online', 'mxfp8', 'minimax_m3_nvfp4', or hybrid NVFP4 models.\"\n"
                "        )\n"
                '        if view.moe_a2a_backend == "none":\n'
            ),
            (
                '                "mxfp8",\n'
                '                "minimax_m3_nvfp4",\n'
                '                "mistral5_mx",\n'
                "            ]\n"
                "            or model_config_of(server_args).nvfp4_moe_meta is not None\n"
                "        ), (\n"
                "            f\"Invalid quantization '{view.quantization}'. \\nFlashInfer CuteDSL MOE currently supports only: 'modelopt_fp4', 'modelopt_mixed' (with NVFP4 MoE layers), 'nvfp4_online', 'mxfp8', 'minimax_m3_nvfp4', 'mistral5_mx', or hybrid NVFP4 models.\"\n"
                "        )\n"
                '        if view.moe_a2a_backend == "none":\n'
            ),
        ),
    ],
    "sglang/srt/arg_groups/nemotron_shortcut_hook.py": [
        (
            (
                "from typing import Any\n"
                "\n"
                "from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view\n"
                "from sglang.srt.arg_groups.overrides import declare_resolution\n"
                "from sglang.srt.configs.nemotron_shortcut import TEXT_MODEL_TYPE\n"
                "from sglang.srt.environ import envs\n"
            ),
            (
                "from typing import Any\n"
                "\n"
                "import torch\n"
                "\n"
                "from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view\n"
                "from sglang.srt.arg_groups.overrides import declare_resolution\n"
                "from sglang.srt.configs.mistral_large_5 import MISTRAL_LARGE_5_TEXT_MODEL_TYPE\n"
                "from sglang.srt.configs.nemotron_shortcut import TEXT_MODEL_TYPE\n"
                "from sglang.srt.environ import envs\n"
            ),
        ),
        (
            (
                "\n"
                '_NVFP4_QUANTIZATIONS = ("modelopt_fp4", "modelopt_mixed")\n'
                '_CUTEDSL_QUANTIZATIONS = (*_NVFP4_QUANTIZATIONS, "mxfp8")\n'
                "\n"
                "\n"
            ),
            (
                "\n"
                '_NVFP4_QUANTIZATIONS = ("modelopt_fp4", "modelopt_mixed")\n'
                '_CUTEDSL_QUANTIZATIONS = (*_NVFP4_QUANTIZATIONS, "mxfp8", "mistral5_mx")\n'
                "\n"
                "\n"
            ),
        ),
        (
            (
                '    take precedence."""\n'
                "    model_config = model_config_of(server_args)\n"
                "    if model_config.hf_text_config.model_type != TEXT_MODEL_TYPE:\n"
                "        return\n"
                "    cfg = resolving_view(server_args)\n"
                "    defaults = {}\n"
            ),
            (
                '    take precedence."""\n'
                "    model_config = model_config_of(server_args)\n"
                "    text_config = model_config.hf_text_config\n"
                "    if text_config.model_type not in (TEXT_MODEL_TYPE, MISTRAL_LARGE_5_TEXT_MODEL_TYPE):\n"
                "        return\n"
                "    is_mistral_large_5 = text_config.model_type == MISTRAL_LARGE_5_TEXT_MODEL_TYPE\n"
                "    cfg = resolving_view(server_args)\n"
                "    defaults = {}\n"
            ),
        ),
        (
            (
                "        )\n"
                '        defaults["moe_runner_backend"] = moe_runner_backend\n'
                "    if cfg.speculative_algorithm is not None:\n"
                "        defaults.update(_mtp_defaults(cfg, model_config.hf_text_config))\n"
                "    if defaults:\n"
                '        declare_resolution(server_args, "nemotron_shortcut_launch_defaults", **defaults)\n'
            ),
            (
                "        )\n"
                '        defaults["moe_runner_backend"] = moe_runner_backend\n'
                "    if is_mistral_large_5:\n"
                "        if _is_sm12x() and cfg.moe_runner_backend is None:\n"
                '            moe_runner_backend = defaults["moe_runner_backend"] = "marlin"\n'
                "        defaults.update(_mistral_large_5_defaults(cfg, text_config))\n"
                "    if cfg.speculative_algorithm is not None:\n"
                "        defaults.update(\n"
                "            _mtp_defaults(cfg, text_config, is_mistral_large_5=is_mistral_large_5)\n"
                "        )\n"
                "    if defaults:\n"
                '        declare_resolution(server_args, "nemotron_shortcut_launch_defaults", **defaults)\n'
            ),
        ),
        (
            (
                "\n"
                "\n"
                "def _mtp_defaults(cfg: Any, text_config: Any) -> dict:\n"
                '    """The MTP head ships in the target checkpoint, unquantized, with one\n'
                '    repeated layer trained for num_nextn_predict_layers chain steps."""\n'
                "    defaults = {}\n"
                "    if cfg.speculative_draft_model_path is None:\n"
                '        defaults["speculative_draft_model_path"] = cfg.model_path\n'
                "    if cfg.speculative_moe_runner_backend is None:\n"
                '        defaults["speculative_moe_runner_backend"] = "triton"\n'
                "    if (\n"
                "        cfg.speculative_num_steps is None\n"
            ),
            (
                "\n"
                "\n"
                "def _is_sm12x() -> bool:\n"
                "    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12\n"
                "\n"
                "\n"
                "def _mistral_large_5_defaults(cfg: Any, text_config: Any) -> dict:\n"
                "    defaults = {}\n"
                "    for flag, backend in (\n"
                '        ("--attention-backend", cfg.attention_backend),\n'
                '        ("--prefill-attention-backend", cfg.prefill_attention_backend),\n'
                '        ("--decode-attention-backend", cfg.decode_attention_backend),\n'
                "    ):\n"
                '        if backend not in (None, "sparse_mqa"):\n'
                "            raise ValueError(\n"
                '                f"Mistral 5 attention runs on the sparse_mqa backend; got {flag} {backend}."\n'
                "            )\n"
                "    if cfg.attention_backend is None:\n"
                '        defaults["attention_backend"] = "sparse_mqa"\n'
                "    if text_config.lm_head_in_fp32 and not cfg.enable_fp32_lm_head:\n"
                "        # The checkpoint computes its unembedding logits in FP32.\n"
                '        defaults["enable_fp32_lm_head"] = True\n'
                '    if cfg.kv_cache_dtype == "auto" and text_config.dsa_fp8_kv_cache:\n'
                "        # Sparse MQA reads the checkpoint's fp8_ds_mla rows.\n"
                '        defaults["kv_cache_dtype"] = "fp8_e4m3"\n'
                "    if cfg.page_size is None:\n"
                "        # The index keys live in DeepGEMM's 64-token pages.\n"
                '        defaults["page_size"] = 64\n'
                "    return defaults\n"
                "\n"
                "\n"
                "def _mtp_defaults(cfg: Any, text_config: Any, *, is_mistral_large_5: bool) -> dict:\n"
                '    """The MTP head ships in the target checkpoint with one repeated layer\n'
                "    trained for num_nextn_predict_layers chain steps; its experts are BF16\n"
                '    (Nemotron Shortcut) or MXFP4 (Mistral 5)."""\n'
                "    defaults = {}\n"
                "    if cfg.speculative_draft_model_path is None:\n"
                '        defaults["speculative_draft_model_path"] = cfg.model_path\n'
                "    if cfg.speculative_moe_runner_backend is None:\n"
                '        defaults["speculative_moe_runner_backend"] = (\n'
                '            ("marlin" if _is_sm12x() else "flashinfer_cutedsl")\n'
                "            if is_mistral_large_5\n"
                '            else "triton"\n'
                "        )\n"
                "    if (\n"
                "        cfg.speculative_num_steps is None\n"
            ),
        ),
    ],
    "sglang/srt/configs/all_configs.py": [
        (
            (
                "from sglang.srt.configs.minicpmv4_7 import MiniCPMV4_7Config\n"
                "from sglang.srt.configs.minimax_vl import MiniMaxM3VLConfig\n"
                "from sglang.srt.configs.muse_glimmer import (\n"
                "    MuseGlimmerAssistantConfig,\n"
            ),
            (
                "from sglang.srt.configs.minicpmv4_7 import MiniCPMV4_7Config\n"
                "from sglang.srt.configs.minimax_vl import MiniMaxM3VLConfig\n"
                "from sglang.srt.configs.mistral_large_5 import (\n"
                "    MistralLarge5Config,\n"
                "    MistralLarge5TextConfig,\n"
                ")\n"
                "from sglang.srt.configs.muse_glimmer import (\n"
                "    MuseGlimmerAssistantConfig,\n"
            ),
        ),
        (
            ('    "Step3p5Config",\n    "MiniMaxM3VLConfig",\n    "Spark2_5Config",\n    "Step3p7Config",\n'),
            (
                '    "Step3p5Config",\n'
                '    "MiniMaxM3VLConfig",\n'
                '    "MistralLarge5Config",\n'
                '    "MistralLarge5TextConfig",\n'
                '    "Spark2_5Config",\n'
                '    "Step3p7Config",\n'
            ),
        ),
    ],
    "sglang/srt/configs/model_config.py": [
        (
            (
                "        if (\n"
                "            is_draft_model\n"
                '            and self.hf_config.architectures[0] == "NemotronH_Omni_Reasoning_V3"\n'
                "        ):\n"
            ),
            (
                "        if (\n"
                "            is_draft_model\n"
                "            and self.hf_config.architectures[0]\n"
                '            == "MistralLarge5ForConditionalGeneration"\n'
                "        ):\n"
                "            # Deep-copy: the target's ModelConfig may share this hf_config object.\n"
                "            self.hf_config = copy.deepcopy(self.hf_config)\n"
                "            self.hf_text_config = get_hf_text_config(self.hf_config)\n"
                '            self.hf_config.architectures[0] = "MistralLarge5MTP"\n'
                "\n"
                "        if (\n"
                "            is_draft_model\n"
                '            and self.hf_config.architectures[0] == "NemotronH_Omni_Reasoning_V3"\n'
                "        ):\n"
            ),
        ),
        (
            ('            "fp8",\n            "marlin",\n            "modelopt_fp8",\n            "modelopt_fp4",\n'),
            (
                '            "fp8",\n'
                '            "marlin",\n'
                '            "mistral5_mx",\n'
                '            "modelopt_fp8",\n'
                '            "modelopt_fp4",\n'
            ),
        ),
        (
            (
                '    "NemotronH_Omni_Reasoning_V3",\n'
                '    "Nemotron4ForConditionalGeneration",\n'
                '    "MuseGlimmerForConditionalGeneration",\n'
                '    "MuseSparkForConditionalGeneration",\n'
            ),
            (
                '    "NemotronH_Omni_Reasoning_V3",\n'
                '    "Nemotron4ForConditionalGeneration",\n'
                '    "MistralLarge5ForConditionalGeneration",\n'
                '    "MuseGlimmerForConditionalGeneration",\n'
                '    "MuseSparkForConditionalGeneration",\n'
            ),
        ),
    ],
    "sglang/srt/configs/nemotron_shortcut.py": [
        (
            ("    mamba2_state_dtype,\n)\n\n# The checkpoint's text-config model_type.\n"),
            (
                "    mamba2_state_dtype,\n"
                ")\n"
                "from sglang.srt.configs.mistral_large_5 import (\n"
                "    MISTRAL_LARGE_5_ARCH,\n"
                "    MISTRAL_LARGE_5_MTP_ARCH,\n"
                "    is_mistral_large_5_text_config,\n"
                ")\n"
                "\n"
                "# The checkpoint's text-config model_type.\n"
            ),
        ),
        (
            (
                "\n"
                "def check_supported_text_config(text_config: PretrainedConfig) -> None:\n"
                "    settings = text_config.to_dict()\n"
                "    unsupported = {\n"
            ),
            (
                "\n"
                "def check_supported_text_config(text_config: PretrainedConfig) -> None:\n"
                "    if is_mistral_large_5_text_config(text_config):\n"
                "        # Built and checked by configs/mistral_large_5.py from params.json.\n"
                "        return\n"
                "    settings = text_config.to_dict()\n"
                "    unsupported = {\n"
            ),
        ),
        (
            (
                "\n"
                "def is_nemotron_shortcut_text_config(config: PretrainedConfig) -> bool:\n"
                "    return config.model_type == TEXT_MODEL_TYPE\n"
                "\n"
                "\n"
            ),
            (
                "\n"
                "def is_nemotron_shortcut_text_config(config: PretrainedConfig) -> bool:\n"
                '    """Nemotron Shortcut, or Mistral 5 on the same stack."""\n'
                "    return config.model_type == TEXT_MODEL_TYPE or is_mistral_large_5_text_config(\n"
                "        config\n"
                "    )\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "        return None\n"
                "    text_config = hf_config.get_text_config()\n"
                "    if is_nemotron_shortcut_text_config(text_config):\n"
                "        return text_config.index_head_dim\n"
                "    return None\n"
                "\n"
                "\n"
                "def _is_nemotron_shortcut_config(config: PretrainedConfig) -> bool:\n"
                "    return is_nemotron_shortcut_text_config(config.get_text_config())\n"
                "\n"
                "\n"
            ),
            (
                "        return None\n"
                "    text_config = hf_config.get_text_config()\n"
                "    if text_config.model_type == TEXT_MODEL_TYPE:\n"
                "        return text_config.index_head_dim\n"
                "    return None\n"
                "\n"
                "\n"
                "def uses_sparse_mqa(hf_config: PretrainedConfig) -> bool:\n"
                '    """Whether sparse MQA serves this model\'s attention: Mistral 5, target and\n'
                '    MTP draft (layers/attention/sparse_mqa_backend.py)."""\n'
                "    return isinstance(hf_config, PretrainedConfig) and is_mistral_large_5_text_config(\n"
                "        hf_config.get_text_config()\n"
                "    )\n"
                "\n"
                "\n"
                "def _is_nemotron_shortcut_config(config: PretrainedConfig) -> bool:\n"
                "    return config.get_text_config().model_type == TEXT_MODEL_TYPE\n"
                "\n"
                "\n"
                "def _is_mistral_large_5_config(config: PretrainedConfig) -> bool:\n"
                "    return is_mistral_large_5_text_config(config.get_text_config())\n"
                "\n"
                "\n"
            ),
        ),
        (
            ("    )\n)\n"),
            (
                "    )\n"
                ")\n"
                "register_linear_attn_model(\n"
                "    LinearAttnModelSpec(\n"
                "        config_class=PretrainedConfig,\n"
                "        config_predicate=_is_mistral_large_5_config,\n"
                "        config_view=_nemotron_shortcut_layout,\n"
                "        backend_class_name=(\n"
                '            "sglang.srt.layers.attention.linear.gdp_backend.GDPAttnBackend"\n'
                "        ),\n"
                "        arch_names=[MISTRAL_LARGE_5_ARCH, MISTRAL_LARGE_5_MTP_ARCH],\n"
                "        uses_mamba_radix_cache=True,\n"
                "        support_mamba_cache=True,\n"
                "        support_mamba_cache_extra_buffer=True,\n"
                "    )\n"
                ")\n"
            ),
        ),
    ],
    "sglang/srt/hf_transformers/common.py": [
        (
            (
                "    MiniCPMV4_7Config,\n"
                "    MiniMaxM3VLConfig,\n"
                "    MultiModalityConfig,\n"
                "    MuseGlimmerAssistantConfig,\n"
            ),
            (
                "    MiniCPMV4_7Config,\n"
                "    MiniMaxM3VLConfig,\n"
                "    MistralLarge5Config,\n"
                "    MistralLarge5TextConfig,\n"
                "    MultiModalityConfig,\n"
                "    MuseGlimmerAssistantConfig,\n"
            ),
        ),
        (
            ("        InklingMMConfig,\n        MiniMaxM3VLConfig,\n        Xing4_0Config,\n        XllmConfig,\n"),
            (
                "        InklingMMConfig,\n"
                "        MiniMaxM3VLConfig,\n"
                "        MistralLarge5Config,\n"
                "        MistralLarge5TextConfig,\n"
                "        Xing4_0Config,\n"
                "        XllmConfig,\n"
            ),
        ),
    ],
    "sglang/srt/hf_transformers/mistral_utils.py": [
        (
            (
                "from transformers import AutoConfig, PretrainedConfig, WhisperConfig\n"
                "\n"
                "from sglang.srt.utils import logger\n"
                "from sglang.srt.utils.common import find_local_repo_dir\n"
            ),
            (
                "from transformers import AutoConfig, PretrainedConfig, WhisperConfig\n"
                "\n"
                "from sglang.srt.configs.mistral_large_5 import (\n"
                "    is_mistral_large_5_params,\n"
                "    mistral_large_5_config_dict,\n"
                ")\n"
                "from sglang.srt.utils import logger\n"
                "from sglang.srt.utils.common import find_local_repo_dir\n"
            ),
        ),
        (
            (
                ") -> tuple[dict, PretrainedConfig]:\n"
                "    config_dict.update(kwargs)\n"
                '    has_explicit_max_seq_len = "max_seq_len" in config_dict\n'
                "    config_dict = _remap_general_mistral_args(config_dict)\n"
            ),
            (
                ") -> tuple[dict, PretrainedConfig]:\n"
                "    config_dict.update(kwargs)\n"
                "    if is_mistral_large_5_params(config_dict):\n"
                "        config_dict = mistral_large_5_config_dict(config_dict, model)\n"
                "        return config_dict, PretrainedConfig.from_dict(config_dict)\n"
                '    has_explicit_max_seq_len = "max_seq_len" in config_dict\n'
                "    config_dict = _remap_general_mistral_args(config_dict)\n"
            ),
        ),
    ],
    "sglang/srt/hf_transformers/processor.py": [
        (
            (
                "from transformers.utils import cached_file\n"
                "\n"
                "from sglang.srt.multimodal.customized_mm_processor_utils import _CUSTOMIZED_MM_PROCESSOR\n"
                "from sglang.srt.utils import logger\n"
            ),
            (
                "from transformers.utils import cached_file\n"
                "\n"
                "from sglang.srt.configs.mistral_large_5 import MISTRAL_LARGE_5_MODEL_TYPE\n"
                "from sglang.srt.multimodal.customized_mm_processor_utils import _CUSTOMIZED_MM_PROCESSOR\n"
                "from sglang.srt.utils import logger\n"
            ),
        ),
        (
            (
                '        if config.model_type == "minimax_m3_vl":\n'
                "            processor = _get_minimax_m31_processor(tokenizer_name, config, revision)\n"
                '        elif "InternVL3_5" in tokenizer_name:\n'
                "            processor = AutoTokenizer.from_pretrained(\n"
            ),
            (
                '        if config.model_type == "minimax_m3_vl":\n'
                "            processor = _get_minimax_m31_processor(tokenizer_name, config, revision)\n"
                "        elif config.model_type == MISTRAL_LARGE_5_MODEL_TYPE:\n"
                "            # No config.json in the repo: AutoProcessor fails for a hub id when offline.\n"
                "            processor = get_tokenizer(\n"
                "                tokenizer_name,\n"
                "                trust_remote_code=trust_remote_code,\n"
                "                tokenizer_revision=revision,\n"
                "            )\n"
                '        elif "InternVL3_5" in tokenizer_name:\n'
                "            processor = AutoTokenizer.from_pretrained(\n"
            ),
        ),
        (
            (
                "        kwargs,\n"
                "    )\n"
                "    if (\n"
                "        isinstance(processor, PreTrainedTokenizerBase)\n"
                '        and getattr(config, "model_type", None) == "pixtral"\n'
                "    ):\n"
                "        processor = wrap_as_pixtral(processor, config)\n"
            ),
            (
                "        kwargs,\n"
                "    )\n"
                "    if isinstance(processor, PreTrainedTokenizerBase) and config.model_type in (\n"
                '        "pixtral",\n'
                "        MISTRAL_LARGE_5_MODEL_TYPE,\n"
                "    ):\n"
                "        processor = wrap_as_pixtral(processor, config)\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/attention_registry.py": [
        (
            ("\n    return QwenSparseAttnBackend(runner)\n\n\n"),
            (
                "\n"
                "    return QwenSparseAttnBackend(runner)\n"
                "\n"
                "\n"
                '@register_attention_backend("sparse_mqa")\n'
                "def create_sparse_mqa_backend(runner):\n"
                "    from sglang.srt.layers.attention.sparse_mqa_backend import (\n"
                "        create_sparse_mqa_backend,\n"
                "    )\n"
                "\n"
                "    return create_sparse_mqa_backend(runner)\n"
                "\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/graph_utils.py": [
        (
            (
                '        "idx_q",\n'
                '        "sdsa_index_q",\n'
                '        "mxfp8_norm_rope_positions",\n'
                '        "mxfp8_norm_rope_temp_scale",\n'
            ),
            (
                '        "idx_q",\n'
                '        "sdsa_index_q",\n'
                '        "mqa_index_q",\n'
                '        "mqa_index_weights",\n'
                '        "mxfp8_norm_rope_positions",\n'
                '        "mxfp8_norm_rope_temp_scale",\n'
            ),
        ),
        (
            (
                '    "sdsa_index_q",\n'
                '    "sdsa_index_k",\n'
                ")\n"
                "# The per-row inputs that follow K and V rather than the queries.\n"
                "_KEY_ROW_KWARGS = frozenset(\n"
                '    {"k_rope", "k_descale", "v_descale", "idx_k", "idx_v", "sdsa_index_k"}\n'
                ")\n"
                "\n"
            ),
            (
                '    "sdsa_index_q",\n'
                '    "sdsa_index_k",\n'
                '    "mqa_index_q",\n'
                '    "mqa_index_k",\n'
                '    "mqa_index_weights",\n'
                ")\n"
                "# The per-row inputs that follow K and V rather than the queries.\n"
                "_KEY_ROW_KWARGS = frozenset(\n"
                "    {\n"
                '        "k_rope",\n'
                '        "k_descale",\n'
                '        "v_descale",\n'
                '        "idx_k",\n'
                '        "idx_v",\n'
                '        "sdsa_index_k",\n'
                '        "mqa_index_k",\n'
                "    }\n"
                ")\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/linear/gdp_backend.py": [
        (
            (
                "    causal_conv1d_update,\n"
                ")\n"
                "from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase\n"
                "from sglang.srt.layers.attention.linear.utils import (\n"
            ),
            (
                "    causal_conv1d_update,\n"
                ")\n"
                "from sglang.kernels.ops.mamba.gdp_step_triton import gdp_step\n"
                "from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase\n"
                "from sglang.srt.layers.attention.linear.utils import (\n"
            ),
        ),
        (
            ("    assert beta.shape[0] == a.shape[0] * num_householder\n    return log_alpha.exp(), beta\n\n\n"),
            (
                "    assert beta.shape[0] == a.shape[0] * num_householder\n"
                "    return log_alpha.exp(), beta\n"
                "\n"
                "\n"
                "def gdp_prefill_fla(\n"
                "    *,\n"
                "    query: torch.Tensor,\n"
                "    key: torch.Tensor,\n"
                "    value: torch.Tensor,\n"
                "    alpha: torch.Tensor,\n"
                "    beta: torch.Tensor,\n"
                "    ssm_states: torch.Tensor,\n"
                "    cache_indices: torch.Tensor,\n"
                "    cu_seqlens: torch.Tensor,\n"
                ") -> torch.Tensor:\n"
                '    """Exact n-Householder GDP prefill via n*T reduction to Triton FLA\n'
                '    ``chunk_gated_delta_rule`` (updates ``ssm_states[cache_indices]`` in place)."""\n'
                "    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule\n"
                "\n"
                "    num_tokens, n, num_heads, head_k_dim = key.shape\n"
                "    head_v_dim = value.shape[-1]\n"
                "    if num_tokens == 0:\n"
                "        return value.new_empty((0, num_heads, head_v_dim))\n"
                "\n"
                "    log_alpha = alpha.float().clamp_min(1e-38).log()\n"
                "    q_exp = query.new_zeros((1, num_tokens, n, num_heads, head_k_dim))\n"
                "    q_exp[0, :, n - 1] = query\n"
                "    q_exp = q_exp.view(1, num_tokens * n, num_heads, head_k_dim)\n"
                "\n"
                "    k_exp = key.reshape(1, num_tokens * n, num_heads, head_k_dim).contiguous()\n"
                "    v_exp = value.reshape(1, num_tokens * n, num_heads, head_v_dim).contiguous()\n"
                "\n"
                "    g_exp = torch.zeros(\n"
                "        (1, num_tokens, n, num_heads), dtype=torch.float32, device=query.device\n"
                "    )\n"
                "    g_exp[0, :, 0] = log_alpha\n"
                "    g_exp = g_exp.view(1, num_tokens * n, num_heads)\n"
                "\n"
                "    b_exp = beta.float().reshape(1, num_tokens * n, num_heads).contiguous()\n"
                "    cu_exp = cu_seqlens.to(torch.int64) * n\n"
                "\n"
                "    o_exp, *_ = chunk_gated_delta_rule(\n"
                "        q=q_exp,\n"
                "        k=k_exp,\n"
                "        v=v_exp,\n"
                "        g=g_exp,\n"
                "        beta=b_exp,\n"
                "        initial_state=ssm_states,\n"
                "        initial_state_indices=cache_indices.to(torch.int32).contiguous(),\n"
                "        cu_seqlens=cu_exp,\n"
                "        head_first=False,\n"
                "        use_qk_l2norm_in_kernel=True,\n"
                "        inplace_update=True,\n"
                "    )\n"
                "    return o_exp[0, n - 1 :: n].contiguous()\n"
                "\n"
                "\n"
                "def gdp_decode_triton(\n"
                "    *,\n"
                "    layer: RadixLinearAttention,\n"
                "    query: torch.Tensor,\n"
                "    key: torch.Tensor,\n"
                "    value: torch.Tensor,\n"
                "    a: torch.Tensor,\n"
                "    b: torch.Tensor,\n"
                "    ssm_states: torch.Tensor,\n"
                "    cache_indices: torch.Tensor,\n"
                ") -> torch.Tensor:\n"
                "    batch, n, num_heads, _ = key.shape\n"
                "    slots = cache_indices[:batch]\n"
                "    out = gdp_step(\n"
                "        q=query.unsqueeze(1),\n"
                "        k=key.unsqueeze(1),\n"
                "        v=value.unsqueeze(1),\n"
                "        a=a.view(batch, 1, num_heads),\n"
                "        b=b.view(batch, 1, n, num_heads),\n"
                "        A_log=layer.A_log,\n"
                "        dt_bias=layer.dt_bias,\n"
                "        state=ssm_states,\n"
                "        read_slots=slots,\n"
                "        write_state=ssm_states,\n"
                "        write_slots=slots.unsqueeze(1),\n"
                "    )\n"
                "    return out.squeeze(1)\n"
                "\n"
                "\n"
                "def gdp_verify_triton(\n"
                "    *,\n"
                "    layer: RadixLinearAttention,\n"
                "    query: torch.Tensor,\n"
                "    key: torch.Tensor,\n"
                "    value: torch.Tensor,\n"
                "    a: torch.Tensor,\n"
                "    b: torch.Tensor,\n"
                "    ssm_states: torch.Tensor,\n"
                "    cache_indices: torch.Tensor,\n"
                "    scratch: torch.Tensor,\n"
                "    scratch_rows: torch.Tensor,\n"
                "    num_draft_tokens: int,\n"
                ") -> torch.Tensor:\n"
                "    num_tokens, n, num_heads, head_k_dim = key.shape\n"
                "    batch = num_tokens // num_draft_tokens\n"
                "    head_v_dim = value.shape[-1]\n"
                "    # Rows as wide as the commit reads; sgl-project/sglang#59290's FlashInfer verify has this bug under adaptive.\n"
                "    base = scratch_rows[:batch].to(torch.int64) * scratch.shape[1]\n"
                "    steps = torch.arange(num_draft_tokens, device=base.device)\n"
                "    out = gdp_step(\n"
                "        q=query.view(batch, num_draft_tokens, num_heads, head_k_dim),\n"
                "        k=key.view(batch, num_draft_tokens, n, num_heads, head_k_dim),\n"
                "        v=value.view(batch, num_draft_tokens, n, num_heads, head_v_dim),\n"
                "        a=a.view(batch, num_draft_tokens, num_heads),\n"
                "        b=b.view(batch, num_draft_tokens, n, num_heads),\n"
                "        A_log=layer.A_log,\n"
                "        dt_bias=layer.dt_bias,\n"
                "        state=ssm_states,\n"
                "        read_slots=cache_indices[:batch],\n"
                "        write_state=scratch.view(-1, *scratch.shape[2:]),\n"
                "        write_slots=base[:, None] + steps,\n"
                "    )\n"
                "    return out.view(num_tokens, num_heads, head_v_dim)\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "    if major == 9:\n"
                '        return "cake"\n'
                "    raise NotImplementedError(\n"
                '        f"Nemotron Shortcut GDP needs an SM90 or SM100-family GPU, got SM{major}x."\n'
            ),
            (
                "    if major == 9:\n"
                '        return "cake"\n'
                "    if major == 12:\n"
                '        return "triton"\n'
                "    raise NotImplementedError(\n"
                '        f"Nemotron Shortcut GDP needs an SM90 or SM100-family GPU, got SM{major}x."\n'
            ),
        ),
        (
            (
                "        )\n"
                "        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))\n"
                "        out = gdp_decode_flashinfer(\n"
                "            layer=layer,\n"
                "            query=query,\n"
            ),
            (
                "        )\n"
                "        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))\n"
                "        decode = (\n"
                "            gdp_decode_triton\n"
                '            if self.prefill_backend == "triton"\n'
                "            else gdp_decode_flashinfer\n"
                "        )\n"
                "        out = decode(\n"
                "            layer=layer,\n"
                "            query=query,\n"
            ),
        ),
        (
            (
                "        mixed = mixed.transpose(1, 2).reshape(mixed_qkv.shape[0], -1)\n"
                "        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))\n"
                "        return gdp_verify_flashinfer(\n"
                "            layer=layer,\n"
                "            query=query,\n"
            ),
            (
                "        mixed = mixed.transpose(1, 2).reshape(mixed_qkv.shape[0], -1)\n"
                "        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))\n"
                "        verify = (\n"
                "            gdp_verify_triton\n"
                '            if self.prefill_backend == "triton"\n'
                "            else gdp_verify_flashinfer\n"
                "        )\n"
                "        return verify(\n"
                "            layer=layer,\n"
                "            query=query,\n"
            ),
        ),
        (
            (
                "        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens\n"
                "    ) -> torch.Tensor:\n"
                "        return gdp_prefill_flashinfer(\n"
                "            query=query,\n"
            ),
            (
                "        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens\n"
                "    ) -> torch.Tensor:\n"
                '        if self.prefill_backend == "triton":\n'
                "            return gdp_prefill_fla(\n"
                "                query=query,\n"
                "                key=key,\n"
                "                value=value,\n"
                "                alpha=alpha,\n"
                "                beta=beta,\n"
                "                ssm_states=ssm_states,\n"
                "                cache_indices=cache_indices,\n"
                "                cu_seqlens=cu_seqlens,\n"
                "            )\n"
                "        return gdp_prefill_flashinfer(\n"
                "            query=query,\n"
            ),
        ),
    ],
    "sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py": [
        (
            (
                "import triton.language as tl\n"
                "\n"
                "from sglang.kernels.ops.activation.minimax_m3_swiglu import swiglu_oai_split\n"
                "from sglang.srt.layers import zero_copy_context\n"
            ),
            (
                "import triton.language as tl\n"
                "\n"
                "from sglang.kernels.ops.moe.clamped_relu2_triton import clamped_relu2\n"
                "from sglang.kernels.ops.activation.minimax_m3_swiglu import swiglu_oai_split\n"
                "from sglang.srt.layers import zero_copy_context\n"
            ),
        ),
        (
            (
                "        intermediate_cache2 = F.silu(intermediate_cache1.view(-1, N))\n"
                '    elif activation == "relu2" and not is_gated:\n'
                "        intermediate_cache2 = torch.square(F.relu(intermediate_cache1.view(-1, N)))\n"
                "    else:\n"
                '        raise ValueError(f"Unsupported activation: {activation=}, with {is_gated=}")\n'
            ),
            (
                "        intermediate_cache2 = F.silu(intermediate_cache1.view(-1, N))\n"
                '    elif activation == "relu2" and not is_gated:\n'
                "        intermediate = intermediate_cache1.view(-1, N)\n"
                "        if clamp_limit:\n"
                "            intermediate_cache2 = clamped_relu2(intermediate, clamp_limit)\n"
                "        else:\n"
                "            intermediate_cache2 = torch.square(F.relu(intermediate))\n"
                "    else:\n"
                '        raise ValueError(f"Unsupported activation: {activation=}, with {is_gated=}")\n'
            ),
        ),
    ],
    "sglang/srt/layers/moe/moe_runner/flashinfer_cutedsl.py": [
        (
            (
                "\n"
                '    ``quant_mode`` defaults to the NVFP4 modes; ``"mxfp8"`` serves MXFP8\n'
                "    experts (E4M3 weights with UE8M0 block-32 scales and MXFP8 activations),\n"
                "    whose block scales carry the whole dequantization, so no alphas apply.\n"
                "\n"
                "    The wrapper is created lazily (not in __init__ / create_weights) because\n"
            ),
            (
                "\n"
                '    ``quant_mode`` defaults to the NVFP4 modes; ``"mxfp8"`` serves MXFP8\n'
                "    experts (E4M3 weights with UE8M0 block-32 scales and MXFP8 activations) and\n"
                '    ``"w4a8"`` MXFP4 experts with MXFP8 activations, whose block scales carry\n'
                "    the whole dequantization, so no alphas apply.\n"
                "\n"
                "    The wrapper is created lazily (not in __init__ / create_weights) because\n"
            ),
        ),
        (
            (
                "        )\n"
                "\n"
                '        if quant_mode == "mxfp8":\n'
                "            ones = torch.ones(\n"
                "                layer.num_local_experts,\n"
            ),
            (
                "        )\n"
                "\n"
                '        if quant_mode in ("mxfp8", "w4a8"):\n'
                "            ones = torch.ones(\n"
                "                layer.num_local_experts,\n"
            ),
        ),
        (
            (
                "        x_sf = None\n"
                "        per_token_scale = None\n"
                '    elif quant_info.quant_mode == "mxfp8":\n'
                "        from flashinfer import mxfp8_quantize\n"
                "\n"
            ),
            (
                "        x_sf = None\n"
                "        per_token_scale = None\n"
                '    elif quant_info.quant_mode in ("mxfp8", "w4a8"):\n'
                "        from flashinfer import mxfp8_quantize\n"
                "\n"
            ),
        ),
        (
            (
                "        per_token_scale = None\n"
                "\n"
                '    if quant_info.quant_mode in ("w4a4", "w4a8"):\n'
                "        seq_len, hidden_size = hidden_states.shape\n"
                "        x_fp4 = x_fp4.reshape(seq_len, hidden_size // 2)\n"
            ),
            (
                "        per_token_scale = None\n"
                "\n"
                '    if quant_info.quant_mode == "w4a4":\n'
                "        seq_len, hidden_size = hidden_states.shape\n"
                "        x_fp4 = x_fp4.reshape(seq_len, hidden_size // 2)\n"
            ),
        ),
    ],
    "sglang/srt/layers/moe/moe_runner/marlin.py": [
        (
            (
                "            runner_config.gemm1_clamp_limit\n"
                "            if runner_config.gemm1_alpha is not None\n"
                "            else runner_config.swiglu_limit\n"
                "        ),\n"
            ),
            (
                "            runner_config.gemm1_clamp_limit\n"
                "            if runner_config.gemm1_alpha is not None\n"
                '            or runner_config.activation == "relu2"\n'
                "            else runner_config.swiglu_limit\n"
                "        ),\n"
            ),
        ),
    ],
    "sglang/srt/layers/quantization/__init__.py": [
        (
            (
                "from sglang.srt.layers.quantization.humming import HummingConfig\n"
                "from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4Config\n"
                "from sglang.srt.layers.quantization.mlx import MlxQuantizationConfig\n"
                "from sglang.srt.layers.quantization.modelopt_quant import (\n"
            ),
            (
                "from sglang.srt.layers.quantization.humming import HummingConfig\n"
                "from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4Config\n"
                "from sglang.srt.layers.quantization.mistral5_mx import Mistral5MxConfig\n"
                "from sglang.srt.layers.quantization.mlx import MlxQuantizationConfig\n"
                "from sglang.srt.layers.quantization.modelopt_quant import (\n"
            ),
        ),
        (
            ('    "humming": HummingConfig,\n    "mxfp_w4a8": Mxfp4W4A8Config,\n}\n\n'),
            (
                '    "humming": HummingConfig,\n'
                '    "mxfp_w4a8": Mxfp4W4A8Config,\n'
                '    "mistral5_mx": Mistral5MxConfig,\n'
                "}\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/mem_cache/kv_cache_configurator.py": [
        (
            (
                '                "compressed QSA indexer (Qwen4-Exp); this model has none"\n'
                "            )\n"
                "        from sglang.srt.configs.nemotron_shortcut import sdsa_index_head_dim\n"
                "\n"
                "        sdsa_head_dim = sdsa_index_head_dim(self.model_config.hf_config)\n"
                "        if sdsa_head_dim is not None:\n"
            ),
            (
                '                "compressed QSA indexer (Qwen4-Exp); this model has none"\n'
                "            )\n"
                "        from sglang.srt.configs.nemotron_shortcut import (\n"
                "            sdsa_index_head_dim,\n"
                "            uses_sparse_mqa,\n"
                "        )\n"
                "\n"
                "        if uses_sparse_mqa(self.model_config.hf_config):\n"
                "            return self._build_sparse_mqa_kv_pool(\n"
                "                size=max_total_num_tokens,\n"
                "                full_attention_layer_ids=full_attention_layer_ids,\n"
                "                state_pool=state_pool,\n"
                "                quant_method=quant_method,\n"
                "            )\n"
                "        sdsa_head_dim = sdsa_index_head_dim(self.model_config.hf_config)\n"
                "        if sdsa_head_dim is not None:\n"
            ),
        ),
        (
            ("        )\n        return token_to_kv_pool\n\n    def _dflash_draft_kv_ring_bytes(self) -> int:\n"),
            (
                "        )\n"
                "        return token_to_kv_pool\n"
                "\n"
                "    def _build_sparse_mqa_kv_pool(\n"
                "        self, *, size: int, full_attention_layer_ids, state_pool, quant_method\n"
                "    ) -> KVCache:\n"
                "        from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool\n"
                "\n"
                "        if quant_method is not None or self.modelslim_cache_layout is not None:\n"
                "            raise ValueError(\n"
                '                "Sparse MQA attention stores bf16 or fp8_e4m3 rows only; "\n'
                '                f"--kv-cache-dtype {self.kv_cache_dtype_str} is not supported."\n'
                "            )\n"
                "        return SparseMqaTokenToKVPool(\n"
                "            size=size,\n"
                "            dtype=self.kv_cache_dtype,\n"
                "            page_size=self.pool_page_size,\n"
                "            full_attention_layer_ids=full_attention_layer_ids,\n"
                "            device=self.device,\n"
                "            mamba_pool=state_pool,\n"
                "            index_head_dim=self.model_config.hf_text_config.index_head_dim,\n"
                "            enable_memory_saver=get_exec().features.enable_memory_saver,\n"
                "            start_layer=self.layer_info.start_layer,\n"
                "            post_capture_active=self.post_capture_kv_active,\n"
                "        )\n"
                "\n"
                "    def _dflash_draft_kv_ring_bytes(self) -> int:\n"
            ),
        ),
    ],
    "sglang/srt/model_executor/pool_configurator.py": [
        (
            (
                "            dcp_size = get_parallel().attn_dcp_size\n"
                "\n"
                "        if kvc.modelslim_cache_layout is not None:\n"
                "            cell_size = (\n"
            ),
            (
                "            dcp_size = get_parallel().attn_dcp_size\n"
                "\n"
                "        from sglang.srt.configs.nemotron_shortcut import uses_sparse_mqa\n"
                "\n"
                "        if uses_sparse_mqa(model_config.hf_config):\n"
                "            from sglang.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool\n"
                "\n"
                "            return SparseMqaTokenToKVPool.bytes_per_token(\n"
                "                dtype=kv_cache_dtype, num_layers=effective_num_layers\n"
                "            )\n"
                "        if kvc.modelslim_cache_layout is not None:\n"
                "            cell_size = (\n"
            ),
        ),
    ],
    "sglang/srt/model_executor/runner/flashinfer_autotune.py": [
        (
            (
                "    )\n"
                "\n"
                '    if model_quantization == "mxfp8" or model_quantization == "minimax_m3_nvfp4":\n'
                "        fp8_gemm_needs_autotune = resolve_mxfp8_dense_gemm_backend().is_flashinfer()\n"
                '    elif model_quantization in ("modelopt", "modelopt_fp8", "modelopt_mixed"):\n'
            ),
            (
                "    )\n"
                "\n"
                '    if model_quantization in ("mxfp8", "minimax_m3_nvfp4", "mistral5_mx"):\n'
                "        fp8_gemm_needs_autotune = resolve_mxfp8_dense_gemm_backend().is_flashinfer()\n"
                '    elif model_quantization in ("modelopt", "modelopt_fp8", "modelopt_mixed"):\n'
            ),
        ),
    ],
    "sglang/srt/models/nemotron_shortcut.py": [
        (
            (
                "\n"
                "from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated\n"
                "from sglang.srt.configs.nemotron_shortcut import (\n"
                "    GDP_LAYER_TYPES,\n"
            ),
            (
                "\n"
                "from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated\n"
                "from sglang.srt.configs.mistral_large_5 import is_mistral_large_5_text_config\n"
                "from sglang.srt.configs.nemotron_shortcut import (\n"
                "    GDP_LAYER_TYPES,\n"
            ),
        ),
        (
            (
                "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n"
                "from sglang.srt.model_loader.weight_utils import default_weight_loader\n"
                "from sglang.srt.models.nemotron_shortcut_vision import (\n"
                "    NemotronShortcutMultiModalProjector,\n"
            ),
            (
                "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n"
                "from sglang.srt.model_loader.weight_utils import default_weight_loader\n"
                "from sglang.srt.models.mistral_large_5_indexer import MistralLarge5Indexer\n"
                "from sglang.srt.models.nemotron_shortcut_vision import (\n"
                "    NemotronShortcutMultiModalProjector,\n"
            ),
        ),
        (
            (
                "        projected, _ = self.in_proj(hidden_states)\n"
                "        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)\n"
                "        a = self._clamp_decay_input(a)\n"
                "        core = self.attn(forward_batch, mixed_qkv=mixed_vkq.contiguous(), a=a, b=b)\n"
                "        core = core.reshape(-1, self.value_dim)\n"
            ),
            (
                "        projected, _ = self.in_proj(hidden_states)\n"
                "        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)\n"
                "        if self.g_clamp_value is not None:\n"
                "            a = self._clamp_decay_input(a)\n"
                "        core = self.attn(forward_batch, mixed_qkv=mixed_vkq.contiguous(), a=a, b=b)\n"
                "        core = core.reshape(-1, self.value_dim)\n"
            ),
        ),
        (
            (
                "        quant_config: Optional[QuantizationConfig],\n"
                "        prefix: str,\n"
                "        use_sdsa: bool = True,\n"
                "    ):\n"
                "        super().__init__()\n"
            ),
            (
                "        quant_config: Optional[QuantizationConfig],\n"
                "        prefix: str,\n"
                "        use_indexer: bool = True,\n"
                "    ):\n"
                "        super().__init__()\n"
            ),
        ),
        (
            (
                '            prefix=add_prefix("o_proj", prefix),\n'
                "        )\n"
                "        # SDSA: the indexer's one-head query/key pick each query's top-k keys\n"
                "        # (layers/attention/sdsa_backend.py).\n"
                "        self.indexer = (\n"
                "            NemotronShortcutIndexer(\n"
                '                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)\n'
                "            )\n"
                "            if use_sdsa\n"
                "            else None\n"
                "        )\n"
            ),
            (
                '            prefix=add_prefix("o_proj", prefix),\n'
                "        )\n"
                "        # The indexer picks each query's top-k keys: one-head query/key for\n"
                "        # SDSA (sdsa_backend.py), multi-head FP8 queries with head weights for\n"
                "        # Mistral 5's sparse MQA (sparse_mqa_backend.py).\n"
                "        indexer_cls = (\n"
                "            MistralLarge5Indexer\n"
                "            if is_mistral_large_5_text_config(config)\n"
                "            else NemotronShortcutIndexer\n"
                "        )\n"
                "        self.indexer = (\n"
                "            indexer_cls(\n"
                '                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)\n'
                "            )\n"
                "            if use_indexer\n"
                "            else None\n"
                "        )\n"
            ),
        ),
        (
            (
                "            out = self.attn(q, k, v, forward_batch)\n"
                "        else:\n"
                "            index_q, _ = self.indexer.q_proj(hidden_states)\n"
                "            index_k, _ = self.indexer.k_proj(hidden_states)\n"
                "            out = self.attn(\n"
                "                q, k, v, forward_batch, sdsa_index_q=index_q, sdsa_index_k=index_k\n"
                "            )\n"
                "        out, _ = self.o_proj(out)\n"
                "        return out\n"
            ),
            (
                "            out = self.attn(q, k, v, forward_batch)\n"
                "        else:\n"
                "            out = self.attn(q, k, v, forward_batch, **self.indexer(hidden_states))\n"
                "        out, _ = self.o_proj(out)\n"
                "        return out\n"
            ),
        ),
        (
            ("        )\n\n\ndef route_logit_space(\n"),
            (
                "        )\n"
                "\n"
                "    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:\n"
                "        index_q, _ = self.q_proj(hidden_states)\n"
                "        index_k, _ = self.k_proj(hidden_states)\n"
                '        return {"sdsa_index_q": index_q, "sdsa_index_k": index_k}\n'
                "\n"
                "\n"
                "def route_logit_space(\n"
            ),
        ),
        (
            (
                "\n"
                "\n"
                "def _check_clamped_relu2_backend() -> None:\n"
                '    """The experts\' soft-clamped squared ReLU runs on FlashInfer\'s CuTe-DSL\n'
                '    NVFP4 / MXFP8 MoE and on Triton (BF16 experts, as in the MTP head)."""\n'
                "    backend = get_moe_runner_backend()\n"
                "    if backend.is_flashinfer_cutedsl() or backend.is_triton():\n"
                "        return\n"
                "    raise ValueError(\n"
            ),
            (
                "\n"
                "\n"
                "def route_score_space(\n"
                "    *,\n"
                "    hidden_states: torch.Tensor,\n"
                "    gating_output: torch.Tensor,\n"
                "    topk: int,\n"
                "    renormalize: bool,\n"
                "    bias: torch.Tensor,\n"
                ") -> tuple[torch.Tensor, torch.Tensor]:\n"
                '    """Select topk(sigmoid(logits) + bias), weight by the unbiased sigmoid\n'
                '    scores (routed_scaling_factor is applied by the caller)."""\n'
                "    scores = gating_output.float().sigmoid()\n"
                "    topk_ids = torch.topk(scores + bias, k=topk, dim=-1, sorted=False)[1]\n"
                "    topk_weights = scores.gather(1, topk_ids)\n"
                "    if renormalize:\n"
                "        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)\n"
                "    return topk_weights, topk_ids.to(torch.int32)\n"
                "\n"
                "\n"
                '_ROUTE_BY_BIAS_SPACE = {"logit": route_logit_space, "score": route_score_space}\n'
                "\n"
                "\n"
                "def _check_clamped_relu2_backend() -> None:\n"
                '    """The experts\' soft-clamped squared ReLU runs on FlashInfer\'s CuTe-DSL\n'
                '    NVFP4 / MXFP8 MoE and on Triton (BF16 experts, as in the MTP head)."""\n'
                "    backend = get_moe_runner_backend()\n"
                "    if backend.is_flashinfer_cutedsl() or backend.is_triton() or backend.is_marlin():\n"
                "        return\n"
                "    raise ValueError(\n"
            ),
        ),
        (
            (
                '            scoring_func="sigmoid",\n'
                "            custom_routing_function=functools.partial(\n"
                "                route_logit_space, bias=self.gate.e_score_correction_bias\n"
                "            ),\n"
                "            routed_scaling_factor=self.routed_scaling_factor,\n"
            ),
            (
                '            scoring_func="sigmoid",\n'
                "            custom_routing_function=functools.partial(\n"
                "                _ROUTE_BY_BIAS_SPACE[config.moe_router_bias_space],\n"
                "                bias=self.gate.e_score_correction_bias,\n"
                "            ),\n"
                "            routed_scaling_factor=self.routed_scaling_factor,\n"
            ),
        ),
        (
            (
                "\n"
                "class NemotronShortcutMoEAttentionLayer(nn.Module):\n"
                '    """Attention then latent MoE on a plain residual: the MTP block. Routed and\n'
                '    shared experts both read the post-attention state; the attention is dense."""\n'
                "\n"
                "    def __init__(self, config, layer_id, quant_config, prefix):\n"
                "        super().__init__()\n"
                "        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
                "        self.self_attn = NemotronShortcutAttention(\n"
            ),
            (
                "\n"
                "class NemotronShortcutMoEAttentionLayer(nn.Module):\n"
                '    """Attention then latent MoE on a plain residual: the MTP block; the\n'
                "    attention is dense (Nemotron Shortcut) or sparse MQA with the block's own\n"
                "    indexer (Mistral 5). The shared experts read the post-attention state, and\n"
                "    so do the routed experts unless ``shortcut``, where they read the block\n"
                '    input through their own norm."""\n'
                "\n"
                "    def __init__(self, config, layer_id, quant_config, prefix, shortcut=False):\n"
                "        super().__init__()\n"
                "        self.shortcut_input_layernorm = (\n"
                "            RMSNorm(config.hidden_size, eps=config.rms_norm_eps) if shortcut else None\n"
                "        )\n"
                "        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
                "        self.self_attn = NemotronShortcutAttention(\n"
            ),
        ),
        (
            (
                "            quant_config,\n"
                '            prefix=add_prefix("self_attn", prefix),\n'
                "            use_sdsa=False,\n"
                "        )\n"
                "        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
            ),
            (
                "            quant_config,\n"
                '            prefix=add_prefix("self_attn", prefix),\n'
                "            use_indexer=is_mistral_large_5_text_config(config),\n"
                "        )\n"
                "        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
            ),
        ),
        (
            (
                "        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch\n"
                "    ) -> torch.Tensor:\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
                "            hidden_states = hidden_states + self.self_attn(\n"
            ),
            (
                "        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch\n"
                "    ) -> torch.Tensor:\n"
                "        routed_input = (\n"
                "            None\n"
                "            if self.shortcut_input_layernorm is None\n"
                "            else self.shortcut_input_layernorm(hidden_states)\n"
                "        )\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
                "            hidden_states = hidden_states + self.self_attn(\n"
            ),
        ),
        (
            (
                "            )\n"
                "        moe_input = self.pre_moe_layernorm(hidden_states)\n"
                "        return hidden_states + self.moe(moe_input, moe_input, forward_batch)\n"
                "\n"
                "\n"
            ),
            (
                "            )\n"
                "        moe_input = self.pre_moe_layernorm(hidden_states)\n"
                "        if routed_input is None:\n"
                "            routed_input = moe_input\n"
                "        return hidden_states + self.moe(routed_input, moe_input, forward_batch)\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "        self.residual_readout = NemotronShortcutWideResidualRead(config)\n"
                "        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
                "\n"
                "    def get_input_embeddings(self) -> VocabParallelEmbedding:\n"
            ),
            (
                "        self.residual_readout = NemotronShortcutWideResidualRead(config)\n"
                "        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)\n"
                "        self.residual_dtype = (\n"
                "            torch.float32 if config.residual_in_fp32 else torch.get_default_dtype()\n"
                "        )\n"
                "\n"
                "    def get_input_embeddings(self) -> VocabParallelEmbedding:\n"
            ),
        ),
        (
            (
                "        if input_embeds is None:\n"
                "            input_embeds = self.embed_tokens(input_ids)\n"
                "        # The wide residual streams are carried in FP32.\n"
                "        streams = input_embeds.repeat(1, self.num_streams).float()\n"
                "        for layer in self.layers:\n"
                "            streams = layer(streams, forward_batch)\n"
            ),
            (
                "        if input_embeds is None:\n"
                "            input_embeds = self.embed_tokens(input_ids)\n"
                "        streams = input_embeds.repeat(1, self.num_streams).to(self.residual_dtype)\n"
                "        for layer in self.layers:\n"
                "            streams = layer(streams, forward_batch)\n"
            ),
        ),
    ],
    "sglang/srt/models/nemotron_shortcut_mtp.py": [
        (
            (
                "        quant_config: Optional[QuantizationConfig],\n"
                "        prefix: str,\n"
                "    ):\n"
                "        super().__init__()\n"
            ),
            (
                "        quant_config: Optional[QuantizationConfig],\n"
                "        prefix: str,\n"
                "        shortcut: bool = False,\n"
                "    ):\n"
                "        super().__init__()\n"
            ),
        ),
        (
            (
                "        # The draft worker's KV pool holds this one attention layer as layer 0.\n"
                "        self.block = NemotronShortcutMoEAttentionLayer(\n"
                '            config, 0, quant_config, add_prefix("block", prefix)\n'
                "        )\n"
                "        self.final_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)\n"
            ),
            (
                "        # The draft worker's KV pool holds this one attention layer as layer 0.\n"
                "        self.block = NemotronShortcutMoEAttentionLayer(\n"
                '            config, 0, quant_config, add_prefix("block", prefix), shortcut=shortcut\n'
                "        )\n"
                "        self.final_layernorm = RMSNorm(hidden, eps=config.rms_norm_eps)\n"
            ),
        ),
    ],
    "sglang/srt/models/pixtral.py": [
        (
            (
                "\n"
                "class VisionLanguageAdapter(nn.Module):\n"
                "    def __init__(self, args: VisionEncoderArgs, dim: int):\n"
                "        super().__init__()\n"
                "        assert isinstance(args, VisionEncoderArgs)\n"
            ),
            (
                "\n"
                "class VisionLanguageAdapter(nn.Module):\n"
                '    def __init__(self, args: VisionEncoderArgs, dim: int, gelu_approximate="none"):\n'
                "        super().__init__()\n"
                "        assert isinstance(args, VisionEncoderArgs)\n"
            ),
        ),
        (
            (
                "            bias=args.adapter_bias,\n"
                "        )\n"
                "        self.gelu = nn.GELU()\n"
                "        self.w_out = nn.Linear(dim, dim, bias=args.adapter_bias)\n"
                "\n"
            ),
            (
                "            bias=args.adapter_bias,\n"
                "        )\n"
                "        self.gelu = nn.GELU(approximate=gelu_approximate)\n"
                "        self.w_out = nn.Linear(dim, dim, bias=args.adapter_bias)\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/multimodal/processors/pixtral.py": [
        (
            (
                "from sglang.srt.managers.io_struct import EmbeddingReqInput\n"
                "from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput\n"
                "from sglang.srt.models.pixtral import (\n"
                "    PixtralForConditionalGeneration,\n"
            ),
            (
                "from sglang.srt.managers.io_struct import EmbeddingReqInput\n"
                "from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput\n"
                "from sglang.srt.models.mistral_large_5 import MistralLarge5ForConditionalGeneration\n"
                "from sglang.srt.models.pixtral import (\n"
                "    PixtralForConditionalGeneration,\n"
            ),
        ),
        (
            (
                "\n"
                "class PixtralProcessor(BaseMultimodalProcessor):\n"
                "    models = [PixtralVisionModel, PixtralForConditionalGeneration]\n"
                "    # Native Pixtral masks vision attention between images; its causal decoder\n"
                "    # receives their embeddings only at the per-image patch rows. The standalone\n"
            ),
            (
                "\n"
                "class PixtralProcessor(BaseMultimodalProcessor):\n"
                "    models = [\n"
                "        PixtralVisionModel,\n"
                "        PixtralForConditionalGeneration,\n"
                "        MistralLarge5ForConditionalGeneration,\n"
                "    ]\n"
                "    # Native Pixtral masks vision attention between images; its causal decoder\n"
                "    # receives their embeddings only at the per-image patch rows. The standalone\n"
            ),
        ),
    ],
    "sglang/srt/speculative/draft_utils.py": [
        (
            (
                "        # The draft runner's own backend, not the process-wide config.\n"
                "        self.draft_attn_backend = draft_model_runner.draft_attention_backend\n"
                "\n"
                "    def _create_backend(\n"
            ),
            (
                "        # The draft runner's own backend, not the process-wide config.\n"
                "        self.draft_attn_backend = draft_model_runner.draft_attention_backend\n"
                "        from sglang.srt.configs.nemotron_shortcut import uses_sparse_mqa\n"
                "\n"
                "        self.sparse_mqa = uses_sparse_mqa(draft_model_runner.model_config.hf_config)\n"
                "\n"
                "    def _create_backend(\n"
            ),
        ),
        (
            (
                "        if self.qsa_profile is not None:\n"
                "            return self._create_qwen_qsa_decode_backend()\n"
                "\n"
                "        # Returns a per-step CONTAINER, not an AttentionBackend, so\n"
            ),
            (
                "        if self.qsa_profile is not None:\n"
                "            return self._create_qwen_qsa_decode_backend()\n"
                "        if self.sparse_mqa:\n"
                "            return self._create_sparse_mqa_decode_backend()\n"
                "\n"
                "        # Returns a per-step CONTAINER, not an AttentionBackend, so\n"
            ),
        ),
        (
            (
                "        if self.qsa_profile is not None:\n"
                "            return self._create_qwen_qsa_draft_extend_backend()\n"
                "\n"
                "        backend_map = {\n"
            ),
            (
                "        if self.qsa_profile is not None:\n"
                "            return self._create_qwen_qsa_draft_extend_backend()\n"
                "        if self.sparse_mqa:\n"
                "            return self._create_sparse_mqa_draft_extend_backend()\n"
                "\n"
                "        backend_map = {\n"
            ),
        ),
        (
            (
                "            wrapped.decode_attention_backend_str = backend.decode_attention_backend_str\n"
                "        return wrapped\n"
                "\n"
                "    @staticmethod\n"
            ),
            (
                "            wrapped.decode_attention_backend_str = backend.decode_attention_backend_str\n"
                "        return wrapped\n"
                "\n"
                "    @staticmethod\n"
                "    def _stamp_sparse_mqa(backend) -> None:\n"
                '        backend.prefill_attention_backend_str = "sparse_mqa"\n'
                '        backend.decode_attention_backend_str = "sparse_mqa"\n'
                "\n"
                "    def _create_sparse_mqa_draft_extend_backend(self):\n"
                "        from sglang.srt.layers.attention.sparse_mqa_backend import (\n"
                "            SparseMqaAttnBackend,\n"
                "        )\n"
                "\n"
                "        # The draft is full-attention only: give it a sparse MQA backend of its\n"
                "        # own instead of the hybrid wrapper whose linear side has no draft layers.\n"
                "        backend = SparseMqaAttnBackend(self.draft_model_runner)\n"
                "        self._stamp_sparse_mqa(backend)\n"
                "        return backend\n"
                "\n"
                "    def _create_sparse_mqa_decode_backend(self):\n"
                "        from sglang.srt.layers.attention.sparse_mqa_backend import (\n"
                "            SparseMqaMultiStepDraftBackend,\n"
                "        )\n"
                "\n"
                "        backend = SparseMqaMultiStepDraftBackend(\n"
                "            self.draft_model_runner, self.topk, self.speculative_num_steps\n"
                "        )\n"
                "        self._stamp_sparse_mqa(backend)\n"
                "        for child in backend.attn_backends:\n"
                "            self._stamp_sparse_mqa(child)\n"
                "        return backend\n"
                "\n"
                "    @staticmethod\n"
            ),
        ),
    ],
}

NEW_FILES: dict[str, str] = {
    "sglang/kernels/ops/attention/dsa/triton_sparse_mqa.py": (
        "# Adapted from the Triton sparse MQA kernels of Mistral's NemoChonk reference\n"
        "# implementation (https://github.com/mistral/Mistral5-NemoChonk-Preview).\n"
        '"""Triton sparse MQA over ``[K (256) | V (256)]`` rows, the FlashMLA SM100\n'
        "sparse-MQA fallback.\n"
        "\n"
        "- ``triton_sparse_mqa_fwd``: BF16 ``[K | V]`` rows.\n"
        "- ``triton_sparse_mqa_fp8_fwd``: 528-byte ``fp8_ds_mla`` rows\n"
        "  ``[K e4m3 (256) | V e4m3 (256) | 4 fp32 power-of-two scales]``.\n"
        "\n"
        "The attention kernels take 1..128 query heads, a per-row ``topk_length``, and\n"
        "mask ``-1`` / out-of-range indices without reading those rows; they return\n"
        "``(out, max_logits, lse)`` with a natural-log LSE (``+inf`` on empty rows).\n"
        "They run on SM90 and SM100.\n"
        '"""\n'
        "\n"
        "import functools\n"
        "\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n"
        "\n"
        "FP8_ROW_BYTES = 528\n"
        "LOG2E = 1.4426950408889634\n"
        "LOGE2 = 0.6931471805599453\n"
        "\n"
        "_HEAD_DIM = 256\n"
        "_GROUP_SIZE = 128\n"
        "_MAX_NUM_HEADS = 128\n"
        "\n"
        "_BLOCK_N = 64\n"
        "_MERGE_BLOCK_DV = 128\n"
        "_KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)\n"
        "_MIN_TOPK_PER_SPLIT = 128\n"
        "_MIN_TOPK_PER_EXTRA_SPLIT = 256\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _online_softmax_update(\n"
        "    qk: tl.tensor,\n"
        "    mask_h: tl.tensor,\n"
        "    mask_kv: tl.tensor,\n"
        "    e_max: tl.tensor,\n"
        "    e_sum: tl.tensor,\n"
        ") -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:\n"
        '    """Exact online-softmax step in base-2 without a finite logit sentinel."""\n'
        '    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))\n'
        "    tile_max = tl.max(qk, axis=1)\n"
        "    n_e_max = tl.maximum(tile_max, e_max)\n"
        "    # Guard `-inf - (-inf) = NaN` when both `e_max` and the entire tile are -inf.\n"
        '    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)\n'
        "    re_scale = tl.exp2(e_max - safe_max)\n"
        "    p = tl.where(\n"
        "        mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0\n"
        "    )\n"
        "    e_sum = e_sum * re_scale + tl.sum(p, axis=1)\n"
        "    return p, re_scale, n_e_max, e_sum\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _compute_bf16_tile(\n"
        "    q_ptr: tl.tensor,\n"
        "    kv_ptr: tl.tensor,\n"
        "    indices_ptr: tl.tensor,\n"
        "    cur_q: tl.tensor,\n"
        "    cur_head: tl.tensor,\n"
        "    mask_h: tl.tensor,\n"
        "    split_start: tl.tensor,\n"
        "    loop_end: tl.tensor,\n"
        "    seq_kv: tl.tensor,\n"
        "    stride_q_token: tl.tensor,\n"
        "    stride_q_head: tl.tensor,\n"
        "    stride_kv_token: tl.tensor,\n"
        "    stride_indices_token: tl.tensor,\n"
        "    sm_scale_log2: tl.tensor,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    HEAD_DIM: tl.constexpr,\n"
        ") -> tuple[tl.tensor, tl.tensor, tl.tensor]:\n"
        "    offs_d = tl.arange(0, HEAD_DIM)\n"
        "    q = tl.load(\n"
        "        q_ptr\n"
        "        + cur_q * stride_q_token\n"
        "        + cur_head[:, None] * stride_q_head\n"
        "        + offs_d[None, :],\n"
        "        mask=mask_h[:, None],\n"
        "        other=0.0,\n"
        "    )\n"
        "\n"
        '    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)\n'
        "    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)\n"
        "    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)\n"
        "\n"
        "    idx_base = indices_ptr + cur_q * stride_indices_token\n"
        "    for start in range(split_start, loop_end, BLOCK_N):\n"
        "        offs_n = start + tl.arange(0, BLOCK_N)\n"
        "        mask_n = offs_n < loop_end\n"
        "        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)\n"
        "        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)\n"
        "        row_offs = indices.to(tl.int64) * stride_kv_token\n"
        "\n"
        "        k = tl.load(\n"
        "            kv_ptr + row_offs[None, :] + offs_d[:, None],\n"
        "            mask=mask_kv[None, :],\n"
        "            other=0.0,\n"
        "        )\n"
        "        qk = tl.dot(q, k) * sm_scale_log2\n"
        "        p, re_scale, e_max, e_sum = _online_softmax_update(\n"
        "            qk, mask_h, mask_kv, e_max, e_sum\n"
        "        )\n"
        "\n"
        "        v = tl.load(\n"
        "            kv_ptr + row_offs[:, None] + (HEAD_DIM + offs_d)[None, :],\n"
        "            mask=mask_kv[:, None],\n"
        "            other=0.0,\n"
        "        )\n"
        "        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)\n"
        "\n"
        "    return acc, e_max, e_sum\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _compute_fp8_tile(\n"
        "    q_ptr: tl.tensor,\n"
        "    kv_fp8_ptr: tl.tensor,\n"
        "    kv_u8_ptr: tl.tensor,\n"
        "    indices_ptr: tl.tensor,\n"
        "    cur_q: tl.tensor,\n"
        "    cur_head: tl.tensor,\n"
        "    mask_h: tl.tensor,\n"
        "    split_start: tl.tensor,\n"
        "    loop_end: tl.tensor,\n"
        "    seq_kv: tl.tensor,\n"
        "    stride_q_token: tl.tensor,\n"
        "    stride_q_head: tl.tensor,\n"
        "    stride_kv_token: tl.tensor,\n"
        "    stride_indices_token: tl.tensor,\n"
        "    sm_scale_log2: tl.tensor,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    GROUP_SIZE: tl.constexpr,\n"
        ") -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:\n"
        '    """Direct FP8 `fp8_ds_mla` sparse MQA loop.\n'
        "\n"
        "    Each 528-byte row holds `[K0(128) | K1(128) | V0(128) | V1(128) | 4 fp32\n"
        "    power-of-two scales]`. Factoring each 128-element group's scalar scale out\n"
        "    of the dot product avoids per-element dequantization of K and V tiles while\n"
        "    preserving exact power-of-two scaling.\n"
        '    """\n'
        "    offs_g = tl.arange(0, GROUP_SIZE)\n"
        "    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head\n"
        "    q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0)\n"
        "    q1 = tl.load(\n"
        "        q_base + (GROUP_SIZE + offs_g)[None, :], mask=mask_h[:, None], other=0.0\n"
        "    )\n"
        "\n"
        '    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)\n'
        "    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)\n"
        "    acc0 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)\n"
        "    acc1 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)\n"
        "\n"
        "    idx_base = indices_ptr + cur_q * stride_indices_token\n"
        "    for start in range(split_start, loop_end, BLOCK_N):\n"
        "        offs_n = start + tl.arange(0, BLOCK_N)\n"
        "        mask_n = offs_n < loop_end\n"
        "        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)\n"
        "        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)\n"
        "        row_offs = indices.to(tl.int64) * stride_kv_token\n"
        "\n"
        "        scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE\n"
        "        sk0 = tl.load(\n"
        "            scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0\n"
        "        )\n"
        "        sk1 = tl.load(\n"
        "            (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0\n"
        "        )\n"
        "        sv0 = tl.load(\n"
        "            (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0\n"
        "        )\n"
        "        sv1 = tl.load(\n"
        "            (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0\n"
        "        )\n"
        "\n"
        "        k0 = tl.load(\n"
        "            kv_fp8_ptr + row_offs[None, :] + offs_g[:, None],\n"
        "            mask=mask_kv[None, :],\n"
        "            other=0.0,\n"
        "        ).to(q0.dtype)\n"
        "        k1 = tl.load(\n"
        "            kv_fp8_ptr + row_offs[None, :] + (GROUP_SIZE + offs_g)[:, None],\n"
        "            mask=mask_kv[None, :],\n"
        "            other=0.0,\n"
        "        ).to(q0.dtype)\n"
        "        qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * (\n"
        "            sm_scale_log2\n"
        "        )\n"
        "        p, re_scale, e_max, e_sum = _online_softmax_update(\n"
        "            qk, mask_h, mask_kv, e_max, e_sum\n"
        "        )\n"
        "\n"
        "        v0 = tl.load(\n"
        "            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],\n"
        "            mask=mask_kv[:, None],\n"
        "            other=0.0,\n"
        "        ).to(q0.dtype)\n"
        "        v1 = tl.load(\n"
        "            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],\n"
        "            mask=mask_kv[:, None],\n"
        "            other=0.0,\n"
        "        ).to(q0.dtype)\n"
        "        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)\n"
        "        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)\n"
        "\n"
        "    return acc0, acc1, e_max, e_sum\n"
        "\n"
        "\n"
        "@triton.jit(\n"
        '    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],\n'
        '    do_not_specialize_on_alignment=["topk_length_ptr"],\n'
        ")\n"
        "def _sparse_mqa_bf16_final_kernel(\n"
        "    q_ptr: tl.tensor,\n"
        "    kv_ptr: tl.tensor,\n"
        "    indices_ptr: tl.tensor,\n"
        "    topk_length_ptr: tl.tensor,\n"
        "    out_ptr: tl.tensor,\n"
        "    max_logits_ptr: tl.tensor,\n"
        "    lse_ptr: tl.tensor,\n"
        "    seq_kv: tl.tensor,\n"
        "    h_q: tl.tensor,\n"
        "    index_topk: tl.tensor,\n"
        "    stride_q_token: tl.tensor,\n"
        "    stride_q_head: tl.tensor,\n"
        "    stride_kv_token: tl.tensor,\n"
        "    stride_indices_token: tl.tensor,\n"
        "    stride_out_token: tl.tensor,\n"
        "    stride_out_head: tl.tensor,\n"
        "    stride_lse_token: tl.tensor,\n"
        "    stride_lse_head: tl.tensor,\n"
        "    sm_scale_log2: tl.tensor,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    HEAD_DIM: tl.constexpr,\n"
        "    HAS_TOPK_LENGTH: tl.constexpr,\n"
        "    LOGE2_VAL: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)\n"
        "    mask_h = cur_head < h_q\n"
        "\n"
        "    loop_end = index_topk\n"
        "    if HAS_TOPK_LENGTH:\n"
        "        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)\n"
        "\n"
        "    acc, e_max, e_sum = _compute_bf16_tile(\n"
        "        q_ptr,\n"
        "        kv_ptr,\n"
        "        indices_ptr,\n"
        "        cur_q,\n"
        "        cur_head,\n"
        "        mask_h,\n"
        "        0,\n"
        "        loop_end,\n"
        "        seq_kv,\n"
        "        stride_q_token,\n"
        "        stride_q_head,\n"
        "        stride_kv_token,\n"
        "        stride_indices_token,\n"
        "        sm_scale_log2,\n"
        "        BLOCK_H=BLOCK_H,\n"
        "        BLOCK_N=BLOCK_N,\n"
        "        HEAD_DIM=HEAD_DIM,\n"
        "    )\n"
        "\n"
        "    has_valid = e_sum > 0.0\n"
        "    e_sum_safe = tl.where(has_valid, e_sum, 1.0)\n"
        "\n"
        "    offs_d = tl.arange(0, HEAD_DIM)\n"
        "    out_vals = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(\n"
        "        out_ptr.dtype.element_ty\n"
        "    )\n"
        "    tl.store(\n"
        "        out_ptr\n"
        "        + cur_q * stride_out_token\n"
        "        + cur_head[:, None] * stride_out_head\n"
        "        + offs_d[None, :],\n"
        "        out_vals,\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    lse = tl.where(\n"
        "        has_valid,\n"
        "        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,\n"
        '        float("inf"),\n'
        "    )\n"
        '    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))\n'
        "    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head\n"
        "    tl.store(lse_ptr + lse_off, lse, mask=mask_h)\n"
        "    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)\n"
        "\n"
        "\n"
        "@triton.jit(\n"
        '    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],\n'
        '    do_not_specialize_on_alignment=["topk_length_ptr"],\n'
        ")\n"
        "def _sparse_mqa_bf16_split_kernel(\n"
        "    q_ptr: tl.tensor,\n"
        "    kv_ptr: tl.tensor,\n"
        "    indices_ptr: tl.tensor,\n"
        "    topk_length_ptr: tl.tensor,\n"
        "    mid_out_ptr: tl.tensor,\n"
        "    mid_lse_ptr: tl.tensor,\n"
        "    mid_max_ptr: tl.tensor,\n"
        "    seq_kv: tl.tensor,\n"
        "    h_q: tl.tensor,\n"
        "    index_topk: tl.tensor,\n"
        "    stride_q_token: tl.tensor,\n"
        "    stride_q_head: tl.tensor,\n"
        "    stride_kv_token: tl.tensor,\n"
        "    stride_indices_token: tl.tensor,\n"
        "    stride_mid_token: tl.tensor,\n"
        "    stride_mid_head: tl.tensor,\n"
        "    stride_mid_split: tl.tensor,\n"
        "    stride_mlse_token: tl.tensor,\n"
        "    stride_mlse_head: tl.tensor,\n"
        "    stride_mlse_split: tl.tensor,\n"
        "    sm_scale_log2: tl.tensor,\n"
        "    NUM_KV_SPLITS: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    HEAD_DIM: tl.constexpr,\n"
        "    HAS_TOPK_LENGTH: tl.constexpr,\n"
        "    LOGE2_VAL: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    split_id = tl.program_id(2)\n"
        "    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)\n"
        "    mask_h = cur_head < h_q\n"
        "\n"
        "    eff_topk = index_topk\n"
        "    if HAS_TOPK_LENGTH:\n"
        "        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)\n"
        "    eff_topk = tl.maximum(eff_topk, 0)\n"
        "\n"
        "    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)\n"
        "    split_start = split_id * split_topk\n"
        "    loop_end = tl.minimum(split_start + split_topk, eff_topk)\n"
        "\n"
        "    acc, e_max, e_sum = _compute_bf16_tile(\n"
        "        q_ptr,\n"
        "        kv_ptr,\n"
        "        indices_ptr,\n"
        "        cur_q,\n"
        "        cur_head,\n"
        "        mask_h,\n"
        "        split_start,\n"
        "        loop_end,\n"
        "        seq_kv,\n"
        "        stride_q_token,\n"
        "        stride_q_head,\n"
        "        stride_kv_token,\n"
        "        stride_indices_token,\n"
        "        sm_scale_log2,\n"
        "        BLOCK_H=BLOCK_H,\n"
        "        BLOCK_N=BLOCK_N,\n"
        "        HEAD_DIM=HEAD_DIM,\n"
        "    )\n"
        "\n"
        "    has_valid = e_sum > 0.0\n"
        "    e_sum_safe = tl.where(has_valid, e_sum, 1.0)\n"
        "    offs_d = tl.arange(0, HEAD_DIM)\n"
        "    tl.store(\n"
        "        mid_out_ptr\n"
        "        + cur_q * stride_mid_token\n"
        "        + cur_head[:, None] * stride_mid_head\n"
        "        + split_id * stride_mid_split\n"
        "        + offs_d[None, :],\n"
        "        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0),\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    mlse_off = (\n"
        "        cur_q * stride_mlse_token\n"
        "        + cur_head * stride_mlse_head\n"
        "        + split_id * stride_mlse_split\n"
        "    )\n"
        '    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))\n'
        '    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))\n'
        "    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)\n"
        "    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)\n"
        "\n"
        "\n"
        "@triton.jit(\n"
        '    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],\n'
        '    do_not_specialize_on_alignment=["topk_length_ptr"],\n'
        ")\n"
        "def _sparse_mqa_fp8_final_kernel(\n"
        "    q_ptr: tl.tensor,\n"
        "    kv_fp8_ptr: tl.tensor,\n"
        "    kv_u8_ptr: tl.tensor,\n"
        "    indices_ptr: tl.tensor,\n"
        "    topk_length_ptr: tl.tensor,\n"
        "    out_ptr: tl.tensor,\n"
        "    max_logits_ptr: tl.tensor,\n"
        "    lse_ptr: tl.tensor,\n"
        "    seq_kv: tl.tensor,\n"
        "    h_q: tl.tensor,\n"
        "    index_topk: tl.tensor,\n"
        "    stride_q_token: tl.tensor,\n"
        "    stride_q_head: tl.tensor,\n"
        "    stride_kv_token: tl.tensor,\n"
        "    stride_indices_token: tl.tensor,\n"
        "    stride_out_token: tl.tensor,\n"
        "    stride_out_head: tl.tensor,\n"
        "    stride_lse_token: tl.tensor,\n"
        "    stride_lse_head: tl.tensor,\n"
        "    sm_scale_log2: tl.tensor,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    GROUP_SIZE: tl.constexpr,\n"
        "    HAS_TOPK_LENGTH: tl.constexpr,\n"
        "    LOGE2_VAL: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)\n"
        "    mask_h = cur_head < h_q\n"
        "\n"
        "    loop_end = index_topk\n"
        "    if HAS_TOPK_LENGTH:\n"
        "        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)\n"
        "\n"
        "    acc0, acc1, e_max, e_sum = _compute_fp8_tile(\n"
        "        q_ptr,\n"
        "        kv_fp8_ptr,\n"
        "        kv_u8_ptr,\n"
        "        indices_ptr,\n"
        "        cur_q,\n"
        "        cur_head,\n"
        "        mask_h,\n"
        "        0,\n"
        "        loop_end,\n"
        "        seq_kv,\n"
        "        stride_q_token,\n"
        "        stride_q_head,\n"
        "        stride_kv_token,\n"
        "        stride_indices_token,\n"
        "        sm_scale_log2,\n"
        "        BLOCK_H=BLOCK_H,\n"
        "        BLOCK_N=BLOCK_N,\n"
        "        GROUP_SIZE=GROUP_SIZE,\n"
        "    )\n"
        "\n"
        "    has_valid = e_sum > 0.0\n"
        "    e_sum_safe = tl.where(has_valid, e_sum, 1.0)\n"
        "\n"
        "    offs_g = tl.arange(0, GROUP_SIZE)\n"
        "    out_base = out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head\n"
        "    tl.store(\n"
        "        out_base + offs_g[None, :],\n"
        "        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(\n"
        "            out_ptr.dtype.element_ty\n"
        "        ),\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    tl.store(\n"
        "        out_base + (GROUP_SIZE + offs_g)[None, :],\n"
        "        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(\n"
        "            out_ptr.dtype.element_ty\n"
        "        ),\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    lse = tl.where(\n"
        "        has_valid,\n"
        "        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,\n"
        '        float("inf"),\n'
        "    )\n"
        '    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))\n'
        "    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head\n"
        "    tl.store(lse_ptr + lse_off, lse, mask=mask_h)\n"
        "    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)\n"
        "\n"
        "\n"
        "@triton.jit(\n"
        '    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],\n'
        '    do_not_specialize_on_alignment=["topk_length_ptr"],\n'
        ")\n"
        "def _sparse_mqa_fp8_split_kernel(\n"
        "    q_ptr: tl.tensor,\n"
        "    kv_fp8_ptr: tl.tensor,\n"
        "    kv_u8_ptr: tl.tensor,\n"
        "    indices_ptr: tl.tensor,\n"
        "    topk_length_ptr: tl.tensor,\n"
        "    mid_out_ptr: tl.tensor,\n"
        "    mid_lse_ptr: tl.tensor,\n"
        "    mid_max_ptr: tl.tensor,\n"
        "    seq_kv: tl.tensor,\n"
        "    h_q: tl.tensor,\n"
        "    index_topk: tl.tensor,\n"
        "    stride_q_token: tl.tensor,\n"
        "    stride_q_head: tl.tensor,\n"
        "    stride_kv_token: tl.tensor,\n"
        "    stride_indices_token: tl.tensor,\n"
        "    stride_mid_token: tl.tensor,\n"
        "    stride_mid_head: tl.tensor,\n"
        "    stride_mid_split: tl.tensor,\n"
        "    stride_mlse_token: tl.tensor,\n"
        "    stride_mlse_head: tl.tensor,\n"
        "    stride_mlse_split: tl.tensor,\n"
        "    sm_scale_log2: tl.tensor,\n"
        "    NUM_KV_SPLITS: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    GROUP_SIZE: tl.constexpr,\n"
        "    HAS_TOPK_LENGTH: tl.constexpr,\n"
        "    LOGE2_VAL: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    split_id = tl.program_id(2)\n"
        "    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)\n"
        "    mask_h = cur_head < h_q\n"
        "\n"
        "    eff_topk = index_topk\n"
        "    if HAS_TOPK_LENGTH:\n"
        "        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)\n"
        "    eff_topk = tl.maximum(eff_topk, 0)\n"
        "\n"
        "    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)\n"
        "    split_start = split_id * split_topk\n"
        "    loop_end = tl.minimum(split_start + split_topk, eff_topk)\n"
        "\n"
        "    acc0, acc1, e_max, e_sum = _compute_fp8_tile(\n"
        "        q_ptr,\n"
        "        kv_fp8_ptr,\n"
        "        kv_u8_ptr,\n"
        "        indices_ptr,\n"
        "        cur_q,\n"
        "        cur_head,\n"
        "        mask_h,\n"
        "        split_start,\n"
        "        loop_end,\n"
        "        seq_kv,\n"
        "        stride_q_token,\n"
        "        stride_q_head,\n"
        "        stride_kv_token,\n"
        "        stride_indices_token,\n"
        "        sm_scale_log2,\n"
        "        BLOCK_H=BLOCK_H,\n"
        "        BLOCK_N=BLOCK_N,\n"
        "        GROUP_SIZE=GROUP_SIZE,\n"
        "    )\n"
        "\n"
        "    has_valid = e_sum > 0.0\n"
        "    e_sum_safe = tl.where(has_valid, e_sum, 1.0)\n"
        "    offs_g = tl.arange(0, GROUP_SIZE)\n"
        "    mid_base = (\n"
        "        mid_out_ptr\n"
        "        + cur_q * stride_mid_token\n"
        "        + cur_head[:, None] * stride_mid_head\n"
        "        + split_id * stride_mid_split\n"
        "    )\n"
        "    tl.store(\n"
        "        mid_base + offs_g[None, :],\n"
        "        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    tl.store(\n"
        "        mid_base + (GROUP_SIZE + offs_g)[None, :],\n"
        "        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    mlse_off = (\n"
        "        cur_q * stride_mlse_token\n"
        "        + cur_head * stride_mlse_head\n"
        "        + split_id * stride_mlse_split\n"
        "    )\n"
        '    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))\n'
        '    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))\n'
        "    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)\n"
        "    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)\n"
        "\n"
        "\n"
        '@triton.jit(do_not_specialize=["h_q"])\n'
        "def _sparse_mqa_merge_kernel(\n"
        "    mid_out_ptr: tl.tensor,\n"
        "    mid_lse_ptr: tl.tensor,\n"
        "    mid_max_ptr: tl.tensor,\n"
        "    out_ptr: tl.tensor,\n"
        "    max_logits_ptr: tl.tensor,\n"
        "    lse_ptr: tl.tensor,\n"
        "    h_q: tl.tensor,\n"
        "    stride_mid_token: tl.tensor,\n"
        "    stride_mid_head: tl.tensor,\n"
        "    stride_mid_split: tl.tensor,\n"
        "    stride_mlse_token: tl.tensor,\n"
        "    stride_mlse_head: tl.tensor,\n"
        "    stride_mlse_split: tl.tensor,\n"
        "    stride_out_token: tl.tensor,\n"
        "    stride_out_head: tl.tensor,\n"
        "    stride_lse_token: tl.tensor,\n"
        "    stride_lse_head: tl.tensor,\n"
        "    NUM_KV_SPLITS: tl.constexpr,\n"
        "    BLOCK_H: tl.constexpr,\n"
        "    BLOCK_DV_TILE: tl.constexpr,\n"
        ") -> None:\n"
        "    cur_q = tl.program_id(0).to(tl.int64)\n"
        "    cur_head_group = tl.program_id(1)\n"
        "    cur_dv_tile = tl.program_id(2)\n"
        "    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)\n"
        "    mask_h = cur_head < h_q\n"
        "    offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)\n"
        "\n"
        '    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)\n'
        "    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)\n"
        '    max_l = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)\n'
        "    acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)\n"
        "\n"
        "    mid_base = (\n"
        "        mid_out_ptr + cur_q * stride_mid_token + cur_head[:, None] * stride_mid_head\n"
        "    )\n"
        "    mlse_base = cur_q * stride_mlse_token + cur_head * stride_mlse_head\n"
        "\n"
        "    for s in tl.static_range(NUM_KV_SPLITS):\n"
        "        tv = tl.load(\n"
        "            mid_base + s * stride_mid_split + offs_dv[None, :],\n"
        "            mask=mask_h[:, None],\n"
        "            other=0.0,\n"
        "        )\n"
        "        tlogic = tl.load(\n"
        "            mid_lse_ptr + mlse_base + s * stride_mlse_split,\n"
        "            mask=mask_h,\n"
        '            other=-float("inf"),\n'
        "        )\n"
        "        tmax = tl.load(\n"
        "            mid_max_ptr + mlse_base + s * stride_mlse_split,\n"
        "            mask=mask_h,\n"
        '            other=-float("inf"),\n'
        "        )\n"
        "        max_l = tl.maximum(max_l, tmax)\n"
        "        n_e_max = tl.maximum(tlogic, e_max)\n"
        '        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)\n'
        "        old_scale = tl.exp(e_max - safe_max)\n"
        "        exp_logic = tl.exp(tlogic - safe_max)\n"
        "        acc = acc * old_scale[:, None] + exp_logic[:, None] * tv\n"
        "        e_sum = e_sum * old_scale + exp_logic\n"
        "        e_max = n_e_max\n"
        "\n"
        "    has_valid = e_sum > 0.0\n"
        "    e_sum_safe = tl.where(has_valid, e_sum, 1.0)\n"
        "\n"
        "    tl.store(\n"
        "        out_ptr\n"
        "        + cur_q * stride_out_token\n"
        "        + cur_head[:, None] * stride_out_head\n"
        "        + offs_dv[None, :],\n"
        "        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(\n"
        "            out_ptr.dtype.element_ty\n"
        "        ),\n"
        "        mask=mask_h[:, None],\n"
        "    )\n"
        "    if cur_dv_tile == 0:\n"
        "        lse = tl.where(\n"
        "            has_valid,\n"
        "            e_max + tl.log(e_sum_safe),\n"
        '            float("inf"),\n'
        "        )\n"
        "        lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head\n"
        "        tl.store(lse_ptr + lse_off, lse, mask=mask_h)\n"
        "        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)\n"
        "\n"
        "\n"
        "@functools.lru_cache(maxsize=256)\n"
        "def _choose_num_kv_splits(\n"
        "    num_tokens: int, num_head_groups: int, index_topk: int, sm_count: int\n"
        ") -> int:\n"
        "    baseline = num_tokens * num_head_groups\n"
        "    if baseline <= 0 or index_topk <= _MIN_TOPK_PER_SPLIT:\n"
        "        return 1\n"
        "    max_useful = min(\n"
        "        triton.next_power_of_2(max(1, index_topk // _MIN_TOPK_PER_SPLIT)),\n"
        "        max(_KV_SPLITS_CANDIDATES),\n"
        "    )\n"
        "    num_splits = 1\n"
        "    while num_splits < max_useful and (\n"
        "        baseline * num_splits < sm_count\n"
        "        or (\n"
        "            baseline * num_splits < 2 * sm_count\n"
        "            and index_topk // num_splits > _MIN_TOPK_PER_EXTRA_SPLIT\n"
        "        )\n"
        "    ):\n"
        "        num_splits *= 2\n"
        "    return num_splits\n"
        "\n"
        "\n"
        "@functools.cache\n"
        "def _num_sms(device_index: int) -> int:\n"
        "    return torch.cuda.get_device_properties(device_index).multi_processor_count\n"
        "\n"
        "\n"
        "def _block_h_for(num_heads: int) -> int:\n"
        "    return min(64, max(16, triton.next_power_of_2(num_heads)))\n"
        "\n"
        "\n"
        "def _run_sparse_mqa(\n"
        "    q: torch.Tensor,\n"
        "    kv: torch.Tensor,\n"
        "    indices: torch.Tensor,\n"
        "    sm_scale: float,\n"
        "    attn_sink: torch.Tensor | None,\n"
        "    topk_length: torch.Tensor | None,\n"
        "    out: torch.Tensor | None,\n"
        "    num_splits: int | None,\n"
        "    *,\n"
        "    is_fp8: bool,\n"
        ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
        "    assert attn_sink is None, (\n"
        '        f"Triton sparse MQA does not support attn_sink, got {tuple(attn_sink.shape)}"\n'
        "    )\n"
        "    assert q.ndim == 3 and kv.ndim == 3 and indices.ndim == 3, (\n"
        '        f"Expected 3D q, kv, and indices, got shapes {tuple(q.shape)}, "\n'
        '        f"{tuple(kv.shape)}, and {tuple(indices.shape)}"\n'
        "    )\n"
        '    assert q.dtype == torch.bfloat16, f"Expected bfloat16 q, got {q.dtype}"\n'
        "    s_q, h_q, d = q.shape\n"
        '    assert d == _HEAD_DIM, f"Expected head dim {_HEAD_DIM}, got {d}"\n'
        '    assert 1 <= h_q <= _MAX_NUM_HEADS, f"Expected 1..{_MAX_NUM_HEADS} heads, got {h_q}"\n'
        '    assert kv.shape[1] == 1, f"Expected MQA kv.shape[1] == 1, got {tuple(kv.shape)}"\n'
        "    assert indices.shape[0] == s_q and indices.shape[1] == 1, (\n"
        '        f"Expected indices shape ({s_q}, 1, K), got {tuple(indices.shape)}"\n'
        "    )\n"
        "    assert q.stride(-1) == 1 and kv.stride(-1) == 1 and indices.stride(-1) == 1, (\n"
        '        f"Expected contiguous last dim on q, kv, and indices, got strides "\n'
        '        f"{q.stride()}, {kv.stride()}, and {indices.stride()}"\n'
        "    )\n"
        "    if topk_length is not None:\n"
        "        assert (\n"
        "            topk_length.ndim == 1\n"
        "            and topk_length.shape[0] == s_q\n"
        "            and topk_length.stride(-1) == 1\n"
        "        ), (\n"
        '            f"Expected contiguous 1D topk_length of length {s_q}, got shape "\n'
        '            f"{tuple(topk_length.shape)} and strides {topk_length.stride()}"\n'
        "        )\n"
        "    if is_fp8:\n"
        "        assert kv.dtype == torch.uint8 and kv.shape[2] == FP8_ROW_BYTES, (\n"
        '            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, got {kv.dtype} "\n'
        '            f"{tuple(kv.shape)}"\n'
        "        )\n"
        "        assert kv.data_ptr() % 4 == 0 and kv.stride(0) % 4 == 0, (\n"
        '            f"Expected 4-byte aligned FP8 KV cache and row stride, got "\n'
        '            f"ptr%4={kv.data_ptr() % 4} and stride(0)={kv.stride(0)}"\n'
        "        )\n"
        "    else:\n"
        "        assert kv.dtype == torch.bfloat16 and kv.shape[2] == 2 * _HEAD_DIM, (\n"
        '            f"Expected bfloat16 KV rows of width {2 * _HEAD_DIM}, got {kv.dtype} "\n'
        '            f"{tuple(kv.shape)}"\n'
        "        )\n"
        "\n"
        "    if out is None:\n"
        "        out = torch.empty((s_q, h_q, _HEAD_DIM), dtype=q.dtype, device=q.device)\n"
        "    else:\n"
        "        assert out.shape == (s_q, h_q, _HEAD_DIM), (\n"
        '            f"Expected out shape {(s_q, h_q, _HEAD_DIM)}, got {tuple(out.shape)}"\n'
        "        )\n"
        '        assert out.dtype == q.dtype, f"Expected out dtype {q.dtype}, got {out.dtype}"\n'
        "        assert out.stride(-1) == 1, (\n"
        '            f"Expected contiguous last dim on out, got strides {out.stride()}"\n'
        "        )\n"
        "    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)\n"
        "    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)\n"
        "    if s_q == 0:\n"
        "        return out, max_logits, lse\n"
        "\n"
        "    block_h = _block_h_for(h_q)\n"
        "    num_head_groups = triton.cdiv(h_q, block_h)\n"
        "    index_topk = indices.shape[2]\n"
        "    if num_splits is None or num_splits <= 0:\n"
        "        sm_count = _num_sms(q.device.index)\n"
        "        num_splits = _choose_num_kv_splits(s_q, num_head_groups, index_topk, sm_count)\n"
        "    else:\n"
        "        num_splits = min(num_splits, max(_KV_SPLITS_CANDIDATES))\n"
        "\n"
        "    has_topk_length = topk_length is not None\n"
        "    topk_len_arg = topk_length if topk_length is not None else q\n"
        "    sm_scale_log2 = float(sm_scale) * LOG2E\n"
        "    num_warps = 4 if block_h <= 32 else 8\n"
        "\n"
        "    if num_splits == 1:\n"
        "        grid = (s_q, num_head_groups)\n"
        "        if is_fp8:\n"
        "            _sparse_mqa_fp8_final_kernel[grid](\n"
        "                q,\n"
        "                kv.view(torch.float8_e4m3fn),\n"
        "                kv,\n"
        "                indices,\n"
        "                topk_len_arg,\n"
        "                out,\n"
        "                max_logits,\n"
        "                lse,\n"
        "                kv.shape[0],\n"
        "                h_q,\n"
        "                index_topk,\n"
        "                q.stride(0),\n"
        "                q.stride(1),\n"
        "                kv.stride(0),\n"
        "                indices.stride(0),\n"
        "                out.stride(0),\n"
        "                out.stride(1),\n"
        "                lse.stride(0),\n"
        "                lse.stride(1),\n"
        "                sm_scale_log2,\n"
        "                BLOCK_H=block_h,\n"
        "                BLOCK_N=_BLOCK_N,\n"
        "                GROUP_SIZE=_GROUP_SIZE,\n"
        "                HAS_TOPK_LENGTH=has_topk_length,\n"
        "                LOGE2_VAL=LOGE2,\n"
        "                num_warps=num_warps,\n"
        "                num_stages=2,\n"
        "            )\n"
        "        else:\n"
        "            _sparse_mqa_bf16_final_kernel[grid](\n"
        "                q,\n"
        "                kv,\n"
        "                indices,\n"
        "                topk_len_arg,\n"
        "                out,\n"
        "                max_logits,\n"
        "                lse,\n"
        "                kv.shape[0],\n"
        "                h_q,\n"
        "                index_topk,\n"
        "                q.stride(0),\n"
        "                q.stride(1),\n"
        "                kv.stride(0),\n"
        "                indices.stride(0),\n"
        "                out.stride(0),\n"
        "                out.stride(1),\n"
        "                lse.stride(0),\n"
        "                lse.stride(1),\n"
        "                sm_scale_log2,\n"
        "                BLOCK_H=block_h,\n"
        "                BLOCK_N=_BLOCK_N,\n"
        "                HEAD_DIM=_HEAD_DIM,\n"
        "                HAS_TOPK_LENGTH=has_topk_length,\n"
        "                LOGE2_VAL=LOGE2,\n"
        "                num_warps=num_warps,\n"
        "                num_stages=2,\n"
        "            )\n"
        "        return out, max_logits, lse\n"
        "\n"
        "    mid_out = torch.empty(\n"
        "        (s_q, h_q, num_splits, _HEAD_DIM), dtype=torch.float32, device=q.device\n"
        "    )\n"
        "    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)\n"
        "    mid_max = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)\n"
        "    split_grid = (s_q, num_head_groups, num_splits)\n"
        "    if is_fp8:\n"
        "        _sparse_mqa_fp8_split_kernel[split_grid](\n"
        "            q,\n"
        "            kv.view(torch.float8_e4m3fn),\n"
        "            kv,\n"
        "            indices,\n"
        "            topk_len_arg,\n"
        "            mid_out,\n"
        "            mid_lse,\n"
        "            mid_max,\n"
        "            kv.shape[0],\n"
        "            h_q,\n"
        "            index_topk,\n"
        "            q.stride(0),\n"
        "            q.stride(1),\n"
        "            kv.stride(0),\n"
        "            indices.stride(0),\n"
        "            mid_out.stride(0),\n"
        "            mid_out.stride(1),\n"
        "            mid_out.stride(2),\n"
        "            mid_lse.stride(0),\n"
        "            mid_lse.stride(1),\n"
        "            mid_lse.stride(2),\n"
        "            sm_scale_log2,\n"
        "            NUM_KV_SPLITS=num_splits,\n"
        "            BLOCK_H=block_h,\n"
        "            BLOCK_N=_BLOCK_N,\n"
        "            GROUP_SIZE=_GROUP_SIZE,\n"
        "            HAS_TOPK_LENGTH=has_topk_length,\n"
        "            LOGE2_VAL=LOGE2,\n"
        "            num_warps=num_warps,\n"
        "            num_stages=2,\n"
        "        )\n"
        "    else:\n"
        "        _sparse_mqa_bf16_split_kernel[split_grid](\n"
        "            q,\n"
        "            kv,\n"
        "            indices,\n"
        "            topk_len_arg,\n"
        "            mid_out,\n"
        "            mid_lse,\n"
        "            mid_max,\n"
        "            kv.shape[0],\n"
        "            h_q,\n"
        "            index_topk,\n"
        "            q.stride(0),\n"
        "            q.stride(1),\n"
        "            kv.stride(0),\n"
        "            indices.stride(0),\n"
        "            mid_out.stride(0),\n"
        "            mid_out.stride(1),\n"
        "            mid_out.stride(2),\n"
        "            mid_lse.stride(0),\n"
        "            mid_lse.stride(1),\n"
        "            mid_lse.stride(2),\n"
        "            sm_scale_log2,\n"
        "            NUM_KV_SPLITS=num_splits,\n"
        "            BLOCK_H=block_h,\n"
        "            BLOCK_N=_BLOCK_N,\n"
        "            HEAD_DIM=_HEAD_DIM,\n"
        "            HAS_TOPK_LENGTH=has_topk_length,\n"
        "            LOGE2_VAL=LOGE2,\n"
        "            num_warps=num_warps,\n"
        "            num_stages=2,\n"
        "        )\n"
        "\n"
        "    num_dv_tiles = _HEAD_DIM // _MERGE_BLOCK_DV\n"
        "    _sparse_mqa_merge_kernel[(s_q, num_head_groups, num_dv_tiles)](\n"
        "        mid_out,\n"
        "        mid_lse,\n"
        "        mid_max,\n"
        "        out,\n"
        "        max_logits,\n"
        "        lse,\n"
        "        h_q,\n"
        "        mid_out.stride(0),\n"
        "        mid_out.stride(1),\n"
        "        mid_out.stride(2),\n"
        "        mid_lse.stride(0),\n"
        "        mid_lse.stride(1),\n"
        "        mid_lse.stride(2),\n"
        "        out.stride(0),\n"
        "        out.stride(1),\n"
        "        lse.stride(0),\n"
        "        lse.stride(1),\n"
        "        NUM_KV_SPLITS=num_splits,\n"
        "        BLOCK_H=block_h,\n"
        "        BLOCK_DV_TILE=_MERGE_BLOCK_DV,\n"
        "        num_warps=4,\n"
        "    )\n"
        "    return out, max_logits, lse\n"
        "\n"
        "\n"
        "def triton_sparse_mqa_fwd(\n"
        "    q: torch.Tensor,\n"
        "    kv: torch.Tensor,\n"
        "    indices: torch.Tensor,\n"
        "    sm_scale: float,\n"
        "    attn_sink: torch.Tensor | None = None,\n"
        "    topk_length: torch.Tensor | None = None,\n"
        "    out: torch.Tensor | None = None,\n"
        "    num_splits: int | None = None,\n"
        ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
        '    """Triton BF16 sparse MQA attention (`[K (256) | V (256)]` rows)."""\n'
        "    return _run_sparse_mqa(\n"
        "        q,\n"
        "        kv,\n"
        "        indices,\n"
        "        sm_scale,\n"
        "        attn_sink,\n"
        "        topk_length,\n"
        "        out,\n"
        "        num_splits,\n"
        "        is_fp8=False,\n"
        "    )\n"
        "\n"
        "\n"
        "def triton_sparse_mqa_fp8_fwd(\n"
        "    q: torch.Tensor,\n"
        "    kv: torch.Tensor,\n"
        "    indices: torch.Tensor,\n"
        "    sm_scale: float,\n"
        "    attn_sink: torch.Tensor | None = None,\n"
        "    topk_length: torch.Tensor | None = None,\n"
        "    out: torch.Tensor | None = None,\n"
        "    num_splits: int | None = None,\n"
        ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:\n"
        '    """Triton FP8 (`fp8_ds_mla`) sparse MQA attention (528-byte rows)."""\n'
        "    return _run_sparse_mqa(\n"
        "        q,\n"
        "        kv,\n"
        "        indices,\n"
        "        sm_scale,\n"
        "        attn_sink,\n"
        "        topk_length,\n"
        "        out,\n"
        "        num_splits,\n"
        "        is_fp8=True,\n"
        "    )\n"
    ),
    "sglang/srt/configs/mistral_large_5.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Mistral 5 (NemoChonk) configs, built from a Mistral-native ``params.json``.\n'
        "\n"
        "Mistral 5 is the Nemotron Shortcut architecture (GDP / sparse-MQA hybrid on a\n"
        "wide residual, latent shortcut MoE, Pixtral vision) with a multi-head FP8 DSA\n"
        "indexer. Its text config carries the Nemotron Shortcut attribute names, so the\n"
        "Nemotron Shortcut stack serves it; ``hybrid_layer_pattern`` is parsed into the\n"
        "same ``layer_types``.\n"
        "\n"
        "The checkpoint numbers its layers by sublayer: ``layers.N`` is the N-th\n"
        "character of ``hybrid_layer_pattern``, and an ``E`` (MoE) is stored under the\n"
        "mixer before it, so ``E`` positions have no layer of their own.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import json\n"
        "import os\n"
        "import re\n"
        "from typing import Any, Optional\n"
        "\n"
        "from transformers import PixtralVisionConfig\n"
        "from transformers.configuration_utils import PretrainedConfig\n"
        "\n"
        'MISTRAL_LARGE_5_MODEL_TYPE = "mistral_large_5"\n'
        'MISTRAL_LARGE_5_TEXT_MODEL_TYPE = "mistral_large_5_text"\n'
        'MISTRAL_LARGE_5_ARCH = "MistralLarge5ForConditionalGeneration"\n'
        'MISTRAL_LARGE_5_MTP_ARCH = "MistralLarge5MTP"\n'
        'MISTRAL_LARGE_5_QUANT_METHOD = "mistral5_mx"\n'
        "\n"
        '_MIXER_LAYER_TYPES = {"M": "linear_attention", "*": "attention"}\n'
        '_SHORTCUT_MOE_LAYER_TYPES = {"M": "shortcut_moe_gdp", "*": "shortcut_moe_attn"}\n'
        "\n"
        "\n"
        "class MistralLarge5TextConfig(PretrainedConfig):\n"
        "    model_type = MISTRAL_LARGE_5_TEXT_MODEL_TYPE\n"
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        hidden_size: int = 3072,\n"
        "        num_hidden_layers: int = 44,\n"
        "        layer_types: Optional[list[str]] = None,\n"
        "        checkpoint_layer_ids: Optional[list[int]] = None,\n"
        "        num_attention_heads: int = 16,\n"
        "        num_key_value_heads: int = 1,\n"
        "        head_dim: int = 256,\n"
        "        intermediate_size: int = 12288,\n"
        "        rms_norm_eps: float = 1e-5,\n"
        "        vocab_size: int = 262144,\n"
        "        max_position_embeddings: int = 1048576,\n"
        "        activation_clamp_value: float = 16.0,\n"
        "        gdp_conv_kernel: int = 4,\n"
        "        gdp_g_clamp_value: Optional[float] = None,\n"
        "        gdp_head_dim: int = 64,\n"
        "        gdp_key_head_dim: int = 128,\n"
        "        gdp_num_groups: int = 24,\n"
        "        gdp_num_heads: int = 24,\n"
        "        gdp_num_householder: int = 3,\n"
        "        gdp_norm_eps: float = 1e-5,\n"
        "        index_topk: int = 2048,\n"
        "        index_n_heads: int = 4,\n"
        "        index_head_dim: int = 128,\n"
        "        index_norm_eps: float = 1e-6,\n"
        "        dsa_fp8_kv_cache: bool = False,\n"
        "        n_routed_experts: int = 512,\n"
        "        num_experts_per_tok: int = 10,\n"
        "        routed_scaling_factor: float = 1.0,\n"
        "        moe_intermediate_size: int = 4096,\n"
        "        moe_latent_size: int = 768,\n"
        "        moe_shared_expert_intermediate_size: int = 4096,\n"
        '        moe_router_bias_space: str = "logit",\n'
        "        wide_residual_num_streams: int = 3,\n"
        "        wide_residual_retention_max_forget: float = 0.1,\n"
        "        residual_in_fp32: bool = False,\n"
        "        num_nextn_predict_layers: int = 0,\n"
        "        mtp_shortcut_moe: bool = False,\n"
        "        lm_head_in_fp32: bool = False,\n"
        "        tie_word_embeddings: bool = False,\n"
        "        **kwargs,\n"
        "    ):\n"
        "        self.hidden_size = hidden_size\n"
        "        self.num_hidden_layers = num_hidden_layers\n"
        "        self.checkpoint_layer_ids = list(checkpoint_layer_ids or [])\n"
        "        self.num_attention_heads = num_attention_heads\n"
        "        self.num_key_value_heads = num_key_value_heads\n"
        "        self.head_dim = head_dim\n"
        "        self.intermediate_size = intermediate_size\n"
        "        self.rms_norm_eps = rms_norm_eps\n"
        "        self.vocab_size = vocab_size\n"
        "        self.max_position_embeddings = max_position_embeddings\n"
        "        self.activation_clamp_value = activation_clamp_value\n"
        "        self.gdp_conv_kernel = gdp_conv_kernel\n"
        "        self.gdp_g_clamp_value = gdp_g_clamp_value\n"
        "        self.gdp_head_dim = gdp_head_dim\n"
        "        self.gdp_key_head_dim = gdp_key_head_dim\n"
        "        self.gdp_num_groups = gdp_num_groups\n"
        "        self.gdp_num_heads = gdp_num_heads\n"
        "        self.gdp_num_householder = gdp_num_householder\n"
        "        self.gdp_norm_eps = gdp_norm_eps\n"
        "        self.index_topk = index_topk\n"
        "        self.index_n_heads = index_n_heads\n"
        "        self.index_head_dim = index_head_dim\n"
        "        self.index_norm_eps = index_norm_eps\n"
        "        # The checkpoint serves its sparse-MQA KV cache as fp8_ds_mla rows.\n"
        "        self.dsa_fp8_kv_cache = dsa_fp8_kv_cache\n"
        "        self.n_routed_experts = n_routed_experts\n"
        "        self.num_experts_per_tok = num_experts_per_tok\n"
        "        self.routed_scaling_factor = routed_scaling_factor\n"
        "        self.moe_intermediate_size = moe_intermediate_size\n"
        "        self.moe_latent_size = moe_latent_size\n"
        "        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size\n"
        "        self.moe_router_bias_space = moe_router_bias_space\n"
        "        self.wide_residual_num_streams = wide_residual_num_streams\n"
        "        self.wide_residual_retention_max_forget = wide_residual_retention_max_forget\n"
        "        self.residual_in_fp32 = residual_in_fp32\n"
        "        self.num_nextn_predict_layers = num_nextn_predict_layers\n"
        "        self.mtp_shortcut_moe = mtp_shortcut_moe\n"
        "        self.lm_head_in_fp32 = lm_head_in_fp32\n"
        "        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)\n"
        "        # Set after the base init: its layer_types check only knows the\n"
        "        # transformers layer kinds, not the Nemotron Shortcut block types.\n"
        "        self.layer_types = list(layer_types or [])\n"
        "\n"
        "\n"
        "class MistralLarge5Config(PretrainedConfig):\n"
        "    model_type = MISTRAL_LARGE_5_MODEL_TYPE\n"
        "    sub_configs = {\n"
        '        "text_config": MistralLarge5TextConfig,\n'
        '        "vision_config": PixtralVisionConfig,\n'
        "    }\n"
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        text_config=None,\n"
        "        vision_config=None,\n"
        "        image_token_index: int = 10,\n"
        "        **kwargs,\n"
        "    ):\n"
        "        if isinstance(text_config, dict):\n"
        "            text_config = MistralLarge5TextConfig(**text_config)\n"
        "        self.text_config = text_config or MistralLarge5TextConfig()\n"
        "        if isinstance(vision_config, dict):\n"
        "            vision_config = PixtralVisionConfig(**vision_config)\n"
        "        self.vision_config = vision_config\n"
        "        self.image_token_index = image_token_index\n"
        "        super().__init__(**kwargs)\n"
        "\n"
        "    def get_text_config(self, *args, **kwargs) -> MistralLarge5TextConfig:\n"
        "        return self.text_config\n"
        "\n"
        "\n"
        "def is_mistral_large_5_params(params: dict[str, Any]) -> bool:\n"
        '    """A Mistral-native params.json of the Mistral 5 hybrid family."""\n'
        '    return bool(params.get("gdp")) and bool(params.get("hybrid_layer_pattern"))\n'
        "\n"
        "\n"
        "def is_mistral_large_5_text_config(config: PretrainedConfig) -> bool:\n"
        "    return config.model_type == MISTRAL_LARGE_5_TEXT_MODEL_TYPE\n"
        "\n"
        "\n"
        "def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[int]]:\n"
        '    """``layer_types`` and the checkpoint layer id of each layer: a mixer, or\n'
        "    ``-`` (dense MLP), is a layer; ``E`` turns the mixer before it into a\n"
        '    shortcut-MoE layer."""\n'
        "    layer_types: list[str] = []\n"
        "    checkpoint_ids: list[int] = []\n"
        "    for index, symbol in enumerate(pattern):\n"
        "        if symbol in _MIXER_LAYER_TYPES:\n"
        "            layer_types.append(_MIXER_LAYER_TYPES[symbol])\n"
        "            checkpoint_ids.append(index)\n"
        '        elif symbol == "-":\n'
        '            layer_types.append("mlp")\n'
        "            checkpoint_ids.append(index)\n"
        "        elif (\n"
        '            symbol == "E"\n'
        "            and layer_types\n"
        "            and layer_types[-1] in _MIXER_LAYER_TYPES.values()\n"
        "        ):\n"
        "            mixer = pattern[checkpoint_ids[-1]]\n"
        "            layer_types[-1] = _SHORTCUT_MOE_LAYER_TYPES[mixer]\n"
        "        else:\n"
        "            raise ValueError(\n"
        '                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "\n'
        '                f"{pattern!r}: an E must follow a mixer (M or *)."\n'
        "            )\n"
        '    if "attention" in layer_types:\n'
        "        raise NotImplementedError(\n"
        '            "Mistral 5 attention layers without a shortcut MoE are not supported."\n'
        "        )\n"
        "    return layer_types, checkpoint_ids\n"
        "\n"
        "\n"
        "def _text_config_dict(params: dict[str, Any]) -> dict[str, Any]:\n"
        "    layer_types, checkpoint_ids = parse_hybrid_layer_pattern(\n"
        '        params["hybrid_layer_pattern"]\n'
        "    )\n"
        '    gdp, moe, dsa = params["gdp"], params["moe"], params["dsa"]\n'
        '    if gdp["n_qk_heads"] != gdp["n_v_heads"] or gdp["output_gate"] != "mamba2":\n'
        '        raise NotImplementedError(f"Unsupported Mistral 5 GDP config: {gdp}")\n'
        '    if moe.get("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID":\n'
        '        raise NotImplementedError(f"Unsupported Mistral 5 MoE routing: {moe}")\n'
        '    if not dsa.get("fp8_indexer", True):\n'
        '        raise NotImplementedError("Mistral 5 needs the FP8 DSA indexer.")\n'
        '    if "shared" in (dsa.get("sharing") or "").split(","):\n'
        "        # Every attention layer runs its own indexer; reusing an earlier\n"
        "        # layer's top-k is not implemented.\n"
        "        raise NotImplementedError(\n"
        "            f\"Mistral 5 DSA index sharing {dsa['sharing']!r} is not supported.\"\n"
        "        )\n"
        '    wide_residual = params["residual"]["wide_residual"]\n'
        '    lower_bound = gdp["decay"]["lower_bound"]\n'
        '    mtp = params.get("mtp") or {}\n'
        "    return {\n"
        '        "model_type": MISTRAL_LARGE_5_TEXT_MODEL_TYPE,\n'
        '        "hidden_size": params["dim"],\n'
        '        "num_hidden_layers": len(layer_types),\n'
        '        "layer_types": layer_types,\n'
        '        "checkpoint_layer_ids": checkpoint_ids,\n'
        '        "num_attention_heads": params["n_heads"],\n'
        '        "num_key_value_heads": params["n_kv_heads"],\n'
        '        "head_dim": params["head_dim"],\n'
        '        "intermediate_size": params["hidden_dim"],\n'
        '        "rms_norm_eps": params["norm_eps"],\n'
        '        "vocab_size": params["vocab_size"],\n'
        '        "max_position_embeddings": params["max_position_embeddings"],\n'
        '        "activation_clamp_value": params["squared_relu_tanh_clamp_scale"],\n'
        '        "gdp_conv_kernel": gdp["conv_kernel_size"],\n'
        '        "gdp_g_clamp_value": None if lower_bound is None else -float(lower_bound),\n'
        '        "gdp_head_dim": gdp["v_head_dim"],\n'
        '        "gdp_key_head_dim": gdp["qk_head_dim"],\n'
        '        "gdp_num_groups": gdp["n_qk_heads"],\n'
        '        "gdp_num_heads": gdp["n_v_heads"],\n'
        '        "gdp_num_householder": gdp["num_householder"],\n'
        '        "gdp_norm_eps": params["norm_eps"],\n'
        '        "index_topk": dsa["topk"],\n'
        '        "index_n_heads": dsa["n_heads"],\n'
        '        "index_head_dim": dsa["head_dim"],\n'
        '        "index_norm_eps": dsa.get("norm_eps", 1e-6),\n'
        '        "dsa_fp8_kv_cache": bool(dsa.get("fp8_kv_cache")),\n'
        '        "n_routed_experts": moe["num_experts"],\n'
        '        "num_experts_per_tok": moe["num_experts_per_tok"],\n'
        '        "routed_scaling_factor": float(moe.get("routed_scale", 1.0)),\n'
        '        "moe_intermediate_size": moe["expert_hidden_dim"],\n'
        '        "moe_latent_size": moe["expert_latent_dim"],\n'
        '        "moe_shared_expert_intermediate_size": moe["expert_hidden_dim"]\n'
        '        * moe.get("num_shared_experts", 1),\n'
        '        "moe_router_bias_space": moe.get("router_bias_space", "score"),\n'
        '        "wide_residual_num_streams": wide_residual["num_residuals"],\n'
        '        "wide_residual_retention_max_forget": float(\n'
        '            wide_residual["retention"]["max_forget"]\n'
        "        ),\n"
        "        # Served with BF16 wide-residual streams, as the reference serves them.\n"
        '        "residual_in_fp32": False,\n'
        '        "num_nextn_predict_layers": mtp.get("depth", 0) if mtp.get("n_layers") else 0,\n'
        '        "mtp_shortcut_moe": bool(mtp.get("shortcut_moe")),\n'
        '        "lm_head_in_fp32": bool(params.get("unemb_logits_in_fp32")),\n'
        '        "tie_word_embeddings": bool(params.get("tied_embeddings")),\n'
        '        "torch_dtype": "bfloat16",\n'
        "    }\n"
        "\n"
        "\n"
        "def _vision_config_dict(vision: dict[str, Any]) -> dict[str, Any]:\n"
        "    return {\n"
        '        "model_type": "pixtral",\n'
        "        **vision,\n"
        '        "head_dim": vision["hidden_size"] // vision["num_attention_heads"],\n'
        "    }\n"
        "\n"
        "\n"
        "def _mxfp8_checkpoint_modules(model_path: str) -> list[str]:\n"
        '    """Mistral names of the modules stored as BF16 weights with MXFP8 block\n'
        '    scales (``qscale_weight``), from the checkpoint\'s index."""\n'
        '    index_path = os.path.join(model_path, "consolidated.safetensors.index.json")\n'
        "    if not os.path.isfile(index_path):\n"
        "        return []\n"
        "    with open(index_path) as f:\n"
        '        weight_map = json.load(f)["weight_map"]\n'
        '    suffix = ".qscale_weight"\n'
        "    return sorted(name[: -len(suffix)] for name in weight_map if name.endswith(suffix))\n"
        "\n"
        "\n"
        "def mistral_large_5_config_dict(\n"
        "    params: dict[str, Any], model_path: str\n"
        ") -> dict[str, Any]:\n"
        '    """The MistralLarge5Config dict of a Mistral-native params.json."""\n'
        "    text = _text_config_dict(params)\n"
        "    mxfp8_modules = _mxfp8_checkpoint_modules(model_path)\n"
        '    vision = params.get("vision_encoder")\n'
        "    config = {\n"
        '        "model_type": MISTRAL_LARGE_5_MODEL_TYPE,\n'
        '        "architectures": [MISTRAL_LARGE_5_ARCH],\n'
        '        "text_config": text,\n'
        '        "vision_config": None if vision is None else _vision_config_dict(vision),\n'
        '        "image_token_index": 10 if vision is None else vision["image_token_id"],\n'
        '        "torch_dtype": "bfloat16",\n'
        '        "tie_word_embeddings": text["tie_word_embeddings"],\n'
        '        "quantization_config": {\n'
        '            "quant_method": MISTRAL_LARGE_5_QUANT_METHOD,\n'
        '            "mxfp8_modules": [\n'
        "                name\n"
        "                for module in mxfp8_modules\n"
        "                for name in mistral_large_5_module_names(module, text)\n"
        "            ],\n"
        "        },\n"
        "    }\n"
        "    return config\n"
        "\n"
        "\n"
        "# ---------------------------------------------------------------------------\n"
        "# Checkpoint names\n"
        "# ---------------------------------------------------------------------------\n"
        "\n"
        "# Wide-residual connection tensors: Mistral suffix -> SGLang suffix.\n"
        "_CONNECTION_TENSORS = {\n"
        '    "reader.read_logit": "read_logit",\n'
        '    "writer.write_logit": "write_logit",\n'
        '    "writer.discount.retention_logit": "retention_logit",\n'
        "}\n"
        "_ATTENTION_PROJECTIONS = {\n"
        '    "wq": "q_proj",\n'
        '    "wk": "k_proj",\n'
        '    "wv": "v_proj",\n'
        '    "wo": "o_proj",\n'
        "}\n"
        "_MOE_TENSORS = {\n"
        '    "gate.weight": "moe.gate.weight",\n'
        '    "router_biases": "moe.gate.e_score_correction_bias",\n'
        '    "routed_expert_down_proj.weight": "moe.fc1_latent_proj.weight",\n'
        '    "routed_expert_norm.weight": "moe.fc2_norm.weight",\n'
        '    "routed_expert_up_proj.weight": "moe.fc2_latent_proj.weight",\n'
        '    "shortcut_moe_pre_norm.weight": "shortcut_input_layernorm.weight",\n'
        "}\n"
        '_EXPERT_PROJECTIONS = {"w1": "up_proj", "w2": "down_proj"}\n'
        '_GDP_PREFIX = "attention."\n'
        '_LAYER_RE = re.compile(r"^layers\\.(\\d+)\\.(.+)$")\n'
        '_EXPERT_RE = re.compile(r"^experts\\.(\\d+)\\.(w1|w2)\\.(.+)$")\n'
        "# The text stack's prefix in the target model.\n"
        'TEXT_PREFIX = "model.language_model."\n'
        "\n"
        "\n"
        "def mistral_large_5_layer_index(\n"
        "    text: dict[str, Any] | PretrainedConfig,\n"
        ") -> dict[int, int]:\n"
        '    """Checkpoint layer id -> SGLang layer id."""\n'
        "    ids = (\n"
        '        text["checkpoint_layer_ids"]\n'
        "        if isinstance(text, dict)\n"
        "        else text.checkpoint_layer_ids\n"
        "    )\n"
        "    return {checkpoint_id: layer_id for layer_id, checkpoint_id in enumerate(ids)}\n"
        "\n"
        "\n"
        "def map_block_tensor(name: str, layer_type: str) -> Optional[str]:\n"
        '    """SGLang name, relative to its layer, of a Mistral decoder-block tensor;\n'
        '    None for the GDP mixer tensors, which the loader assembles itself."""\n'
        '    shortcut = layer_type.startswith("shortcut_moe")\n'
        '    if name.startswith("attention_connection."):\n'
        '        tail = _CONNECTION_TENSORS[name.removeprefix("attention_connection.")]\n'
        '        owner = "mixer_residual_connection" if shortcut else "residual_connection"\n'
        '        return f"{owner}.{tail}"\n'
        '    if name.startswith("ffn_connection."):\n'
        '        tail = _CONNECTION_TENSORS[name.removeprefix("ffn_connection.")]\n'
        '        owner = "moe_residual_connection" if shortcut else "residual_connection"\n'
        '        return f"{owner}.{tail}"\n'
        '    if name == "attention_norm.weight":\n'
        '        return "input_layernorm.weight"\n'
        '    if name == "ffn_norm.weight":\n'
        '        return "pre_moe_layernorm.weight" if shortcut else "input_layernorm.weight"\n'
        '    if name == "shortcut_moe_reader.read_logit":\n'
        '        return "shortcut_read.logit"\n'
        "    if name in _MOE_TENSORS:\n"
        "        return _MOE_TENSORS[name]\n"
        '    if name.startswith("ffn.ffn."):\n'
        '        proj, _, tail = name.removeprefix("ffn.ffn.").partition(".")\n'
        '        return f"mlp.{_EXPERT_PROJECTIONS[proj]}.{tail}"\n'
        '    if name.startswith("shared_experts."):\n'
        '        proj, _, tail = name.removeprefix("shared_experts.").partition(".")\n'
        '        return f"moe.shared_experts.{_EXPERT_PROJECTIONS[proj]}.{tail}"\n'
        "    expert = _EXPERT_RE.match(name)\n"
        "    if expert is not None:\n"
        "        expert_id, proj, tail = expert.groups()\n"
        '        return f"moe.experts.{expert_id}.{_EXPERT_PROJECTIONS[proj]}.{tail}"\n'
        "    if name.startswith(_GDP_PREFIX):\n"
        "        attn = name.removeprefix(_GDP_PREFIX)\n"
        '        if layer_type in ("linear_attention", "shortcut_moe_gdp"):\n'
        "            return None\n"
        '        if attn.startswith("indexer."):\n'
        '            return f"self_attn.{attn}"\n'
        '        proj, _, tail = attn.partition(".")\n'
        '        return f"self_attn.{_ATTENTION_PROJECTIONS[proj]}.{tail}"\n'
        '    raise KeyError(f"Unexpected Mistral 5 block tensor: {name}")\n'
        "\n"
        "\n"
        "def mistral_large_5_module_names(module: str, text: dict[str, Any]) -> list[str]:\n"
        '    """SGLang module prefixes of a Mistral module, in the target model and in\n'
        '    the MTP draft."""\n'
        '    if module == "mtp_linear":\n'
        '        return ["mtp.eh_proj"]\n'
        '    if module.startswith("mtp_layers.0."):\n'
        "        mapped = map_block_tensor(\n"
        '            module.removeprefix("mtp_layers.0.") + ".weight", "shortcut_moe_attn"\n'
        "        )\n"
        "        return [f\"mtp.block.{mapped.removesuffix('.weight')}\"]\n"
        '    match = _LAYER_RE.match(module + ".weight")\n'
        "    if match is None:\n"
        "        return []\n"
        "    layer_id = mistral_large_5_layer_index(text)[int(match.group(1))]\n"
        '    mapped = map_block_tensor(match.group(2), text["layer_types"][layer_id])\n'
        "    if mapped is None:\n"
        "        return []\n"
        "    return [f\"{TEXT_PREFIX}layers.{layer_id}.{mapped.removesuffix('.weight')}\"]\n"
    ),
    "sglang/srt/layers/attention/sparse_mqa_backend.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Sparse MQA attention of Mistral 5\'s NoPE attention layers.\n'
        "\n"
        "Each query row attends to the ``index_topk`` cached tokens its DSA indexer\n"
        "scores highest; with at most ``index_topk`` causal keys every key is kept, so\n"
        "short contexts are exact. Per forward and layer:\n"
        "\n"
        "1. Store the tokens' ``[K | V]`` rows (BF16, or 528-byte ``fp8_ds_mla``) and\n"
        "   FP8 index keys; the current tokens are causal keys of their own rows.\n"
        "2. Score each row's causal keys with DeepGEMM's ``fp8_paged_mqa_logits``.\n"
        "3. ``flashinfer.top_k_page_table_transform``: top-k positions mapped through\n"
        "   ``req_to_token`` to KV slots (-1 padded).\n"
        "4. Attend to those slots with FlashMLA's SM100 sparse-MQA kernels, or their\n"
        "   Triton port where the installed FlashMLA lacks them.\n"
        "\n"
        "The Mistral 5 launch defaults pin ``--attention-backend sparse_mqa``.\n"
        "\n"
        "Metadata comes from the forward batch at forward time and is free of host\n"
        "syncs, so one program serves eager, CUDA-graph, target-verify and draft\n"
        "forwards alike.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import functools\n"
        "import logging\n"
        "from typing import TYPE_CHECKING, Callable\n"
        "\n"
        "import msgspec\n"
        "import torch\n"
        "\n"
        "from sglang.srt.layers.attention.base_attn_backend import AttentionBackend\n"
        "from sglang.srt.mem_cache.sparse_mqa_kv_pool import (\n"
        "    INDEX_PAGE,\n"
        "    SPARSE_MQA_HEAD_DIM,\n"
        "    SparseMqaTokenToKVPool,\n"
        ")\n"
        "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n"
        "from sglang.srt.runtime_context import get_disagg, get_memory\n"
        "\n"
        "if TYPE_CHECKING:\n"
        "    from sglang.srt.layers.radix_attention import RadixAttention\n"
        "    from sglang.srt.model_executor.model_runner import ModelRunner\n"
        "\n"
        "logger = logging.getLogger(__name__)\n"
        "\n"
        "\n"
        "class SparseMqaRows(msgspec.Struct, frozen=True):\n"
        '    """One query row per token: its request (row of the batch\'s page tables)\n'
        '    and its number of causal keys."""\n'
        "\n"
        "    requests: torch.Tensor  # int32 [rows]\n"
        "    context_lens: torch.Tensor  # int32 [rows]\n"
        "\n"
        "\n"
        "def _select_kernels() -> str:\n"
        '    """``flashmla`` or ``triton``: the kernels the sparse MQA backend attends with."""\n'
        "    from sglang.kernels.ops.attention.flash_mla_interface import has_sparse_mqa\n"
        "\n"
        "    if has_sparse_mqa():\n"
        '        return "flashmla"\n'
        "    _warn_triton_fallback()\n"
        '    return "triton"\n'
        "\n"
        "\n"
        "@functools.cache\n"
        "def _warn_triton_fallback() -> None:\n"
        "    logger.warning(\n"
        '        "The installed FlashMLA has no SM100 sparse-MQA kernels; Mistral 5 "\n'
        '        "attention falls back to Triton."\n'
        "    )\n"
        "\n"
        "\n"
        "def create_sparse_mqa_backend(runner: ModelRunner):\n"
        "    _check_supported_deployment()\n"
        "    return SparseMqaAttnBackend(runner)\n"
        "\n"
        "\n"
        "def _check_supported_deployment() -> None:\n"
        "    # Neither PD transfer nor HiCache offload carries the index-key cache.\n"
        '    if get_disagg().disaggregation_mode != "null":\n'
        "        raise NotImplementedError(\n"
        '            "Sparse MQA attention does not support PD disaggregation yet."\n'
        "        )\n"
        "    if get_memory().enable_hierarchical_cache:\n"
        "        raise NotImplementedError(\n"
        '            "Sparse MQA attention does not support --enable-hierarchical-cache."\n'
        "        )\n"
        "\n"
        "\n"
        "class SparseMqaAttnBackend(AttentionBackend):\n"
        '    """Indexer-selected top-k sparse MQA over one ``[K | V]`` KV head."""\n'
        "\n"
        "    needs_cpu_seq_lens = False\n"
        "\n"
        "    def __init__(self, model_runner: ModelRunner):\n"
        "        super().__init__()\n"
        "        model_config = model_runner.model_config\n"
        "        text_config = model_config.hf_text_config\n"
        "        pool = model_runner.token_to_kv_pool\n"
        "        if not isinstance(pool, SparseMqaTokenToKVPool):\n"
        "            raise TypeError(\n"
        '                f"Sparse MQA needs a SparseMqaTokenToKVPool, got {type(pool).__name__}"\n'
        "            )\n"
        "        if model_config.head_dim != SPARSE_MQA_HEAD_DIM:\n"
        "            raise ValueError(\n"
        '                f"Sparse MQA needs head_dim {SPARSE_MQA_HEAD_DIM}, "\n'
        '                f"got {model_config.head_dim}."\n'
        "            )\n"
        "        self.token_to_kv_pool = pool\n"
        "        self.data_type = model_runner.kv_cache_dtype\n"
        "        self.kv_cache_dtype = model_runner.kv_cache_dtype\n"
        "        self.req_to_token_pool = model_runner.req_to_token_pool\n"
        "        self.req_to_token = model_runner.req_to_token_pool.req_to_token\n"
        "        self.index_topk = text_config.index_topk\n"
        "        # FlashMLA's sparse kernels tile top-k slots by 128.\n"
        "        if self.index_topk % 128 != 0:\n"
        "            raise ValueError(\n"
        '                f"Sparse MQA index_topk must be a multiple of 128, got {self.index_topk}"\n'
        "            )\n"
        "        # Score columns covered by the 64-key page table of a req_to_token row.\n"
        "        self.score_width = -(-self.req_to_token.shape[1] // INDEX_PAGE) * INDEX_PAGE\n"
        "        from sglang.srt.layers.attention.dsa.utils import resolve_num_sms\n"
        "\n"
        "        # SM100 DeepGEMM paged MQA logits take at most one row per SM.\n"
        "        self.num_sms = resolve_num_sms()\n"
        "        self.kernels = _select_kernels()\n"
        "        self._attend = _attention_kernel(kernels=self.kernels, fp8=pool.is_fp8)\n"
        "\n"
        "    # ------------------------------------------------------------------\n"
        "    # Metadata: everything is derived from the forward batch per layer.\n"
        "    # ------------------------------------------------------------------\n"
        "    def init_forward_metadata(self, forward_batch: ForwardBatch):\n"
        "        pass\n"
        "\n"
        "    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):\n"
        "        pass\n"
        "\n"
        "    def get_cuda_graph_seq_len_fill_value(self):\n"
        "        return 1\n"
        "\n"
        "    def glue_draft_metadata(self) -> str:\n"
        '        return ""\n'
        "\n"
        "    def update_verify_buffers_to_fill_after_draft(self, spec_info, cuda_graph_bs):\n"
        "        pass\n"
        "\n"
        "    def draft_extend_metadata_captured_in_graph(self) -> bool:\n"
        "        return True\n"
        "\n"
        "    # ------------------------------------------------------------------\n"
        "    # Forward\n"
        "    # ------------------------------------------------------------------\n"
        "    def forward_decode(\n"
        "        self,\n"
        "        q: torch.Tensor,\n"
        "        k: torch.Tensor,\n"
        "        v: torch.Tensor,\n"
        "        layer: RadixAttention,\n"
        "        forward_batch: ForwardBatch,\n"
        "        save_kv_cache: bool = True,\n"
        "        *,\n"
        "        mqa_index_q: torch.Tensor,\n"
        "        mqa_index_k: torch.Tensor,\n"
        "        mqa_index_weights: torch.Tensor,\n"
        "        **kwargs,\n"
        "    ) -> torch.Tensor:\n"
        "        return self._forward(\n"
        "            q,\n"
        "            k,\n"
        "            v,\n"
        "            layer,\n"
        "            forward_batch,\n"
        "            save_kv_cache,\n"
        "            index_q=mqa_index_q,\n"
        "            index_k=mqa_index_k,\n"
        "            index_weights=mqa_index_weights,\n"
        "        )\n"
        "\n"
        "    def forward_extend(\n"
        "        self,\n"
        "        q: torch.Tensor,\n"
        "        k: torch.Tensor,\n"
        "        v: torch.Tensor,\n"
        "        layer: RadixAttention,\n"
        "        forward_batch: ForwardBatch,\n"
        "        save_kv_cache: bool = True,\n"
        "        *,\n"
        "        mqa_index_q: torch.Tensor,\n"
        "        mqa_index_k: torch.Tensor,\n"
        "        mqa_index_weights: torch.Tensor,\n"
        "        **kwargs,\n"
        "    ) -> torch.Tensor:\n"
        "        return self._forward(\n"
        "            q,\n"
        "            k,\n"
        "            v,\n"
        "            layer,\n"
        "            forward_batch,\n"
        "            save_kv_cache,\n"
        "            index_q=mqa_index_q,\n"
        "            index_k=mqa_index_k,\n"
        "            index_weights=mqa_index_weights,\n"
        "        )\n"
        "\n"
        "    def _forward(\n"
        "        self,\n"
        "        q: torch.Tensor,\n"
        "        k: torch.Tensor,\n"
        "        v: torch.Tensor,\n"
        "        layer: RadixAttention,\n"
        "        forward_batch: ForwardBatch,\n"
        "        save_kv_cache: bool,\n"
        "        *,\n"
        "        index_q: torch.Tensor,\n"
        "        index_k: torch.Tensor,\n"
        "        index_weights: torch.Tensor,\n"
        "    ) -> torch.Tensor:\n"
        "        num_rows = q.shape[0]\n"
        "        if save_kv_cache:\n"
        "            self._store(layer, forward_batch, k, v, index_k)\n"
        "        rows = query_rows(forward_batch, num_rows)\n"
        "        slots = self._topk_slots(\n"
        "            layer, forward_batch, rows, index_q=index_q, index_weights=index_weights\n"
        "        )\n"
        "        q = q.reshape(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)\n"
        "        out = q.new_empty(num_rows, layer.tp_q_head_num, SPARSE_MQA_HEAD_DIM)\n"
        "        self._attend(\n"
        "            q.contiguous(),\n"
        "            self.token_to_kv_pool.get_kv_rows(layer.layer_id),\n"
        "            slots.unsqueeze(1),\n"
        "            layer.scaling,\n"
        "            None,\n"
        "            rows.context_lens.clamp(max=self.index_topk),\n"
        "            out,\n"
        "        )\n"
        "        return out.view(num_rows, -1)\n"
        "\n"
        "    def _store(self, layer, forward_batch, k, v, index_k) -> None:\n"
        "        loc = forward_batch.out_cache_loc\n"
        "        self.token_to_kv_pool.set_kv_rows(layer.layer_id, loc, k, v)\n"
        "        self.token_to_kv_pool.set_index_k_buffer(layer.layer_id, loc, index_k)\n"
        "\n"
        "    def _topk_slots(\n"
        "        self,\n"
        "        layer: RadixAttention,\n"
        "        forward_batch: ForwardBatch,\n"
        "        rows: SparseMqaRows,\n"
        "        *,\n"
        "        index_q: torch.Tensor,\n"
        "        index_weights: torch.Tensor,\n"
        "    ) -> torch.Tensor:\n"
        '        """int32 [rows, index_topk] KV slots of each row\'s top-k keys, -1 padded."""\n'
        "        from flashinfer import top_k_page_table_transform\n"
        "\n"
        "        num_rows = rows.requests.shape[0]\n"
        "        index_keys = self.token_to_kv_pool.get_index_k_buffer(layer.layer_id)\n"
        "        # Only the page column is gathered; top-k maps positions through the\n"
        "        # pool's req_to_token rows in place.\n"
        "        page_table = (\n"
        "            self.req_to_token[:, ::INDEX_PAGE][forward_batch.req_pool_indices]\n"
        "            // INDEX_PAGE\n"
        "        )\n"
        "        slots = torch.empty(\n"
        "            (num_rows, self.index_topk), dtype=torch.int32, device=index_q.device\n"
        "        )\n"
        "        for start in range(0, num_rows, self.num_sms):\n"
        "            end = min(num_rows, start + self.num_sms)\n"
        "            requests = rows.requests[start:end]\n"
        "            context_lens = rows.context_lens[start:end]\n"
        "            scores = fp8_mqa_scores(\n"
        "                index_q[start:end],\n"
        "                index_weights[start:end],\n"
        "                index_keys,\n"
        "                block_table=page_table[requests],\n"
        "                context_lens=context_lens,\n"
        "                score_width=self.score_width,\n"
        "                num_sms=self.num_sms,\n"
        "            )\n"
        "            slots[start:end] = top_k_page_table_transform(\n"
        "                scores,\n"
        "                self.req_to_token,\n"
        "                context_lens,\n"
        "                self.index_topk,\n"
        "                row_to_batch=forward_batch.req_pool_indices[requests].to(torch.int32),\n"
        "                dsa_graph_safe=True,\n"
        "            )\n"
        "        return slots\n"
        "\n"
        "\n"
        "class SparseMqaMultiStepDraftBackend:\n"
        '    """Per-step sparse MQA backends of a chain MTP draft. The steps need no\n'
        "    metadata: each reads its rows off the forward batch the draft worker\n"
        '    advances."""\n'
        "\n"
        "    def __init__(\n"
        "        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int\n"
        "    ):\n"
        "        if topk != 1:\n"
        "            raise NotImplementedError(\n"
        '                "Mistral 5 MTP supports chain drafts only (--speculative-eagle-topk 1)."\n'
        "            )\n"
        "        _check_supported_deployment()\n"
        "        self.attn_backends = [\n"
        "            SparseMqaAttnBackend(model_runner) for _ in range(speculative_num_steps - 1)\n"
        "        ]\n"
        "        self.token_to_kv_pool = model_runner.token_to_kv_pool\n"
        "\n"
        "    def init_forward_metadata(self, forward_batch: ForwardBatch):\n"
        "        pass\n"
        "\n"
        "    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):\n"
        "        pass\n"
        "\n"
        "    def init_forward_metadata_out_graph(\n"
        "        self, forward_batch: ForwardBatch, in_capture: bool = False\n"
        "    ):\n"
        "        pass\n"
        "\n"
        "    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):\n"
        "        pass\n"
        "\n"
        "    def get_cuda_graph_seq_len_fill_value(self):\n"
        "        return 1\n"
        "\n"
        "\n"
        "def query_rows(forward_batch: ForwardBatch, num_rows: int) -> SparseMqaRows:\n"
        '    """Rows of a decode, target-verify or (draft) extend forward. Positions are\n'
        "    token indices (NoPE), so a row has position + 1 causal keys; draft decode\n"
        '    steps advance the positions, not seq_lens."""\n'
        "    device = forward_batch.positions.device\n"
        "    mode = forward_batch.forward_mode\n"
        "    row_ids = torch.arange(num_rows, dtype=torch.int32, device=device)\n"
        "    if mode.is_decode():\n"
        "        requests = row_ids\n"
        "    elif mode.is_target_verify():\n"
        "        # Chain drafts: each request's draft_token_num rows are contiguous.\n"
        "        requests = row_ids // forward_batch.spec_info.draft_token_num\n"
        "    else:\n"
        "        # searchsorted needs no host sync, and rows past the batch's tokens\n"
        "        # (graph padding) clamp to its last request.\n"
        "        ends = torch.cumsum(forward_batch.extend_seq_lens, dim=0).to(torch.int32)\n"
        "        requests = torch.searchsorted(ends, row_ids, right=True).clamp_(\n"
        "            max=forward_batch.batch_size - 1\n"
        "        )\n"
        "        requests = requests.to(torch.int32)\n"
        "    context_lens = (forward_batch.positions[:num_rows] + 1).to(torch.int32)\n"
        "    return SparseMqaRows(requests=requests, context_lens=context_lens)\n"
        "\n"
        "\n"
        "def _attention_kernel(*, kernels: str, fp8: bool) -> Callable:\n"
        '    """``(q, kv, indices, sm_scale, attn_sink, topk_length, out)`` sparse MQA."""\n'
        '    if kernels == "flashmla":\n'
        "        from sglang.kernels.ops.attention.flash_mla_interface import (\n"
        "            flash_mla_sparse_mqa_fp8_fwd,\n"
        "            flash_mla_sparse_mqa_fwd,\n"
        "        )\n"
        "\n"
        "        return flash_mla_sparse_mqa_fp8_fwd if fp8 else flash_mla_sparse_mqa_fwd\n"
        "    from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (\n"
        "        triton_sparse_mqa_fp8_fwd,\n"
        "        triton_sparse_mqa_fwd,\n"
        "    )\n"
        "\n"
        "    return triton_sparse_mqa_fp8_fwd if fp8 else triton_sparse_mqa_fwd\n"
        "\n"
        "\n"
        "def fp8_mqa_scores(\n"
        "    index_q: torch.Tensor,\n"
        "    index_weights: torch.Tensor,\n"
        "    index_keys: torch.Tensor,\n"
        "    *,\n"
        "    block_table: torch.Tensor,\n"
        "    context_lens: torch.Tensor,\n"
        "    score_width: int,\n"
        "    num_sms: int,\n"
        ") -> torch.Tensor:\n"
        '    """[rows, score_width] sum_h w_h relu(q_h . k) of E4M3 queries\n'
        "    [rows, 32 or 64, 128] over the paged FP8 keys of each row's block_table;\n"
        "    entries past a row's length are not meaningful. DeepGEMM schedules the\n"
        '    rows over num_sms SMs and takes at most one row per SM."""\n'
        "    from sglang.srt.layers.attention.dsa.utils import (\n"
        "        resolve_fp8_paged_mqa_logits_fn,\n"
        "        resolve_paged_mqa_logits_metadata_fn,\n"
        "    )\n"
        "\n"
        "    num_rows = index_q.shape[0]\n"
        "    lens = context_lens.view(num_rows, 1)\n"
        "    schedule = resolve_paged_mqa_logits_metadata_fn()(lens, INDEX_PAGE, num_sms)\n"
        "    return resolve_fp8_paged_mqa_logits_fn()(\n"
        "        index_q.unsqueeze(1),\n"
        "        index_keys.view(-1, INDEX_PAGE, 1, 132),\n"
        "        index_weights,\n"
        "        lens,\n"
        "        block_table,\n"
        "        schedule,\n"
        "        score_width,\n"
        "        clean_logits=False,\n"
        "    )\n"
    ),
    "sglang/srt/layers/quantization/mistral5_mx.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Mistral 5 checkpoint quantization: MXFP4 routed experts and MXFP8 trunk.\n'
        "\n"
        "The routed experts are packed MXFP4 (E2M1 pairs in uint8, UE8M0 block-32\n"
        "scales) served by FlashInfer's CuTe-DSL MoE in W4A8 mode: MXFP8 activations,\n"
        "the soft-clamped squared ReLU fused into the GEMM1 epilogue. The trunk modules\n"
        "listed in ``mxfp8_modules`` are MXFP8 linears: the checkpoint stores them as\n"
        "BF16 weights with power-of-two block-32 scales, quantized to E4M3 at load.\n"
        "Every other module is BF16.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import os\n"
        "from typing import TYPE_CHECKING, Any, Dict, List, Optional\n"
        "\n"
        "import torch\n"
        "from torch.nn import Module, Parameter\n"
        "\n"
        "from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig\n"
        "from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend\n"
        "from sglang.srt.layers.quantization.base_config import (\n"
        "    FusedMoEMethodBase,\n"
        "    QuantizationConfig,\n"
        "    QuantizeMethodBase,\n"
        ")\n"
        "from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod\n"
        "from sglang.srt.layers.quantization.fp8_utils import _b12x_or_cutlass_mxfp8_linear\n"
        "from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod\n"
        "from sglang.srt.layers.utils.common import set_weight_attrs\n"
        "from sglang.srt.runtime_context import get_platform\n"
        "\n"
        "if TYPE_CHECKING:\n"
        "    from sglang.srt.layers.moe.token_dispatcher import (\n"
        "        CombineInput,\n"
        "        StandardDispatchOutput,\n"
        "    )\n"
        "\n"
        "_MX_BLOCK = 32\n"
        "_UE8M0_ONE = 127\n"
        '_FUSED_QKV = ("q_proj", "k_proj", "v_proj")\n'
        "\n"
        "\n"
        "class Mistral5MxConfig(QuantizationConfig):\n"
        "    def __init__(self, mxfp8_modules: List[str]) -> None:\n"
        "        super().__init__()\n"
        "        self.mxfp8_modules = frozenset(mxfp8_modules)\n"
        "        self.mxfp8_config = Fp8Config(\n"
        '            is_checkpoint_fp8_serialized=True, use_mxfp8=True, scale_fmt="ue8m0"\n'
        "        )\n"
        "\n"
        "    @classmethod\n"
        "    def get_name(cls) -> str:\n"
        '        return "mistral5_mx"\n'
        "\n"
        "    @classmethod\n"
        "    def get_supported_act_dtypes(cls) -> List[torch.dtype]:\n"
        "        return [torch.bfloat16]\n"
        "\n"
        "    @classmethod\n"
        "    def get_min_capability(cls) -> int:\n"
        "        return 100\n"
        "\n"
        "    @staticmethod\n"
        "    def get_config_filenames() -> List[str]:\n"
        "        return []\n"
        "\n"
        "    @classmethod\n"
        "    def from_config(cls, config: Dict[str, Any]) -> Mistral5MxConfig:\n"
        '        return cls(mxfp8_modules=config.get("mxfp8_modules", []))\n'
        "\n"
        "    def is_mxfp8_module(self, prefix: str) -> bool:\n"
        "        if prefix in self.mxfp8_modules:\n"
        "            return True\n"
        "        # q/k/v are listed one by one and quantized together.\n"
        '        parent, _, leaf = prefix.rpartition(".")\n'
        '        return leaf == "qkv_proj" and any(\n'
        '            f"{parent}.{name}" in self.mxfp8_modules for name in _FUSED_QKV\n'
        "        )\n"
        "\n"
        "    def get_quant_method(\n"
        "        self, layer: Module, prefix: str\n"
        "    ) -> Optional[QuantizeMethodBase]:\n"
        "        from sglang.srt.layers.linear import LinearBase\n"
        "        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE\n"
        "\n"
        "        if isinstance(layer, LinearBase):\n"
        "            if _gdp_in_mxfp8(prefix):\n"
        "                return self._online_mxfp8_method()\n"
        "            if self.is_mxfp8_module(prefix):\n"
        "                method = Fp8LinearMethod(self.mxfp8_config)\n"
        "                if get_platform().is_sm120:\n"
        "                    # FlashInfer's b12x beats its CUTLASS kernel on SM12x.\n"
        "                    method.w8a8_mxfp8_linear = _b12x_or_cutlass_mxfp8_linear\n"
        "                return method\n"
        "            return UnquantizedLinearMethod()\n"
        "        if isinstance(layer, FusedMoE):\n"
        "            if get_platform().is_sm120:\n"
        "                return _marlin_mxfp4_moe_method(prefix)\n"
        "            return Mxfp4W4A8CuteDslMoEMethod()\n"
        "        return None\n"
        "\n"
        "    def _online_mxfp8_method(self) -> Fp8LinearMethod:\n"
        "        method = Fp8LinearMethod(\n"
        "            Fp8Config(\n"
        '                is_checkpoint_fp8_serialized=False, use_mxfp8=True, scale_fmt="ue8m0"\n'
        "            )\n"
        "        )\n"
        "        method.w8a8_mxfp8_linear = _b12x_or_cutlass_mxfp8_linear\n"
        "        return method\n"
        "\n"
        "    def get_scaled_act_names(self) -> List[str]:\n"
        "        return []\n"
        "\n"
        "\n"
        "def _gdp_in_mxfp8(prefix: str) -> bool:\n"
        '    """The GDP mixer projections, BF16 in Mistral\'s checkpoint; quantized at load."""\n'
        "    return (\n"
        '        os.environ.get("SGLANG_MISTRAL5_FP8_GDP", "1") != "0"\n'
        "        and get_platform().is_sm120\n"
        '        and prefix.endswith((".mixer.in_proj", ".mixer.out_proj"))\n'
        "    )\n"
        "\n"
        "\n"
        "def _marlin_mxfp4_moe_method(prefix: str) -> FusedMoEMethodBase:\n"
        "    if not get_moe_runner_backend().is_marlin():\n"
        "        raise NotImplementedError(\n"
        '            "Mistral 5 MXFP4 experts on SM12x need --moe-runner-backend marlin "\n'
        '            "(and --speculative-moe-runner-backend marlin for MTP)."\n'
        "        )\n"
        "    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod\n"
        "\n"
        "    return Mxfp4MoEMethod(prefix)\n"
        "\n"
        "\n"
        "def _mma_layout_scale(scale: torch.Tensor, *, cols: int) -> Parameter:\n"
        '    """[E, rows, cols / 32] row-major UE8M0 scales swizzled into the CuTe-DSL\n'
        '    kernel\'s MMA layout."""\n'
        "    from flashinfer.cute_dsl.utils import convert_row_major_sf_to_mma_layout\n"
        "\n"
        "    num_experts, rows, _ = scale.shape\n"
        "    mma = convert_row_major_sf_to_mma_layout(\n"
        "        scale.data.view(torch.uint8),\n"
        "        m=rows,\n"
        "        k=cols,\n"
        "        num_groups=num_experts,\n"
        "        sf_vec_size=_MX_BLOCK,\n"
        "    )\n"
        "    # The kernel checks the MMA view's exact strides: keep the view.\n"
        "    return Parameter(mma, requires_grad=False)\n"
        "\n"
        "\n"
        "class Mxfp4W4A8CuteDslMoEMethod(FusedMoEMethodBase):\n"
        '    """Packed MXFP4 experts on ``--moe-runner-backend flashinfer_cutedsl``\n'
        '    (FlashInfer ``quant_mode="w4a8"``), non-gated only."""\n'
        "\n"
        "    def create_weights(\n"
        "        self,\n"
        "        layer: Module,\n"
        "        num_experts: int,\n"
        "        hidden_size: int,\n"
        "        intermediate_size_per_partition: int,\n"
        "        params_dtype: torch.dtype,\n"
        "        **extra_weight_attrs,\n"
        "    ):\n"
        "        if hidden_size % _MX_BLOCK or intermediate_size_per_partition % _MX_BLOCK:\n"
        "            raise ValueError(\n"
        '                f"MXFP4 experts need hidden ({hidden_size}) and per-rank "\n'
        '                f"intermediate ({intermediate_size_per_partition}) sizes that are "\n'
        '                f"multiples of {_MX_BLOCK}."\n'
        "            )\n"
        '        extra_weight_attrs.pop("with_bias", None)\n'
        "        shapes = {\n"
        '            "w13": (num_experts, intermediate_size_per_partition, hidden_size),\n'
        '            "w2": (num_experts, hidden_size, intermediate_size_per_partition),\n'
        "        }\n"
        "        for name, (experts, rows, cols) in shapes.items():\n"
        "            weight = Parameter(\n"
        "                torch.zeros(experts, rows, cols // 2, dtype=torch.uint8),\n"
        "                requires_grad=False,\n"
        "            )\n"
        '            layer.register_parameter(f"{name}_weight", weight)\n'
        "            set_weight_attrs(weight, extra_weight_attrs)\n"
        "            scale = Parameter(\n"
        "                torch.full(\n"
        "                    (experts, rows, cols // _MX_BLOCK), _UE8M0_ONE, dtype=torch.uint8\n"
        "                ),\n"
        "                requires_grad=False,\n"
        "            )\n"
        '            layer.register_parameter(f"{name}_weight_scale", scale)\n'
        "            set_weight_attrs(scale, extra_weight_attrs)\n"
        '            scale.quant_method = "group"\n'
        "\n"
        "    def process_weights_after_loading(self, layer: Module) -> None:\n"
        "        layer.w13_weight_scale = _mma_layout_scale(\n"
        "            layer.w13_weight_scale, cols=layer.w13_weight.shape[2] * 2\n"
        "        )\n"
        "        layer.w2_weight_scale = _mma_layout_scale(\n"
        "            layer.w2_weight_scale, cols=layer.w2_weight.shape[2] * 2\n"
        "        )\n"
        "\n"
        "    def create_moe_runner(\n"
        "        self, layer: Module, moe_runner_config: MoeRunnerConfig\n"
        "    ) -> None:\n"
        "        if not get_moe_runner_backend().is_flashinfer_cutedsl():\n"
        "            raise NotImplementedError(\n"
        '                "MXFP4 W4A8 experts need --moe-runner-backend flashinfer_cutedsl "\n'
        '                "(and --speculative-moe-runner-backend flashinfer_cutedsl for MTP)."\n'
        "            )\n"
        "        if moe_runner_config.is_gated:\n"
        "            raise NotImplementedError(\n"
        '                "MXFP4 W4A8 experts support non-gated activations only, got "\n'
        '                f"{moe_runner_config.activation!r}."\n'
        "            )\n"
        "        if not get_moe_a2a_backend().is_none():\n"
        '            raise NotImplementedError("MXFP4 W4A8 experts need --moe-a2a-backend none.")\n'
        '        # Registers the ("none", "flashinfer_cutedsl") fused function.\n'
        "        import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl  # noqa: F401\n"
        "\n"
        "        self.moe_runner_config = moe_runner_config\n"
        "        layer._cutedsl_wrapper = None\n"
        "        self.runner = MoeRunner(MoeRunnerBackend.FLASHINFER_CUTEDSL, moe_runner_config)\n"
        "\n"
        "    def apply(\n"
        "        self, layer: Module, dispatch_output: StandardDispatchOutput\n"
        "    ) -> CombineInput:\n"
        "        from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (\n"
        "            CuteDslFp4MoeQuantInfo,\n"
        "            ensure_cutedsl_wrapper,\n"
        "        )\n"
        "\n"
        '        ensure_cutedsl_wrapper(layer, quant_mode="w4a8")\n'
        "        w1_alpha, _, w2_alpha = layer._cutedsl_scales\n"
        "        quant_info = CuteDslFp4MoeQuantInfo(\n"
        "            w13_weight=layer.w13_weight,\n"
        "            w2_weight=layer.w2_weight,\n"
        "            w13_weight_sf=layer.w13_weight_scale,\n"
        "            w2_weight_sf=layer.w2_weight_scale,\n"
        "            w1_alpha=w1_alpha,\n"
        "            w2_alpha=w2_alpha,\n"
        "            a1_scale=None,\n"
        "            a2_scale=None,\n"
        "            wrapper=layer._cutedsl_wrapper,\n"
        '            quant_mode="w4a8",\n'
        "        )\n"
        "        return self.runner.run(dispatch_output, quant_info)\n"
    ),
    "sglang/srt/mem_cache/sparse_mqa_kv_pool.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""KV cache of Mistral 5\'s sparse MQA layers.\n'
        "\n"
        "Each token slot holds one ``[K (256) | V (256)]`` row of the layer's single KV\n"
        "head: BF16 ``[slots, 1, 512]``, or with an FP8 cache uint8 ``[slots, 1, 528]``\n"
        "in the ``fp8_ds_mla`` layout (K and V in E4M3, then four FP32 power-of-two\n"
        "scales, one per 128 values). These are the rows FlashMLA's SM100 sparse-MQA\n"
        "kernels and their Triton fallback read; an MLA pool with a 512-wide latent and\n"
        "no RoPE stores exactly them.\n"
        "\n"
        "Beside them sit the FP8 keys of the layer's DSA indexer in DeepGEMM's paged\n"
        "layout: each 64-slot page holds the 64 x 128 E4M3 key values, then their 64\n"
        "FP32 power-of-two scales. Both share the KV slot space, so their lifecycle\n"
        "rides the KV allocator and radix tree. PD transfer and HiCache offload carry\n"
        "neither (create_sparse_mqa_backend rejects both).\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "from contextlib import nullcontext\n"
        "from typing import List, Optional\n"
        "\n"
        "import torch\n"
        "\n"
        "from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE\n"
        "from sglang.srt.mem_cache.memory_pool import (\n"
        "    GB,\n"
        "    HybridLinearKVPool,\n"
        "    MambaPool,\n"
        "    MLATokenToKVPool,\n"
        ")\n"
        "\n"
        "SPARSE_MQA_HEAD_DIM = 256\n"
        "FP8_ROW_BYTES = 2 * SPARSE_MQA_HEAD_DIM + 4 * (2 * SPARSE_MQA_HEAD_DIM // 128)\n"
        "# DeepGEMM's paged MQA logits read the index keys in pages of 64.\n"
        "INDEX_PAGE = 64\n"
        "INDEX_HEAD_DIM = 128\n"
        "# One E4M3 index key and its FP32 scale.\n"
        "_FP8_INDEX_KEY_BYTES = INDEX_HEAD_DIM + 4\n"
        "\n"
        "\n"
        "def is_fp8_kv(dtype: torch.dtype) -> bool:\n"
        "    return dtype == torch.float8_e4m3fn\n"
        "\n"
        "\n"
        "class SparseMqaTokenToKVPool(HybridLinearKVPool):\n"
        '    """Hybrid linear-attention pool whose full-attention layers keep sparse MQA\n'
        '    ``[K | V]`` rows and FP8 index keys."""\n'
        "\n"
        "    @staticmethod\n"
        "    def bytes_per_token(*, dtype: torch.dtype, num_layers: int) -> int:\n"
        "        row_bytes = (\n"
        "            FP8_ROW_BYTES\n"
        "            if is_fp8_kv(dtype)\n"
        "            else 2 * SPARSE_MQA_HEAD_DIM * dtype.itemsize\n"
        "        )\n"
        "        return (row_bytes + _FP8_INDEX_KEY_BYTES) * num_layers\n"
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        *,\n"
        "        size: int,\n"
        "        dtype: torch.dtype,\n"
        "        page_size: int,\n"
        "        full_attention_layer_ids: List[int],\n"
        "        device: str,\n"
        "        mamba_pool: MambaPool,\n"
        "        index_head_dim: int,\n"
        "        enable_memory_saver: bool = False,\n"
        "        start_layer: Optional[int] = None,\n"
        "        post_capture_active: bool = False,\n"
        "    ):\n"
        "        if index_head_dim != INDEX_HEAD_DIM:\n"
        "            raise ValueError(\n"
        '                f"Sparse MQA index keys must be {INDEX_HEAD_DIM} wide, "\n'
        '                f"got {index_head_dim}."\n'
        "            )\n"
        "        if page_size % INDEX_PAGE != 0:\n"
        "            raise ValueError(\n"
        '                f"Sparse MQA needs a KV page size that is a multiple of {INDEX_PAGE} "\n'
        '                f"(DeepGEMM\'s index-key pages), got {page_size}."\n'
        "            )\n"
        "        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):\n"
        "            raise ValueError(\n"
        '                f"Sparse MQA needs a bf16 or fp8_e4m3 KV cache, got {dtype}."\n'
        "            )\n"
        "        self.is_fp8 = is_fp8_kv(dtype)\n"
        "        rows = MLATokenToKVPool(\n"
        "            size=size,\n"
        "            page_size=page_size,\n"
        "            dtype=dtype,\n"
        "            kv_lora_rank=2 * SPARSE_MQA_HEAD_DIM,\n"
        "            qk_rope_head_dim=0,\n"
        "            layer_num=len(full_attention_layer_ids),\n"
        "            device=device,\n"
        "            enable_memory_saver=enable_memory_saver,\n"
        "            # use_dsa with an override width is the MLA pool's fp8_ds_mla layout.\n"
        "            use_dsa=self.is_fp8,\n"
        "            override_kv_cache_dim=FP8_ROW_BYTES if self.is_fp8 else None,\n"
        "            post_capture_active=post_capture_active,\n"
        "        )\n"
        "        # The kernels dequantize scale * e4m3 exactly into BF16 only for\n"
        "        # power-of-two scales.\n"
        "        rows.kv_scale_ue8m0 = True\n"
        "        # super().__init__ sizes mem_usage through the overridden\n"
        "        # get_kv_size_bytes, so the index buffers need a placeholder first.\n"
        "        self.index_k_buffer_pool: list[torch.Tensor] = []\n"
        "        super().__init__(\n"
        "            size=size,\n"
        "            dtype=dtype,\n"
        "            page_size=page_size,\n"
        "            head_num=1,\n"
        "            head_dim=SPARSE_MQA_HEAD_DIM,\n"
        "            full_attention_layer_ids=full_attention_layer_ids,\n"
        "            device=device,\n"
        "            mamba_pool=mamba_pool,\n"
        "            enable_memory_saver=enable_memory_saver,\n"
        "            use_mla=True,\n"
        "            start_layer=start_layer,\n"
        "            full_kv_pool=rows,\n"
        "            post_capture_active=post_capture_active,\n"
        "        )\n"
        "        # Same slot space as the rows (slot 0 is the padding slot).\n"
        "        num_pages = -(-(size + page_size) // INDEX_PAGE)\n"
        "        with (\n"
        "            rows.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),\n"
        "            (\n"
        "                torch.cuda.use_mem_pool(rows.custom_mem_pool)\n"
        "                if rows.enable_custom_mem_pool\n"
        "                else nullcontext()\n"
        "            ),\n"
        "        ):\n"
        "            index_k = torch.zeros(\n"
        "                (\n"
        "                    len(full_attention_layer_ids),\n"
        "                    num_pages,\n"
        "                    INDEX_PAGE * _FP8_INDEX_KEY_BYTES,\n"
        "                ),\n"
        "                dtype=torch.uint8,\n"
        "                device=device,\n"
        "            )\n"
        "        self.index_k_buffer_pool = list(index_k.unbind(0))\n"
        "        self.mem_usage = self.get_kv_size_bytes() / GB\n"
        "\n"
        "    def get_kv_rows(self, layer_id: int) -> torch.Tensor:\n"
        '        """``[slots, 1, 512]`` bf16 or ``[slots, 1, 528]`` uint8, by KV slot."""\n'
        "        self._wait_for_layer(layer_id)\n"
        "        rows = self.full_kv_pool.get_key_buffer(\n"
        "            self._transfer_full_attention_id(layer_id)\n"
        "        )\n"
        "        return rows.view(torch.uint8) if self.is_fp8 else rows\n"
        "\n"
        "    def set_kv_rows(\n"
        "        self, layer_id: int, loc: torch.Tensor, k: torch.Tensor, v: torch.Tensor\n"
        "    ) -> None:\n"
        '        """Write ``[N, 256]`` K and V at their slots (quantized for an FP8 cache)."""\n'
        "        kv = torch.cat(\n"
        "            (\n"
        "                k.view(-1, SPARSE_MQA_HEAD_DIM),\n"
        "                v.view(-1, SPARSE_MQA_HEAD_DIM),\n"
        "            ),\n"
        "            dim=-1,\n"
        "        ).unsqueeze(1)\n"
        "        self.full_kv_pool.set_mla_kv_buffer(\n"
        "            None,\n"
        "            loc,\n"
        "            kv,\n"
        "            kv.new_empty((kv.shape[0], 1, 0)),\n"
        "            layer_id_override=self._transfer_full_attention_id(layer_id),\n"
        "        )\n"
        "\n"
        "    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:\n"
        '        """uint8 ``[slots / 64, 64 * 132]``: a row per 64-slot page."""\n'
        "        self._wait_for_layer(layer_id)\n"
        "        return self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]\n"
        "\n"
        "    def set_index_k_buffer(\n"
        "        self, layer_id: int, loc: torch.Tensor, index_k: torch.Tensor\n"
        "    ) -> None:\n"
        "        _store_fp8_index_k(\n"
        "            self.index_k_buffer_pool[self._transfer_full_attention_id(layer_id)],\n"
        "            loc,\n"
        "            index_k,\n"
        "        )\n"
        "\n"
        "    def get_kv_size_bytes(self):\n"
        "        return super().get_kv_size_bytes() + sum(\n"
        "            t.numel() * t.element_size() for t in self.index_k_buffer_pool\n"
        "        )\n"
        "\n"
        "\n"
        "def _store_fp8_index_k(\n"
        "    buffer: torch.Tensor, loc: torch.Tensor, index_k: torch.Tensor\n"
        ") -> None:\n"
        '    """Quantize [N, 128] keys to E4M3 with power-of-two scales and write them,\n'
        '    and their scales, at their slots of the paged FP8 layout."""\n'
        "    from sglang.kernels.ops.quantization.act_quant_triton import act_quant\n"
        "\n"
        "    if index_k.shape[0] == 0:\n"
        "        return\n"
        '    k_fp8, k_scale = act_quant(index_k.contiguous(), INDEX_HEAD_DIM, "ue8m0")\n'
        "    loc = loc.long()\n"
        "    page_base = (loc // INDEX_PAGE) * buffer.shape[1]\n"
        "    slot = loc % INDEX_PAGE\n"
        "    flat = buffer.view(-1)\n"
        "    values = torch.arange(INDEX_HEAD_DIM, device=loc.device)\n"
        "    flat[(page_base + slot * INDEX_HEAD_DIM).unsqueeze(1) + values] = k_fp8.view(\n"
        "        torch.uint8\n"
        "    )\n"
        "    scale_bytes = torch.arange(4, device=loc.device)\n"
        "    scale_base = page_base + INDEX_PAGE * INDEX_HEAD_DIM + slot * 4\n"
        "    flat[scale_base.unsqueeze(1) + scale_bytes] = k_scale.reshape(-1, 1).view(\n"
        "        torch.uint8\n"
        "    )\n"
    ),
    "sglang/srt/models/mistral_large_5.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Mistral 5 (NemoChonk): the Nemotron Shortcut text stack and MTP head with\n'
        "the Mistral-native Pixtral vision encoder, loaded from Mistral-native\n"
        "checkpoints (``consolidated-*.safetensors``).\n"
        "\n"
        "The checkpoint's names are mapped onto the Nemotron Shortcut module tree. Its\n"
        "GDP projections are head-major ([heads, householder, dim]) and are reordered\n"
        "into the fused ``in_proj`` / ``conv1d`` rows (householder slot major). MXFP8\n"
        "trunk modules arrive as BF16 weights with power-of-two block-32 scales and are\n"
        "quantized to E4M3 here.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import logging\n"
        "import os\n"
        "from array import array\n"
        "from collections.abc import Iterable\n"
        "from dataclasses import fields\n"
        "from typing import List, Optional\n"
        "\n"
        "import torch\n"
        "from torch import nn\n"
        "from transformers import PretrainedConfig\n"
        "\n"
        "from sglang.kernels.ops.gemm.mxfp8_gemv_triton import mxfp8_gemv, quantize_mxfp8_head\n"
        "from sglang.srt.configs.mistral_large_5 import (\n"
        "    TEXT_PREFIX,\n"
        "    map_block_tensor,\n"
        "    mistral_large_5_layer_index,\n"
        ")\n"
        "from sglang.srt.configs.nemotron_shortcut import gdp_key_dim, gdp_value_dim\n"
        "from sglang.srt.layers.dp_attention import is_dp_attention_enabled\n"
        "from sglang.srt.layers.layernorm import RMSNorm\n"
        "from sglang.srt.layers.logits_processor import LogitsProcessor\n"
        "from sglang.srt.layers.quantization import QuantizationConfig\n"
        "from sglang.srt.layers.quantization.fp8_utils import _b12x_or_cutlass_mxfp8_linear\n"
        "from sglang.srt.layers.utils.common import add_prefix\n"
        "from sglang.srt.layers.vocab_parallel_embedding import (\n"
        "    ParallelLMHead,\n"
        "    VocabParallelEmbedding,\n"
        ")\n"
        "from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens\n"
        "from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs\n"
        "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n"
        "from sglang.srt.model_loader.weight_utils import default_weight_loader\n"
        "from sglang.srt.models.nemotron_shortcut import (\n"
        "    NemotronShortcutModel,\n"
        "    _check_parallel_layout,\n"
        "    gdp_head_sharded_params,\n"
        "    load_nemotron_shortcut_weight,\n"
        "    nemotron_shortcut_expert_params_mapping,\n"
        "    warn_unloaded_params,\n"
        ")\n"
        "from sglang.srt.models.nemotron_shortcut_mtp import NemotronShortcutMTPLayer\n"
        "from sglang.srt.models.pixtral import (\n"
        "    PATCH_MERGE,\n"
        "    PatchMerger,\n"
        "    VisionEncoderArgs,\n"
        "    VisionLanguageAdapter,\n"
        "    VisionTransformer,\n"
        ")\n"
        "from sglang.srt.runtime_context import get_parallel, get_platform\n"
        "\n"
        "logger = logging.getLogger(__name__)\n"
        "\n"
        "_VISION_PREFIXES = (\n"
        '    "vision_encoder.",\n'
        '    "patch_merger.",\n'
        '    "pre_mm_projector_norm.",\n'
        '    "vision_language_adapter.",\n'
        ")\n"
        "_MTP_NAMES = {\n"
        '    "mtp_norm_e.weight": "mtp.enorm.weight",\n'
        '    "mtp_norm_h.weight": "mtp.hnorm.weight",\n'
        '    "mtp_linear.weight": "mtp.eh_proj.weight",\n'
        '    "mtp_norm.weight": "mtp.final_layernorm.weight",\n'
        "}\n"
        '_MTP_LAYER = "mtp_layers.0."\n'
        '_QSCALE = ".qscale_weight"\n'
        "# GDP mixer tensors the loader fuses: in_proj rows and conv1d channels.\n"
        '_GDP_IN_PROJ = ("wo_gate", "wv", "wk", "wq", "w_beta", "w_decay")\n'
        '_GDP_CONV = ("v_conv1d", "k_conv1d", "q_conv1d")\n'
        "_GDP_DIRECT = {\n"
        '    "decay.A_log": "A_log",\n'
        '    "decay.dt_bias": "dt_bias",\n'
        '    "o_norm.weight": "norm.weight",\n'
        '    "wo.weight": "out_proj.weight",\n'
        "}\n"
        "\n"
        "\n"
        "# ---------------------------------------------------------------------------\n"
        "# Weight conversion\n"
        "# ---------------------------------------------------------------------------\n"
        "\n"
        "\n"
        "def quantize_mxfp8(\n"
        "    weight: torch.Tensor, scale: torch.Tensor\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n"
        '    """A BF16 [out, in] weight and its FP32 power-of-two [out, in / 32] block\n'
        '    scales as an E4M3 weight and UE8M0 (uint8) scales."""\n'
        "    device = torch.cuda.current_device()\n"
        "    weight = weight.to(device)\n"
        "    scale = scale.to(device, torch.float32)\n"
        "    rows, blocks = scale.shape\n"
        "    scaled = weight.float().view(rows, blocks, -1) / scale.unsqueeze(-1)\n"
        "    finfo = torch.finfo(torch.float8_e4m3fn)\n"
        "    qweight = scaled.clamp(finfo.min, finfo.max).view_as(weight).to(torch.float8_e4m3fn)\n"
        "    exponents = ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)\n"
        "    return qweight, exponents\n"
        "\n"
        "\n"
        "def _householder_major(weight: torch.Tensor, heads: int, householder: int):\n"
        '    """[heads * householder * d, ...] -> [householder * heads * d, ...]."""\n'
        "    rest = weight.shape[1:]\n"
        "    return (\n"
        "        weight.reshape(heads, householder, -1, *rest)\n"
        "        .transpose(0, 1)\n"
        "        .reshape(weight.shape)\n"
        "    )\n"
        "\n"
        "\n"
        "def gdp_fused_weights(\n"
        "    parts: dict[str, torch.Tensor], config: PretrainedConfig\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:\n"
        '    """The full-size ``in_proj`` weight, rows [z, V_0..V_n-1, K_0..K_n-1, Q,\n'
        "    b_0..b_n-1, a], and ``conv1d`` weight, channels [V slots, K slots, Q], of\n"
        '    one GDP mixer from its Mistral tensors."""\n'
        "    heads, n = config.gdp_num_heads, config.gdp_num_householder\n"
        "    in_proj = torch.cat(\n"
        "        [\n"
        '            parts["wo_gate"],\n'
        '            _householder_major(parts["wv"], heads, n),\n'
        '            _householder_major(parts["wk"], heads, n),\n'
        '            parts["wq"],\n'
        '            _householder_major(parts["w_beta"], heads, n),\n'
        '            parts["w_decay"],\n'
        "        ]\n"
        "    )\n"
        "    conv = torch.cat(\n"
        "        [\n"
        '            _householder_major(parts["v_conv1d"], heads, n),\n'
        '            _householder_major(parts["k_conv1d"], heads, n),\n'
        '            parts["q_conv1d"],\n'
        "        ]\n"
        "    )\n"
        "    expected_conv = n * gdp_value_dim(config) + (n + 1) * gdp_key_dim(config)\n"
        "    assert conv.shape[0] == expected_conv, (conv.shape, expected_conv)\n"
        "    return in_proj, conv.unsqueeze(1)\n"
        "\n"
        "\n"
        "class MistralLarge5WeightMapper:\n"
        '    """Maps a stream of Mistral checkpoint tensors to (SGLang name, tensor):\n'
        "    MXFP8 weight/scale pairs are quantized once both have arrived, and a GDP\n"
        '    mixer\'s projections and convolutions are fused once all have arrived."""\n'
        "\n"
        "    def __init__(self, config: PretrainedConfig, quant_config, *, mtp: bool):\n"
        "        self.config = config\n"
        "        self.quant_config = quant_config\n"
        "        self.mtp = mtp\n"
        "        self.layer_index = mistral_large_5_layer_index(config)\n"
        "        self.pending_mxfp8: dict[str, dict[str, torch.Tensor]] = {}\n"
        "        self.pending_gdp: dict[int, dict[str, torch.Tensor]] = {}\n"
        "\n"
        "    def map(self, name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:\n"
        "        if name.endswith(_QSCALE):\n"
        "            module = name.removesuffix(_QSCALE)\n"
        '            mapped_module = self._map_name(module + ".weight")\n'
        "            if mapped_module is None or not self._is_mxfp8(mapped_module):\n"
        "                return []\n"
        '            return self._pair_mxfp8(module, "scale", tensor)\n'
        "        mapped = self._map_name(name)\n"
        "        if mapped is None:\n"
        "            return []\n"
        "        if isinstance(mapped, tuple):\n"
        "            layer_id, part = mapped\n"
        "            return self._gdp_part(layer_id, part, tensor)\n"
        '        if mapped.endswith(".weight") and self._is_mxfp8(mapped):\n'
        '            return self._pair_mxfp8(name.removesuffix(".weight"), "weight", tensor)\n'
        "        return [(mapped, tensor)]\n"
        "\n"
        "    def finish(self) -> None:\n"
        "        if self.pending_mxfp8 or self.pending_gdp:\n"
        "            raise ValueError(\n"
        '                "Mistral 5 checkpoint is missing tensors: MXFP8 "\n'
        '                f"{sorted(self.pending_mxfp8)[:4]}, GDP layers "\n'
        '                f"{sorted(self.pending_gdp)[:4]}"\n'
        "            )\n"
        "\n"
        "    def _is_mxfp8(self, sglang_weight: str) -> bool:\n"
        "        return self.quant_config is not None and self.quant_config.is_mxfp8_module(\n"
        '            sglang_weight.removesuffix(".weight")\n'
        "        )\n"
        "\n"
        "    def _map_name(self, name: str):\n"
        '        """SGLang name; (layer id, part) for a fused GDP tensor; None to skip."""\n'
        "        if self.mtp:\n"
        "            return self._map_mtp_name(name)\n"
        '        if name.startswith(("mtp_", "mtp_layers.")):\n'
        "            return None\n"
        '        if name == "tok_embeddings.weight":\n'
        '            return f"{TEXT_PREFIX}embed_tokens.weight"\n'
        '        if name == "norm.weight":\n'
        '            return f"{TEXT_PREFIX}norm.weight"\n'
        '        if name == "output.weight":\n'
        '            return "lm_head.weight"\n'
        '        if name == "wide_residual_readout.read_logit":\n'
        '            return f"{TEXT_PREFIX}residual_readout.logit"\n'
        '        layer, _, tail = name.removeprefix("layers.").partition(".")\n'
        "        layer_id = self.layer_index[int(layer)]\n"
        "        layer_type = self.config.layer_types[layer_id]\n"
        "        mapped = map_block_tensor(tail, layer_type)\n"
        "        if mapped is None:\n"
        '            return self._map_gdp(layer_id, tail.removeprefix("attention."))\n'
        '        return f"{TEXT_PREFIX}layers.{layer_id}.{mapped}"\n'
        "\n"
        "    def _map_mtp_name(self, name: str):\n"
        "        if name in _MTP_NAMES:\n"
        "            return _MTP_NAMES[name]\n"
        "        if not name.startswith(_MTP_LAYER):\n"
        "            return None\n"
        "        tail = name.removeprefix(_MTP_LAYER)\n"
        "        return f\"mtp.block.{map_block_tensor(tail, 'shortcut_moe_attn')}\"\n"
        "\n"
        "    def _map_gdp(self, layer_id: int, tail: str):\n"
        '        mixer = f"{TEXT_PREFIX}layers.{layer_id}.mixer."\n'
        "        if tail in _GDP_DIRECT:\n"
        "            return mixer + _GDP_DIRECT[tail]\n"
        '        part = tail.removesuffix(".weight")\n'
        "        if part in _GDP_IN_PROJ or part in _GDP_CONV:\n"
        "            return (layer_id, part)\n"
        '        raise KeyError(f"Unexpected Mistral 5 GDP tensor: {tail}")\n'
        "\n"
        "    def _gdp_part(self, layer_id: int, part: str, tensor: torch.Tensor):\n"
        "        parts = self.pending_gdp.setdefault(layer_id, {})\n"
        "        parts[part] = tensor\n"
        "        if len(parts) < len(_GDP_IN_PROJ) + len(_GDP_CONV):\n"
        "            return []\n"
        "        del self.pending_gdp[layer_id]\n"
        "        in_proj, conv = gdp_fused_weights(parts, self.config)\n"
        '        mixer = f"{TEXT_PREFIX}layers.{layer_id}.mixer."\n'
        '        return [(mixer + "in_proj.weight", in_proj), (mixer + "conv1d.weight", conv)]\n'
        "\n"
        "    def _pair_mxfp8(self, module: str, kind: str, tensor: torch.Tensor):\n"
        "        pair = self.pending_mxfp8.setdefault(module, {})\n"
        "        pair[kind] = tensor\n"
        "        if len(pair) < 2:\n"
        "            return []\n"
        "        del self.pending_mxfp8[module]\n"
        '        mapped = self._map_name(module + ".weight")\n'
        '        qweight, scale = quantize_mxfp8(pair["weight"], pair["scale"])\n'
        "        return [\n"
        "            (mapped, qweight),\n"
        '            (mapped.removesuffix("weight") + "weight_scale", scale),\n'
        "        ]\n"
        "\n"
        "\n"
        "# ---------------------------------------------------------------------------\n"
        "# Vision\n"
        "# ---------------------------------------------------------------------------\n"
        "\n"
        "\n"
        "def _vision_encoder_args(vision_config: PretrainedConfig) -> VisionEncoderArgs:\n"
        "    config = vision_config.to_dict()\n"
        '    if config.get("rope_parameters"):\n'
        '        config["rope_theta"] = config["rope_parameters"]["rope_theta"]\n'
        "    names = {field.name for field in fields(VisionEncoderArgs)}\n"
        "    return VisionEncoderArgs(**{k: v for k, v in config.items() if k in names})\n"
        "\n"
        "\n"
        "class MistralLarge5Vision(nn.Module):\n"
        '    """Pixtral encoder, pre-projector RMSNorm, 2x2 patch merger and the\n'
        '    two-layer GELU adapter, under the checkpoint\'s top-level names."""\n'
        "\n"
        "    def __init__(self, vision_config: PretrainedConfig, text_hidden: int):\n"
        "        super().__init__()\n"
        "        self.args = _vision_encoder_args(vision_config)\n"
        "        if (\n"
        "            self.args.mm_projector_id != PATCH_MERGE\n"
        "            or not self.args.add_pre_mm_projector_layer_norm\n"
        "        ):\n"
        "            raise NotImplementedError(\n"
        '                f"Unsupported Mistral 5 vision projector: {self.args}"\n'
        "            )\n"
        "        self.vision_encoder = VisionTransformer(self.args)\n"
        "        self.pre_mm_projector_norm = RMSNorm(self.args.hidden_size, eps=1e-5)\n"
        "        self.patch_merger = PatchMerger(\n"
        "            vision_encoder_dim=self.args.hidden_size,\n"
        "            spatial_merge_size=self.args.spatial_merge_size,\n"
        "            use_mlp_bias=False,\n"
        "        )\n"
        "        tanh = vision_config.projector_gelu_tanh_approximate\n"
        "        self.vision_language_adapter = VisionLanguageAdapter(\n"
        '            self.args, dim=text_hidden, gelu_approximate="tanh" if tanh else "none"\n'
        "        )\n"
        "\n"
        "    def forward(self, items: List[MultimodalDataItem]) -> torch.Tensor:\n"
        "        images = [item.feature for item in items]\n"
        "        features = self.vision_encoder(images)\n"
        "        features = self.pre_mm_projector_norm(features.view(-1, features.shape[-1]))\n"
        "        patch = self.args.patch_size\n"
        "        grids = [\n"
        "            (image.shape[-2] // patch, image.shape[-1] // patch)\n"
        "            for image in images\n"
        "            for _ in range(image.shape[0])\n"
        "        ]\n"
        "        features = self.patch_merger(features, image_sizes=grids)\n"
        "        return self.vision_language_adapter(features)\n"
        "\n"
        "\n"
        "# ---------------------------------------------------------------------------\n"
        "# LM head\n"
        "# ---------------------------------------------------------------------------\n"
        "\n"
        "\n"
        "class _Mxfp8HeadLogitsProcessor(LogitsProcessor):\n"
        '    """Logits from an MXFP8 copy of the LM head: up to TRITON_ROWS rows with BF16\n'
        '    activations (Triton), more rows on FlashInfer\'s b12x with MXFP8 activations."""\n'
        "\n"
        "    # More rows need more shared memory than SM121 has.\n"
        "    TRITON_ROWS = 64\n"
        "    mxfp8_head: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None\n"
        "\n"
        "    def set_mxfp8_head(self, lm_head: nn.Module):\n"
        '        """Target and draft share one quantized copy, cached on the head."""\n'
        '        if getattr(lm_head, "mxfp8_copy", None) is None:\n'
        "            from flashinfer import block_scale_interleave\n"
        "\n"
        "            weight, exponents = quantize_mxfp8_head(lm_head.weight.data)\n"
        "            swizzled = block_scale_interleave(exponents.contiguous()).contiguous()\n"
        "            lm_head.mxfp8_copy = (weight, exponents, swizzled)\n"
        "        self.mxfp8_head = lm_head.mxfp8_copy\n"
        "\n"
        "    def _compute_lm_head(self, hidden_states, lm_head, embedding_bias=None, *, out=None):\n"
        "        if (\n"
        "            self.mxfp8_head is None\n"
        "            or hidden_states.dtype != torch.bfloat16\n"
        "            or hidden_states.ndim != 2\n"
        "        ):\n"
        "            return super()._compute_lm_head(\n"
        "                hidden_states, lm_head, embedding_bias, out=out\n"
        "            )\n"
        "        weight, exponents, swizzled = self.mxfp8_head\n"
        "        if hidden_states.shape[0] <= self.TRITON_ROWS:\n"
        "            return mxfp8_gemv(hidden_states, weight, exponents)\n"
        "        return _b12x_or_cutlass_mxfp8_linear(\n"
        "            hidden_states, weight, swizzled, output_dtype=torch.bfloat16\n"
        "        ).float()\n"
        "\n"
        "\n"
        "# ---------------------------------------------------------------------------\n"
        "# Target model\n"
        "# ---------------------------------------------------------------------------\n"
        "\n"
        "\n"
        "class MistralLarge5ForConditionalGeneration(nn.Module):\n"
        '    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}\n'
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        *,\n"
        "        config: PretrainedConfig,\n"
        "        quant_config: Optional[QuantizationConfig] = None,\n"
        '        prefix: str = "",\n'
        "    ):\n"
        "        super().__init__()\n"
        "        text_config = config.get_text_config()\n"
        "        _check_parallel_layout()\n"
        "        self.config = config\n"
        "        self.text_config = text_config\n"
        "        self.quant_config = quant_config\n"
        "        self.model = NemotronShortcutModel(\n"
        '            text_config, quant_config, prefix=add_prefix("model", prefix)\n'
        "        )\n"
        "        self.has_vision = config.vision_config is not None\n"
        "        if self.has_vision:\n"
        "            # The vision tower runs unsharded, outside the quantized trunk.\n"
        "            self.vision = MistralLarge5Vision(\n"
        "                config.vision_config, text_config.hidden_size\n"
        "            )\n"
        "        self.lm_head = ParallelLMHead(\n"
        "            text_config.vocab_size,\n"
        "            text_config.hidden_size,\n"
        "            quant_config=quant_config,\n"
        "            use_attn_tp_group=get_parallel().enable_dp_lm_head,\n"
        '            prefix=add_prefix("lm_head", prefix),\n'
        "        )\n"
        "        self.logits_processor = _Mxfp8HeadLogitsProcessor(text_config)\n"
        "\n"
        "    def get_input_embeddings(self) -> nn.Embedding:\n"
        "        return self.model.language_model.embed_tokens\n"
        "\n"
        "    def get_embed_and_head(self):\n"
        "        return self.model.language_model.embed_tokens.weight, self.lm_head.weight\n"
        "\n"
        "    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:\n"
        "        return pad_mm_tokens(input_ids, mm_inputs)\n"
        "\n"
        "    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:\n"
        "        return self.vision(items)\n"
        "\n"
        "    @torch.no_grad()\n"
        "    def forward(\n"
        "        self,\n"
        "        input_ids: torch.Tensor,\n"
        "        positions: torch.Tensor,\n"
        "        forward_batch: ForwardBatch,\n"
        "        input_embeds: Optional[torch.Tensor] = None,\n"
        "        **kwargs,\n"
        "    ):\n"
        "        if self.has_vision and input_embeds is None:\n"
        "            hidden_states = general_mm_embed_routine(\n"
        "                input_ids=input_ids,\n"
        "                forward_batch=forward_batch,\n"
        "                language_model=self.model.language_model,\n"
        "                multimodal_model=self,\n"
        "            )\n"
        "        else:\n"
        "            hidden_states = self.model.language_model(\n"
        "                input_ids, forward_batch, input_embeds\n"
        "            )\n"
        "        return self.logits_processor(\n"
        "            input_ids, hidden_states, self.lm_head, forward_batch\n"
        "        )\n"
        "\n"
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:\n"
        "        params_dict = dict(self.named_parameters())\n"
        "        _load_mistral_large_5_weights(\n"
        "            self,\n"
        "            weights,\n"
        "            params_dict=params_dict,\n"
        "            mapper=MistralLarge5WeightMapper(\n"
        "                self.text_config, self.quant_config, mtp=False\n"
        "            ),\n"
        "            vision_params={\n"
        '                name.removeprefix("vision."): param\n'
        "                for name, param in params_dict.items()\n"
        '                if name.startswith("vision.")\n'
        "            },\n"
        "        )\n"
        "        if (\n"
        "            get_platform().is_sm120\n"
        '            and os.environ.get("SGLANG_MISTRAL5_FP8_HEAD", "1") != "0"\n'
        "        ):\n"
        "            self.logits_processor.set_mxfp8_head(self.lm_head)\n"
        "\n"
        "\n"
        "def _load_mistral_large_5_weights(\n"
        "    model: nn.Module,\n"
        "    weights: Iterable[tuple[str, torch.Tensor]],\n"
        "    *,\n"
        "    params_dict: dict[str, nn.Parameter],\n"
        "    mapper: MistralLarge5WeightMapper,\n"
        "    vision_params: dict[str, nn.Parameter],\n"
        ") -> None:\n"
        "    text_config = mapper.config\n"
        "    expert_params_mapping = nemotron_shortcut_expert_params_mapping(\n"
        "        text_config.n_routed_experts\n"
        "    )\n"
        "    head_sharded = gdp_head_sharded_params(model, text_config)\n"
        "    loaded: set[str] = set()\n"
        "    for name, tensor in weights:\n"
        "        if name.startswith(_VISION_PREFIXES):\n"
        '            if vision_params and "fake_quantizer" not in name:\n'
        "                default_weight_loader(vision_params[name], tensor)\n"
        '                loaded.add("vision." + name)\n'
        "            continue\n"
        "        for mapped, mapped_tensor in mapper.map(name, tensor):\n"
        "            load_nemotron_shortcut_weight(\n"
        "                params_dict,\n"
        "                mapped,\n"
        "                mapped_tensor,\n"
        "                loaded,\n"
        "                expert_params_mapping,\n"
        "                head_sharded=head_sharded,\n"
        "            )\n"
        "    mapper.finish()\n"
        "    warn_unloaded_params(params_dict, loaded)\n"
        "\n"
        "\n"
        "# ---------------------------------------------------------------------------\n"
        "# MTP draft\n"
        "# ---------------------------------------------------------------------------\n"
        "\n"
        "\n"
        "class MistralLarge5MTP(nn.Module):\n"
        '    """The checkpoint\'s one MTP layer, repeated for every draft step; its\n'
        '    attention is sparse MQA with the layer\'s own indexer, as the target\'s."""\n'
        "\n"
        '    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}\n'
        "\n"
        "    def __init__(\n"
        "        self,\n"
        "        *,\n"
        "        config: PretrainedConfig,\n"
        "        quant_config: Optional[QuantizationConfig] = None,\n"
        '        prefix: str = "",\n'
        "    ):\n"
        "        super().__init__()\n"
        "        text_config = config.get_text_config()\n"
        "        self.config = config\n"
        "        self.text_config = text_config\n"
        "        self.quant_config = quant_config\n"
        "        self.image_token_id = config.image_token_index\n"
        "        self.embed_tokens = VocabParallelEmbedding(\n"
        "            text_config.vocab_size,\n"
        "            text_config.hidden_size,\n"
        "            # Must match the target's layout: set_embed_and_head shares its weight.\n"
        "            use_attn_tp_group=is_dp_attention_enabled(),\n"
        '            prefix=add_prefix("embed_tokens", prefix),\n'
        "        )\n"
        "        self.mtp = NemotronShortcutMTPLayer(\n"
        "            text_config,\n"
        "            quant_config,\n"
        '            prefix=add_prefix("mtp", prefix),\n'
        "            shortcut=text_config.mtp_shortcut_moe,\n"
        "        )\n"
        "        # Adopted from the target in set_lm_head_from_target.\n"
        "        self.lm_head: Optional[nn.Module] = None\n"
        "        self.logits_processor = _Mxfp8HeadLogitsProcessor(text_config)\n"
        "\n"
        "    @torch.no_grad()\n"
        "    def forward(\n"
        "        self,\n"
        "        input_ids: torch.Tensor,\n"
        "        positions: torch.Tensor,\n"
        "        forward_batch: ForwardBatch,\n"
        "        input_embeds: Optional[torch.Tensor] = None,\n"
        "        **kwargs,\n"
        "    ):\n"
        "        if self.lm_head is None:\n"
        '            raise RuntimeError("Mistral 5 MTP needs the target\'s lm_head (EAGLE v2).")\n'
        "        if input_embeds is None:\n"
        "            # Image positions hold per-image pad ids past the vocabulary.\n"
        "            input_ids = torch.where(\n"
        "                input_ids >= self.text_config.vocab_size,\n"
        "                self.image_token_id,\n"
        "                input_ids,\n"
        "            )\n"
        "            input_embeds = self.embed_tokens(input_ids)\n"
        "        hidden_states = self.mtp(\n"
        "            input_embeds, forward_batch.spec_info.hidden_states, forward_batch\n"
        "        )\n"
        "        return self.logits_processor(\n"
        "            input_ids, hidden_states, self.lm_head, forward_batch\n"
        "        )\n"
        "\n"
        "    def get_embed_and_head(self):\n"
        "        return self.embed_tokens.weight, None\n"
        "\n"
        "    def set_embed_and_head(self, embed, head):\n"
        "        del self.embed_tokens.weight\n"
        "        self.embed_tokens.weight = embed\n"
        "        torch.cuda.empty_cache()\n"
        "\n"
        "    def set_lm_head_from_target(self, target_lm_head: nn.Module) -> None:\n"
        "        self.lm_head = target_lm_head\n"
        "        if get_platform().is_sm120:\n"
        "            self.logits_processor.set_mxfp8_head(target_lm_head)\n"
        "\n"
        "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:\n"
        "        params_dict = {\n"
        "            name: param\n"
        "            for name, param in self.named_parameters()\n"
        "            # Shared with the target in set_embed_and_head.\n"
        '            if not name.startswith("embed_tokens.")\n'
        "        }\n"
        "        _load_mistral_large_5_weights(\n"
        "            self,\n"
        "            weights,\n"
        "            params_dict=params_dict,\n"
        "            mapper=MistralLarge5WeightMapper(\n"
        "                self.text_config, self.quant_config, mtp=True\n"
        "            ),\n"
        "            vision_params={},\n"
        "        )\n"
        "\n"
        "\n"
        "EntryClass = [MistralLarge5ForConditionalGeneration, MistralLarge5MTP]\n"
    ),
    "sglang/srt/models/mistral_large_5_indexer.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Mistral 5 DSA lightning indexer (NoPE): multi-head FP8 index queries with\n'
        "per-token head weights against one FP8 index key per token.\n"
        "\n"
        "score(t, s) = sum_h w[t, h] * relu(q[t, h] . k[s]), with q and k quantized to\n"
        "E4M3 with power-of-two scales per 128 values; the query scale and\n"
        "(head_dim * n_heads)^-0.5 fold into w. The sparse MQA attention backend\n"
        "caches the keys and scores them with DeepGEMM's paged MQA logits.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "from typing import Optional\n"
        "\n"
        "import torch\n"
        "import torch.nn.functional as F\n"
        "from torch import nn\n"
        "from transformers import PretrainedConfig\n"
        "\n"
        "from sglang.srt.layers.linear import ReplicatedLinear\n"
        "from sglang.srt.layers.quantization import QuantizationConfig\n"
        "from sglang.srt.layers.utils.common import add_prefix\n"
        "\n"
        "# DeepGEMM's MQA-logits kernels take 32 or 64 query heads.\n"
        "_DEEP_GEMM_HEADS = (32, 64)\n"
        "_QUANT_BLOCK = 128\n"
        "\n"
        "\n"
        "class MistralLarge5Indexer(nn.Module):\n"
        "    def __init__(\n"
        "        self,\n"
        "        config: PretrainedConfig,\n"
        "        quant_config: Optional[QuantizationConfig],\n"
        "        prefix: str,\n"
        "    ):\n"
        "        super().__init__()\n"
        "        hidden = config.hidden_size\n"
        "        self.n_heads = config.index_n_heads\n"
        "        self.head_dim = config.index_head_dim\n"
        "        if self.head_dim != _QUANT_BLOCK:\n"
        "            raise ValueError(\n"
        '                f"Mistral 5 index head_dim must be {_QUANT_BLOCK}, got {self.head_dim}"\n'
        "            )\n"
        "        self.padded_heads = next(h for h in _DEEP_GEMM_HEADS if h >= self.n_heads)\n"
        "        self.weights_scale = self.head_dim**-0.5 * self.n_heads**-0.5\n"
        "        eps = config.index_norm_eps\n"
        "        self.q_input_norm = nn.LayerNorm(hidden, eps=eps)\n"
        "        self.wq_b = ReplicatedLinear(\n"
        "            hidden,\n"
        "            self.n_heads * self.head_dim,\n"
        "            bias=False,\n"
        "            quant_config=quant_config,\n"
        '            prefix=add_prefix("wq_b", prefix),\n'
        "        )\n"
        "        self.wk = ReplicatedLinear(\n"
        "            hidden,\n"
        "            self.head_dim,\n"
        "            bias=False,\n"
        "            quant_config=quant_config,\n"
        '            prefix=add_prefix("wk", prefix),\n'
        "        )\n"
        "        self.weights_proj = ReplicatedLinear(\n"
        "            hidden,\n"
        "            self.n_heads,\n"
        "            bias=False,\n"
        "            quant_config=quant_config,\n"
        '            prefix=add_prefix("weights_proj", prefix),\n'
        "        )\n"
        "        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)\n"
        "\n"
        "    def forward(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:\n"
        '        """The sparse MQA backend\'s index inputs: E4M3 queries [T, padded_heads, 128],\n'
        '        FP32 head weights [T, padded_heads] and BF16 keys [T, 128]."""\n'
        "        from sglang.kernels.ops.quantization.act_quant_triton import act_quant\n"
        "\n"
        "        num_tokens = hidden_states.shape[0]\n"
        "        q, _ = self.wq_b(self.q_input_norm(hidden_states))\n"
        "        k, _ = self.wk(hidden_states)\n"
        "        k = self.k_norm(k)\n"
        "        weights, _ = self.weights_proj(hidden_states)\n"
        "        q = q.view(num_tokens, self.n_heads, self.head_dim)\n"
        "        if num_tokens == 0:\n"
        "            q_fp8 = q.to(torch.float8_e4m3fn)\n"
        "            q_scale = q.new_empty(num_tokens, self.n_heads, dtype=torch.float32)\n"
        "        else:\n"
        '            q_fp8, q_scale = act_quant(q.contiguous(), _QUANT_BLOCK, "ue8m0")\n'
        "            q_scale = q_scale.view(num_tokens, self.n_heads)\n"
        "        weights = weights.float() * q_scale * self.weights_scale\n"
        "        pad = self.padded_heads - self.n_heads\n"
        "        if pad:\n"
        "            q_fp8 = F.pad(q_fp8.view(torch.uint8), (0, 0, 0, pad)).view(\n"
        "                torch.float8_e4m3fn\n"
        "            )\n"
        "            weights = F.pad(weights, (0, pad))\n"
        "        return {\n"
        '            "mqa_index_q": q_fp8,\n'
        '            "mqa_index_k": k,\n'
        '            "mqa_index_weights": weights,\n'
        "        }\n"
    ),
    "sglang/kernels/ops/mamba/gdp_step_triton.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Token-wise Gated DeltaProduct steps without host syncs, so decode and target\n'
        "verify can be captured in a CUDA graph on GPUs FlashInfer has no GDP kernel for.\n"
        "\n"
        "Per row and head, for each token: S = alpha * S, then for every Householder\n"
        "update S += beta * (v - S k) k^T, then o = S q * D^-0.5, q and k L2-normalized.\n"
        '"""\n'
        "\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _l2norm(x):\n"
        "    return x / tl.sqrt(tl.sum(x * x, axis=0) + 1e-6)\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _gdp_step_kernel(\n"
        "    q_ptr,\n"
        "    k_ptr,\n"
        "    v_ptr,\n"
        "    a_ptr,\n"
        "    b_ptr,\n"
        "    a_log_ptr,\n"
        "    dt_bias_ptr,\n"
        "    state_ptr,\n"
        "    src_ptr,\n"
        "    scratch_ptr,\n"
        "    dst_ptr,\n"
        "    out_ptr,\n"
        "    q_sb,\n"
        "    q_st,\n"
        "    q_sh,\n"
        "    k_sb,\n"
        "    k_st,\n"
        "    k_sn,\n"
        "    k_sh,\n"
        "    v_sb,\n"
        "    v_st,\n"
        "    v_sn,\n"
        "    v_sh,\n"
        "    a_sb,\n"
        "    a_st,\n"
        "    b_sb,\n"
        "    b_st,\n"
        "    b_sn,\n"
        "    T: tl.constexpr,\n"
        "    N: tl.constexpr,\n"
        "    H: tl.constexpr,\n"
        "    V: tl.constexpr,\n"
        "    D: tl.constexpr,\n"
        "    BV: tl.constexpr,\n"
        "    BD: tl.constexpr,\n"
        "):\n"
        "    row = tl.program_id(0)\n"
        "    head = tl.program_id(1)\n"
        "    slot = tl.load(src_ptr + row)\n"
        "    if slot < 0:\n"
        "        return\n"
        "\n"
        "    ov = tl.arange(0, BV)\n"
        "    od = tl.arange(0, BD)\n"
        "    at = ov[:, None] * D + od[None, :]\n"
        "    state = tl.load(state_ptr + slot.to(tl.int64) * (H * V * D) + head * (V * D) + at)\n"
        "    decay = tl.exp(tl.load(a_log_ptr + head))\n"
        "    bias = tl.load(dt_bias_ptr + head)\n"
        "\n"
        "    for t in range(T):\n"
        "        x = tl.load(a_ptr + row * a_sb + t * a_st + head).to(tl.float32) + bias\n"
        "        softplus = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))\n"
        "        state *= tl.exp(-decay * softplus)\n"
        "        for n in range(N):\n"
        "            k = _l2norm(tl.load(k_ptr + row * k_sb + t * k_st + n * k_sn + head * k_sh + od).to(tl.float32))\n"
        "            v = tl.load(v_ptr + row * v_sb + t * v_st + n * v_sn + head * v_sh + ov).to(tl.float32)\n"
        "            beta = tl.sigmoid(tl.load(b_ptr + row * b_sb + t * b_st + n * b_sn + head).to(tl.float32))\n"
        "            err = beta * (v - tl.sum(state * k[None, :], axis=1))\n"
        "            state += err[:, None] * k[None, :]\n"
        "        q = _l2norm(tl.load(q_ptr + row * q_sb + t * q_st + head * q_sh + od).to(tl.float32))\n"
        "        out = tl.sum(state * q[None, :], axis=1) * (D**-0.5)\n"
        "        tl.store(out_ptr + ((row * T + t) * H + head) * V + ov, out.to(out_ptr.dtype.element_ty))\n"
        "        dst = tl.load(dst_ptr + row * T + t)\n"
        "        if dst >= 0:\n"
        "            tl.store(scratch_ptr + dst.to(tl.int64) * (H * V * D) + head * (V * D) + at, state)\n"
        "\n"
        "\n"
        "def gdp_step(\n"
        "    *,\n"
        "    q: torch.Tensor,\n"
        "    k: torch.Tensor,\n"
        "    v: torch.Tensor,\n"
        "    a: torch.Tensor,\n"
        "    b: torch.Tensor,\n"
        "    A_log: torch.Tensor,\n"
        "    dt_bias: torch.Tensor,\n"
        "    state: torch.Tensor,\n"
        "    read_slots: torch.Tensor,\n"
        "    write_state: torch.Tensor,\n"
        "    write_slots: torch.Tensor,\n"
        ") -> torch.Tensor:\n"
        '    """q [B, T, H, D], k [B, T, N, H, D], v [B, T, N, H, V], a [B, T, H],\n'
        "    b [B, T, N, H]; state pools [slots, H, V, D] FP32; read_slots [B] and\n"
        '    write_slots [B, T] int32, negative entries skip. Returns [B, T, H, V]."""\n'
        "    batch, num_tokens, num_updates, num_heads, dim = k.shape\n"
        "    value_dim = v.shape[-1]\n"
        "    assert state.dtype == write_state.dtype == torch.float32\n"
        "    assert state.is_contiguous() and write_state.is_contiguous()\n"
        "    assert state.shape[1:] == write_state.shape[1:] == (num_heads, value_dim, dim)\n"
        "    out = v.new_zeros((batch, num_tokens, num_heads, value_dim))\n"
        "    if batch == 0:\n"
        "        return out\n"
        "    read_slots = read_slots.to(torch.int32).contiguous()\n"
        "    write_slots = write_slots.to(torch.int32).contiguous()\n"
        "    _gdp_step_kernel[(batch, num_heads)](\n"
        "        q,\n"
        "        k,\n"
        "        v,\n"
        "        a,\n"
        "        b,\n"
        "        A_log,\n"
        "        dt_bias,\n"
        "        state,\n"
        "        read_slots,\n"
        "        write_state,\n"
        "        write_slots,\n"
        "        out,\n"
        "        q.stride(0),\n"
        "        q.stride(1),\n"
        "        q.stride(2),\n"
        "        k.stride(0),\n"
        "        k.stride(1),\n"
        "        k.stride(2),\n"
        "        k.stride(3),\n"
        "        v.stride(0),\n"
        "        v.stride(1),\n"
        "        v.stride(2),\n"
        "        v.stride(3),\n"
        "        a.stride(0),\n"
        "        a.stride(1),\n"
        "        b.stride(0),\n"
        "        b.stride(1),\n"
        "        b.stride(2),\n"
        "        T=num_tokens,\n"
        "        N=num_updates,\n"
        "        H=num_heads,\n"
        "        V=value_dim,\n"
        "        D=dim,\n"
        "        BV=triton.next_power_of_2(value_dim),\n"
        "        BD=triton.next_power_of_2(dim),\n"
        "        num_warps=8,\n"
        "    )\n"
        "    return out\n"
    ),
    "sglang/kernels/ops/gemm/mxfp8_gemv_triton.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""Low-M GEMV over MXFP8 weights (E4M3 with one UE8M0 scale per 32 columns) and\n'
        "BF16 activations, FP32 accumulation. Half the weight bytes of a BF16 head, and\n"
        'decode on GB10 is bound by those bytes."""\n'
        "\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n"
        "\n"
        "_BLOCK = 32\n"
        "_BN, _BK = 32, 256\n"
        "_CHUNK_ROWS = 8192\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _mxfp8_gemv_kernel(X, W, S, Y, M, N, K, SX, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):\n"
        "    pid = tl.program_id(0).to(tl.int64)\n"
        "    cols = pid * BN + tl.arange(0, BN)\n"
        "    rows = tl.arange(0, MP)\n"
        "    acc = tl.zeros((MP, BN), tl.float32)\n"
        "    for k0 in range(0, K, BK):\n"
        "        ks = k0 + tl.arange(0, BK)\n"
        "        w = tl.load(W + cols[None, :] * K + ks[:, None], cols[None, :] < N, other=0.0).to(tl.float32)\n"
        "        e = tl.load(S + cols[None, :] * (K // 32) + ks[:, None] // 32, cols[None, :] < N, other=127)\n"
        "        scale = (e.to(tl.int32) << 23).to(tl.float32, bitcast=True)\n"
        "        x = tl.load(X + rows[:, None] * SX + ks[None, :], rows[:, None] < M, other=0.0)\n"
        "        acc += tl.dot(x, (w * scale).to(tl.bfloat16))\n"
        "    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))\n"
        "\n"
        "\n"
        "def quantize_mxfp8_head(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:\n"
        '    """BF16 [N, K] as E4M3 [N, K] and uint8 UE8M0 exponents [N, K / 32]."""\n'
        "    n, k = weight.shape\n"
        "    assert k % _BK == 0, k\n"
        "    qweight = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)\n"
        "    exponents = torch.empty((n, k // _BLOCK), dtype=torch.uint8, device=weight.device)\n"
        "    limit = torch.finfo(torch.float8_e4m3fn).max\n"
        "    for start in range(0, n, _CHUNK_ROWS):\n"
        "        block = weight[start : start + _CHUNK_ROWS].float().view(-1, k // _BLOCK, _BLOCK)\n"
        "        amax = block.abs().amax(dim=-1).clamp_min(2.0**-100)\n"
        "        exponent = torch.log2(amax / limit).ceil().clamp(-126, 127)\n"
        "        qweight[start : start + _CHUNK_ROWS] = (\n"
        "            (block / torch.exp2(exponent).unsqueeze(-1)).clamp(-limit, limit).reshape(-1, k)\n"
        "        ).to(torch.float8_e4m3fn)\n"
        "        exponents[start : start + _CHUNK_ROWS] = (exponent + 127).to(torch.uint8)\n"
        "    return qweight, exponents\n"
        "\n"
        "\n"
        "def mxfp8_gemv(x: torch.Tensor, qweight: torch.Tensor, exponents: torch.Tensor) -> torch.Tensor:\n"
        '    """x [M, K] BF16 @ weight [N, K]^T, FP32 [M, N]."""\n'
        "    x = x.contiguous()\n"
        "    m, k = x.shape\n"
        "    n = qweight.shape[0]\n"
        "    out = torch.empty((m, n), device=x.device, dtype=torch.float32)\n"
        "    if m:\n"
        "        _mxfp8_gemv_kernel[(triton.cdiv(n, _BN),)](\n"
        "            x,\n"
        "            qweight,\n"
        "            exponents,\n"
        "            out,\n"
        "            m,\n"
        "            n,\n"
        "            k,\n"
        "            x.stride(0),\n"
        "            BN=_BN,\n"
        "            BK=_BK,\n"
        "            MP=max(16, triton.next_power_of_2(m)),\n"
        "            num_warps=4,\n"
        "        )\n"
        "    return out\n"
    ),
    "sglang/kernels/ops/moe/clamped_relu2_triton.py": (
        "# Copyright 2026 SGLang Team\n"
        '# Licensed under the Apache License, Version 2.0 (the "License");\n'
        "# you may not use this file except in compliance with the License.\n"
        "# You may obtain a copy of the License at\n"
        "#\n"
        "#     http://www.apache.org/licenses/LICENSE-2.0\n"
        "#\n"
        "# Unless required by applicable law or agreed to in writing, software\n"
        '# distributed under the License is distributed on an "AS IS" BASIS,\n'
        "# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.\n"
        "# See the License for the specific language governing permissions and\n"
        "# limitations under the License.\n"
        '"""relu(c * tanh(x / c))^2 of BF16 values in one pass, the soft clamp rounded to\n'
        'BF16 before the square as in the eager ops it replaces."""\n'
        "\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n"
        "from triton.language.extra import libdevice\n"
        "\n"
        "_BLOCK = 2048\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _clamped_relu2_kernel(x_ptr, out_ptr, n, limit, BLOCK: tl.constexpr):\n"
        "    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)\n"
        "    x = tl.load(x_ptr + at, at < n, other=0.0).to(tl.float32)\n"
        "    y = (limit * libdevice.tanh(x / limit)).to(tl.bfloat16).to(tl.float32)\n"
        "    y = tl.maximum(y, 0.0)\n"
        "    tl.store(out_ptr + at, (y * y).to(tl.bfloat16), at < n)\n"
        "\n"
        "\n"
        "def clamped_relu2(x: torch.Tensor, limit: float) -> torch.Tensor:\n"
        "    assert x.is_contiguous() and x.dtype == torch.bfloat16, (x.shape, x.dtype)\n"
        "    out = torch.empty_like(x)\n"
        "    n = x.numel()\n"
        "    if n:\n"
        "        _clamped_relu2_kernel[(triton.cdiv(n, _BLOCK),)](\n"
        "            x, out, n, float(limit), BLOCK=_BLOCK\n"
        "        )\n"
        "    return out\n"
    ),
}
