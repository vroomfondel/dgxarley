"""[dgxarley] Data for p71_qwen4_day0_pr55182.py: (old, new) edits per file and the files PR #55182 adds.

Generated from the diff "SGLang v1.0.0 vs v1.0.0 + #55182 (head 87c7111d)", see the p71 docstring. The
leading underscore keeps the runner glob `p[0-9][0-9]_*.py` from executing this module; it is imported by
p71 only. Each `old` occurs exactly once in the pristine v1.0.0 file, each `new` does not occur in it.
"""

EDITS: dict[str, list[tuple[str, str]]] = {
    "sglang/kernels/ops/attention/dsv4/fp4_rope_fake_quant.py": [
        (
            (
                "import torch\n"
                "import triton\n"
                "import triton.language as tl\n"
                "from triton.language.extra import libdevice\n"
                "\n"
                "from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_AMAX_FLOOR\n"
                "\n"
                "\n"
            ),
            (
                "import torch\n"
                "import triton\n"
                "import triton.language as tl\n"
                "\n"
                "from sglang.kernels.ops.quantization.fp4_compressed_kv import fp4_quant_blocks\n"
                "from sglang.kernels.ops.quantization.fp4_fake_quant import FP4_AMAX_FLOOR\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "    v = tl.where(in_tail, rot, v)\n"
                "\n"
                "    # ---- FP4 round-trip, with a separate scale format for compressed KV.\n"
                "    vb = tl.reshape(v, (D // BLK, BLK))\n"
                "    amax = tl.max(tl.abs(vb), axis=1)\n"
                "    if COMPRESSED_KV:\n"
                "        scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)\n"
                "        scale = scale.to(tl.float8e4nv).to(tl.float32)\n"
                "        s = tl.div_rn(vb, scale[:, None])\n"
                "    else:\n"
                "        amax = tl.maximum(amax, AMAX_FLOOR) * (1.0 / 6.0)\n"
                "        # ceil_pow2 on the IEEE bits, exact at powers of two\n"
                "        bits = amax.to(tl.int32, bitcast=True)\n"
                "        expo = ((bits >> 23) & 0xFF) - 127\n"
                "        expo = expo + ((bits & 0x7FFFFF) != 0).to(tl.int32)\n"
                "        scale = ((expo + 127) << 23).to(tl.float32, bitcast=True)\n"
                "        s = vb / scale[:, None]\n"
                "    s = tl.minimum(tl.maximum(s, -6.0), 6.0)\n"
                "    mag = tl.abs(s)\n"
                "    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))\n"
                "    # torch.round is round-half-to-even; torch.sign(0) is 0\n"
                "    sgn = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))\n"
                "    q = libdevice.rint(mag / step) * step * sgn\n"
                "    return tl.reshape(q * scale[:, None], (D,))\n"
                "\n"
                "\n"
            ),
            (
                "    v = tl.where(in_tail, rot, v)\n"
                "\n"
                "    # ---- FP4 round-trip, with a separate scale format for compressed KV.\n"
                "    q, scale = fp4_quant_blocks(v, D, BLK, AMAX_FLOOR, COMPRESSED_KV)\n"
                "    return tl.reshape(q * scale[:, None], (D,))\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "\n"
                "def rope_tail_fake_quant_fp4(\n"
                "    x: torch.Tensor,\n"
                "    freqs: torch.Tensor,\n"
                "    rope_dim: int,\n"
                "    inverse: bool = False,\n"
                "    block_size: int = 32,\n"
            ),
            (
                "\n"
                "def rope_tail_fake_quant_fp4(\n"
                "    x: torch.Tensor,\n"
                "    freqs: Optional[torch.Tensor],\n"
                "    rope_dim: int,\n"
                "    inverse: bool = False,\n"
                "    block_size: int = 32,\n"
            ),
        ),
        (
            (
                '    """RoPE and FP4 round-trip: per-16 E4M3 for compressed KV, per-32 UE8M0 otherwise.\n'
                "\n"
                "    x: [T, ..., D] contiguous in the last dim; freqs: complex [T, rope_dim // 2], or with\n"
                "    positions ([T] int) the whole table that row t reads at positions[t].\n"
                '    """\n'
                "    x = x.contiguous()\n"
                "    if compressed_kv:\n"
            ),
            (
                '    """RoPE and FP4 round-trip: per-16 E4M3 for compressed KV, per-32 UE8M0 otherwise.\n'
                "\n"
                "    x: [T, ..., D] contiguous in the last dim; freqs: complex [T, rope_dim // 2], or with\n"
                "    positions ([T] int) the whole table that row t reads at positions[t]; None with\n"
                "    rope_dim 0 for the round-trip alone.\n"
                '    """\n'
                "    x = x.contiguous()\n"
                "    if compressed_kv:\n"
            ),
        ),
        (
            (
                "    if rows == 0:\n"
                "        return out\n"
                "    rows_per_token = rows // x.shape[0]\n"
                "    f_real = torch.view_as_real(freqs.contiguous()).contiguous()\n"
                "    if positions is not None:\n"
                "        assert positions.dim() == 1 and positions.shape[0] == x.shape[0], (\n"
                "            positions.shape,\n"
            ),
            (
                "    if rows == 0:\n"
                "        return out\n"
                "    rows_per_token = rows // x.shape[0]\n"
                "    if freqs is None:\n"
                "        assert rope_dim == 0 and positions is None\n"
                "        f_real = x2\n"
                "    else:\n"
                "        f_real = torch.view_as_real(freqs.contiguous()).contiguous()\n"
                "    if positions is not None:\n"
                "        assert positions.dim() == 1 and positions.shape[0] == x.shape[0], (\n"
                "            positions.shape,\n"
            ),
        ),
    ],
    "sglang/kernels/ops/attention/linear/fused_sigmoid_gating_recurrent.py": [
        (
            (
                "_is_sm90 = is_sm90_supported()\n"
                "_is_sm103 = is_cuda() and get_device_sm() == 103\n"
                "_is_sm107 = is_cuda() and get_device_sm() == 107\n"
                "\n"
                "\n"
                "def _select_recurrent_launch_config(\n"
            ),
            (
                "_is_sm90 = is_sm90_supported()\n"
                "_is_sm103 = is_cuda() and get_device_sm() == 103\n"
                "_is_sm107 = is_cuda() and get_device_sm() == 107\n"
                "_is_sm120 = is_cuda() and get_device_sm() == 120\n"
                "\n"
                "\n"
                "def _select_recurrent_launch_config(\n"
            ),
        ),
        (
            (
                "        # with narrow tiles but not bit-identical to BV=32. Only the dense\n"
                "        # intermediate-state verify sets target_verify; cache_ring keeps BV=32.\n"
                "        return 4, 1\n"
                "    if (\n"
                "        _is_sm103\n"
                "        and is_kda\n"
            ),
            (
                "        # with narrow tiles but not bit-identical to BV=32. Only the dense\n"
                "        # intermediate-state verify sets target_verify; cache_ring keeps BV=32.\n"
                "        return 4, 1\n"
                "    if _is_sm120 and target_verify and not is_kda and n == 1 and k == 128 and v == 128:\n"
                "        # RTX PRO 6000, one request, 32 value heads, 4..8-token verify: BV=8 is 24%\n"
                "        # faster than BV=32 and bit-identical; larger batches are unmeasured.\n"
                "        return 8, 1\n"
                "    if (\n"
                "        _is_sm103\n"
                "        and is_kda\n"
            ),
        ),
        (
            (
                "    USE_GDC: tl.constexpr = False,\n"
                "    MATCH_CUTEDSL_DECODE: tl.constexpr = False,\n"
                "    ROUND_STATE_TO_BF16: tl.constexpr = False,\n"
                "):\n"
                '    """\n'
                "    Fused kernel that combines sigmoid gating computation with recurrent delta rule update.\n"
            ),
            (
                "    USE_GDC: tl.constexpr = False,\n"
                "    MATCH_CUTEDSL_DECODE: tl.constexpr = False,\n"
                "    ROUND_STATE_TO_BF16: tl.constexpr = False,\n"
                "    ROUND_BETA_TO_INPUT_DTYPE: tl.constexpr = False,\n"
                "):\n"
                '    """\n'
                "    Fused kernel that combines sigmoid gating computation with recurrent delta rule update.\n"
            ),
        ),
        (
            (
                "            b_beta = b_b\n"
                "        else:\n"
                "            b_beta = 1.0 / (1.0 + tl.exp(-b_b))\n"
                "\n"
                "        # fused ring-write: stash this step's raw inputs + in-kernel gate/beta\n"
                "        # into the per-slot ring for the commit fold to replay. Must sit here --\n"
            ),
            (
                "            b_beta = b_b\n"
                "        else:\n"
                "            b_beta = 1.0 / (1.0 + tl.exp(-b_b))\n"
                "            if ROUND_BETA_TO_INPUT_DTYPE:\n"
                "                b_beta = b_beta.to(p_b.dtype.element_ty).to(tl.float32)\n"
                "\n"
                "        # fused ring-write: stash this step's raw inputs + in-kernel gate/beta\n"
                "        # into the per-slot ring for the commit fold to replay. Must sit here --\n"
            ),
        ),
        (
            (
                "    # decays and updates through FMA, and a BF16 state pool is rounded after\n"
                "    # every token.\n"
                "    match_cutedsl_decode: bool = False,\n"
                "):\n"
                '    """\n'
                "    Fused triton implementation of sigmoid gating delta rule update.\n"
            ),
            (
                "    # decays and updates through FMA, and a BF16 state pool is rounded after\n"
                "    # every token.\n"
                "    match_cutedsl_decode: bool = False,\n"
                "    round_state_to_bf16: bool = False,\n"
                "    round_beta_to_input_dtype: bool = False,\n"
                "):\n"
                '    """\n'
                "    Fused triton implementation of sigmoid gating delta rule update.\n"
            ),
        ),
        (
            (
                "    # writes BF16 after every token and reloads FP32 for the next recurrence;\n"
                "    # its FP32 path has no such rounding boundary. Keep CuTe math parity and\n"
                "    # state-persistence precision as separate compile-time choices.\n"
                "    round_state_to_bf16 = match_cutedsl_decode and (\n"
                "        initial_state_source is None or initial_state_source.dtype == torch.bfloat16\n"
                "    )\n"
                "\n"
                "    fused_sigmoid_gating_delta_rule_update_kernel[grid](\n"
                "        A_log=A_log,\n"
            ),
            (
                "    # writes BF16 after every token and reloads FP32 for the next recurrence;\n"
                "    # its FP32 path has no such rounding boundary. Keep CuTe math parity and\n"
                "    # state-persistence precision as separate compile-time choices.\n"
                "    if match_cutedsl_decode:\n"
                "        round_state_to_bf16 = (\n"
                "            initial_state_source is None or initial_state_source.dtype == torch.bfloat16\n"
                "        )\n"
                "\n"
                "    fused_sigmoid_gating_delta_rule_update_kernel[grid](\n"
                "        A_log=A_log,\n"
            ),
        ),
        (
            (
                "        SPLIT_N_HV_GRID=split_n_hv_grid,\n"
                "        MATCH_CUTEDSL_DECODE=match_cutedsl_decode,\n"
                "        ROUND_STATE_TO_BF16=round_state_to_bf16,\n"
                "        num_warps=num_warps,\n"
                "        num_stages=num_stages,\n"
                "        **pdl_kwargs,\n"
            ),
            (
                "        SPLIT_N_HV_GRID=split_n_hv_grid,\n"
                "        MATCH_CUTEDSL_DECODE=match_cutedsl_decode,\n"
                "        ROUND_STATE_TO_BF16=round_state_to_bf16,\n"
                "        ROUND_BETA_TO_INPUT_DTYPE=round_beta_to_input_dtype,\n"
                "        num_warps=num_warps,\n"
                "        num_stages=num_stages,\n"
                "        **pdl_kwargs,\n"
            ),
        ),
    ],
    "sglang/kernels/ops/elementwise/elementwise.py": [
        (
            (
                "            gate_stride_row = hidden_dim\n"
                "        gate_stride_head = hidden_dim\n"
                "\n"
                "    out = attn_output if inplace else torch.empty_like(attn_output)\n"
                "    block_h = 1024 if guard_or_true(num_tokens < 1024) else 2048\n"
                "    kwargs = {}\n"
                "    if quant:  # one block per row; returns per-token FP8 (q, scale [T, 1])\n"
            ),
            (
                "            gate_stride_row = hidden_dim\n"
                "        gate_stride_head = hidden_dim\n"
                "\n"
                "    if attn_output.dtype == torch.float8_e4m3fn:\n"
                "        assert not quant\n"
                "        out = torch.empty_like(attn_output, dtype=gate.dtype)\n"
                "    else:\n"
                "        out = attn_output if inplace else torch.empty_like(attn_output)\n"
                "    block_h = 1024 if guard_or_true(num_tokens < 1024) else 2048\n"
                "    kwargs = {}\n"
                "    if quant:  # one block per row; returns per-token FP8 (q, scale [T, 1])\n"
            ),
        ),
    ],
    "sglang/srt/arg_groups/choices.py": [
        (
            (
                '    "bfloat16",\n'
                '    "nvfp4",\n'
                '    "fp4_mx_block16",\n'
                ")\n"
                "KV_CACHE_DTYPE_CHOICES = list(BUILT_IN_KV_CACHE_DTYPES)\n"
                "\n"
            ),
            (
                '    "bfloat16",\n'
                '    "nvfp4",\n'
                '    "fp4_mx_block16",\n'
                '    "fp4_e4m3_block16",\n'
                ")\n"
                "KV_CACHE_DTYPE_CHOICES = list(BUILT_IN_KV_CACHE_DTYPES)\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/arg_groups/fields/model.py": [
        (
            (
                "                'by the FA4 backend. \"nvfp4\" selects '\n"
                "                'the NVFP4 FP4 E2M1 KV cache recipe; \"fp4_mx_block16\" '\n"
                '                "selects the MX-style block-size-16 FP4 E2M1 KV cache "\n'
                '                "recipe. Both require CUDA 12.8+ and PyTorch 2.8.0+. Out-of-tree "\n'
                '                "platform plugins can register further values for KV cache formats "\n'
                '                "that only their KV pool implements; in-tree platforms reject them."\n'
                "            ),\n"
            ),
            (
                "                'by the FA4 backend. \"nvfp4\" selects '\n"
                "                'the NVFP4 FP4 E2M1 KV cache recipe; \"fp4_mx_block16\" '\n"
                '                "selects the MX-style block-size-16 FP4 E2M1 KV cache "\n'
                "                'recipe; \"fp4_e4m3_block16\" selects the DeepSeek-V4.1 block-size-16 '\n"
                '                "FP4 E2M1 recipe with E4M3 scales and no global scale (Qwen4-Exp QSA "\n'
                "                'on Blackwell only; \"auto\" selects it for Qwen4 checkpoints there). '\n"
                '                "All require CUDA 12.8+ and PyTorch 2.8.0+. Out-of-tree "\n'
                '                "platform plugins can register further values for KV cache formats "\n'
                '                "that only their KV pool implements; in-tree platforms reject them."\n'
                "            ),\n"
            ),
        ),
    ],
    "sglang/srt/arg_groups/kv_cache_hook.py": [
        (
            (
                '    """Check FP4 KV cache compatibility with the attention backend"""\n'
                "\n"
                "    cfg = resolving_view(server_args)\n"
                "\n"
                '    if cfg.kv_cache_dtype not in ("nvfp4", "fp4_mx_block16"):\n'
                "        return\n"
            ),
            (
                '    """Check FP4 KV cache compatibility with the attention backend"""\n'
                "\n"
                "    cfg = resolving_view(server_args)\n"
                "\n"
                '    if "fp4_e4m3_block16" in (\n'
                "        cfg.kv_cache_dtype,\n"
                "        cfg.speculative_draft_kv_cache_dtype,\n"
                "    ):\n"
                "        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa\n"
                "\n"
                "        if not is_qwen_qsa(model_config_of(server_args).hf_config):\n"
                "            raise ValueError(\n"
                '                "--kv-cache-dtype=fp4_e4m3_block16 is only read by the compressed "\n'
                '                "QSA backend (Qwen4-Exp)."\n'
                "            )\n"
                "        return\n"
                "\n"
                '    if cfg.kv_cache_dtype not in ("nvfp4", "fp4_mx_block16"):\n'
                "        return\n"
            ),
        ),
        (
            (
                '            "Other prefill-only workloads may be supported in a future change once "\n'
                '            "their attention paths stop reading or writing the paged KV cache."\n'
                "        )\n"
                '    if cfg.kv_cache_dtype in ("nvfp4", "fp4_mx_block16"):\n'
                "        raise ValueError(\n"
                '            "--prefill-only-disable-kv-cache does not currently support "\n'
                '            "--kv-cache-dtype=nvfp4 or --kv-cache-dtype=fp4_mx_block16 because "\n'
                '            "the FP4 pool uses a separate allocation path."\n'
                "        )\n"
                '    if cfg.kv_cache_dtype == "mxfp8":\n'
            ),
            (
                '            "Other prefill-only workloads may be supported in a future change once "\n'
                '            "their attention paths stop reading or writing the paged KV cache."\n'
                "        )\n"
                '    if cfg.kv_cache_dtype in ("nvfp4", "fp4_mx_block16", "fp4_e4m3_block16"):\n'
                "        raise ValueError(\n"
                '            "--prefill-only-disable-kv-cache does not currently support "\n'
                '            f"--kv-cache-dtype={cfg.kv_cache_dtype} because "\n'
                '            "the FP4 pool uses a separate allocation path."\n'
                "        )\n"
                '    if cfg.kv_cache_dtype == "mxfp8":\n'
            ),
        ),
    ],
    "sglang/srt/arg_groups/model_overrides/qwen4_exp.py": [
        (
            (
                "from sglang.srt.runtime_context import get_platform\n"
                "\n"
                "logger = logging.getLogger(__name__)\n"
                "\n"
                "\n"
                '@_register_for("Qwen4ExpForConditionalGeneration")\n'
            ),
            (
                "from sglang.srt.runtime_context import get_platform\n"
                "\n"
                "logger = logging.getLogger(__name__)\n"
                "\n"
                "\n"
                "def _checkpoint_kv_cache_quant_algo(hf_config: Any):\n"
                '    for config in (hf_config, getattr(hf_config, "text_config", None)):\n'
                '        quant = getattr(config, "quantization_config", None)\n'
                "        if not isinstance(quant, dict):\n"
                "            continue\n"
                '        for scope in (quant, quant.get("quantization") or {}):\n'
                '            if scope.get("kv_cache_quant_algo"):\n'
                '                return scope["kv_cache_quant_algo"]\n'
                "    return None\n"
                "\n"
                "\n"
                '@_register_for("Qwen4ExpForConditionalGeneration")\n'
            ),
        ),
        (
            (
                "        )\n"
                "\n"
                '    text_config = getattr(hf_config, "text_config", hf_config)\n'
                "    if (\n"
                '        getattr(text_config, "num_experts", None) is not None\n'
                "        and cfg.moe_dense_tp_size == 1\n"
            ),
            (
                "        )\n"
                "\n"
                '    text_config = getattr(hf_config, "text_config", hf_config)\n'
                '    if cfg.enable_layernorm_sp and getattr(text_config, "num_experts", None) is None:\n'
                '        raise ValueError("--enable-layernorm-sp does not support dense Qwen4-Exp yet")\n'
                "    if (\n"
                '        getattr(text_config, "num_experts", None) is not None\n'
                "        and cfg.moe_dense_tp_size == 1\n"
            ),
        ),
        (
            (
                '        overrides["attention_backend"] = sm100_default_attn_backend\n'
                '        overrides["page_size"] = 64 if sm100_default_attn_backend == "trtllm_mha" else 1\n'
                "\n"
                "    from sglang.srt.layers.attention.qsa.config import (\n"
                "        parse_qsa_profile,\n"
                "    )\n"
            ),
            (
                '        overrides["attention_backend"] = sm100_default_attn_backend\n'
                '        overrides["page_size"] = 64 if sm100_default_attn_backend == "trtllm_mha" else 1\n'
                "\n"
                "    from sglang.srt.configs.qwen4_exp import QWEN4_MODEL_TYPES\n"
                "    from sglang.srt.layers.attention.qsa.config import (\n"
                "        parse_qsa_profile,\n"
                "    )\n"
            ),
        ),
        (
            (
                '    if cfg.qsa_indexer_dtype == "fp8_e4m3":\n'
                "        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.\n"
                "        platform = get_platform()\n"
                "        if not (platform.is_cuda and (platform.is_sm90 or platform.is_sm100)):\n"
                "            raise ValueError(\n"
                '                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100 GPU"\n'
                "            )\n"
                "        if profile is None:\n"
                "            raise ValueError(\n"
                '                "--qsa-indexer-dtype fp8_e4m3 requires the compressed QSA indexer"\n'
                "            )\n"
                "    if profile is not None:\n"
                "        # Compressed slot = full_slot // ratio; all backends need page-aligned pages.\n"
                "        # mamba_radix_cache_strategy resolves later, so do not gate on it.\n"
            ),
            (
                '    if cfg.qsa_indexer_dtype == "fp8_e4m3":\n'
                "        # fp8 scoring runs on TileLang fp8 GEMMs, validated on Hopper and Blackwell.\n"
                "        platform = get_platform()\n"
                "        if not (\n"
                "            platform.is_cuda\n"
                "            and (platform.is_sm90 or platform.is_sm100 or platform.is_sm120)\n"
                "        ):\n"
                "            raise ValueError(\n"
                '                "--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100/SM120 GPU"\n'
                "            )\n"
                "        if profile is None:\n"
                "            raise ValueError(\n"
                '                "--qsa-indexer-dtype fp8_e4m3 requires the compressed QSA indexer"\n'
                "            )\n"
                "    import torch\n"
                "\n"
                "    platform = get_platform()\n"
                "    fp4_kv_supported = platform.is_cuda and platform.is_blackwell\n"
                "    fp4_kv_unsupported_features = (\n"
                "        cfg.attn_cp_size > 1\n"
                "        or cfg.enable_nvidia_megakernel\n"
                '        or cfg.disaggregation_mode != "null"\n'
                "        or cfg.enable_hierarchical_cache\n"
                "        or cfg.enable_lmcache\n"
                "    )\n"
                "    draft_kv_cache_dtype = cfg.speculative_draft_kv_cache_dtype\n"
                '    if draft_kv_cache_dtype == "auto":\n'
                "        draft_kv_cache_dtype = None\n"
                "    kv_cache_dtype = cfg.kv_cache_dtype\n"
                "    if (\n"
                '        kv_cache_dtype == "auto"\n'
                "        and fp4_kv_supported\n"
                '        and hasattr(torch, "float4_e2m1fn_x2")\n'
                "        and profile is not None\n"
                '        and getattr(text_config, "source_model_type", None) in QWEN4_MODEL_TYPES\n'
                "        and not _checkpoint_kv_cache_quant_algo(hf_config)\n"
                "        and not fp4_kv_unsupported_features\n"
                "        and not cfg.prefill_only_disable_kv_cache\n"
                "        and cfg.dcp_size <= 1\n"
                '        and draft_kv_cache_dtype in (None, "fp4_e4m3_block16")\n'
                "    ):\n"
                '        kv_cache_dtype = overrides["kv_cache_dtype"] = "fp4_e4m3_block16"\n'
                '        logger.info("Use fp4_e4m3_block16 KV cache by default for Qwen4 on Blackwell")\n'
                '    if kv_cache_dtype == "fp4_e4m3_block16":\n'
                "        if not fp4_kv_supported:\n"
                "            raise ValueError(\n"
                '                "--kv-cache-dtype fp4_e4m3_block16 requires a Blackwell GPU"\n'
                "            )\n"
                "        if fp4_kv_unsupported_features:\n"
                "            raise ValueError(\n"
                '                "--kv-cache-dtype fp4_e4m3_block16 does not support prefill context "\n'
                '                "parallelism, --enable-nvidia-megakernel, PD disaggregation or host "\n'
                '                "KV tiers yet"\n'
                "            )\n"
                '    if "fp4_e4m3_block16" in (\n'
                "        kv_cache_dtype,\n"
                "        draft_kv_cache_dtype,\n"
                "    ) and draft_kv_cache_dtype not in (None, kv_cache_dtype):\n"
                "        raise ValueError(\n"
                '            "--kv-cache-dtype fp4_e4m3_block16 needs the same "\n'
                '            "--speculative-draft-kv-cache-dtype, since the shared layers pick K/V "\n'
                '            "rounding from it"\n'
                "        )\n"
                "    if profile is not None:\n"
                "        # Compressed slot = full_slot // ratio; all backends need page-aligned pages.\n"
                "        # mamba_radix_cache_strategy resolves later, so do not gate on it.\n"
            ),
        ),
    ],
    "sglang/srt/entrypoints/openai/protocol.py": [
        (
            (
                "from pydantic import (\n"
                "    AfterValidator,\n"
                "    BaseModel,\n"
                "    ConfigDict,\n"
                "    Field,\n"
                "    PrivateAttr,\n"
            ),
            (
                "from pydantic import (\n"
                "    AfterValidator,\n"
                "    BaseModel,\n"
                "    BeforeValidator,\n"
                "    ConfigDict,\n"
                "    Field,\n"
                "    PrivateAttr,\n"
            ),
        ),
        (
            (
                "# The typed /v1/responses stream events validate against OpenAI's narrower\n"
                "# ``Reasoning.effort``; echoing a tier outside this set kills the stream.\n"
                'ECHOABLE_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})\n'
                "# Chat Completions and /v1/tokenize additionally accept a fine-grained float in\n"
                "# [0.0, 0.99] as an sglang extension (not part of the OpenAI schema, so the\n"
                "# /v1/responses surface deliberately keeps the string tiers only). Single-sourced\n"
                "# so these surfaces cannot drift apart.\n"
                "ReasoningEffortType = Optional[\n"
                "    Union[\n"
                "        ReasoningEffortTier,\n"
                "        Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)],\n"
                "    ]\n"
                "]\n"
                "\n"
                "\n"
                "def _parse_effort(effort: Any, field: str) -> Union[str, float]:\n"
                "    if isinstance(effort, str) and effort in get_args(ReasoningEffortTier):\n"
                "        return effort\n"
                "    if isinstance(effort, (int, float)) and not isinstance(effort, bool):\n"
            ),
            (
                "# The typed /v1/responses stream events validate against OpenAI's narrower\n"
                "# ``Reasoning.effort``; echoing a tier outside this set kills the stream.\n"
                'ECHOABLE_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high"})\n'
                "\n"
                "\n"
                "def _alias_off_effort(effort: Any) -> Any:\n"
                '    """Map "off", Qwen4\'s documented name for the "none" tier, onto it."""\n'
                '    return "none" if effort == "off" else effort\n'
                "\n"
                "\n"
                "# Chat Completions and /v1/tokenize additionally accept a fine-grained float in\n"
                "# [0.0, 0.99] as an sglang extension (not part of the OpenAI schema, so the\n"
                "# /v1/responses surface deliberately keeps the string tiers only). Single-sourced\n"
                "# so these surfaces cannot drift apart.\n"
                "ReasoningEffortType = Annotated[\n"
                "    Optional[\n"
                "        Union[\n"
                "            ReasoningEffortTier,\n"
                "            Annotated[float, Field(ge=0.0, le=0.99, allow_inf_nan=False)],\n"
                "        ]\n"
                "    ],\n"
                "    BeforeValidator(_alias_off_effort),\n"
                "]\n"
                "\n"
                "\n"
                "def _parse_effort(effort: Any, field: str) -> Union[str, float]:\n"
                "    effort = _alias_off_effort(effort)\n"
                "    if isinstance(effort, str) and effort in get_args(ReasoningEffortTier):\n"
                "        return effort\n"
                "    if isinstance(effort, (int, float)) and not isinstance(effort, bool):\n"
            ),
        ),
        (
            (
                "                )\n"
                '            thinking_type = thinking_config.get("type")\n'
                "\n"
                '        effort = values.get("reasoning_effort")\n'
                "        if effort is not None:\n"
                '            thinking = effort != "none"\n'
                "        if thinking_type is not None:\n"
            ),
            (
                "                )\n"
                '            thinking_type = thinking_config.get("type")\n'
                "\n"
                '        effort = _alias_off_effort(values.get("reasoning_effort"))\n'
                "        if effort is not None:\n"
                '            thinking = effort != "none"\n'
                "        if thinking_type is not None:\n"
            ),
        ),
    ],
    "sglang/srt/entrypoints/openai/serving_chat.py": [
        (
            (
                ")\n"
                "from sglang.srt.entrypoints.request_headers import apply_header_overrides\n"
                "from sglang.srt.environ import envs\n"
                "from sglang.srt.function_call.core_types import ToolCallItem\n"
                "from sglang.srt.function_call.function_call_parser import FunctionCallParser\n"
                "from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector\n"
                "from sglang.srt.function_call.json_array_parser import JsonArrayParser\n"
            ),
            (
                ")\n"
                "from sglang.srt.entrypoints.request_headers import apply_header_overrides\n"
                "from sglang.srt.environ import envs\n"
                "from sglang.srt.function_call.core_types import ToolCallItem, ToolCallParseError\n"
                "from sglang.srt.function_call.function_call_parser import FunctionCallParser\n"
                "from sglang.srt.function_call.glm47_moe_detector import Glm47MoeDetector\n"
                "from sglang.srt.function_call.json_array_parser import JsonArrayParser\n"
            ),
        ),
        (
            (
                "from sglang.srt.parser.python_chat_template import render_chat_segments\n"
                "from sglang.srt.parser.reasoning_parser import (\n"
                "    IQuestQ1ReasoningDetector,\n"
                "    ReasoningParser,\n"
                ")\n"
                "from sglang.srt.parser.response_template import (\n"
            ),
            (
                "from sglang.srt.parser.python_chat_template import render_chat_segments\n"
                "from sglang.srt.parser.reasoning_parser import (\n"
                "    IQuestQ1ReasoningDetector,\n"
                "    Qwen4ReasoningDetector,\n"
                "    ReasoningParser,\n"
                ")\n"
                "from sglang.srt.parser.response_template import (\n"
            ),
        ),
        (
            (
                "    grammar_holds_calls,\n"
                "    tool_close_tokens,\n"
                ")\n"
                "from sglang.srt.parser.template_detection import detect_inline_system_support\n"
                "from sglang.srt.sampling.sampling_params import (\n"
                "    set_request_reasoning_end_token_ids,\n"
                "    set_request_reasoning_in_grammar,\n"
            ),
            (
                "    grammar_holds_calls,\n"
                "    tool_close_tokens,\n"
                ")\n"
                "from sglang.srt.parser.template_detection import (\n"
                "    detect_inline_system_support,\n"
                "    is_qwen4_checkpoint,\n"
                ")\n"
                "from sglang.srt.sampling.sampling_params import (\n"
                "    set_request_reasoning_end_token_ids,\n"
                "    set_request_reasoning_in_grammar,\n"
            ),
        ),
        (
            (
                "    return config or None\n"
                "\n"
                "\n"
                "class OpenAIServingChat(OpenAIServingBase):\n"
                '    """Handler for /v1/chat/completions requests"""\n'
                "\n"
            ),
            (
                "    return config or None\n"
                "\n"
                "\n"
                '_QWEN4_TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")\n'
                "_QWEN4_REASONING_EFFORTS = {\n"
                '    "none": "off",\n'
                '    "off": "off",\n'
                '    "minimal": "low",\n'
                '    "low": "low",\n'
                '    "medium": "high",\n'
                '    "high": "high",\n'
                '    "xhigh": "xhigh",\n'
                '    "ultra": "xhigh",\n'
                '    "max": "xhigh",\n'
                "}\n"
                "\n"
                "\n"
                "def _qwen4_reasoning_effort(effort) -> str:\n"
                "    if isinstance(effort, str) and effort.lower() in _QWEN4_REASONING_EFFORTS:\n"
                "        return _QWEN4_REASONING_EFFORTS[effort.lower()]\n"
                "    # Numbers share the range of the top-level reasoning_effort field.\n"
                "    if isinstance(effort, (int, float)) and not isinstance(effort, bool):\n"
                "        if 0 <= effort <= 0.99:\n"
                "            if effort == 0:\n"
                '                return "off"\n'
                '            return "low" if effort < 1 / 3 else "high" if effort < 2 / 3 else "xhigh"\n'
                "    raise ValueError(\n"
                '        f"Unsupported reasoning_effort {effort!r} for Qwen4; expected one of "\n'
                '        f"{sorted(_QWEN4_REASONING_EFFORTS)} or a number in [0, 0.99]"\n'
                "    )\n"
                "\n"
                "\n"
                "def _qwen4_thinking_kwargs(template_kwargs: dict) -> tuple[bool | None, str | None]:\n"
                '    """The thinking toggle and Qwen4 effort in a set of template kwargs, rejecting\n'
                '    the pairs the Qwen4 encoder rejects."""\n'
                '    enable = template_kwargs.get("enable_thinking")\n'
                "    if enable is not None and not isinstance(enable, bool):\n"
                "        raise ValueError(\n"
                '            f"Unsupported enable_thinking {enable!r} for Qwen4; expected true or false"\n'
                "        )\n"
                '    effort = template_kwargs.get("reasoning_effort")\n'
                "    if effort is None:\n"
                "        return enable, None\n"
                "    effort = _qwen4_reasoning_effort(effort)\n"
                '    if enable is not None and enable != (effort != "off"):\n'
                "        raise ValueError(\n"
                '            "Conflicting thinking settings for Qwen4: "\n'
                '            f"enable_thinking={enable!r} with reasoning_effort={effort!r}"\n'
                "        )\n"
                "    return enable, effort\n"
                "\n"
                "\n"
                "def _normalize_qwen4_request(\n"
                "    request: ChatCompletionRequest, default_template_kwargs: dict\n"
                ") -> None:\n"
                '    """Resolve the request\'s thinking inputs into Qwen4\'s two template kwargs.\n'
                "\n"
                "    An effort given as a template kwarg is final. Otherwise a thinking toggle\n"
                "    outranks the request's effort tier, and the server's default template kwargs\n"
                "    only fill what the request left unset.\n"
                '    """\n'
                "    kwargs = dict(request.chat_template_kwargs or {})\n"
                "    enable, effort = _qwen4_thinking_kwargs(kwargs)\n"
                "    if effort is None:\n"
                "        if request.reasoning_effort is not None:\n"
                "            effort = _qwen4_reasoning_effort(request.reasoning_effort)\n"
                "        thinking_type = (\n"
                '            request.thinking.get("type") if isinstance(request.thinking, dict) else None\n'
                "        )\n"
                "        if enable is False:\n"
                '            effort = "off"\n'
                '        elif effort == "off" and thinking_type is not None:\n'
                "            effort = None\n"
                "    if effort is None:\n"
                "        default_enable, default_effort = _qwen4_thinking_kwargs(default_template_kwargs)\n"
                "        if default_effort is None and default_enable is False:\n"
                '            default_effort = "off"\n'
                "        if enable is None:\n"
                "            effort = default_effort\n"
                "        else:\n"
                '            # Thinking is on with no tier named; "high" is the encoder\'s default.\n'
                '            effort = default_effort if default_effort not in (None, "off") else "high"\n'
                "    if effort is not None:\n"
                '        kwargs["reasoning_effort"] = effort\n'
                '        kwargs["enable_thinking"] = effort != "off"\n'
                '        if "thinking" in kwargs:\n'
                '            kwargs["thinking"] = kwargs["enable_thinking"]\n'
                "    request.chat_template_kwargs = kwargs\n"
                "    request.reasoning_effort = None\n"
                "\n"
                "\n"
                "class OpenAIServingChat(OpenAIServingBase):\n"
                '    """Handler for /v1/chat/completions requests"""\n'
                "\n"
            ),
        ),
        (
            (
                "            and self.tokenizer_manager.model_config.hf_config.model_type\n"
                '            == "minimax_m3_vl"\n'
                "        )\n"
                "\n"
                "        # Which Python-based chat encoder (if any) bypasses apply_chat_template.\n"
                '        # Values: "dsv32", "dsv4", or custom values set by subclass. None for default.\n'
            ),
            (
                "            and self.tokenizer_manager.model_config.hf_config.model_type\n"
                '            == "minimax_m3_vl"\n'
                "        )\n"
                "        self.is_qwen4_tokenizer = any(\n"
                '            cls.__name__.startswith("Qwen4Tokenizer")\n'
                '            for cls in type(getattr(self.tokenizer_manager, "tokenizer", None)).__mro__\n'
                "        )\n"
                "        # The checkpoint's tokenizer-compat/ Jinja template takes the same thinking\n"
                "        # kwargs as Qwen4Tokenizer but loads as a generic fast tokenizer.\n"
                "        self.uses_qwen4_thinking_kwargs = (\n"
                "            self.is_qwen4_tokenizer\n"
                '            or self.reasoning_parser == "qwen4"\n'
                "            or (\n"
                '                hasattr(self.tokenizer_manager.model_config, "hf_config")\n'
                "                and is_qwen4_checkpoint(self.tokenizer_manager.model_config.hf_config)\n"
                "            )\n"
                "        )\n"
                "\n"
                "        # Which Python-based chat encoder (if any) bypasses apply_chat_template.\n"
                '        # Values: "dsv32", "dsv4", or custom values set by subclass. None for default.\n'
            ),
        ),
        (
            (
                "            )\n"
                "        except Exception:\n"
                "            self._tokenizer_auto_adds_specials = True\n"
                "        self._prompt_text_round_trip_is_lossy = self._probe_prompt_text_round_trip()\n"
                "        self._template_reads_reasoning_content = (\n"
                "            self._chat_template_reads_reasoning_content()\n"
                "        )\n"
            ),
            (
                "            )\n"
                "        except Exception:\n"
                "            self._tokenizer_auto_adds_specials = True\n"
                "        # Qwen4Tokenizer encodes message text with special tokens disabled; a\n"
                "        # rendered string re-encodes any control-token text in it as control ids,\n"
                "        # which the probe's plain message cannot show.\n"
                "        self._prompt_text_round_trip_is_lossy = (\n"
                "            self.is_qwen4_tokenizer or self._probe_prompt_text_round_trip()\n"
                "        )\n"
                "        self._template_reads_reasoning_content = (\n"
                "            self._chat_template_reads_reasoning_content()\n"
                "        )\n"
            ),
        ),
        (
            (
                "        python_template = self.template_manager.python_chat_template\n"
                "        if python_template is not None:\n"
                "            return python_template.supports_inline_system\n"
                "        tokenizer = self.tokenizer_manager.tokenizer\n"
                "        return tokenizer is not None and detect_inline_system_support(\n"
                "            tokenizer.chat_template\n"
            ),
            (
                "        python_template = self.template_manager.python_chat_template\n"
                "        if python_template is not None:\n"
                "            return python_template.supports_inline_system\n"
                "        if self.is_qwen4_tokenizer:\n"
                "            # Its Python encoder renders a system message wherever it appears.\n"
                "            return True\n"
                "        tokenizer = self.tokenizer_manager.tokenizer\n"
                "        return tokenizer is not None and detect_inline_system_support(\n"
                "            tokenizer.chat_template\n"
            ),
        ),
        (
            (
                '        """\n'
                "        # A lossy text round-trip makes the rendered prompt unusable, so send the\n"
                "        # ids instead. Only when nothing needs placeholder expansion: with media\n"
                "        # attached the MM processor still has to tokenize the text itself.\n"
                "        prefers_prompt_ids = (\n"
                "            self._prompt_text_round_trip_is_lossy\n"
                "            and isinstance(processed_messages.prompt_ids, list)\n"
                "            and processed_messages.prompt_ids\n"
                "            and not (\n"
                "                processed_messages.image_data\n"
                "                or processed_messages.video_data\n"
                "                or processed_messages.audio_data\n"
                "            )\n"
                "        )\n"
                "        if (\n"
            ),
            (
                '        """\n'
                "        # A lossy text round-trip makes the rendered prompt unusable, so send the\n"
                "        # ids instead. Only when nothing needs placeholder expansion: with media\n"
                "        # attached the MM processor still has to tokenize the text itself, except\n"
                "        # for Qwen4, whose processors expand the placeholder ids they are given.\n"
                "        prefers_prompt_ids = (\n"
                "            self._prompt_text_round_trip_is_lossy\n"
                "            and isinstance(processed_messages.prompt_ids, list)\n"
                "            and processed_messages.prompt_ids\n"
                "            and (\n"
                "                self.is_qwen4_tokenizer\n"
                "                or not (\n"
                "                    processed_messages.image_data\n"
                "                    or processed_messages.video_data\n"
                "                    or processed_messages.audio_data\n"
                "                )\n"
                "            )\n"
                "        )\n"
                "        if (\n"
            ),
        ),
        (
            (
                "            # Settle the request's own thinking and effort first; server defaults\n"
                "            # only fill what it left unset.\n"
                "            _normalize_minimax_m3_request(request)\n"
                "        if self.default_chat_template_kwargs:\n"
                "            ctk = dict(request.chat_template_kwargs or {})\n"
                "            for k, v in self.default_chat_template_kwargs.items():\n"
            ),
            (
                "            # Settle the request's own thinking and effort first; server defaults\n"
                "            # only fill what it left unset.\n"
                "            _normalize_minimax_m3_request(request)\n"
                "        if self.uses_qwen4_thinking_kwargs:\n"
                "            # As for M3: the request's own inputs settle before defaults merge in.\n"
                "            _normalize_qwen4_request(request, self.default_chat_template_kwargs)\n"
                "        if self.default_chat_template_kwargs:\n"
                "            ctk = dict(request.chat_template_kwargs or {})\n"
                "            for k, v in self.default_chat_template_kwargs.items():\n"
            ),
        ),
        (
            (
                "\n"
                "        if self.is_minimax_m3:\n"
                "            _normalize_minimax_m3_request(request)\n"
                "\n"
                "        normalize_hunyuan_reasoning_effort(\n"
                "            request, self.reasoning_parser, self.template_manager.reasoning_config\n"
            ),
            (
                "\n"
                "        if self.is_minimax_m3:\n"
                "            _normalize_minimax_m3_request(request)\n"
                "        if self.uses_qwen4_thinking_kwargs:\n"
                "            # The merge copied the resolved effort back onto the request.\n"
                "            _normalize_qwen4_request(request, self.default_chat_template_kwargs)\n"
                "        if self.is_qwen4_tokenizer and self.reasoning_parser:\n"
                "            request.skip_special_tokens = False\n"
                "\n"
                "        normalize_hunyuan_reasoning_effort(\n"
                "            request, self.reasoning_parser, self.template_manager.reasoning_config\n"
            ),
        ),
        (
            (
                "                        self.tokenizer_manager.served_model_name,\n"
                "                        request.reasoning_effort,\n"
                "                    )\n"
                "\n"
                "            # Split apply_chat_template(tokenize=True) into render + encode so we\n"
                "            # can skip add_special_tokens=False on tokenizers that don't auto-add\n"
            ),
            (
                "                        self.tokenizer_manager.served_model_name,\n"
                "                        request.reasoning_effort,\n"
                "                    )\n"
                "            if self.is_qwen4_tokenizer:\n"
                "                extra_template_kwargs = {\n"
                "                    k: v\n"
                "                    for k, v in extra_template_kwargs.items()\n"
                "                    if k in _QWEN4_TEMPLATE_KWARGS\n"
                "                }\n"
                "\n"
                "            # Split apply_chat_template(tokenize=True) into render + encode so we\n"
                "            # can skip add_special_tokens=False on tokenizers that don't auto-add\n"
            ),
        ),
        (
            (
                "                )\n"
                "                for chunk in end_frames(close_open_choices=True):\n"
                "                    yield chunk\n"
                "            else:\n"
                "                error = self.create_streaming_error_response(str(e))\n"
                '                yield f"data: {error}\\n\\n"\n'
            ),
            (
                "                )\n"
                "                for chunk in end_frames(close_open_choices=True):\n"
                "                    yield chunk\n"
                "            elif isinstance(e, ToolCallParseError):\n"
                "                error = self.create_streaming_error_response(str(e), e.error_type, 500)\n"
                '                yield f"data: {error}\\n\\n"\n'
                "            else:\n"
                "                error = self.create_streaming_error_response(str(e))\n"
                '                yield f"data: {error}\\n\\n"\n'
            ),
        ),
        (
            (
                "                and not answer_started\n"
                "            ):\n"
                "                history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)\n"
                "                tool_calls, text, finish_reason = self._process_tool_calls(\n"
                "                    text,\n"
                "                    effective_tools,\n"
                "                    finish_reason,\n"
                "                    request.tool_choice,\n"
                "                    history_tool_calls_cnt,\n"
                "                    request._response_parser_prefix,\n"
                "                    grammar_holds_calls(\n"
                "                        request._response_parser_tool_grammar,\n"
                "                        request._response_parser_grammar_start,\n"
                "                    ),\n"
                "                )\n"
                "\n"
                "            # Extract prompt_token_ids if requested\n"
                "            choice_prompt_token_ids = (\n"
            ),
            (
                "                and not answer_started\n"
                "            ):\n"
                "                history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)\n"
                "                try:\n"
                "                    tool_calls, text, finish_reason = self._process_tool_calls(\n"
                "                        text,\n"
                "                        effective_tools,\n"
                "                        finish_reason,\n"
                "                        request.tool_choice,\n"
                "                        history_tool_calls_cnt,\n"
                "                        request._response_parser_prefix,\n"
                "                        grammar_holds_calls(\n"
                "                            request._response_parser_tool_grammar,\n"
                "                            request._response_parser_grammar_start,\n"
                "                        ),\n"
                "                    )\n"
                "                except ToolCallParseError as e:\n"
                '                    logger.warning("Request %s: %s", ret_item["meta_info"]["id"], e)\n'
                "                    return self.create_error_response(\n"
                "                        str(e), err_type=e.error_type, status_code=500\n"
                "                    )\n"
                "\n"
                "            # Extract prompt_token_ids if requested\n"
                "            choice_prompt_token_ids = (\n"
            ),
        ),
        (
            (
                "            if should_try_parser and parser.has_tool_call(text):\n"
                "                try:\n"
                "                    text, call_info_list = parser.parse_non_stream(text)\n"
                "                    if not call_info_list:\n"
                "                        logger.warning(\n"
                '                            "Tool call marker present but no complete call parsed "\n'
            ),
            (
                "            if should_try_parser and parser.has_tool_call(text):\n"
                "                try:\n"
                "                    text, call_info_list = parser.parse_non_stream(text)\n"
                "                    parser.raise_for_unparsed_call(finish_reason)\n"
                "                    if not call_info_list:\n"
                "                        logger.warning(\n"
                '                            "Tool call marker present but no complete call parsed "\n'
            ),
        ),
        (
            (
                '                        finish_reason["type"] = "tool_calls"\n'
                '                        finish_reason["matched"] = None\n'
                "                    return ToolCallProcessingResult(tool_calls, text, finish_reason)\n"
                "                except Exception as e:\n"
                '                    logger.error(f"Tool call parsing error: {e}")\n'
                "                    return ToolCallProcessingResult(None, text, finish_reason)\n"
            ),
            (
                '                        finish_reason["type"] = "tool_calls"\n'
                '                        finish_reason["matched"] = None\n'
                "                    return ToolCallProcessingResult(tool_calls, text, finish_reason)\n"
                "                except ToolCallParseError:\n"
                "                    raise\n"
                "                except Exception as e:\n"
                '                    logger.error(f"Tool call parsing error: {e}")\n'
                "                    return ToolCallProcessingResult(None, text, finish_reason)\n"
            ),
        ),
        (
            (
                "            request.skip_special_tokens = False\n"
                '        if self.reasoning_parser == "xing4_0":\n'
                "            request.skip_special_tokens = False\n"
                "\n"
                "        if (\n"
                '            self.reasoning_parser in ["mistral"]\n'
            ),
            (
                "            request.skip_special_tokens = False\n"
                '        if self.reasoning_parser == "xing4_0":\n'
                "            request.skip_special_tokens = False\n"
                '        if self.reasoning_parser == "qwen4":\n'
                "            # </think> is a special token in Qwen4's tokenizer-compat/ tokenizer.\n"
                "            request.skip_special_tokens = False\n"
                "\n"
                "        if (\n"
                '            self.reasoning_parser in ["mistral"]\n'
            ),
        ),
        (
            (
                "        rather than via :meth:`wrap_reasoning_history`; see\n"
                "        :func:`chat_encoding.spec_owns_reasoning_history` for why.\n"
                '        """\n'
                "        return chat_encoding.spec_owns_reasoning_history(self.chat_encoding_spec) or (\n"
                "            isinstance(self._reasoning_detector, ResponseTemplateReasoningDetector)\n"
                "            and self.template_manager.chat_template_name is None\n"
                "            and self._template_reads_reasoning_content\n"
                "        )\n"
                "\n"
                "    def wrap_reasoning_history(self, reasoning_text: str) -> str:\n"
            ),
            (
                "        rather than via :meth:`wrap_reasoning_history`; see\n"
                "        :func:`chat_encoding.spec_owns_reasoning_history` for why.\n"
                '        """\n'
                "        return (\n"
                "            chat_encoding.spec_owns_reasoning_history(self.chat_encoding_spec)\n"
                "            # Qwen4Tokenizer has no Jinja template to inspect; its Python encoder\n"
                "            # renders reasoning_content as the turn's think block.\n"
                "            or self.is_qwen4_tokenizer\n"
                "            or (\n"
                "                isinstance(\n"
                "                    self._reasoning_detector,\n"
                "                    (ResponseTemplateReasoningDetector, Qwen4ReasoningDetector),\n"
                "                )\n"
                "                and self.template_manager.chat_template_name is None\n"
                "                and self._template_reads_reasoning_content\n"
                "            )\n"
                "        )\n"
                "\n"
                "    def wrap_reasoning_history(self, reasoning_text: str) -> str:\n"
            ),
        ),
        (
            (
                "            segments = parser.parse_stream_segments(delta)\n"
                "            if flush:\n"
                "                segments.append(parser.parse_stream_end())\n"
                "\n"
                "        history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)\n"
                "        for normal_text, calls in segments:\n"
            ),
            (
                "            segments = parser.parse_stream_segments(delta)\n"
                "            if flush:\n"
                "                segments.append(parser.parse_stream_end())\n"
                "                try:\n"
                "                    parser.raise_for_unparsed_call(\n"
                '                        content["meta_info"].get("finish_reason")\n'
                "                    )\n"
                "                except ToolCallParseError as e:\n"
                '                    logger.warning("Request %s: %s", content["meta_info"]["id"], e)\n'
                "                    raise\n"
                "\n"
                "        history_tool_calls_cnt = self._get_history_tool_calls_cnt(request)\n"
                "        for normal_text, calls in segments:\n"
            ),
        ),
    ],
    "sglang/srt/entrypoints/openai/serving_responses.py": [
        (
            (
                ")\n"
                "from sglang.srt.entrypoints.openai.tool_server import MCPToolServer, ToolServer\n"
                "from sglang.srt.entrypoints.openai.utils import to_openai_style_logprobs\n"
                "from sglang.srt.function_call.core_types import ToolCallItem\n"
                "from sglang.srt.function_call.function_call_parser import FunctionCallParser\n"
                "from sglang.srt.function_call.json_array_parser import JsonArrayParser\n"
                "from sglang.srt.managers.io_struct import GenerateReqInput\n"
            ),
            (
                ")\n"
                "from sglang.srt.entrypoints.openai.tool_server import MCPToolServer, ToolServer\n"
                "from sglang.srt.entrypoints.openai.utils import to_openai_style_logprobs\n"
                "from sglang.srt.function_call.core_types import ToolCallItem, ToolCallParseError\n"
                "from sglang.srt.function_call.function_call_parser import FunctionCallParser\n"
                "from sglang.srt.function_call.json_array_parser import JsonArrayParser\n"
                "from sglang.srt.managers.io_struct import GenerateReqInput\n"
            ),
        ),
        (
            (
                "                if request.is_include_output_logprobs() and isinstance(meta_info, dict)\n"
                "                else None\n"
                "            )\n"
                "            output = self._make_response_output_items(\n"
                "                request,\n"
                "                self._settle_response_template_stop(\n"
                '                    final_res["text"],\n'
                "                    (\n"
                '                        meta_info.get("finish_reason")\n'
                "                        if isinstance(meta_info, dict)\n"
                "                        else None\n"
                "                    ),\n"
                "                    request,\n"
                '                    final_res["text"],\n'
                "                ),\n"
                "                tokenizer,\n"
                "                output_logprobs=output_logprobs,\n"
                "                require_reasoning=require_reasoning,\n"
                '                output_ids=final_res.get("output_ids"),\n'
                '                finish_reason=meta_info.get("finish_reason") if meta_info else None,\n'
                "            )\n"
                "\n"
                "            if meta_info is not None:\n"
                '                num_prompt_tokens = meta_info.get("prompt_tokens", 0)\n'
            ),
            (
                "                if request.is_include_output_logprobs() and isinstance(meta_info, dict)\n"
                "                else None\n"
                "            )\n"
                "            try:\n"
                "                output = self._make_response_output_items(\n"
                "                    request,\n"
                "                    self._settle_response_template_stop(\n"
                '                        final_res["text"],\n'
                "                        (\n"
                '                            meta_info.get("finish_reason")\n'
                "                            if isinstance(meta_info, dict)\n"
                "                            else None\n"
                "                        ),\n"
                "                        request,\n"
                '                        final_res["text"],\n'
                "                    ),\n"
                "                    tokenizer,\n"
                "                    output_logprobs=output_logprobs,\n"
                "                    require_reasoning=require_reasoning,\n"
                '                    output_ids=final_res.get("output_ids"),\n'
                '                    finish_reason=meta_info.get("finish_reason") if meta_info else None,\n'
                "                )\n"
                "            except ToolCallParseError as e:\n"
                '                logger.warning("Request %s: %s", request.request_id, e)\n'
                "                return self.create_error_response(\n"
                "                    str(e), err_type=e.error_type, status_code=500\n"
                "                )\n"
                "\n"
                "            if meta_info is not None:\n"
                '                num_prompt_tokens = meta_info.get("prompt_tokens", 0)\n'
            ),
        ),
        (
            (
                "                    final_output,\n"
                "                    chat_tools,\n"
                "                    require_reasoning=require_reasoning,\n"
                "                )\n"
                "            )\n"
                "        return self._output_items(\n"
            ),
            (
                "                    final_output,\n"
                "                    chat_tools,\n"
                "                    require_reasoning=require_reasoning,\n"
                "                    finish_reason=finish_reason,\n"
                "                )\n"
                "            )\n"
                "        return self._output_items(\n"
            ),
        ),
        (
            (
                "        chat_tools: list[Tool],\n"
                "        *,\n"
                "        require_reasoning: bool,\n"
                "    ) -> tuple[Optional[str], Any, list[ToolCallItem], set[int]]:\n"
                '        """The reasoning, content and calls, and the indices of calls the\n'
                '        output cut off."""\n'
            ),
            (
                "        chat_tools: list[Tool],\n"
                "        *,\n"
                "        require_reasoning: bool,\n"
                "        finish_reason: Optional[dict[str, Any]] = None,\n"
                "    ) -> tuple[Optional[str], Any, list[ToolCallItem], set[int]]:\n"
                '        """The reasoning, content and calls, and the indices of calls the\n'
                '        output cut off."""\n'
            ),
        ),
        (
            (
                "                    content, calls = parser.parse_non_stream(\n"
                "                        content, preserve_incomplete=True\n"
                "                    )\n"
                "                    incomplete_calls = _incomplete_tool_call_indices(parser)\n"
                "                    parsed_via_native = bool(calls)\n"
                "                except Exception as e:\n"
                '                    logger.error("Tool call parsing error: %s", e)\n'
                "\n"
            ),
            (
                "                    content, calls = parser.parse_non_stream(\n"
                "                        content, preserve_incomplete=True\n"
                "                    )\n"
                "                    parser.raise_for_unparsed_call(finish_reason)\n"
                "                    incomplete_calls = _incomplete_tool_call_indices(parser)\n"
                "                    parsed_via_native = bool(calls)\n"
                "                except ToolCallParseError:\n"
                "                    raise\n"
                "                except Exception as e:\n"
                '                    logger.error("Tool call parsing error: %s", e)\n'
                "\n"
            ),
        ),
        (
            (
                "                    segments = tool_parser.parse_stream_segments(delta)\n"
                "                    if flush:\n"
                "                        segments.append(tool_parser.parse_stream_end())\n"
                "                else:\n"
                "                    segments = [(delta, [])]\n"
                "\n"
            ),
            (
                "                    segments = tool_parser.parse_stream_segments(delta)\n"
                "                    if flush:\n"
                "                        segments.append(tool_parser.parse_stream_end())\n"
                "                        tool_parser.raise_for_unparsed_call(finish_reason)\n"
                "                else:\n"
                "                    segments = [(delta, [])]\n"
                "\n"
            ),
        ),
        (
            (
                '                status="failed",\n'
                "                usage=None,\n"
                "            )\n"
                '            failed.error = {"code": "server_error", "message": str(e)}\n'
                "            yield _send_event(\n"
                '                ResponsesLifecycleEvent(type="response.failed", response=failed)\n'
                "            )\n"
            ),
            (
                '                status="failed",\n'
                "                usage=None,\n"
                "            )\n"
                "            failed.error = {\n"
                '                "code": (\n'
                "                    e.error_type\n"
                "                    if isinstance(e, ToolCallParseError)\n"
                '                    else "server_error"\n'
                "                ),\n"
                '                "message": str(e),\n'
                "            }\n"
                "            yield _send_event(\n"
                '                ResponsesLifecycleEvent(type="response.failed", response=failed)\n'
                "            )\n"
            ),
        ),
    ],
    "sglang/srt/environ.py": [
        (
            (
                "    # Bitwise-exact, shape-guarded Qwen4 PLE decode fusion. Unsupported inputs\n"
                "    # and phases fall back to the original implementation.\n"
                "    SGLANG_ENABLE_QWEN4_PLE_FUSION = EnvBool(True)\n"
                "    # --ple-offload-backend file: where the sparse, file-backed PLE table lives\n"
                "    # (deterministic name, reused across restarts), whether prefill-sized\n"
                "    # gathers hint the page cache first, and an escape hatch for the device\n"
            ),
            (
                "    # Bitwise-exact, shape-guarded Qwen4 PLE decode fusion. Unsupported inputs\n"
                "    # and phases fall back to the original implementation.\n"
                "    SGLANG_ENABLE_QWEN4_PLE_FUSION = EnvBool(True)\n"
                "    SGLANG_QSA_FP4_KV_NATIVE_DECODE = EnvBool(True)\n"
                "    # --ple-offload-backend file: where the sparse, file-backed PLE table lives\n"
                "    # (deterministic name, reused across restarts), whether prefill-sized\n"
                "    # gathers hint the page cache first, and an escape hatch for the device\n"
            ),
        ),
    ],
    "sglang/srt/function_call/core_types.py": [
        (
            (
                "from typing import Callable, List, Optional\n"
                "\n"
                "from pydantic import BaseModel, Field\n"
                "\n"
                "\n"
                "class ToolCallItem(BaseModel):\n"
            ),
            (
                "from typing import Callable, List, Optional\n"
                "\n"
                "from pydantic import BaseModel, Field\n"
                "\n"
                "\n"
                "class ToolCallParseError(ValueError):\n"
                '    """Model output that opens a tool call and cannot be parsed into one.\n'
                "\n"
                "    ``error_type`` is the error type the client receives: ``incomplete_tool_call``\n"
                "    for a call the output ends inside, ``malformed_tool_call`` for a closed call\n"
                "    whose body is not valid.\n"
                '    """\n'
                "\n"
                "    def __init__(self, message: str, *, error_type: str):\n"
                "        super().__init__(message)\n"
                "        self.error_type = error_type\n"
                "\n"
                "\n"
                "class ToolCallItem(BaseModel):\n"
            ),
        ),
    ],
    "sglang/srt/function_call/function_call_parser.py": [
        (
            (
                "from sglang.srt.function_call.poolside_v1_detector import PoolsideV1Detector\n"
                "from sglang.srt.function_call.pythonic_detector import PythonicDetector\n"
                "from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector\n"
                "from sglang.srt.function_call.qwen25_detector import Qwen25Detector\n"
                "from sglang.srt.function_call.spark25_detector import Spark25Detector\n"
                "from sglang.srt.function_call.step3_detector import Step3Detector\n"
            ),
            (
                "from sglang.srt.function_call.poolside_v1_detector import PoolsideV1Detector\n"
                "from sglang.srt.function_call.pythonic_detector import PythonicDetector\n"
                "from sglang.srt.function_call.qwen3_coder_detector import Qwen3CoderDetector\n"
                "from sglang.srt.function_call.qwen4_detector import Qwen4Detector\n"
                "from sglang.srt.function_call.qwen25_detector import Qwen25Detector\n"
                "from sglang.srt.function_call.spark25_detector import Spark25Detector\n"
                "from sglang.srt.function_call.step3_detector import Step3Detector\n"
            ),
        ),
        (
            (
                '        "pythonic": PythonicDetector,\n'
                '        "qwen": Qwen25Detector,\n'
                '        "qwen3_coder": Qwen3CoderDetector,\n'
                '        "spark25": Spark25Detector,\n'
                '        "step3": Step3Detector,\n'
                '        "step3p5": Qwen3CoderDetector,\n'
            ),
            (
                '        "pythonic": PythonicDetector,\n'
                '        "qwen": Qwen25Detector,\n'
                '        "qwen3_coder": Qwen3CoderDetector,\n'
                '        "qwen4": Qwen4Detector,\n'
                '        "spark25": Spark25Detector,\n'
                '        "step3": Step3Detector,\n'
                '        "step3p5": Qwen3CoderDetector,\n'
            ),
        ),
        (
            (
                '            return "", []\n'
                "        sp_result = self.detector.finish(self.tools)\n"
                "        return sp_result.normal_text, sp_result.calls\n"
                "\n"
                "    def get_legacy_structural_tag(\n"
                "        self, at_least_one: bool = False\n"
            ),
            (
                '            return "", []\n'
                "        sp_result = self.detector.finish(self.tools)\n"
                "        return sp_result.normal_text, sp_result.calls\n"
                "\n"
                "    def raise_for_unparsed_call(self, finish_reason: Optional[dict]) -> None:\n"
                '        """Raise the ToolCallParseError the detector recorded for a call it\n'
                "        dropped, when the model ended the turn itself.\n"
                "\n"
                "        A response cut by the token limit, an abort or a stop string may end\n"
                "        inside a call; its finish reason already says so.\n"
                '        """\n'
                '        error = getattr(self.detector, "parse_error", None)\n'
                "        if (\n"
                "            error is not None\n"
                "            and isinstance(finish_reason, dict)\n"
                '            and finish_reason.get("type") == "stop"\n'
                '            and not isinstance(finish_reason.get("matched"), str)\n'
                "        ):\n"
                "            raise error\n"
                "\n"
                "    def get_legacy_structural_tag(\n"
                "        self, at_least_one: bool = False\n"
            ),
        ),
    ],
    "sglang/srt/function_call/parser_names.py": [
        (
            (
                '    "pythonic",\n'
                '    "qwen",\n'
                '    "qwen3_coder",\n'
                '    "spark25",\n'
                '    "step3",\n'
                '    "step3p5",\n'
            ),
            (
                '    "pythonic",\n'
                '    "qwen",\n'
                '    "qwen3_coder",\n'
                '    "qwen4",\n'
                '    "spark25",\n'
                '    "step3",\n'
                '    "step3p5",\n'
            ),
        ),
    ],
    "sglang/srt/hf_transformers/common.py": [
        (
            (
                "from sglang.srt.configs.deepseek_ocr import DeepseekVLV2Config\n"
                "from sglang.srt.configs.deepseek_v41 import DEEPSEEK_V41_CONFIG_CLASSES\n"
                "from sglang.srt.configs.internvl import InternVLChatConfig\n"
                "from sglang.srt.utils import get_bool_env_var, logger, lru_cache_frozenset\n"
                "from sglang.srt.utils.hf_transformers_patches import normalize_rope_scaling_compat\n"
                "from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri\n"
            ),
            (
                "from sglang.srt.configs.deepseek_ocr import DeepseekVLV2Config\n"
                "from sglang.srt.configs.deepseek_v41 import DEEPSEEK_V41_CONFIG_CLASSES\n"
                "from sglang.srt.configs.internvl import InternVLChatConfig\n"
                "from sglang.srt.configs.qwen4_exp import Qwen4Config, Qwen4MoeConfig\n"
                "from sglang.srt.utils import get_bool_env_var, logger, lru_cache_frozenset\n"
                "from sglang.srt.utils.hf_transformers_patches import normalize_rope_scaling_compat\n"
                "from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri\n"
            ),
        ),
        (
            (
                "        err = str(e).lower()\n"
                '        if "already registered" not in err and "already used" not in err:\n'
                '            logger.warning("Failed to register config %s: %s", name, e)\n'
                "\n"
                "# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema. Register it\n"
                "# with AutoConfig only (not `_CONFIG_REGISTRY`), so the nested `text_config` is\n"
            ),
            (
                "        err = str(e).lower()\n"
                '        if "already registered" not in err and "already used" not in err:\n'
                '            logger.warning("Failed to register config %s: %s", name, e)\n'
                "\n"
                "for _qwen4_config_cls in (Qwen4MoeConfig, Qwen4Config):\n"
                "    try:\n"
                "        AutoConfig.register(_qwen4_config_cls.model_type, _qwen4_config_cls)\n"
                "    except ValueError as e:\n"
                "        err = str(e).lower()\n"
                '        if "already registered" not in err and "already used" not in err:\n'
                "            logger.warning(\n"
                '                "Failed to register config %s: %s", _qwen4_config_cls.model_type, e\n'
                "            )\n"
                "\n"
                "# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema. Register it\n"
                "# with AutoConfig only (not `_CONFIG_REGISTRY`), so the nested `text_config` is\n"
            ),
        ),
    ],
    "sglang/srt/hf_transformers/config.py": [
        (
            (
                "    ModelConfigParserBase,\n"
                "    get_model_config_parser,\n"
                "    register_model_config_parser,\n"
                ")\n"
                "from sglang.srt.connector import create_remote_connector\n"
                "from sglang.srt.utils import is_remote_url, lru_cache_frozenset\n"
            ),
            (
                "    ModelConfigParserBase,\n"
                "    get_model_config_parser,\n"
                "    register_model_config_parser,\n"
                ")\n"
                "from sglang.srt.configs.qwen4_exp import (\n"
                "    QWEN4_MODEL_TYPES,\n"
                "    Qwen4ExpConfig,\n"
                "    normalize_qwen4_config_dict,\n"
                ")\n"
                "from sglang.srt.connector import create_remote_connector\n"
                "from sglang.srt.utils import is_remote_url, lru_cache_frozenset\n"
            ),
        ),
        (
            (
                "}\n"
                "\n"
                "\n"
                "def _try_load_longcat_config(model, revision: Optional[str], **kwargs):\n"
                "    config_dict, _ = PretrainedConfig.get_config_dict(\n"
                "        model, revision=revision, **kwargs\n"
            ),
            (
                "}\n"
                "\n"
                "\n"
                "def _try_load_qwen4_config(model, config_dict, unused_kwargs):\n"
                "    normalized = normalize_qwen4_config_dict(config_dict)\n"
                "    if normalized is None:\n"
                "        return None\n"
                "    config = Qwen4ExpConfig.from_dict(normalized, **unused_kwargs)\n"
                "    config._name_or_path = str(model)\n"
                "    return config\n"
                "\n"
                "\n"
                "def _try_load_longcat_config(model, revision: Optional[str], **kwargs):\n"
                "    config_dict, _ = PretrainedConfig.get_config_dict(\n"
                "        model, revision=revision, **kwargs\n"
            ),
        ),
        (
            (
                "        revision: Optional[str] = None,\n"
                "        **kwargs,\n"
                "    ):\n"
                "        config = _try_load_longcat_config(model, revision, **kwargs)\n"
                "        if config is None:\n"
                "            config = _try_load_raw_mamba_config(model, revision, **kwargs)\n"
                "        if config is None:\n"
            ),
            (
                "        revision: Optional[str] = None,\n"
                "        **kwargs,\n"
                "    ):\n"
                "        config_dict, unused_kwargs = PretrainedConfig.get_config_dict(\n"
                "            model, revision=revision, **kwargs\n"
                "        )\n"
                "        config = _try_load_qwen4_config(model, config_dict, unused_kwargs)\n"
                "        if config is None:\n"
                "            config = _try_load_longcat_config(model, revision, **kwargs)\n"
                "        if config is None:\n"
                "            config = _try_load_raw_mamba_config(model, revision, **kwargs)\n"
                "        if config is None:\n"
            ),
        ),
        (
            (
                "            from sglang.srt.configs.mamba import FalconMambaConfig, MambaConfig\n"
                "            from sglang.srt.configs.mamba2 import Mamba2Config\n"
                "\n"
                "            if not isinstance(config, (Mamba2Config, MambaConfig, FalconMambaConfig)):\n"
                "                config = _CONFIG_REGISTRY[model_type].from_pretrained(\n"
                "                    model, revision=revision\n"
                "                )\n"
            ),
            (
                "            from sglang.srt.configs.mamba import FalconMambaConfig, MambaConfig\n"
                "            from sglang.srt.configs.mamba2 import Mamba2Config\n"
                "\n"
                '            if config_dict.get("model_type") in QWEN4_MODEL_TYPES:\n'
                "                config = _try_load_qwen4_config(model, config_dict, unused_kwargs)\n"
                "            elif not isinstance(config, (Mamba2Config, MambaConfig, FalconMambaConfig)):\n"
                "                config = _CONFIG_REGISTRY[model_type].from_pretrained(\n"
                "                    model, revision=revision\n"
                "                )\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/graph_utils.py": [
        (
            (
                "    for name in (\n"
                '        "q_rope",\n'
                '        "topk_indices",\n'
                '        "rel_bias",\n'
                '        "q_descale",\n'
                '        "idx_q",\n'
            ),
            (
                "    for name in (\n"
                '        "q_rope",\n'
                '        "topk_indices",\n'
                '        "output_gate",\n'
                '        "rel_bias",\n'
                '        "q_descale",\n'
                '        "idx_q",\n'
            ),
        ),
        (
            (
                "# Per-row attention inputs beside Q, K and V that the tc-piecewise op schema\n"
                "# cannot carry. The padded paths narrow them with the rows they belong to.\n"
                "_PER_ROW_EXTRA_KWARGS = (\n"
                '    "rel_bias",\n'
                '    "q_descale",\n'
                '    "k_descale",\n'
            ),
            (
                "# Per-row attention inputs beside Q, K and V that the tc-piecewise op schema\n"
                "# cannot carry. The padded paths narrow them with the rows they belong to.\n"
                "_PER_ROW_EXTRA_KWARGS = (\n"
                '    "output_gate",\n'
                '    "rel_bias",\n'
                '    "q_descale",\n'
                '    "k_descale",\n'
            ),
        ),
    ],
    "sglang/srt/layers/attention/linear/gdn_backend.py": [
        (
            (
                "    gdn_track_ssm_state,\n"
                ")\n"
                "from sglang.srt.configs.hybrid_arch import hybrid_gdn_config\n"
                "from sglang.srt.environ import envs\n"
                "from sglang.srt.layers.attention.base_attn_backend import AttentionBackend\n"
                "from sglang.srt.layers.attention.hybrid_linear_attn_backend import (\n"
            ),
            (
                "    gdn_track_ssm_state,\n"
                ")\n"
                "from sglang.srt.configs.hybrid_arch import hybrid_gdn_config\n"
                "from sglang.srt.configs.model_config import is_qwen4_exp\n"
                "from sglang.srt.environ import envs\n"
                "from sglang.srt.layers.attention.base_attn_backend import AttentionBackend\n"
                "from sglang.srt.layers.attention.hybrid_linear_attn_backend import (\n"
            ),
        ),
        (
            (
                "        decode_backend: LinearAttnKernelBackend,\n"
                "        prefill_backend: LinearAttnKernelBackend,\n"
                "        verify_backend: Optional[LinearAttnKernelBackend] = None,\n"
                "    ):\n"
                "        triton_kernel = TritonGDNKernel()\n"
                "        self.tree_verify_kernel = triton_kernel\n"
                "        xpu_kernel = None\n"
                "        if any(\n"
            ),
            (
                "        decode_backend: LinearAttnKernelBackend,\n"
                "        prefill_backend: LinearAttnKernelBackend,\n"
                "        verify_backend: Optional[LinearAttnKernelBackend] = None,\n"
                "        *,\n"
                "        match_packed_verify: bool = False,\n"
                "    ):\n"
                "        triton_kernel = TritonGDNKernel(\n"
                "            match_packed_verify=match_packed_verify\n"
                "            and decode_backend.is_triton()\n"
                "            and is_cuda(),\n"
                "        )\n"
                "        self.tree_verify_kernel = triton_kernel\n"
                "        xpu_kernel = None\n"
                "        if any(\n"
            ),
        ),
        (
            (
                "    prefill_graph_metadata: Optional[GDNPrefillGraphMetadata] = None\n"
                "\n"
                "    def _create_kernel_dispatcher(self, backends):\n"
                "        return GDNKernelDispatcher(backends.decode, backends.prefill, backends.verify)\n"
                "\n"
                "    def __init__(self, model_runner: ModelRunner):\n"
                "        _validate_gdn_linear_attn_backends(model_runner.linear_attn_backends)\n"
            ),
            (
                "    prefill_graph_metadata: Optional[GDNPrefillGraphMetadata] = None\n"
                "\n"
                "    def _create_kernel_dispatcher(self, backends):\n"
                "        return GDNKernelDispatcher(\n"
                "            backends.decode,\n"
                "            backends.prefill,\n"
                "            backends.verify,\n"
                "            match_packed_verify=(\n"
                "                is_qwen4_exp(self._model_runner.model_config.hf_config)\n"
                "                and not get_exec().mamba.enable_linear_replayssm\n"
                "                and not get_exec().mamba.enable_linear_replayssm_spec\n"
                "            ),\n"
                "        )\n"
                "\n"
                "    def __init__(self, model_runner: ModelRunner):\n"
                "        _validate_gdn_linear_attn_backends(model_runner.linear_attn_backends)\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/linear/kernels/gdn_triton.py": [
        (
            (
                "    supports_strided_target_verify_qkv: bool = True\n"
                "    # The chunk kernel steps slots by the pool's stride(0) in int64.\n"
                "    extend_honors_slot_pitch: bool = True\n"
                "\n"
                "    def packed_decode(\n"
                "        self,\n"
            ),
            (
                "    supports_strided_target_verify_qkv: bool = True\n"
                "    # The chunk kernel steps slots by the pool's stride(0) in int64.\n"
                "    extend_honors_slot_pitch: bool = True\n"
                "\n"
                "    def __init__(self, *, match_packed_verify: bool = False):\n"
                "        self._match_packed_verify = match_packed_verify\n"
                "\n"
                "    def packed_decode(\n"
                "        self,\n"
            ),
        ),
        (
            (
                "        retrieve_parent_token: torch.Tensor,\n"
                "        **kwargs,\n"
                "    ) -> torch.Tensor:\n"
                "        return fused_sigmoid_gating_delta_rule_update(\n"
                "            A_log=A_log,\n"
                "            dt_bias=dt_bias,\n"
            ),
            (
                "        retrieve_parent_token: torch.Tensor,\n"
                "        **kwargs,\n"
                "    ) -> torch.Tensor:\n"
                "        precision: dict = {}\n"
                "        if (\n"
                "            self._match_packed_verify\n"
                "            and retrieve_parent_token is None\n"
                "            and b.dtype == torch.bfloat16\n"
                "            and ssm_states.dtype in (torch.bfloat16, torch.float32)\n"
                "        ):\n"
                "            # Packed decode materializes sigmoid(beta) in BF16 and reloads\n"
                "            # the persisted recurrent state at each token boundary.\n"
                "            precision = {\n"
                '                "round_beta_to_input_dtype": True,\n'
                '                "round_state_to_bf16": ssm_states.dtype == torch.bfloat16,\n'
                "            }\n"
                "        return fused_sigmoid_gating_delta_rule_update(\n"
                "            A_log=A_log,\n"
                "            dt_bias=dt_bias,\n"
            ),
        ),
        (
            (
                "            use_qk_l2norm_in_kernel=True,\n"
                "            softplus_beta=1.0,\n"
                "            softplus_threshold=20.0,\n"
                "            is_kda=False,\n"
                "            # target_verify specific parameters\n"
                "            disable_state_update=True,\n"
            ),
            (
                "            use_qk_l2norm_in_kernel=True,\n"
                "            softplus_beta=1.0,\n"
                "            softplus_threshold=20.0,\n"
                "            **precision,\n"
                "            is_kda=False,\n"
                "            # target_verify specific parameters\n"
                "            disable_state_update=True,\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/qsa/graph_metadata.py": [
        (
            (
                "    req_to_token_row_stride,\n"
                "    max_pages,\n"
                "    RATIO: tl.constexpr,\n"
                "    FULL_PAGE: tl.constexpr,  # full-KV tokens per page\n"
                "    PAGE_BLOCK: tl.constexpr,\n"
                "    seq_lens_ptr,\n"
            ),
            (
                "    req_to_token_row_stride,\n"
                "    max_pages,\n"
                "    RATIO: tl.constexpr,\n"
                "    RING: tl.constexpr,\n"
                "    FULL_PAGE: tl.constexpr,  # full-KV tokens per page\n"
                "    PAGE_BLOCK: tl.constexpr,\n"
                "    seq_lens_ptr,\n"
            ),
        ),
        (
            (
                "        tl.store(write_locs_ptr + row, write_loc)\n"
                "\n"
                "        tl.store(logical_positions_ptr + row, current)\n"
                "        tl.store(state_slots_ptr + row, req * RATIO + (current % RATIO).to(tl.int64))\n"
                "        ring_base = row.to(tl.int64) * RATIO\n"
                "        for k in tl.static_range(RATIO):\n"
                "            member = tl.maximum(current - (RATIO - 1 - k), 0)\n"
                "            slot = req * RATIO + (member % RATIO).to(tl.int64)\n"
                "            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))\n"
                "\n"
                "    # Page-table entries are the request's FULL-KV page ids, read from the\n"
            ),
            (
                "        tl.store(write_locs_ptr + row, write_loc)\n"
                "\n"
                "        tl.store(logical_positions_ptr + row, current)\n"
                "        tl.store(state_slots_ptr + row, req * RING + (current % RING).to(tl.int64))\n"
                "        ring_base = row.to(tl.int64) * RATIO\n"
                "        for k in tl.static_range(RATIO):\n"
                "            member = tl.maximum(current - (RATIO - 1 - k), 0)\n"
                "            slot = req * RING + (member % RING).to(tl.int64)\n"
                "            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))\n"
                "\n"
                "    # Page-table entries are the request's FULL-KV page ids, read from the\n"
            ),
        ),
        (
            (
                "        req_to_token.stride(0),\n"
                "        max_pages,\n"
                "        RATIO=indexer.compress_ratio,\n"
                "        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,\n"
                "        PAGE_BLOCK=128,\n"
                "        seq_lens_ptr=seq_lens,\n"
            ),
            (
                "        req_to_token.stride(0),\n"
                "        max_pages,\n"
                "        RATIO=indexer.compress_ratio,\n"
                "        RING=pool.qsa_ring_size,\n"
                "        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,\n"
                "        PAGE_BLOCK=128,\n"
                "        seq_lens_ptr=seq_lens,\n"
            ),
        ),
        (
            (
                "    num_padding,\n"
                "    MAX_PAGES: tl.constexpr,\n"
                "    RATIO: tl.constexpr,\n"
                "    FULL_PAGE: tl.constexpr,\n"
                "):\n"
                "    for step in tl.static_range(len(buffers)):\n"
            ),
            (
                "    num_padding,\n"
                "    MAX_PAGES: tl.constexpr,\n"
                "    RATIO: tl.constexpr,\n"
                "    RING: tl.constexpr,\n"
                "    FULL_PAGE: tl.constexpr,\n"
                "):\n"
                "    for step in tl.static_range(len(buffers)):\n"
            ),
        ),
        (
            (
                "                row_stride,\n"
                "                MAX_PAGES,\n"
                "                RATIO,\n"
                "                FULL_PAGE,\n"
                "                128,\n"
                "                seq_lens,\n"
            ),
            (
                "                row_stride,\n"
                "                MAX_PAGES,\n"
                "                RATIO,\n"
                "                RING,\n"
                "                FULL_PAGE,\n"
                "                128,\n"
                "                seq_lens,\n"
            ),
        ),
        (
            (
                "        req_to_token.stride(0),\n"
                "        metadata[0].indexer_metadata.graph_compressed_page_table.shape[1],\n"
                "        pool.qsa_compress_ratio,\n"
                "        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,\n"
                "    )\n"
                "\n"
                "\n"
                "def launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, num_padding):\n"
                "    buffers, req_to_token, row_stride, max_pages, ratio, full_page = args\n"
                "    if bs == 0:\n"
                "        return\n"
                "    _qsa_draft_graph_metadata_kernel[(bs, triton.cdiv(max_pages, 128), len(buffers))](\n"
            ),
            (
                "        req_to_token.stride(0),\n"
                "        metadata[0].indexer_metadata.graph_compressed_page_table.shape[1],\n"
                "        pool.qsa_compress_ratio,\n"
                "        pool.qsa_ring_size,\n"
                "        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,\n"
                "    )\n"
                "\n"
                "\n"
                "def launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, num_padding):\n"
                "    buffers, req_to_token, row_stride, max_pages, ratio, ring, full_page = args\n"
                "    if bs == 0:\n"
                "        return\n"
                "    _qsa_draft_graph_metadata_kernel[(bs, triton.cdiv(max_pages, 128), len(buffers))](\n"
            ),
        ),
        (
            (
                "        max(0, min(int(num_padding or 0), bs)),\n"
                "        max_pages,\n"
                "        ratio,\n"
                "        full_page,\n"
                "        num_warps=1,\n"
                "    )\n"
            ),
            (
                "        max(0, min(int(num_padding or 0), bs)),\n"
                "        max_pages,\n"
                "        ratio,\n"
                "        ring,\n"
                "        full_page,\n"
                "        num_warps=1,\n"
                "    )\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/qsa/metadata.py": [
        (
            (
                "    sequence_lengths: torch.Tensor,\n"
                "    logical_positions: torch.Tensor,\n"
                "    compress_ratio: int,\n"
                "    is_extend: bool,\n"
                ") -> torch.Tensor:\n"
                '    """Pending-ring slot ``req_pool_idx * ratio + position % ratio`` per token.\n'
                "    On extend, tokens before the pending tail dump into rows [0, ratio),\n"
                '    which no request owns (request slot 0 is never allocated); CUDA-graph safe."""\n'
                "    rows = token_to_batch_idx.long()[: logical_positions.numel()]\n"
                "    requests = req_pool_indices.long()[rows]\n"
                "    positions = logical_positions.long()\n"
                "    slots = requests * compress_ratio + positions % compress_ratio\n"
                "    if is_extend:\n"
                "        lengths = sequence_lengths.long()[rows]\n"
                "        pending = positions >= (lengths // compress_ratio) * compress_ratio\n"
                "        slots = torch.where(pending, slots, positions % compress_ratio)\n"
                "    return slots\n"
                "\n"
                "\n"
            ),
            (
                "    sequence_lengths: torch.Tensor,\n"
                "    logical_positions: torch.Tensor,\n"
                "    compress_ratio: int,\n"
                "    ring_size: int,\n"
                "    is_extend: bool,\n"
                ") -> torch.Tensor:\n"
                '    """Pending-ring slot ``req_pool_idx * ring_size + position % ring_size`` per token.\n'
                "    On extend, tokens before the pending tail dump into rows [0, ring_size),\n"
                '    which no request owns (request slot 0 is never allocated); CUDA-graph safe."""\n'
                "    rows = token_to_batch_idx.long()[: logical_positions.numel()]\n"
                "    requests = req_pool_indices.long()[rows]\n"
                "    positions = logical_positions.long()\n"
                "    slots = requests * ring_size + positions % ring_size\n"
                "    if is_extend:\n"
                "        lengths = sequence_lengths.long()[rows]\n"
                "        pending = positions >= (lengths // compress_ratio) * compress_ratio\n"
                "        slots = torch.where(pending, slots, positions % ring_size)\n"
                "    return slots\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "    group_end_positions: torch.Tensor,\n"
                "    sequence_ids: torch.Tensor,\n"
                "    compress_ratio: int,\n"
                ") -> torch.Tensor:\n"
                '    """Ring slots of a planned group\'s members, oldest first."""\n'
                "    requests = req_pool_indices.long()[sequence_ids]\n"
            ),
            (
                "    group_end_positions: torch.Tensor,\n"
                "    sequence_ids: torch.Tensor,\n"
                "    compress_ratio: int,\n"
                "    ring_size: int,\n"
                ") -> torch.Tensor:\n"
                '    """Ring slots of a planned group\'s members, oldest first."""\n'
                "    requests = req_pool_indices.long()[sequence_ids]\n"
            ),
        ),
        (
            (
                "        dtype=torch.long,\n"
                "    )\n"
                "    positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)\n"
                "    return requests[:, None] * compress_ratio + positions % compress_ratio\n"
                "\n"
                "\n"
                "def build_rope_position_matrix(\n"
            ),
            (
                "        dtype=torch.long,\n"
                "    )\n"
                "    positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)\n"
                "    return requests[:, None] * ring_size + positions % ring_size\n"
                "\n"
                "\n"
                "def build_rope_position_matrix(\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/qsa/qsa_indexer.py": [
        (
            (
                "            sequence_lengths=metadata.sequence_lengths,\n"
                "            logical_positions=logical_positions,\n"
                "            compress_ratio=self.compress_ratio,\n"
                "            is_extend=is_extend,\n"
                "        )\n"
                "\n"
            ),
            (
                "            sequence_lengths=metadata.sequence_lengths,\n"
                "            logical_positions=logical_positions,\n"
                "            compress_ratio=self.compress_ratio,\n"
                "            ring_size=metadata.token_to_kv_pool.qsa_ring_size,\n"
                "            is_extend=is_extend,\n"
                "        )\n"
                "\n"
            ),
        ),
        (
            (
                "            group_end_positions=group_end_positions,\n"
                "            sequence_ids=sequence_ids,\n"
                "            compress_ratio=self.compress_ratio,\n"
                "        )\n"
                "\n"
                "    def update_key_state_and_compress(\n"
            ),
            (
                "            group_end_positions=group_end_positions,\n"
                "            sequence_ids=sequence_ids,\n"
                "            compress_ratio=self.compress_ratio,\n"
                "            ring_size=metadata.token_to_kv_pool.qsa_ring_size,\n"
                "        )\n"
                "\n"
                "    def update_key_state_and_compress(\n"
            ),
        ),
        (
            (
                "                )\n"
                "        else:\n"
                "            # Paged eager rows (speculative fallback) complete at most one\n"
                "            # group each; its members are exactly the pending ring window.\n"
                "            group_locs = metadata.compress_group_ring_locs\n"
                "            if group_locs is None:\n"
                "                group_locs = self._group_ring_slots(\n"
            ),
            (
                "                )\n"
                "        else:\n"
                "            # Paged eager rows (speculative fallback) complete at most one\n"
                "            # group each; the pending ring still holds all of its members.\n"
                "            group_locs = metadata.compress_group_ring_locs\n"
                "            if group_locs is None:\n"
                "                group_locs = self._group_ring_slots(\n"
            ),
        ),
    ],
    "sglang/srt/layers/attention/qsa/sparse_attn.py": [
        (
            (
                "import triton\n"
                "import triton.language as tl\n"
                "\n"
                "from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n"
                "\n"
                "_H20_CONFIGS = [\n"
            ),
            (
                "import triton\n"
                "import triton.language as tl\n"
                "\n"
                "from sglang.kernels.ops.quantization.fp4_compressed_kv import (\n"
                "    dequant_compressed_kv_fp4,\n"
                ")\n"
                "from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n"
                "\n"
                "_H20_CONFIGS = [\n"
            ),
        ),
        (
            (
                "def _pack_qsa_prefill_kv(\n"
                "    k,\n"
                "    v,\n"
                "    packed_k,\n"
                "    packed_v,\n"
                "    req_to_token,\n"
            ),
            (
                "def _pack_qsa_prefill_kv(\n"
                "    k,\n"
                "    v,\n"
                "    k_scales,\n"
                "    v_scales,\n"
                "    packed_k,\n"
                "    packed_v,\n"
                "    req_to_token,\n"
            ),
        ),
        (
            (
                "    TOTAL_K,\n"
                "    BS,\n"
                "    COMPACT: tl.constexpr,\n"
                "):\n"
                "    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)\n"
                "    token = offsets // (HEADS * DIM)\n"
            ),
            (
                "    TOTAL_K,\n"
                "    BS,\n"
                "    COMPACT: tl.constexpr,\n"
                "    FP4: tl.constexpr,\n"
                "):\n"
                "    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)\n"
                "    token = offsets // (HEADS * DIM)\n"
            ),
        ),
        (
            (
                "    head = offsets // DIM % HEADS\n"
                "    dim = offsets % DIM\n"
                "    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)\n"
                "    keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)\n"
                "    values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)\n"
                "    tl.store(packed_k + dst, keys, valid)\n"
                "    tl.store(packed_v + dst, values, valid)\n"
                "\n"
                "\n"
                "def pack_qsa_prefill_kv(\n"
                "    *, k, v, req_to_token, req_indices, cu_k, total_k, max_k, output_dtype=None\n"
                "):\n"
                "    heads, dim = k.shape[1:]\n"
                "    packed_k = torch.empty(\n"
                "        (total_k, heads, dim), dtype=output_dtype or k.dtype, device=k.device\n"
                "    )\n"
            ),
            (
                "    head = offsets // DIM % HEADS\n"
                "    dim = offsets % DIM\n"
                "    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)\n"
                "    if FP4:\n"
                "        high = dim % 2 == 1\n"
                "        sf = (slot * HEADS + head) * (DIM // 16) + dim // 16\n"
                "        keys = dequant_compressed_kv_fp4(\n"
                "            tl.load(k + slot * SK0 + head * SK1 + dim // 2 * SK2, valid, 0),\n"
                "            high,\n"
                "            tl.load(k_scales + sf, valid, 0),\n"
                "        )\n"
                "        values = dequant_compressed_kv_fp4(\n"
                "            tl.load(v + slot * SV0 + head * SV1 + dim // 2 * SV2, valid, 0),\n"
                "            high,\n"
                "            tl.load(v_scales + sf, valid, 0),\n"
                "        )\n"
                "    else:\n"
                "        keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)\n"
                "        values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)\n"
                "    tl.store(packed_k + dst, keys.to(packed_k.dtype.element_ty), valid)\n"
                "    tl.store(packed_v + dst, values.to(packed_v.dtype.element_ty), valid)\n"
                "\n"
                "\n"
                "def pack_qsa_prefill_kv(\n"
                "    *,\n"
                "    k,\n"
                "    v,\n"
                "    req_to_token,\n"
                "    req_indices,\n"
                "    cu_k,\n"
                "    total_k,\n"
                "    max_k,\n"
                "    output_dtype=None,\n"
                "    k_scales=None,\n"
                "    v_scales=None,\n"
                "):\n"
                "    fp4 = k_scales is not None\n"
                "    heads, dim = k.shape[1:]\n"
                "    if fp4:\n"
                "        assert output_dtype is not None\n"
                "        assert k_scales.is_contiguous() and v_scales.is_contiguous()\n"
                "        dim *= 2\n"
                "    packed_k = torch.empty(\n"
                "        (total_k, heads, dim), dtype=output_dtype or k.dtype, device=k.device\n"
                "    )\n"
            ),
        ),
        (
            (
                "    _pack_qsa_prefill_kv[grid](\n"
                "        k,\n"
                "        v,\n"
                "        packed_k,\n"
                "        packed_v,\n"
                "        req_to_token,\n"
            ),
            (
                "    _pack_qsa_prefill_kv[grid](\n"
                "        k,\n"
                "        v,\n"
                "        k_scales if fp4 else k,\n"
                "        v_scales if fp4 else v,\n"
                "        packed_k,\n"
                "        packed_v,\n"
                "        req_to_token,\n"
            ),
        ),
        (
            (
                "        TOTAL_K=total_k,\n"
                "        BS=batch_size,\n"
                "        COMPACT=compact,\n"
                "    )\n"
                "    return packed_k, packed_v\n"
                "\n"
            ),
            (
                "        TOTAL_K=total_k,\n"
                "        BS=batch_size,\n"
                "        COMPACT=compact,\n"
                "        FP4=fp4,\n"
                "    )\n"
                "    return packed_k, packed_v\n"
                "\n"
            ),
        ),
        (
            ("def _compact_kv(\n" "    k,\n" "    v,\n" "    req_to_token,\n" "    req_indices,\n" "    indices,\n"),
            (
                "def _compact_kv(\n"
                "    k,\n"
                "    v,\n"
                "    k_scales,\n"
                "    v_scales,\n"
                "    req_to_token,\n"
                "    req_indices,\n"
                "    indices,\n"
            ),
        ),
        (
            (
                "    BLOCK_TOPK: tl.constexpr,\n"
                "    BLOCK_D: tl.constexpr,\n"
                "    ZERO_FILL: tl.constexpr,\n"
                "):\n"
                "    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n"
                "    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)\n"
            ),
            (
                "    BLOCK_TOPK: tl.constexpr,\n"
                "    BLOCK_D: tl.constexpr,\n"
                "    ZERO_FILL: tl.constexpr,\n"
                "    FP4: tl.constexpr,\n"
                "):\n"
                "    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n"
                "    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)\n"
            ),
        ),
        (
            (
                "    # without per-tensor k/v scales (see set_kv_buffer calls in\n"
                "    # qwen_sparse_attn_backend.py), so no scale is applied here either.\n"
                "    out_dtype = out_k.dtype.element_ty\n"
                "    tl.store(\n"
                "        out_k + dst,\n"
                "        tl.load(k + src, mask=load_mask, other=0.0).to(out_dtype),\n"
                "        mask=store_mask,\n"
                "    )\n"
                "    tl.store(\n"
                "        out_v + dst,\n"
                "        tl.load(v + src, mask=load_mask, other=0.0).to(out_dtype),\n"
                "        mask=store_mask,\n"
                "    )\n"
                "\n"
                "\n"
                "def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):\n"
            ),
            (
                "    # without per-tensor k/v scales (see set_kv_buffer calls in\n"
                "    # qwen_sparse_attn_backend.py), so no scale is applied here either.\n"
                "    out_dtype = out_k.dtype.element_ty\n"
                "    if FP4:\n"
                "        row = slots.to(tl.int64)[:, None] * heads + head\n"
                "        code = row * (dim // 2) + dims[None, :] // 2\n"
                "        sf = row * (dim // 16) + dims[None, :] // 16\n"
                "        high = dims[None, :] % 2 == 1\n"
                "        keys = dequant_compressed_kv_fp4(\n"
                "            tl.load(k + code, mask=load_mask, other=0),\n"
                "            high,\n"
                "            tl.load(k_scales + sf, mask=load_mask, other=0),\n"
                "        )\n"
                "        values = dequant_compressed_kv_fp4(\n"
                "            tl.load(v + code, mask=load_mask, other=0),\n"
                "            high,\n"
                "            tl.load(v_scales + sf, mask=load_mask, other=0),\n"
                "        )\n"
                "    else:\n"
                "        keys = tl.load(k + src, mask=load_mask, other=0.0)\n"
                "        values = tl.load(v + src, mask=load_mask, other=0.0)\n"
                "    tl.store(out_k + dst, keys.to(out_dtype), mask=store_mask)\n"
                "    tl.store(out_v + dst, values.to(out_dtype), mask=store_mask)\n"
                "\n"
                "\n"
                "def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):\n"
            ),
        ),
        (
            (
                "    batch,\n"
                "    topk,\n"
                "    zero_fill_cols: int = 0,\n"
                "):\n"
                '    """Gather the selected K/V rows into ``out_k``/``out_v``.\n'
                "\n"
            ),
            (
                "    batch,\n"
                "    topk,\n"
                "    zero_fill_cols: int = 0,\n"
                "    k_scales=None,\n"
                "    v_scales=None,\n"
                "):\n"
                '    """Gather the selected K/V rows into ``out_k``/``out_v``.\n'
                "\n"
            ),
        ),
        (
            (
                "    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a\n"
                "    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.\n"
                '    """\n'
                "    _, heads, dim = k.shape\n"
                "    block_topk = 16\n"
                "    zero_fill = zero_fill_cols > 0\n"
                "    num_cols = zero_fill_cols if zero_fill else topk\n"
                "    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](\n"
                "        k,\n"
                "        v,\n"
                "        req_to_token,\n"
                "        req_indices,\n"
                "        indices,\n"
            ),
            (
                "    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a\n"
                "    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.\n"
                '    """\n'
                "    fp4 = k_scales is not None\n"
                "    _, heads, dim = k.shape\n"
                "    if fp4:\n"
                "        assert k.is_contiguous() and v.is_contiguous()\n"
                "        assert k_scales.is_contiguous() and v_scales.is_contiguous()\n"
                "        dim *= 2\n"
                "    block_topk = 16\n"
                "    zero_fill = zero_fill_cols > 0\n"
                "    num_cols = zero_fill_cols if zero_fill else topk\n"
                "    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](\n"
                "        k,\n"
                "        v,\n"
                "        k_scales if fp4 else k,\n"
                "        v_scales if fp4 else v,\n"
                "        req_to_token,\n"
                "        req_indices,\n"
                "        indices,\n"
            ),
        ),
        (
            (
                "        BLOCK_TOPK=block_topk,\n"
                "        BLOCK_D=triton.next_power_of_2(dim),\n"
                "        ZERO_FILL=zero_fill,\n"
                "        num_warps=8,\n"
                "    )\n"
                "\n"
                "\n"
            ),
            (
                "        BLOCK_TOPK=block_topk,\n"
                "        BLOCK_D=triton.next_power_of_2(dim),\n"
                "        ZERO_FILL=zero_fill,\n"
                "        FP4=fp4,\n"
                "        num_warps=8,\n"
                "    )\n"
                "\n"
                "\n"
                "@triton.jit\n"
                "def _gather_fp4_kv_paged(\n"
                "    k,\n"
                "    v,\n"
                "    k_scales,\n"
                "    v_scales,\n"
                "    req_to_token,\n"
                "    req_indices,\n"
                "    indices,\n"
                "    seq_lens,\n"
                "    out_k,\n"
                "    out_v,\n"
                "    out_k_scales,\n"
                "    out_v_scales,\n"
                "    q,\n"
                "    out_q,\n"
                "    counts,\n"
                "    q_stride_b,\n"
                "    q_stride_h,\n"
                "    topk: tl.constexpr,\n"
                "    heads: tl.constexpr,\n"
                "    dim: tl.constexpr,\n"
                "    page: tl.constexpr,\n"
                "    stride: tl.constexpr,\n"
                "    req_stride: tl.constexpr,\n"
                "    idx_stride: tl.constexpr,\n"
                "    group: tl.constexpr,\n"
                "    BLOCK_TOPK: tl.constexpr,\n"
                "    BLOCK_COUNT: tl.constexpr,\n"
                "    BLOCK_GROUP: tl.constexpr,\n"
                "):\n"
                "    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n"
                "    length = tl.load(seq_lens + batch)\n"
                "    if block == 0:\n"
                "        if head == 0:\n"
                "            count = 0\n"
                "            for start in range(0, topk, BLOCK_COUNT):\n"
                "                count_cols = start + tl.arange(0, BLOCK_COUNT)\n"
                "                count_positions = tl.load(\n"
                "                    indices + batch * idx_stride + count_cols,\n"
                "                    mask=count_cols < topk,\n"
                "                    other=-1,\n"
                "                )\n"
                "                count_valid = (count_positions >= 0) & (count_positions < length)\n"
                "                count += tl.sum(count_valid.to(tl.int32), axis=0)\n"
                "            tl.store(counts + batch, count)\n"
                "        q_heads = head * group + tl.arange(0, BLOCK_GROUP)[:, None]\n"
                "        q_dims = tl.arange(0, dim)[None, :]\n"
                "        q_mask = q_heads < (head + 1) * group\n"
                "        q_values = tl.load(\n"
                "            q + batch.to(tl.int64) * q_stride_b + q_heads * q_stride_h + q_dims,\n"
                "            mask=q_mask,\n"
                "        )\n"
                "        tl.store(\n"
                "            out_q + (batch.to(tl.int64) * heads * group + q_heads) * dim + q_dims,\n"
                "            tl.clamp(q_values.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv),\n"
                "            mask=q_mask,\n"
                "        )\n"
                "    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)\n"
                "    req = tl.load(req_indices + batch)\n"
                "    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)\n"
                "    valid = (positions >= 0) & (positions < length)\n"
                "    slots = tl.load(\n"
                "        req_to_token + req * req_stride + tl.where(valid, positions, 0),\n"
                "        mask=valid,\n"
                "        other=0,\n"
                "    ).to(tl.int64)\n"
                "    src = (slots * heads + head)[:, None]\n"
                "    rows = batch.to(tl.int64) * stride + cols\n"
                "    token = rows % page\n"
                "    dst = (((rows // page) * heads + head) * page + token)[:, None]\n"
                "    load = valid[:, None]\n"
                "    store = (cols < stride)[:, None]\n"
                "\n"
                "    codes = tl.arange(0, dim // 2)[None, :]\n"
                "    tl.store(\n"
                "        out_k + dst * (dim // 2) + codes,\n"
                "        tl.load(k + src * (dim // 2) + codes, mask=load, other=0),\n"
                "        mask=store,\n"
                "    )\n"
                "    tl.store(\n"
                "        out_v + dst * (dim // 2) + codes,\n"
                "        tl.load(v + src * (dim // 2) + codes, mask=load, other=0),\n"
                "        mask=store,\n"
                "    )\n"
                "    blocks = tl.arange(0, dim // 16)[None, :]\n"
                "    tl.store(\n"
                "        out_k_scales + dst * (dim // 16) + blocks,\n"
                "        tl.load(k_scales + src * (dim // 16) + blocks, mask=load, other=0),\n"
                "        mask=store,\n"
                "    )\n"
                "    lane = (token % 4)[:, None]\n"
                "    tl.store(\n"
                "        out_v_scales + (dst - lane) * (dim // 16) + blocks * 4 + lane,\n"
                "        tl.load(v_scales + src * (dim // 16) + blocks, mask=load, other=0),\n"
                "        mask=store,\n"
                "    )\n"
                "\n"
                "\n"
                "def qwen_sparse_fp4_kv_gather_paged_triton(\n"
                "    k,\n"
                "    v,\n"
                "    k_scales,\n"
                "    v_scales,\n"
                "    req_to_token,\n"
                "    req_indices,\n"
                "    indices,\n"
                "    seq_lens,\n"
                "    out_k,\n"
                "    out_v,\n"
                "    out_k_scales,\n"
                "    out_v_scales,\n"
                "    q,\n"
                "    out_q,\n"
                "    counts,\n"
                "    batch,\n"
                "    topk,\n"
                "    stride,\n"
                "    page,\n"
                "):\n"
                "    _, heads, half_dim = k.shape\n"
                "    dim = half_dim * 2\n"
                "    group = q.shape[1] // heads\n"
                "    assert stride % page == 0 and page % 4 == 0\n"
                "    assert dim >= 64 and dim & (dim - 1) == 0\n"
                "    assert q.shape[1] == heads * group and q.shape[2] == dim and q.stride(2) == 1\n"
                "    assert out_q.is_contiguous() and out_q.dtype == torch.float8_e4m3fn\n"
                "    assert out_q.shape == q.shape and counts.dtype == torch.int32\n"
                "    assert q.shape[0] == batch and counts.shape[0] >= batch\n"
                "    for t in (k, v, k_scales, v_scales, out_k, out_v, out_k_scales, out_v_scales):\n"
                "        assert t.is_contiguous() and t.dtype == torch.uint8\n"
                "    block_topk = 16\n"
                "    _gather_fp4_kv_paged[(batch, heads, triton.cdiv(stride, block_topk))](\n"
                "        k,\n"
                "        v,\n"
                "        k_scales,\n"
                "        v_scales,\n"
                "        req_to_token,\n"
                "        req_indices,\n"
                "        indices,\n"
                "        seq_lens,\n"
                "        out_k,\n"
                "        out_v,\n"
                "        out_k_scales,\n"
                "        out_v_scales,\n"
                "        q,\n"
                "        out_q,\n"
                "        counts,\n"
                "        q.stride(0),\n"
                "        q.stride(1),\n"
                "        topk,\n"
                "        heads,\n"
                "        dim,\n"
                "        page,\n"
                "        stride,\n"
                "        req_to_token.stride(0),\n"
                "        indices.stride(0),\n"
                "        group,\n"
                "        BLOCK_TOPK=block_topk,\n"
                "        BLOCK_COUNT=min(triton.next_power_of_2(topk), 1024),\n"
                "        BLOCK_GROUP=max(triton.next_power_of_2(group), 2),\n"
                "        num_warps=4,\n"
                "    )\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                '    "pack_qsa_prefill_kv",\n'
                '    "qwen_sparse_fa2_cu_seqlens_triton",\n'
                '    "qwen_sparse_valid_counts_triton",\n'
                '    "qwen_sparse_kv_extraction_compact_triton",\n'
                '    "sparse_gqa_fwd_interface_triton",\n'
                '    "sparse_gqa_fwd_interface_triton_ck",\n'
            ),
            (
                '    "pack_qsa_prefill_kv",\n'
                '    "qwen_sparse_fa2_cu_seqlens_triton",\n'
                '    "qwen_sparse_valid_counts_triton",\n'
                '    "qwen_sparse_fp4_kv_gather_paged_triton",\n'
                '    "qwen_sparse_kv_extraction_compact_triton",\n'
                '    "sparse_gqa_fwd_interface_triton",\n'
                '    "sparse_gqa_fwd_interface_triton_ck",\n'
            ),
        ),
    ],
    "sglang/srt/layers/attention/qwen_sparse_attn_backend.py": [
        (
            (
                "import torch\n"
                "import torch.nn.functional as F\n"
                "\n"
                "from sglang.srt.layers.attention.base_attn_backend import AttentionBackend\n"
                "from sglang.srt.layers.attention.kv_shard_hooks import (\n"
                "    get_kv_shard_pool,\n"
            ),
            (
                "import torch\n"
                "import torch.nn.functional as F\n"
                "\n"
                "from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul\n"
                "from sglang.srt.environ import envs\n"
                "from sglang.srt.layers.attention.base_attn_backend import AttentionBackend\n"
                "from sglang.srt.layers.attention.kv_shard_hooks import (\n"
                "    get_kv_shard_pool,\n"
            ),
        ),
        (
            (
                "from sglang.srt.layers.attention.qsa.sparse_attn import (\n"
                "    pack_qsa_prefill_kv,\n"
                "    qwen_sparse_fa2_cu_seqlens_triton,\n"
                "    qwen_sparse_kv_extraction_compact_triton,\n"
                "    qwen_sparse_valid_counts_triton,\n"
                "    sparse_gqa_fwd_interface_triton,\n"
            ),
            (
                "from sglang.srt.layers.attention.qsa.sparse_attn import (\n"
                "    pack_qsa_prefill_kv,\n"
                "    qwen_sparse_fa2_cu_seqlens_triton,\n"
                "    qwen_sparse_fp4_kv_gather_paged_triton,\n"
                "    qwen_sparse_kv_extraction_compact_triton,\n"
                "    qwen_sparse_valid_counts_triton,\n"
                "    sparse_gqa_fwd_interface_triton,\n"
            ),
        ),
        (
            (
                "    cp_materialize_global_token_order,\n"
                "    get_cp_strategy,\n"
                "    is_cp_active,\n"
                ")\n"
                "from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool\n"
                "from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin\n"
            ),
            (
                "    cp_materialize_global_token_order,\n"
                "    get_cp_strategy,\n"
                "    is_cp_active,\n"
                ")\n"
                "from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (\n"
                "    FP4E4M3Block16KVCacheMethod,\n"
                ")\n"
                "from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool\n"
                "from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin\n"
            ),
        ),
        (
            (
                "\n"
                "\n"
                "@lru_cache(maxsize=1)\n"
                "def _resolve_flash_attn_varlen_func():\n"
                "    from sglang.srt.utils import is_hip, is_sm121\n"
                "\n"
                "    if is_sm121():\n"
                "        from sglang.kernels.ops.attention import qwen38_qsa_sm121_varlen\n"
                "\n"
                "        return qwen38_qsa_sm121_varlen\n"
                "    if is_hip():\n"
                "        # ROCm ships neither flash_attn (FA2) nor the FA4 CuTe kernels; aiter provides an\n"
                "        # FA2-compatible varlen kernel (CK) with the same call signature. Fall\n"
            ),
            (
                "\n"
                "\n"
                "@lru_cache(maxsize=1)\n"
                "def _sm120_fp4_sparse_decode():\n"
                '    """SM120 reads the selected KV (FP4 or BF16 pool) in place instead of gathering a copy."""\n'
                "    return is_sm120()\n"
                "\n"
                "\n"
                "@lru_cache(maxsize=1)\n"
                "def _native_fp4_sparse_decode():\n"
                "    return envs.SGLANG_QSA_FP4_KV_NATIVE_DECODE.get()\n"
                "\n"
                "\n"
                "def _resolve_default_flash_attn_varlen_func():\n"
                "    from sglang.srt.utils import is_hip\n"
                "\n"
                "    if is_hip():\n"
                "        # ROCm ships neither flash_attn (FA2) nor the FA4 CuTe kernels; aiter provides an\n"
                "        # FA2-compatible varlen kernel (CK) with the same call signature. Fall\n"
            ),
        ),
        (
            (
                '            "QSA decode requires flash_attn (FA2), the vendored FA4 CuTe kernels, "\n'
                '            "or aiter (ROCm) for its packed varlen fallback."\n'
                "        ) from exc\n"
                "\n"
                "\n"
                "def _gather_cp_kv(\n"
            ),
            (
                '            "QSA decode requires flash_attn (FA2), the vendored FA4 CuTe kernels, "\n'
                '            "or aiter (ROCm) for its packed varlen fallback."\n'
                "        ) from exc\n"
                "\n"
                "\n"
                "@lru_cache(maxsize=1)\n"
                "def _resolve_flash_attn_varlen_func():\n"
                "    from sglang.srt.utils import is_sm121\n"
                "\n"
                "    if is_sm121():\n"
                "        from sglang.kernels.ops.attention import (\n"
                "            can_use_kda_qwen38_qsa_sm121,\n"
                "            qwen38_qsa_sm121_varlen,\n"
                "        )\n"
                "\n"
                "        fallback = None\n"
                "\n"
                "        def sm121_varlen_func(*args, **kwargs):\n"
                "            nonlocal fallback\n"
                '            q = kwargs["q"] if "q" in kwargs else args[0]\n'
                '            k = kwargs["k"] if "k" in kwargs else args[1]\n'
                '            v = kwargs["v"] if "v" in kwargs else args[2]\n'
                "            cu_seqlens_q = (\n"
                '                kwargs["cu_seqlens_q"] if "cu_seqlens_q" in kwargs else args[3]\n'
                "            )\n"
                "            cu_seqlens_k = (\n"
                '                kwargs["cu_seqlens_k"] if "cu_seqlens_k" in kwargs else args[4]\n'
                "            )\n"
                '            max_seqlen_q = kwargs.get("max_seqlen_q", 1)\n'
                '            max_seqlen_k = kwargs.get("max_seqlen_k", 0)\n'
                "            if max_seqlen_q == 1 and can_use_kda_qwen38_qsa_sm121(\n"
                "                q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_k\n"
                "            ):\n"
                "                return qwen38_qsa_sm121_varlen(*args, **kwargs)\n"
                "            if fallback is None:\n"
                "                fallback = _resolve_default_flash_attn_varlen_func()\n"
                "            return fallback(*args, **kwargs)\n"
                "\n"
                "        return sm121_varlen_func\n"
                "    return _resolve_default_flash_attn_varlen_func()\n"
                "\n"
                "\n"
                "def _gather_cp_kv(\n"
            ),
        ),
        (
            (
                "    v: Tuple[torch.Tensor, ...]\n"
                "    compressed_k: Tuple[torch.Tensor, ...]  # slot = token slot // compress_ratio\n"
                "    key_state: Tuple[torch.Tensor, ...]  # pending raw-key ring\n"
                "    rope_positions: torch.Tensor  # [request slots * ratio, 3] of the pending keys\n"
                "    compress_ratio: int\n"
                "    compressed_page_size: int\n"
                "    token_topk: int\n"
            ),
            (
                "    v: Tuple[torch.Tensor, ...]\n"
                "    compressed_k: Tuple[torch.Tensor, ...]  # slot = token slot // compress_ratio\n"
                "    key_state: Tuple[torch.Tensor, ...]  # pending raw-key ring\n"
                "    rope_positions: torch.Tensor  # [request slots * ring, 3] of the pending keys\n"
                "    compress_ratio: int\n"
                "    compressed_page_size: int\n"
                "    token_topk: int\n"
            ),
        ),
        (
            (
                "        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()\n"
                "\n"
                "    def _require_chain_speculation(self, forward_mode, spec_info) -> None:\n"
                "        if forward_mode is None or not forward_mode.is_target_verify():\n"
                "            return\n"
                '        if int(getattr(spec_info, "topk", 1) or 1) != 1:\n'
                "            raise NotImplementedError(\n"
                '                "Qwen QSA target verification supports only speculative_eagle_topk=1"\n'
                "            )\n"
                '        draft_tokens = int(getattr(spec_info, "draft_token_num", 0) or 0)\n'
                "        if draft_tokens > self.compress_ratio:\n"
                "            # The pending-group ring keys state by position % ratio; a verify\n"
                "            # window wider than the ratio would collide within one forward.\n"
                "            raise NotImplementedError(\n"
                '                "Qwen QSA requires speculative_num_draft_tokens <= the QSA "\n'
                '                f"compress ratio ({self.compress_ratio}): the pending "\n'
                '                f"index-key ring holds one group; got {draft_tokens}"\n'
                "            )\n"
                "\n"
                "    @staticmethod\n"
            ),
            (
                "        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()\n"
                "\n"
                "    def _require_chain_speculation(self, forward_mode, spec_info) -> None:\n"
                "        if forward_mode is None:\n"
                "            return\n"
                "        if forward_mode.is_target_verify():\n"
                '            if int(getattr(spec_info, "topk", 1) or 1) != 1:\n'
                "                raise NotImplementedError(\n"
                '                    "Qwen QSA target verification supports only speculative_eagle_topk=1"\n'
                "                )\n"
                '            rows = int(getattr(spec_info, "draft_token_num", 0) or 0)\n'
                "        elif forward_mode.is_draft_extend_v2():\n"
                '            rows = int(getattr(spec_info, "num_tokens_per_req", 0) or 0)\n'
                "        else:\n"
                "            return\n"
                "        ring_size = self.token_to_kv_pool.qsa_ring_size\n"
                "        # Ring must fit max uncompressed tokens (compress_ratio - 1) + draft rows.\n"
                "        if self.compress_ratio + rows - 1 > ring_size:\n"
                "            raise NotImplementedError(\n"
                '                f"Qwen QSA {forward_mode.name} of {rows} rows per request needs "\n'
                '                "a pending index-key ring of at least "\n'
                '                f"{self.compress_ratio + rows - 1} slots, but it has {ring_size} "\n'
                '                "(sized at startup from --speculative-num-draft-tokens)"\n'
                "            )\n"
                "\n"
                "    @staticmethod\n"
            ),
        ),
        (
            (
                "                sequence_lengths=sequence_lengths,\n"
                "                logical_positions=ring_logical_positions,\n"
                "                compress_ratio=self.compress_ratio,\n"
                "                is_extend=group_member_rows is not None,\n"
                "            )\n"
                "            if write_locs.numel():\n"
            ),
            (
                "                sequence_lengths=sequence_lengths,\n"
                "                logical_positions=ring_logical_positions,\n"
                "                compress_ratio=self.compress_ratio,\n"
                "                ring_size=self.token_to_kv_pool.qsa_ring_size,\n"
                "                is_extend=group_member_rows is not None,\n"
                "            )\n"
                "            if write_locs.numel():\n"
            ),
        ),
        (
            (
                "                        group_end_positions=group_positions.long(),\n"
                "                        sequence_ids=group_sequence_ids.long(),\n"
                "                        compress_ratio=self.compress_ratio,\n"
                "                    )\n"
                "        indexer_metadata = QSAIndexerMetadata(\n"
                "            sequence_lengths=sequence_lengths,\n"
            ),
            (
                "                        group_end_positions=group_positions.long(),\n"
                "                        sequence_ids=group_sequence_ids.long(),\n"
                "                        compress_ratio=self.compress_ratio,\n"
                "                        ring_size=self.token_to_kv_pool.qsa_ring_size,\n"
                "                    )\n"
                "        indexer_metadata = QSAIndexerMetadata(\n"
                "            sequence_lengths=sequence_lengths,\n"
            ),
        ),
        (
            (
                "        forward_mode,\n"
                "        spec_info,\n"
                "    ) -> None:\n"
                "        self._require_chain_speculation(forward_mode, spec_info)\n"
                "        if self.token_to_kv_pool is None:\n"
                '            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)\n'
                "            self._fused_kv_pool_eligible = self._supports_fused_kv_pool(\n"
            ),
            (
                "        forward_mode,\n"
                "        spec_info,\n"
                "    ) -> None:\n"
                "        if self.token_to_kv_pool is None:\n"
                '            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)\n'
                "            self._fused_kv_pool_eligible = self._supports_fused_kv_pool(\n"
            ),
        ),
        (
            (
                "            self.req_to_token_pool = req_pool\n"
                "        if self._graph_seq_lens is None or self.token_to_kv_pool is None:\n"
                '            raise RuntimeError("QSA CUDA graph state is not initialized")\n'
                "        pool = self.token_to_kv_pool\n"
                "        speculative_paged = self._is_speculative_paged_mode(forward_mode)\n"
                "        metadata_rows = num_tokens if speculative_paged else bs\n"
            ),
            (
                "            self.req_to_token_pool = req_pool\n"
                "        if self._graph_seq_lens is None or self.token_to_kv_pool is None:\n"
                '            raise RuntimeError("QSA CUDA graph state is not initialized")\n'
                "        self._require_chain_speculation(forward_mode, spec_info)\n"
                "        pool = self.token_to_kv_pool\n"
                "        speculative_paged = self._is_speculative_paged_mode(forward_mode)\n"
                "        metadata_rows = num_tokens if speculative_paged else bs\n"
            ),
        ),
        (
            (
                "                sequence_lengths=metadata.sequence_lengths,\n"
                "                logical_positions=current_positions,\n"
                "                compress_ratio=ratio,\n"
                "                is_extend=False,\n"
                "            )\n"
                "        )\n"
            ),
            (
                "                sequence_lengths=metadata.sequence_lengths,\n"
                "                logical_positions=current_positions,\n"
                "                compress_ratio=ratio,\n"
                "                ring_size=pool.qsa_ring_size,\n"
                "                is_extend=False,\n"
                "            )\n"
                "        )\n"
            ),
        ),
        (
            (
                "                group_end_positions=current_positions,\n"
                "                sequence_ids=metadata.token_to_batch_idx.long(),\n"
                "                compress_ratio=ratio,\n"
                "            ).to(torch.int32)\n"
                "        )\n"
                "\n"
            ),
            (
                "                group_end_positions=current_positions,\n"
                "                sequence_ids=metadata.token_to_batch_idx.long(),\n"
                "                compress_ratio=ratio,\n"
                "                ring_size=pool.qsa_ring_size,\n"
                "            ).to(torch.int32)\n"
                "        )\n"
                "\n"
            ),
        ),
        (
            (
                "            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)\n"
                "        )\n"
                "\n"
                "    def _can_defer_block_expansion(self, forward_mode):\n"
                "        return (\n"
                "            self._fused_kv_pool_eligible\n"
            ),
            (
                "            and storage.dtype in (torch.bfloat16, torch.float8_e4m3fn)\n"
                "        )\n"
                "\n"
                "    def _fp4_kv(self, layer_id):\n"
                "        kv = self.token_to_kv_pool.layer_router.read(layer_id)\n"
                "        if not isinstance(\n"
                '            getattr(kv.view, "quant_method", None), FP4E4M3Block16KVCacheMethod\n'
                "        ):\n"
                "            return None\n"
                "        k, v, k_scales, v_scales = kv.view.get_raw_kv_buffer(kv.view_layer_id)\n"
                "        return k, v, (k_scales.view(torch.uint8), v_scales.view(torch.uint8))\n"
                "\n"
                "    def _can_defer_block_expansion(self, forward_mode):\n"
                "        return (\n"
                "            self._fused_kv_pool_eligible\n"
            ),
        ),
        (
            (
                "            new_kv=(k, v, loc, width),\n"
                "        )\n"
                "\n"
                "    def forward_extend(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
            ),
            (
                "            new_kv=(k, v, loc, width),\n"
                "        )\n"
                "\n"
                "    @staticmethod\n"
                "    def _finish_output(output, dtype, output_gate):\n"
                "        if output_gate is None:\n"
                "            return output.to(dtype)\n"
                "        return fused_sigmoid_mul(output, output_gate, inplace=output.dtype == dtype)\n"
                "\n"
                "    def forward_extend(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
                "        v: torch.Tensor,\n"
                "        layer,\n"
                "        forward_batch,\n"
                "        save_kv_cache: bool = True,\n"
                "        topk_indices: Optional[torch.Tensor] = None,\n"
                "        output_gate: Optional[torch.Tensor] = None,\n"
                "        **kwargs,\n"
                "    ) -> torch.Tensor:\n"
                "        output = self._forward_extend(\n"
                "            q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs\n"
                "        )\n"
                "        return self._finish_output(output, q.dtype, output_gate)\n"
                "\n"
                "    def _forward_extend(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
            ),
        ),
        (
            (
                "            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),\n"
                "            (1, 0),\n"
                "        ).contiguous()\n"
                "        if not any(prefix_lens):\n"
                "            output = sparse_gqa_fwd_interface_triton(\n"
                "                q.contiguous(),\n"
                "                k[:num_valid_rows].contiguous(),\n"
            ),
            (
                "            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),\n"
                "            (1, 0),\n"
                "        ).contiguous()\n"
                "        fp4_kv = self._fp4_kv(layer.layer_id)\n"
                "        if fp4_kv is not None and not save_kv_cache:\n"
                '            raise NotImplementedError("FP4 QSA KV is read back from the cache")\n'
                "        if not any(prefix_lens) and fp4_kv is None:\n"
                "            output = sparse_gqa_fwd_interface_triton(\n"
                "                q.contiguous(),\n"
                "                k[:num_valid_rows].contiguous(),\n"
            ),
        ),
        (
            (
                "            req_indices = torch.arange(\n"
                "                req_to_token.shape[0], dtype=req_indices.dtype, device=q.device\n"
                "            )\n"
                "        packed_k, packed_v = pack_qsa_prefill_kv(\n"
                "            k=pool.layer_router.read(layer.layer_id).key(),\n"
                "            v=pool.layer_router.read(layer.layer_id).value(),\n"
                "            req_to_token=req_to_token,\n"
                "            req_indices=req_indices,\n"
                "            cu_k=cu_seqlens_k,\n"
                "            total_k=sum(sequence_lens),\n"
                "            max_k=max(sequence_lens, default=1),\n"
                "            output_dtype=q.dtype,\n"
                "        )\n"
                "        output = sparse_gqa_fwd_interface_triton_ck(\n"
                "            q.contiguous(),\n"
            ),
            (
                "            req_indices = torch.arange(\n"
                "                req_to_token.shape[0], dtype=req_indices.dtype, device=q.device\n"
                "            )\n"
                "        if fp4_kv is None:\n"
                "            k_cache = pool.layer_router.read(layer.layer_id).key()\n"
                "            v_cache = pool.layer_router.read(layer.layer_id).value()\n"
                "            kv_scales = (None, None)\n"
                "        else:\n"
                "            k_cache, v_cache, kv_scales = fp4_kv\n"
                "        packed_k, packed_v = pack_qsa_prefill_kv(\n"
                "            k=k_cache,\n"
                "            v=v_cache,\n"
                "            req_to_token=req_to_token,\n"
                "            req_indices=req_indices,\n"
                "            cu_k=cu_seqlens_k,\n"
                "            total_k=sum(sequence_lens),\n"
                "            max_k=max(sequence_lens, default=1),\n"
                "            output_dtype=q.dtype,\n"
                "            k_scales=kv_scales[0],\n"
                "            v_scales=kv_scales[1],\n"
                "        )\n"
                "        output = sparse_gqa_fwd_interface_triton_ck(\n"
                "            q.contiguous(),\n"
            ),
        ),
        (
            (
                "        topk_indices: torch.Tensor,\n"
                "        trtllm_decode,\n"
                "        new_kv=None,\n"
                "    ) -> torch.Tensor:\n"
                '        """Pack selected KV at page-aligned row strides for FlashInfer\'s paged decode,\n'
                '        driven by a static arange block table and the per-row valid counts."""\n'
            ),
            (
                "        topk_indices: torch.Tensor,\n"
                "        trtllm_decode,\n"
                "        new_kv=None,\n"
                "        kv_scales=None,\n"
                "    ) -> torch.Tensor:\n"
                '        """Pack selected KV at page-aligned row strides for FlashInfer\'s paged decode,\n'
                '        driven by a static arange block table and the per-row valid counts."""\n'
            ),
        ),
        (
            (
                "            if k_buffer.dtype == torch.float8_e4m3fn and is_sm100_supported()\n"
                "            else q.dtype\n"
                "        )\n"
                "        packed_k, packed_v = self._get_fa2_scratch(\n"
                "            max(capacity_rows, batch) * stride,\n"
                "            k_buffer.shape[1],\n"
                "            k_buffer.shape[2],\n"
                "            packed_dtype,\n"
                "            k_buffer.device,\n"
                "        )\n"
                "        if new_kv is not None:\n"
                "            k, v, loc, width = new_kv\n"
                "            row_requests = metadata.row_req_pool_indices\n"
                "            if row_requests is None:\n"
                "                row_requests = forward_batch.req_pool_indices\n"
                "            fused_kv_prepare(\n"
                "                k_buffer,\n"
                "                v_buffer,\n"
            ),
            (
                "            if k_buffer.dtype == torch.float8_e4m3fn and is_sm100_supported()\n"
                "            else q.dtype\n"
                "        )\n"
                "        num_kv_heads = k_buffer.shape[1]\n"
                "        head_dim = k_buffer.shape[2] * (1 if kv_scales is None else 2)\n"
                "        native_fp4 = (\n"
                "            kv_scales is not None\n"
                "            and is_sm100_supported()\n"
                "            and _native_fp4_sparse_decode()\n"
                "        )\n"
                "        row_requests = metadata.row_req_pool_indices\n"
                "        if row_requests is None:\n"
                "            row_requests = forward_batch.req_pool_indices\n"
                "        scratch_rows = max(capacity_rows, batch) * stride\n"
                "        if native_fp4:\n"
                "            packed_k, packed_v = self._get_fa2_scratch(\n"
                "                scratch_rows, num_kv_heads, head_dim // 2, torch.uint8, device\n"
                "            )\n"
                "            packed_k_scales, packed_v_scales = self._get_fa2_scratch(\n"
                "                scratch_rows, num_kv_heads, head_dim // 16, torch.uint8, device\n"
                "            )\n"
                "        else:\n"
                "            packed_k, packed_v = self._get_fa2_scratch(\n"
                "                scratch_rows, num_kv_heads, head_dim, packed_dtype, device\n"
                "            )\n"
                "        if native_fp4:\n"
                "            assert new_kv is None\n"
                "            query = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=device)\n"
                "            qwen_sparse_fp4_kv_gather_paged_triton(\n"
                "                k_buffer,\n"
                "                v_buffer,\n"
                "                kv_scales[0],\n"
                "                kv_scales[1],\n"
                "                self.req_to_token_pool.req_to_token,\n"
                "                row_requests,\n"
                "                topk_indices,\n"
                "                sequence_lens,\n"
                "                packed_k,\n"
                "                packed_v,\n"
                "                packed_k_scales,\n"
                "                packed_v_scales,\n"
                "                q,\n"
                "                query,\n"
                "                valid_counts,\n"
                "                batch,\n"
                "                topk,\n"
                "                stride,\n"
                "                page,\n"
                "            )\n"
                "        elif new_kv is not None:\n"
                "            k, v, loc, width = new_kv\n"
                "            fused_kv_prepare(\n"
                "                k_buffer,\n"
                "                v_buffer,\n"
            ),
        ),
        (
            (
                "                k_buffer,\n"
                "                v_buffer,\n"
                "                self.req_to_token_pool.req_to_token,\n"
                "                (\n"
                "                    metadata.row_req_pool_indices\n"
                "                    if metadata.row_req_pool_indices is not None\n"
                "                    else forward_batch.req_pool_indices\n"
                "                ),\n"
                "                topk_indices,\n"
                "                sequence_lens,\n"
                "                cu_strided,\n"
            ),
            (
                "                k_buffer,\n"
                "                v_buffer,\n"
                "                self.req_to_token_pool.req_to_token,\n"
                "                row_requests,\n"
                "                topk_indices,\n"
                "                sequence_lens,\n"
                "                cu_strided,\n"
            ),
        ),
        (
            (
                "                batch,\n"
                "                topk,\n"
                "                zero_fill_cols=stride,\n"
                "            )\n"
                "        num_kv_heads = k_buffer.shape[1]\n"
                "        head_dim = k_buffer.shape[2]\n"
                "        kc = (\n"
                "            packed_k[: batch * stride]\n"
                "            .view(-1, page, num_kv_heads, head_dim)\n"
                "            .permute(0, 2, 1, 3)\n"
                "        )\n"
                "        vc = (\n"
                "            packed_v[: batch * stride]\n"
                "            .view(-1, page, num_kv_heads, head_dim)\n"
                "            .permute(0, 2, 1, 3)\n"
                "        )\n"
                "        if self._trtllm_workspace is None:\n"
                "            self._trtllm_workspace = torch.zeros(\n"
                "                128 * 1024 * 1024, dtype=torch.uint8, device=device\n"
            ),
            (
                "                batch,\n"
                "                topk,\n"
                "                zero_fill_cols=stride,\n"
                "                k_scales=None if kv_scales is None else kv_scales[0],\n"
                "                v_scales=None if kv_scales is None else kv_scales[1],\n"
                "            )\n"
                "        if native_fp4:\n"
                "\n"
                "            def paged(packed):\n"
                "                return packed[: batch * stride].view(\n"
                "                    -1, num_kv_heads, page, packed.shape[-1]\n"
                "                )\n"
                "\n"
                "            kc, vc = paged(packed_k), paged(packed_v)\n"
                "            kv_cache_sf = (\n"
                "                paged(packed_k_scales).view(torch.float8_e4m3fn),\n"
                "                paged(packed_v_scales).view(torch.float8_e4m3fn),\n"
                "            )\n"
                "        else:\n"
                "            kc = (\n"
                "                packed_k[: batch * stride]\n"
                "                .view(-1, page, num_kv_heads, head_dim)\n"
                "                .permute(0, 2, 1, 3)\n"
                "            )\n"
                "            vc = (\n"
                "                packed_v[: batch * stride]\n"
                "                .view(-1, page, num_kv_heads, head_dim)\n"
                "                .permute(0, 2, 1, 3)\n"
                "            )\n"
                "            kv_cache_sf = None\n"
                "            query = q.contiguous()\n"
                "        if self._trtllm_workspace is None:\n"
                "            self._trtllm_workspace = torch.zeros(\n"
                "                128 * 1024 * 1024, dtype=torch.uint8, device=device\n"
            ),
        ),
        (
            (
                "                size, dtype=torch.uint8, device=device\n"
                "            )\n"
                "        output = trtllm_decode(\n"
                "            query=q.contiguous(),\n"
                "            kv_cache=(kc, vc),\n"
                "            workspace_buffer=self._trtllm_workspace,\n"
                "            block_tables=block_tables,\n"
            ),
            (
                "                size, dtype=torch.uint8, device=device\n"
                "            )\n"
                "        output = trtllm_decode(\n"
                "            query=query,\n"
                "            kv_cache=(kc, vc),\n"
                "            workspace_buffer=self._trtllm_workspace,\n"
                "            block_tables=block_tables,\n"
            ),
        ),
        (
            (
                "            max_seq_len=stride,\n"
                "            bmm1_scale=layer.scaling,\n"
                "            bmm2_scale=1.0,\n"
                "            multi_ctas_kv_counter_buffer=self._trtllm_counters[key],\n"
                "        )\n"
                "        return output.reshape(q.shape[0], -1)\n"
                "\n"
                "    def forward_decode(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
            ),
            (
                "            max_seq_len=stride,\n"
                "            bmm1_scale=layer.scaling,\n"
                "            bmm2_scale=1.0,\n"
                "            out_dtype=torch.float8_e4m3fn if native_fp4 else None,\n"
                "            kv_cache_sf=kv_cache_sf,\n"
                "            multi_ctas_kv_counter_buffer=self._trtllm_counters[key],\n"
                "        )\n"
                "        return output.reshape(q.shape[0], -1)\n"
                "\n"
                "    def forward_decode(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
                "        v: torch.Tensor,\n"
                "        layer,\n"
                "        forward_batch,\n"
                "        save_kv_cache: bool = True,\n"
                "        topk_indices: Optional[torch.Tensor] = None,\n"
                "        output_gate: Optional[torch.Tensor] = None,\n"
                "        **kwargs,\n"
                "    ) -> torch.Tensor:\n"
                "        output = self._forward_decode(\n"
                "            q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs\n"
                "        )\n"
                "        return self._finish_output(output, q.dtype, output_gate)\n"
                "\n"
                "    def _forward_decode(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        k: torch.Tensor,\n"
            ),
        ),
        (
            (
                "        topk_indices: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        pool = self.token_to_kv_pool\n"
                "        k_buffer = pool.layer_router.read(layer.layer_id).key()\n"
                "        v_buffer = pool.layer_router.read(layer.layer_id).value()\n"
                "        metadata = self._resolve_metadata(forward_batch)\n"
                "        topk_indices = self._expand_block_indices(topk_indices, metadata)\n"
                "        if _is_npu or not q.is_cuda:\n"
            ),
            (
                "        topk_indices: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        pool = self.token_to_kv_pool\n"
                "        fp4_kv = self._fp4_kv(layer.layer_id)\n"
                "        if fp4_kv is None:\n"
                "            k_buffer = pool.layer_router.read(layer.layer_id).key()\n"
                "            v_buffer = pool.layer_router.read(layer.layer_id).value()\n"
                "            kv_scales = None\n"
                "        else:\n"
                "            k_buffer, v_buffer, kv_scales = fp4_kv\n"
                "        metadata = self._resolve_metadata(forward_batch)\n"
                "        topk_indices = self._expand_block_indices(topk_indices, metadata)\n"
                "        if _is_npu or not q.is_cuda:\n"
            ),
        ),
        (
            (
                "            return output.reshape(q.shape[0], -1)\n"
                "\n"
                "        topk_indices = topk_indices.to(torch.int32).contiguous()\n"
                "        trtllm_decode = _resolve_trtllm_sparse_decode()\n"
                "        if trtllm_decode is not None:\n"
                "            return self._forward_trtllm_sparse(\n"
            ),
            (
                "            return output.reshape(q.shape[0], -1)\n"
                "\n"
                "        topk_indices = topk_indices.to(torch.int32).contiguous()\n"
                "        if (\n"
                "            _sm120_fp4_sparse_decode()\n"
                "            and q.dtype == torch.bfloat16\n"
                "            # FP4 pools are token-major; a BF16 pool may also be HND [pages, heads, page, D].\n"
                "            and (k_buffer.dim() == 3 or (kv_scales is None and k_buffer.dim() == 4))\n"
                "            and (\n"
                "                kv_scales is not None\n"
                "                or (k_buffer.dtype == torch.bfloat16 and k_buffer.shape[-1] == 256)\n"
                "            )\n"
                "        ):\n"
                "            from sglang.kernels.ops.attention.qsa_fp4_sparse_decode import (\n"
                "                qsa_fp4_sparse_decode,\n"
                "            )\n"
                "            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n"
                "\n"
                "            row_requests = metadata.row_req_pool_indices\n"
                "            if row_requests is None:\n"
                "                row_requests = forward_batch.req_pool_indices\n"
                "            output = qsa_fp4_sparse_decode(\n"
                "                q.contiguous(),\n"
                "                k_buffer,\n"
                "                v_buffer,\n"
                "                None if kv_scales is None else kv_scales[0],\n"
                "                None if kv_scales is None else kv_scales[1],\n"
                "                self.req_to_token_pool.req_to_token,\n"
                "                row_requests,\n"
                "                topk_indices,\n"
                "                metadata.sequence_lengths,\n"
                "                layer.scaling,\n"
                "                batch_invariant=is_batch_invariant_mode_enabled(),\n"
                "            )\n"
                "            return output.reshape(q.shape[0], -1)\n"
                "        trtllm_decode = _resolve_trtllm_sparse_decode()\n"
                "        if trtllm_decode is not None:\n"
                "            return self._forward_trtllm_sparse(\n"
            ),
        ),
        (
            (
                "                metadata,\n"
                "                topk_indices,\n"
                "                trtllm_decode,\n"
                "            )\n"
                "\n"
                "        batch, topk = topk_indices.shape\n"
            ),
            (
                "                metadata,\n"
                "                topk_indices,\n"
                "                trtllm_decode,\n"
                "                kv_scales=kv_scales,\n"
                "            )\n"
                "\n"
                "        batch, topk = topk_indices.shape\n"
            ),
        ),
        (
            (
                "        packed_k, packed_v = self._get_fa2_scratch(\n"
                "            scratch_capacity,\n"
                "            k_buffer.shape[1],\n"
                "            k_buffer.shape[2],\n"
                "            q.dtype,\n"
                "            k_buffer.device,\n"
                "        )\n"
            ),
            (
                "        packed_k, packed_v = self._get_fa2_scratch(\n"
                "            scratch_capacity,\n"
                "            k_buffer.shape[1],\n"
                "            k_buffer.shape[2] * (1 if kv_scales is None else 2),\n"
                "            q.dtype,\n"
                "            k_buffer.device,\n"
                "        )\n"
            ),
        ),
        (
            (
                "            packed_v,\n"
                "            batch,\n"
                "            topk,\n"
                "        )\n"
                "        if is_hip():\n"
                "            relative_indices = torch.arange(\n"
            ),
            (
                "            packed_v,\n"
                "            batch,\n"
                "            topk,\n"
                "            k_scales=None if kv_scales is None else kv_scales[0],\n"
                "            v_scales=None if kv_scales is None else kv_scales[1],\n"
                "        )\n"
                "        if is_hip():\n"
                "            relative_indices = torch.arange(\n"
            ),
        ),
    ],
    "sglang/srt/layers/moe/paged_experts/disk_tier.py": [
        (
            (
                "        self.budget_measured = False\n"
                "        # None: every expert fits (pinned, as without the tier).\n"
                "        self.budget_bytes: Optional[int] = None\n"
                "        # When every expert fits: the memory that was compared with the first layer's\n"
                "        # estimate, and what the layers pinned so far (layers of other formats can be larger).\n"
                "        self.fits_bytes: Optional[int] = None\n"
                "        self.pinned_bytes = 0\n"
                "        self.token_routed = 0  # leading layers that keep every expert in host memory\n"
            ),
            (
                "        self.budget_measured = False\n"
                "        # None: every expert fits (pinned, as without the tier).\n"
                "        self.budget_bytes: Optional[int] = None\n"
                "        # When all experts must stay in host memory: the limit for all layers together,\n"
                "        # and the bytes reserved so far (target and draft can have different formats).\n"
                "        self.fits_bytes: Optional[int] = None\n"
                "        self.pinned_bytes = 0\n"
                "        self.token_routed = 0  # leading layers that keep every expert in host memory\n"
            ),
        ),
        (
            (
                "    experts follow the token sequence, not the hidden state, so a share of host rows misses\n"
                "    about as often as random access (DeepSeek-V4-Flash: 3 reads per token in each of these\n"
                '    layers, 0.3-1 in the others)."""\n'
                "    from sglang.srt.runtime_context import process_model_config\n"
                "\n"
                "    model = current_model()\n"
                "    num_layers = process_model_config().num_hidden_layers\n"
                "    per_expert = sum(\n"
                "        math.prod(shape) * dtype.itemsize for shape, dtype in layout.values()\n"
                "    )\n"
                "    need = num_experts * per_expert * num_layers\n"
                "    if not model.budget_measured:\n"
                "        model.budget_measured = True\n"
                "        model.budget_bytes = host_memory_budget_bytes(need)\n"
                "        full = token_routed_layers() * num_experts * per_expert\n"
                "        if model.budget_bytes is not None and 0 < full <= model.budget_bytes // 2:\n"
                "            model.token_routed = token_routed_layers()\n"
                "    if model.budget_bytes is None:\n"
                "        # Every expert fits, judged from the first layer's size: a later layer of another\n"
                "        # format (e.g. bf16 experts a quantization leaves out) must not pin past it.\n"
                "        model.pinned_bytes += num_experts * per_expert\n"
                "        if model.fits_bytes is not None and model.pinned_bytes > model.fits_bytes:\n"
                "            raise RuntimeError(\n"
                '                f"Paged experts: the experts need more pinned host memory than the first MoE "\n'
                '                f"layer suggested (their layers differ in size): "\n'
                '                f"{model.pinned_bytes / _GIB:.1f} GiB by layer {layer_id}, "\n'
                '                f"{model.fits_bytes / _GIB:.1f} GiB available; set "\n'
                '                "--paged-experts-host-memory-gb to what the experts may pin"\n'
                "            )\n"
                "        return num_experts\n"
                "    if layer_id is not None and layer_id < model.token_routed:\n"
                "        return num_experts\n"
            ),
            (
                "    experts follow the token sequence, not the hidden state, so a share of host rows misses\n"
                "    about as often as random access (DeepSeek-V4-Flash: 3 reads per token in each of these\n"
                '    layers, 0.3-1 in the others)."""\n'
                "    from sglang.srt.configs.model_config import is_qwen4_exp\n"
                "    from sglang.srt.runtime_context import get_spec, process_model_config\n"
                "\n"
                "    model = current_model()\n"
                "    config = process_model_config()\n"
                "    num_layers = config.num_hidden_layers\n"
                "    per_expert = sum(\n"
                "        math.prod(shape) * dtype.itemsize for shape, dtype in layout.values()\n"
                "    )\n"
                "    layer_bytes = num_experts * per_expert\n"
                "    need = layer_bytes * num_layers\n"
                "    if not model.budget_measured:\n"
                "        if (\n"
                '            is_qwen4_exp(getattr(config, "hf_config", None))\n'
                '            and get_spec().speculative_algorithm == "EAGLE"\n'
                "        ):\n"
                "            # NEXTN keeps all experts in host memory. Its BF16 draft can need\n"
                "            # more than an equal share of the budget for NVFP4 target layers.\n"
                "            budget = host_memory_budget_bytes(layer_bytes)\n"
                "            if budget is not None:\n"
                "                model.fits_bytes = budget\n"
                "        else:\n"
                "            model.budget_bytes = host_memory_budget_bytes(need)\n"
                "            full = token_routed_layers() * layer_bytes\n"
                "            if model.budget_bytes is not None and 0 < full <= model.budget_bytes // 2:\n"
                "                model.token_routed = token_routed_layers()\n"
                "        model.budget_measured = True\n"
                "    if model.budget_bytes is None:\n"
                "        required = model.pinned_bytes + layer_bytes\n"
                "        if model.fits_bytes is not None and required > model.fits_bytes:\n"
                "            raise RuntimeError(\n"
                '                f"Paged experts: the expert weights through layer {layer_id} require "\n'
                '                f"{required:,} bytes of pinned host memory, exceeding the budget of "\n'
                '                f"{model.fits_bytes:,} bytes. Increase available host memory or raise "\n'
                '                "--paged-experts-host-memory-gb if set."\n'
                "            )\n"
                "        model.pinned_bytes = required\n"
                "        return num_experts\n"
                "    if layer_id is not None and layer_id < model.token_routed:\n"
                "        return num_experts\n"
            ),
        ),
    ],
    "sglang/srt/layers/moe/paged_experts/method.py": [
        (
            (
                "    num_resident = min(\n"
                "        requested if requested is not None else _router_top_k(layer), num_experts\n"
                "    )\n"
                "    if requested is not None:  # auto caps once K is sized\n"
                "        _cap_decode_capture_batch_sizes(num_resident // _router_top_k(layer))\n"
                "    return PagedExpertsMoEMethod(\n"
                "        base_method=base_method,\n"
                "        expert_format=expert_format,\n"
            ),
            (
                "    num_resident = min(\n"
                "        requested if requested is not None else _router_top_k(layer), num_experts\n"
                "    )\n"
                "    if requested is not None and check_cuda_graph_backend(Phase.DECODE, Backend.FULL):\n"
                "        # NEXTN target verify and draft extend capture a full chain per request.\n"
                "        # The decision to use the device executor is based on routed entries,\n"
                "        # even when multiple entries would ultimately select the same expert.\n"
                "        spec = get_spec()\n"
                "        width = spec.speculative_num_draft_tokens if spec.speculative_algorithm else 1\n"
                "        entries = _router_top_k(layer) * width\n"
                "        if num_resident < entries:\n"
                "            raise RuntimeError(\n"
                '                f"Paged experts: a full decode graph needs at least {entries} expert "\n'
                '                f"slots for one request, but this layer has {num_resident}. Reduce "\n'
                '                "the draft width or disable decode CUDA graphs."\n'
                "            )\n"
                "        _cap_decode_capture_batch_sizes(num_resident // entries)\n"
                "    return PagedExpertsMoEMethod(\n"
                "        base_method=base_method,\n"
                "        expert_format=expert_format,\n"
            ),
        ),
        (
            (
                "    capture_bs = sorted({bs for bs in decode.bs if bs <= cap} | {cap})\n"
                "    if capture_bs != list(decode.bs):\n"
                "        logger.info(\n"
                '            "Paged experts: decode CUDA graphs captured at batch sizes %s (at most K // top_k)",\n'
                "            capture_bs,\n"
                "        )\n"
                "    decode.bs = capture_bs\n"
            ),
            (
                "    capture_bs = sorted({bs for bs in decode.bs if bs <= cap} | {cap})\n"
                "    if capture_bs != list(decode.bs):\n"
                "        logger.info(\n"
                '            "Paged experts: decode CUDA graphs captured at batch sizes %s (bounded by resident slots)",\n'
                "            capture_bs,\n"
                "        )\n"
                "    decode.bs = capture_bs\n"
            ),
        ),
        (
            (
                '    """Raise if the server or layer configuration is outside what paged experts supports;\n'
                '    ``expert_format`` is None when no format handles the layer\'s quantization method."""\n'
                "\n"
                "    problems = []\n"
                "    parallel = get_parallel()\n"
                '    for name in ("tp_size", "ep_size", "pp_size", "dp_size"):\n'
                "        if getattr(parallel, name) > 1:\n"
                "            problems.append(f\"--{name.replace('_', '-')} must be 1 (single GPU only)\")\n"
                "    if get_exec().moe.enable_eplb:\n"
                '        problems.append("--enable-eplb is not supported")\n'
                "    if get_spec().speculative_algorithm:\n"
                '        problems.append("speculative decoding is not supported")\n'
                "    # Host-planned waves run as eager breaks in a breakable prefill graph; a full graph only\n"
                "    # captures steps that fit one wave, which decode can be limited to and prefill cannot.\n"
                "    if not (\n"
            ),
            (
                '    """Raise if the server or layer configuration is outside what paged experts supports;\n'
                '    ``expert_format`` is None when no format handles the layer\'s quantization method."""\n'
                "\n"
                "    from sglang.srt.configs.model_config import is_qwen4_exp\n"
                "\n"
                "    problems = []\n"
                "    num_resident = _requested_num_resident()\n"
                "    parallel = get_parallel()\n"
                '    for name in ("tp_size", "ep_size", "pp_size", "dp_size"):\n'
                "        if getattr(parallel, name) > 1:\n"
                "            problems.append(f\"--{name.replace('_', '-')} must be 1 (single GPU only)\")\n"
                "    if get_exec().moe.enable_eplb:\n"
                '        problems.append("--enable-eplb is not supported")\n'
                "    spec = get_spec()\n"
                "    if spec.speculative_algorithm:\n"
                "        # NEXTN is normalized to EAGLE before either model is constructed.\n"
                "        if not (\n"
                "            is_qwen4_exp(process_model_config().hf_config)\n"
                '            and spec.speculative_algorithm == "EAGLE"\n'
                "            and spec.speculative_eagle_topk == 1\n"
                "            and not spec.speculative_adaptive\n"
                "            and not spec.enable_multi_layer_eagle\n"
                "            and (spec.speculative_num_draft_tokens or 0) > 0\n"
                "            and num_resident is not None\n"
                "        ):\n"
                "            problems.append(\n"
                '                "speculative decoding requires built-in Qwen4 NEXTN with top-k 1, "\n'
                '                "one draft layer, a fixed draft width and an explicit resident expert count"\n'
                "            )\n"
                "        model = get_model()\n"
                '        # An explicit draft path can resolve to "main" while the target keeps None.\n'
                '        draft_revision = spec.speculative_draft_model_revision or "main"\n'
                "        if spec.speculative_draft_model_path != model.model_path or draft_revision != (\n"
                '            model.revision or "main"\n'
                "        ):\n"
                "            problems.append(\n"
                '                "speculative decoding requires the same checkpoint path and revision "\n'
                '                "for the target and draft"\n'
                "            )\n"
                "    # Host-planned waves run as eager breaks in a breakable prefill graph; a full graph only\n"
                "    # captures steps that fit one wave, which decode can be limited to and prefill cannot.\n"
                "    if not (\n"
            ),
        ),
        (
            (
                "        problems.append(\n"
                '            f"--load-format {load_format} is not supported: {_refusal(load_format)}"\n'
                "        )\n"
                "    num_resident = _requested_num_resident()\n"
                "    top_k = _router_top_k(layer)\n"
                "    if num_resident is not None and num_resident < top_k:\n"
                "        problems.append(\n"
            ),
            (
                "        problems.append(\n"
                '            f"--load-format {load_format} is not supported: {_refusal(load_format)}"\n'
                "        )\n"
                "    top_k = _router_top_k(layer)\n"
                "    if num_resident is not None and num_resident < top_k:\n"
                "        problems.append(\n"
            ),
        ),
        (
            (
                "    --paged-experts-host-memory-gb every expert, as without the disk tier: no budget is\n"
                '    measured."""\n'
                "    moe = get_exec().moe\n"
                "    if num_experts <= num_resident or not (\n"
                "        moe.paged_experts_enable_disk or moe.paged_experts_host_memory_gb is not None\n"
                "    ):\n"
                "        return num_experts\n"
                "    return host_rows(\n"
                "        rows_like,\n"
            ),
            (
                "    --paged-experts-host-memory-gb every expert, as without the disk tier: no budget is\n"
                '    measured."""\n'
                "    moe = get_exec().moe\n"
                "    if not (\n"
                "        moe.paged_experts_enable_disk or moe.paged_experts_host_memory_gb is not None\n"
                "    ):\n"
                "        return num_experts\n"
                "    # NEXTN keeps a host backing copy even when every expert fits in GPU slots.\n"
                "    if num_experts <= num_resident and not get_spec().speculative_algorithm:\n"
                "        return num_experts\n"
                "    return host_rows(\n"
                "        rows_like,\n"
            ),
        ),
    ],
    "sglang/srt/layers/quantization/fp4_kv_cache_quant_method.py": [
        (
            (
                "        return fp4_size + scale_size + dq_size\n"
                "\n"
                "\n"
                "# Registry: method name -> attention access rules.\n"
                "_PREFILL = KVCacheAttentionPhase.PREFILL\n"
                "_DECODE = KVCacheAttentionPhase.DECODE\n"
            ),
            (
                "        return fp4_size + scale_size + dq_size\n"
                "\n"
                "\n"
                "class FP4E4M3Block16KVCacheMethod(KVCacheQuantMethodBase):\n"
                '    name = "fp4_e4m3_block16"\n'
                "    SCALE_BLOCK_SIZE = 16\n"
                "\n"
                "    def __init__(\n"
                "        self,\n"
                "        num_layers: Optional[int] = None,\n"
                "        device: Optional[str] = None,\n"
                "        page_size: Optional[int] = None,\n"
                "    ):\n"
                "        pass\n"
                "\n"
                "    def scale_buffer_view_dtype(self) -> Optional[torch.dtype]:\n"
                "        return torch.float8_e4m3fn\n"
                "\n"
                "    def create_buffers(\n"
                "        self, size: int, head_num: int, head_dim: int, layer_num: int, device: str\n"
                "    ) -> dict:\n"
                "        def buffers(width):\n"
                "            return [\n"
                "                torch.zeros((size, head_num, width), dtype=torch.uint8, device=device)\n"
                "                for _ in range(layer_num)\n"
                "            ]\n"
                "\n"
                "        return {\n"
                '            "k_buffer": buffers(head_dim // 2),\n'
                '            "v_buffer": buffers(head_dim // 2),\n'
                '            "k_scale_buffer": buffers(head_dim // self.SCALE_BLOCK_SIZE),\n'
                '            "v_scale_buffer": buffers(head_dim // self.SCALE_BLOCK_SIZE),\n'
                '            "dq_k_buffer": None,\n'
                '            "dq_v_buffer": None,\n'
                '            "store_dtype": torch.uint8,\n'
                "        }\n"
                "\n"
                "    def quantize_and_store(\n"
                "        self,\n"
                "        k_buffer,\n"
                "        v_buffer,\n"
                "        k_scale_buffer,\n"
                "        v_scale_buffer,\n"
                "        loc,\n"
                "        cache_k,\n"
                "        cache_v,\n"
                "        k_scale=None,\n"
                "        v_scale=None,\n"
                "        native_k_scale_buffer=None,\n"
                "        native_v_scale_buffer=None,\n"
                "    ) -> None:\n"
                "        from sglang.kernels.ops.quantization.fp4_compressed_kv import (\n"
                "            store_compressed_kv_fp4_pair,\n"
                "        )\n"
                "\n"
                "        head_num, packed_dim = k_buffer.shape[1:]\n"
                "        store_compressed_kv_fp4_pair(\n"
                "            cache_k.view(-1, head_num, packed_dim * 2),\n"
                "            cache_v.view(-1, head_num, packed_dim * 2),\n"
                "            loc,\n"
                "            k_buffer,\n"
                "            k_scale_buffer,\n"
                "            v_buffer,\n"
                "            v_scale_buffer,\n"
                "        )\n"
                "\n"
                "    def dequantize_kv_tensor(\n"
                "        self,\n"
                "        fp4_tensor: Tensor,\n"
                "        scales: Tensor,\n"
                "        layer_id: int,\n"
                "        dtype: Optional[torch.dtype] = None,\n"
                "    ) -> Tensor:\n"
                "        from sglang.kernels.ops.quantization.fp4_compressed_kv import (\n"
                "            dequantize_compressed_kv_fp4,\n"
                "        )\n"
                "\n"
                "        return dequantize_compressed_kv_fp4(fp4_tensor, scales, dtype or _BF16)\n"
                "\n"
                "    def dequantize_prev_kv(\n"
                "        self,\n"
                "        k_fp4: Tensor,\n"
                "        k_scales: Tensor,\n"
                "        v_fp4: Tensor,\n"
                "        v_scales: Tensor,\n"
                "        layer_id: int,\n"
                "    ) -> tuple[Tensor, Tensor]:\n"
                "        return (\n"
                "            self.dequantize_kv_tensor(k_fp4, k_scales, layer_id),\n"
                "            self.dequantize_kv_tensor(v_fp4, v_scales, layer_id),\n"
                "        )\n"
                "\n"
                "    def compute_cell_size(\n"
                "        self, head_num: int, head_dim: int, num_layers: int, kv_size: int\n"
                "    ) -> int:\n"
                "        per_head = head_dim // 2 + head_dim // self.SCALE_BLOCK_SIZE\n"
                "        return head_num * per_head * num_layers * 2 * kv_size\n"
                "\n"
                "\n"
                "# Registry: method name -> attention access rules.\n"
                "_PREFILL = KVCacheAttentionPhase.PREFILL\n"
                "_DECODE = KVCacheAttentionPhase.DECODE\n"
            ),
        ),
        (
            (
                "_ANY_BACKEND = KVCacheBackendMatcher(any_backend=True)\n"
                '_NVFP4_SCALE = "nvfp4"\n'
                '_FP4_MX_SCALE = "fp4_mx_block16"\n'
                "_FP8_E4M3 = torch.float8_e4m3fn\n"
                '_TORCH_FP4 = getattr(torch, "float4_e2m1fn_x2", None)\n'
                "_BF16 = torch.bfloat16\n"
            ),
            (
                "_ANY_BACKEND = KVCacheBackendMatcher(any_backend=True)\n"
                '_NVFP4_SCALE = "nvfp4"\n'
                '_FP4_MX_SCALE = "fp4_mx_block16"\n'
                '_FP4_E4M3_SCALE = "fp4_e4m3_block16"\n'
                "_FP8_E4M3 = torch.float8_e4m3fn\n"
                '_TORCH_FP4 = getattr(torch, "float4_e2m1fn_x2", None)\n'
                "_BF16 = torch.bfloat16\n"
            ),
        ),
        (
            (
                "        _plain(_PREFILL, _FP4_MX_PREFILL_BACKENDS, _FP4_MX_SCALE, _BF16),\n"
                "        _plain(_DECODE, _FP4_MX_MHA_BACKENDS, _FP4_MX_SCALE, _BF16),\n"
                "    ),\n"
                "}\n"
                "\n"
                "\n"
            ),
            (
                "        _plain(_PREFILL, _FP4_MX_PREFILL_BACKENDS, _FP4_MX_SCALE, _BF16),\n"
                "        _plain(_DECODE, _FP4_MX_MHA_BACKENDS, _FP4_MX_SCALE, _BF16),\n"
                "    ),\n"
                "    FP4E4M3Block16KVCacheMethod.name: (\n"
                "        _plain(_PREFILL, _ANY_BACKEND, _FP4_E4M3_SCALE, _BF16),\n"
                "        _plain(_DECODE, _ANY_BACKEND, _FP4_E4M3_SCALE, _BF16),\n"
                "    ),\n"
                "}\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                '    "cpu_fp8_e4m3": CPUFP8KVCacheMethod,\n'
                '    "nvfp4": NVFP4KVCacheMethod,\n'
                '    "fp4_mx_block16": FP4MXBlock16KVCacheMethod,\n'
                "}\n"
                "\n"
                "\n"
            ),
            (
                '    "cpu_fp8_e4m3": CPUFP8KVCacheMethod,\n'
                '    "nvfp4": NVFP4KVCacheMethod,\n'
                '    "fp4_mx_block16": FP4MXBlock16KVCacheMethod,\n'
                '    "fp4_e4m3_block16": FP4E4M3Block16KVCacheMethod,\n'
                "}\n"
                "\n"
                "\n"
            ),
        ),
        (
            (
                "        ):\n"
                "            raise ValueError(\n"
                '                "FP4 KV cache storage dtype does not identify the recipe. "\n'
                "                \"Pass the explicit --kv-cache-dtype value: 'nvfp4' or 'fp4_mx_block16'.\"\n"
                "            )\n"
                "        return None\n"
                "\n"
            ),
            (
                "        ):\n"
                "            raise ValueError(\n"
                '                "FP4 KV cache storage dtype does not identify the recipe. "\n'
                "                \"Pass the explicit --kv-cache-dtype value: 'nvfp4', 'fp4_mx_block16' \"\n"
                "                \"or 'fp4_e4m3_block16'.\"\n"
                "            )\n"
                "        return None\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/layers/quantization/modelopt_quant.py": [
        (
            (
                "        moe_runner_backend = get_moe_runner_backend()\n"
                "\n"
                "        if moe_runner_backend.is_auto():\n"
                "            if is_cuda() and (8, 0) <= get_device_capability() < (10, 0):\n"
                "                moe_runner_backend = MoeRunnerBackend.MARLIN\n"
                "            else:\n"
                "                # TRTLLM is currently the most performant and tested FP4 MoE\n"
            ),
            (
                "        moe_runner_backend = get_moe_runner_backend()\n"
                "\n"
                "        if moe_runner_backend.is_auto():\n"
                "            # FlashInfer's TRT-LLM FP4 MoE kernels target SM10x only; SM12x\n"
                "            # (RTX PRO 6000, RTX 5090, GB10) fails at load, so it also gets Marlin.\n"
                "            if is_cuda() and (\n"
                "                (8, 0) <= get_device_capability() < (10, 0)\n"
                "                or get_device_capability()[0] == 12\n"
                "            ):\n"
                "                moe_runner_backend = MoeRunnerBackend.MARLIN\n"
                "            else:\n"
                "                # TRTLLM is currently the most performant and tested FP4 MoE\n"
            ),
        ),
    ],
    "sglang/srt/mem_cache/kv_cache_configurator.py": [
        (
            (
                '                "Supported configurations today: plain MHA models on CUDA with the FA "\n'
                '                "(fa3/fa4) prefill backend, --is-embedding, --chunked-prefill-size=-1, "\n'
                '                "--disable-radix-cache, no context-parallel attention, no HiSparse, "\n'
                '                "and --kv-cache-dtype not in {nvfp4, fp4_mx_block16}."\n'
                "            )\n"
                "        return _InitializedPools(\n"
                "            req_to_token_pool=req_to_token_pool,\n"
            ),
            (
                '                "Supported configurations today: plain MHA models on CUDA with the FA "\n'
                '                "(fa3/fa4) prefill backend, --is-embedding, --chunked-prefill-size=-1, "\n'
                '                "--disable-radix-cache, no context-parallel attention, no HiSparse, "\n'
                '                "and --kv-cache-dtype not in {nvfp4, fp4_mx_block16, fp4_e4m3_block16}."\n'
                "            )\n"
                "        return _InitializedPools(\n"
                "            req_to_token_pool=req_to_token_pool,\n"
            ),
        ),
        (
            (
                '                f"{unsupported_pool_family}. Supported configurations today: plain MHA "\n'
                '                "models on CUDA with the FA (fa3/fa4) prefill backend, --is-embedding, "\n'
                '                "--chunked-prefill-size=-1, --disable-radix-cache, no context-parallel "\n'
                '                "attention, no HiSparse, and --kv-cache-dtype not in {nvfp4, fp4_mx_block16}."\n'
                "            )\n"
                "\n"
                "    def _req_pool_rows(self, max_running_requests: int) -> int:\n"
            ),
            (
                '                f"{unsupported_pool_family}. Supported configurations today: plain MHA "\n'
                '                "models on CUDA with the FA (fa3/fa4) prefill backend, --is-embedding, "\n'
                '                "--chunked-prefill-size=-1, --disable-radix-cache, no context-parallel "\n'
                '                "attention, no HiSparse, and --kv-cache-dtype not in {nvfp4, fp4_mx_block16, fp4_e4m3_block16}."\n'
                "            )\n"
                "\n"
                "    def _req_pool_rows(self, max_running_requests: int) -> int:\n"
            ),
        ),
        (
            (
                "                qsa_token_topk=qsa_profile.budget,\n"
                "                num_request_slots=req_to_token_pool.req_to_token.shape[0],\n"
                "                qsa_indexer_dtype=resolve_qsa_indexer_dtype(qsa_indexer_dtype),\n"
                "            )\n"
                "        if self.modelslim_cache_layout is not None:\n"
                "            full_pool_class = partial(\n"
            ),
            (
                "                qsa_token_topk=qsa_profile.budget,\n"
                "                num_request_slots=req_to_token_pool.req_to_token.shape[0],\n"
                "                qsa_indexer_dtype=resolve_qsa_indexer_dtype(qsa_indexer_dtype),\n"
                "                qsa_max_rows_per_request=max_speculative_num_draft_tokens() or 1,\n"
                "            )\n"
                "        if self.modelslim_cache_layout is not None:\n"
                "            full_pool_class = partial(\n"
            ),
        ),
    ],
    "sglang/srt/mem_cache/kv_cache_dtype.py": [
        (
            (
                "        kv_cache_dtype = torch.float8_e4m3fn\n"
                '    elif server_args_kv_cache_dtype in ("bf16", "bfloat16"):\n'
                "        kv_cache_dtype = torch.bfloat16\n"
                '    elif server_args_kv_cache_dtype in ("nvfp4", "fp4_mx_block16"):\n'
                '        if hasattr(torch, "float4_e2m1fn_x2"):\n'
                "            kv_cache_dtype = torch.float4_e2m1fn_x2\n"
                "            logger.warning(\n"
            ),
            (
                "        kv_cache_dtype = torch.float8_e4m3fn\n"
                '    elif server_args_kv_cache_dtype in ("bf16", "bfloat16"):\n'
                "        kv_cache_dtype = torch.bfloat16\n"
                '    elif server_args_kv_cache_dtype in ("nvfp4", "fp4_mx_block16", "fp4_e4m3_block16"):\n'
                '        if hasattr(torch, "float4_e2m1fn_x2"):\n'
                "            kv_cache_dtype = torch.float4_e2m1fn_x2\n"
                "            logger.warning(\n"
            ),
        ),
    ],
    "sglang/srt/mem_cache/qsa_kv_pool.py": [
        (
            (
                '        f"Unsupported --qsa-indexer-dtype {name!r}; expected one of "\n'
                '        f"{QSA_INDEXER_DTYPE_CHOICES}"\n'
                "    )\n"
                "\n"
                "\n"
                "class QSATokenToKVPool(HybridLinearKVPool):\n"
            ),
            (
                '        f"Unsupported --qsa-indexer-dtype {name!r}; expected one of "\n'
                '        f"{QSA_INDEXER_DTYPE_CHOICES}"\n'
                "    )\n"
                "\n"
                "\n"
                "def qsa_pending_ring_size(compress_ratio: int, max_rows_per_request: int = 1) -> int:\n"
                "    span = int(compress_ratio) + max(int(max_rows_per_request), 1) - 1\n"
                "    return 1 << (span - 1).bit_length()\n"
                "\n"
                "\n"
                "class QSATokenToKVPool(HybridLinearKVPool):\n"
            ),
        ),
        (
            (
                "        quant_method=None,\n"
                "        post_capture_active: bool = False,\n"
                "        qsa_indexer_dtype: torch.dtype = torch.bfloat16,\n"
                "    ):\n"
                "        if page_size <= 1 or page_size % qsa_compress_ratio != 0:\n"
                "            raise ValueError(\n"
            ),
            (
                "        quant_method=None,\n"
                "        post_capture_active: bool = False,\n"
                "        qsa_indexer_dtype: torch.dtype = torch.bfloat16,\n"
                "        qsa_max_rows_per_request: int = 1,\n"
                "    ):\n"
                "        if page_size <= 1 or page_size % qsa_compress_ratio != 0:\n"
                "            raise ValueError(\n"
            ),
        ),
        (
            (
                "        self.qsa_compressed_page_size = page_size // self.qsa_compress_ratio\n"
                "        self.qsa_compressed_capacity = -(state_size // -self.qsa_compress_ratio)\n"
                "        # Pre-compression index-K state is a per-request ring, not a per-token cache:\n"
                "        # only the pending group's ``ratio`` members must survive a forward,\n"
                "        # addressed as ``req_pool_idx * ratio + position % ratio``.\n"
                "        # Request slot 0 is never allocated, so rows [0, ratio) are the inert dump.\n"
                "        if num_request_slots <= 0:\n"
                "            raise ValueError(\n"
                '                f"QSA pending ring needs request slots, got {num_request_slots}"\n'
                "            )\n"
                "        self.qsa_num_request_slots = int(num_request_slots)\n"
                "        ring_slots = self.qsa_num_request_slots * self.qsa_compress_ratio\n"
                "        # These buffers participate in Mooncake PD transfer just like the base\n"
                "        # KV and Mamba pools.  Keep their allocation in the same memory-saver\n"
                "        # and Mooncake custom-pool regions; otherwise MNNVL cannot resolve the\n"
            ),
            (
                "        self.qsa_compressed_page_size = page_size // self.qsa_compress_ratio\n"
                "        self.qsa_compressed_capacity = -(state_size // -self.qsa_compress_ratio)\n"
                "        # Pre-compression index-K state is a per-request ring, not a per-token cache:\n"
                "        # only the members of groups still to be compressed must survive a\n"
                "        # forward, addressed as ``req_pool_idx * ring + position % ring``\n"
                "        # (qsa_pending_ring_size). Request slot 0 is never allocated, so rows\n"
                "        # [0, ring) are the inert dump.\n"
                "        if num_request_slots <= 0:\n"
                "            raise ValueError(\n"
                '                f"QSA pending ring needs request slots, got {num_request_slots}"\n'
                "            )\n"
                "        self.qsa_num_request_slots = int(num_request_slots)\n"
                "        self.qsa_ring_size = qsa_pending_ring_size(\n"
                "            self.qsa_compress_ratio, qsa_max_rows_per_request\n"
                "        )\n"
                "        ring_slots = self.qsa_num_request_slots * self.qsa_ring_size\n"
                "        # These buffers participate in Mooncake PD transfer just like the base\n"
                "        # KV and Mamba pools.  Keep their allocation in the same memory-saver\n"
                "        # and Mooncake custom-pool regions; otherwise MNNVL cannot resolve the\n"
            ),
        ),
        (
            (
                "        tensors = [*self.qsa_key_state_buffer_pool, self.qsa_rope_position_buffer]\n"
                "        return self._get_paged_state_buf_infos(\n"
                "            tensors,\n"
                "            self.qsa_compress_ratio,\n"
                "        )\n"
                "\n"
                "    def get_qsa_pending_state_layer_ids(self):\n"
            ),
            (
                "        tensors = [*self.qsa_key_state_buffer_pool, self.qsa_rope_position_buffer]\n"
                "        return self._get_paged_state_buf_infos(\n"
                "            tensors,\n"
                "            self.qsa_ring_size,\n"
                "        )\n"
                "\n"
                "    def get_qsa_pending_state_layer_ids(self):\n"
            ),
        ),
    ],
    "sglang/srt/models/qwen3_5.py": [
        (
            (
                "def _qwen3_5_is_moe(config: Qwen3_5TextConfig) -> bool:\n"
                '    """Whether the model\'s layers run sparse MoE blocks rather than dense MLPs:\n'
                '    every layer of either kind alike."""\n'
                "    return config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES\n"
                "\n"
                "\n"
                "def _qwen3_5_stage_facts(\n"
            ),
            (
                "def _qwen3_5_is_moe(config: Qwen3_5TextConfig) -> bool:\n"
                '    """Whether the model\'s layers run sparse MoE blocks rather than dense MLPs:\n'
                '    every layer of either kind alike."""\n'
                '    if config.model_type == "qwen4_exp_text":\n'
                "        return config.num_experts is not None\n"
                "    return config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES\n"
                "\n"
                "\n"
                "def _qwen3_5_is_dense(config: Qwen3_5TextConfig) -> bool:\n"
                '    if config.model_type == "qwen4_exp_text":\n'
                "        return config.num_experts is None\n"
                '    return config.model_type == "qwen3_5_text"\n'
                "\n"
                "\n"
                "def _qwen3_5_stage_facts(\n"
            ),
        ),
        (
            (
                "                # The stage boundary completes this stage's sum.\n"
                "                reduce_results=False,\n"
                "            )\n"
                '        elif config.model_type == "qwen3_5_text":\n'
                "            self.mlp = Qwen2MoeMLP(\n"
                "                hidden_size=config.hidden_size,\n"
                "                intermediate_size=config.intermediate_size,\n"
            ),
            (
                "                # The stage boundary completes this stage's sum.\n"
                "                reduce_results=False,\n"
                "            )\n"
                "        elif _qwen3_5_is_dense(config):\n"
                "            self.mlp = Qwen2MoeMLP(\n"
                "                hidden_size=config.hidden_size,\n"
                "                intermediate_size=config.intermediate_size,\n"
            ),
        ),
        (
            (
                "            quant_config.init_kv_cache(self.attn, prefix, qkv_proj=self.qkv_proj)\n"
                "\n"
                "        # Dense MLP for non-MoE variant\n"
                '        if config.model_type == "qwen3_5_text":\n'
                "            self.mlp = Qwen2MoeMLP(\n"
                "                hidden_size=config.hidden_size,\n"
                "                intermediate_size=config.intermediate_size,\n"
            ),
            (
                "            quant_config.init_kv_cache(self.attn, prefix, qkv_proj=self.qkv_proj)\n"
                "\n"
                "        # Dense MLP for non-MoE variant\n"
                "        if _qwen3_5_is_dense(config):\n"
                "            self.mlp = Qwen2MoeMLP(\n"
                "                hidden_size=config.hidden_size,\n"
                "                intermediate_size=config.intermediate_size,\n"
            ),
        ),
        (
            (
                '        elif module_name == "gate_up_proj":\n'
                "            # MoE: shared expert uses shared_expert_intermediate_size\n"
                "            # Dense: regular MLP uses intermediate_size\n"
                "            is_moe = config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES\n"
                "            if is_moe:\n"
                "                inter = config.shared_expert_intermediate_size\n"
                "            else:\n"
                "                inter = config.intermediate_size\n"
                "            return config.hidden_size, inter * 2\n"
                '        elif module_name == "down_proj":\n'
                "            is_moe = config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES\n"
                "            if is_moe:\n"
                "                inter = config.shared_expert_intermediate_size\n"
                "            else:\n"
            ),
            (
                '        elif module_name == "gate_up_proj":\n'
                "            # MoE: shared expert uses shared_expert_intermediate_size\n"
                "            # Dense: regular MLP uses intermediate_size\n"
                "            is_moe = _qwen3_5_is_moe(config)\n"
                "            if is_moe:\n"
                "                inter = config.shared_expert_intermediate_size\n"
                "            else:\n"
                "                inter = config.intermediate_size\n"
                "            return config.hidden_size, inter * 2\n"
                '        elif module_name == "down_proj":\n'
                "            is_moe = _qwen3_5_is_moe(config)\n"
                "            if is_moe:\n"
                "                inter = config.shared_expert_intermediate_size\n"
                "            else:\n"
            ),
        ),
        (
            (
                "    if not _is_hip:\n"
                "        return None\n"
                '    text_config = getattr(hf_config, "text_config", hf_config)\n'
                "    if text_config.model_type not in _QWEN3_5_MOE_TEXT_MODEL_TYPES:\n"
                "        return None\n"
                "    if can_fuse_shared_expert(text_config, quant_config):\n"
                "        return None\n"
            ),
            (
                "    if not _is_hip:\n"
                "        return None\n"
                '    text_config = getattr(hf_config, "text_config", hf_config)\n'
                "    if not _qwen3_5_is_moe(text_config):\n"
                "        return None\n"
                "    if can_fuse_shared_expert(text_config, quant_config):\n"
                "        return None\n"
            ),
        ),
    ],
    "sglang/srt/models/qwen4_exp.py": [
        (
            (
                "from torch import nn\n"
                "\n"
                "from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul\n"
                "from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig\n"
                "from sglang.srt.distributed import tensor_model_parallel_all_reduce\n"
                "from sglang.srt.distributed.device_communicators.pynccl_allocator import (\n"
                "    use_symmetric_memory,\n"
            ),
            (
                "from torch import nn\n"
                "\n"
                "from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul\n"
                "from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv\n"
                "from sglang.srt.configs.qwen4_exp import (\n"
                "    QWEN4_MODEL_TYPES,\n"
                "    Qwen4ExpConfig,\n"
                "    Qwen4ExpTextConfig,\n"
                ")\n"
                "from sglang.srt.distributed import tensor_model_parallel_all_reduce\n"
                "from sglang.srt.distributed.device_communicators.pynccl_allocator import (\n"
                "    use_symmetric_memory,\n"
            ),
        ),
        (
            (
                ")\n"
                "from sglang.srt.runtime_context import (\n"
                "    get_forward,\n"
                "    get_parallel,\n"
                "    linear_attn_parallel_group,\n"
                ")\n"
                "from sglang.srt.utils import get_bool_env_var, is_cuda, is_hip, is_npu, logger\n"
                "\n"
                "_is_cuda = is_cuda()\n"
                "_is_npu = is_npu()\n"
            ),
            (
                ")\n"
                "from sglang.srt.runtime_context import (\n"
                "    get_forward,\n"
                "    get_model,\n"
                "    get_parallel,\n"
                "    linear_attn_parallel_group,\n"
                ")\n"
                "from sglang.srt.utils import (\n"
                "    get_bool_env_var,\n"
                "    is_cuda,\n"
                "    is_gfx95_supported,\n"
                "    is_hip,\n"
                "    is_npu,\n"
                "    logger,\n"
                ")\n"
                "\n"
                "_is_cuda = is_cuda()\n"
                "_is_npu = is_npu()\n"
            ),
        ),
        (
            (
                "    output: Optional[torch.Tensor] = None\n"
                "\n"
                "\n"
                "def _has_ple(layer_id, config) -> bool:\n"
                "    return (layer_id + 1) in config.ple_layer_ids\n"
                "\n"
            ),
            (
                "    output: Optional[torch.Tensor] = None\n"
                "\n"
                "\n"
                "def _fused_kv_fp4_supported(x: torch.Tensor, head_dim: int) -> bool:\n"
                "    if not x.is_cuda or head_dim & (head_dim - 1) or head_dim % 16:\n"
                "        return False\n"
                "    if _is_cuda:\n"
                "        return torch.cuda.get_device_capability(x.device) >= (8, 9)\n"
                "    return is_gfx95_supported()\n"
                "\n"
                "\n"
                "def _kv_fp4_round_trip(x: torch.Tensor, head_dim: int) -> torch.Tensor:\n"
                "    if not _fused_kv_fp4_supported(x, head_dim):\n"
                "        return fake_quant_compressed_kv(x)\n"
                "    from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (\n"
                "        rope_tail_fake_quant_fp4,\n"
                "    )\n"
                "\n"
                "    return rope_tail_fake_quant_fp4(\n"
                "        x.view(x.shape[0], x.shape[1] // head_dim, head_dim),\n"
                "        None,\n"
                "        0,\n"
                "        compressed_kv=True,\n"
                "    ).view(x.shape)\n"
                "\n"
                "\n"
                "def _has_ple(layer_id, config) -> bool:\n"
                "    return (layer_id + 1) in config.ple_layer_ids\n"
                "\n"
            ),
        ),
        (
            (
                "        hidden_states: torch.Tensor,\n"
                "        forward_batch: ForwardBatch,\n"
                "        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],\n"
                "    ) -> torch.Tensor:\n"
                "        # The read runs inside prepare and reaches the PLE batch through the\n"
                "        # layer for the duration of that call.\n"
                "        if self.ple is None:\n"
                "            return self.attn_boundary.prepare(hidden_states, forward_batch)\n"
                "        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch\n"
                "        try:\n"
                "            return self.attn_boundary.prepare(hidden_states, forward_batch)\n"
                "        finally:\n"
                "            self._ple_forward_batch = self._ple_batch = None\n"
                "\n"
                "    def _run_ffn_stage(\n"
                "        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch\n"
            ),
            (
                "        hidden_states: torch.Tensor,\n"
                "        forward_batch: ForwardBatch,\n"
                "        ple_batch: Optional[Union[_PLEBatch, _BreakablePLEBatch]],\n"
                "        captured: Optional[AuxHiddenStateList] = None,\n"
                "    ) -> torch.Tensor:\n"
                "        # The read runs inside prepare and reaches the PLE batch through the\n"
                "        # layer for the duration of that call.\n"
                "        self._ple_forward_batch, self._ple_batch = forward_batch, ple_batch\n"
                "        try:\n"
                "            hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)\n"
                "        finally:\n"
                "            self._ple_forward_batch = self._ple_batch = None\n"
                "        if captured is not None:\n"
                "            captured.capture(hidden_states)\n"
                "        return hidden_states\n"
                "\n"
                "    def _run_ffn_stage(\n"
                "        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch\n"
            ),
        ),
        (
            (
                '        forward_batch = kwargs.get("forward_batch", None)\n'
                "\n"
                "        hidden_states = self._prepare_attn_stage(\n"
                '            hidden_states, forward_batch, kwargs.get("ple_batch")\n'
                "        )\n"
                "\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
            ),
            (
                '        forward_batch = kwargs.get("forward_batch", None)\n'
                "\n"
                "        hidden_states = self._prepare_attn_stage(\n"
                "            hidden_states,\n"
                "            forward_batch,\n"
                '            kwargs.get("ple_batch"),\n'
                '            kwargs.get("captured_last_layer_outputs"),\n'
                "        )\n"
                "\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
            ),
        ),
        (
            (
                "        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer\n"
                "\n"
                "        self.is_qsa = is_qwen_qsa(config)\n"
                "        # The prefill graphs' top-k bridges, newest first. Buckets share the newest.\n"
                "        self._qsa_prefill_topk_bridges: list = []\n"
                "        if self.is_qsa:\n"
            ),
            (
                "        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer\n"
                "\n"
                "        self.is_qsa = is_qwen_qsa(config)\n"
                "        self.kv_fp4_quant = (\n"
                "            config.source_model_type in QWEN4_MODEL_TYPES\n"
                '            and get_model().kv_cache_dtype != "fp4_e4m3_block16"\n'
                "        )\n"
                "        # The prefill graphs' top-k bridges, newest first. Buckets share the newest.\n"
                "        self._qsa_prefill_topk_bridges: list = []\n"
                "        if self.is_qsa:\n"
            ),
        ),
        (
            (
                "            hidden_states=hidden_states,\n"
                "            forward_batch=forward_batch,\n"
                "        )\n"
                "\n"
                "        if overlap_indexer:\n"
                "            with torch.cuda.stream(self.alt_stream):\n"
            ),
            (
                "            hidden_states=hidden_states,\n"
                "            forward_batch=forward_batch,\n"
                "        )\n"
                "        if self.kv_fp4_quant:\n"
                "            k = _kv_fp4_round_trip(k, self.head_dim)\n"
                "            v = _kv_fp4_round_trip(v, self.head_dim)\n"
                "\n"
                "        if overlap_indexer:\n"
                "            with torch.cuda.stream(self.alt_stream):\n"
            ),
        ),
        (
            (
                "                hidden_states, positions, forward_batch\n"
                "            )\n"
                "\n"
                "        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)\n"
                "        if gate is not None:\n"
                "            if attn_output.is_cuda:\n"
            ),
            (
                "                hidden_states, positions, forward_batch\n"
                "            )\n"
                "\n"
                '        if gate is not None and "topk_indices" in attention_kwargs and q.is_cuda:\n'
                '            attention_kwargs["output_gate"] = gate\n'
                "            gate = None\n"
                "        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)\n"
                "        if gate is not None:\n"
                "            if attn_output.is_cuda:\n"
            ),
        ),
        (
            (
                "        **kwargs: Any,\n"
                "    ):\n"
                "        hidden_states = self._prepare_attn_stage(\n"
                '            hidden_states, forward_batch, kwargs.get("ple_batch")\n'
                "        )\n"
                "\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
            ),
            (
                "        **kwargs: Any,\n"
                "    ):\n"
                "        hidden_states = self._prepare_attn_stage(\n"
                "            hidden_states,\n"
                "            forward_batch,\n"
                '            kwargs.get("ple_batch"),\n'
                '            kwargs.get("captured_last_layer_outputs"),\n'
                "        )\n"
                "\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
            ),
        ),
        (
            (
                "                else None\n"
                "            )\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
                "            return hidden_states, hc_hidden_states\n"
                "\n"
                "        if len(aux_hidden_states) == 0:\n"
            ),
            (
                "                else None\n"
                "            )\n"
                "        if not forward_batch.forward_mode.is_idle():\n"
                "            self.last_aux_hidden_states = aux_hidden_states\n"
                "            return hidden_states, hc_hidden_states\n"
                "\n"
                "        if len(aux_hidden_states) == 0:\n"
            ),
        ),
        (
            (
                "                input_ids,\n"
                "                forward_batch,\n"
                "            )\n"
                "            return hidden_states\n"
                "        return model_output\n"
                "\n"
            ),
            (
                "                input_ids,\n"
                "                forward_batch,\n"
                "            )\n"
                "            if self.layers_to_capture:\n"
                "                return hidden_states, self.last_aux_hidden_states\n"
                "            return hidden_states\n"
                "        return model_output\n"
                "\n"
            ),
        ),
        (
            (
                "            pp_proxy_tensors=pp_proxy_tensors,\n"
                "        )\n"
                "        hc_hidden_states = self.model.last_hc_hidden_states\n"
                "        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):\n"
                "            output.hidden_states = hc_hidden_states\n"
                "        return output\n"
                "\n"
            ),
            (
                "            pp_proxy_tensors=pp_proxy_tensors,\n"
                "        )\n"
                "        hc_hidden_states = self.model.last_hc_hidden_states\n"
                "        if (\n"
                "            hc_hidden_states is not None\n"
                "            and not self.capture_aux_hidden_states\n"
                "            and isinstance(output, LogitsProcessorOutput)\n"
                "        ):\n"
                "            output.hidden_states = hc_hidden_states\n"
                "        return output\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/multimodal/processors/qwen_vl.py": [
        (
            (
                "\n"
                "        super().__init__(hf_config, server_args, _processor, *args, **kwargs)\n"
                "\n"
                "        self.IM_START_TOKEN_ID = hf_config.vision_start_token_id\n"
                "        self.IM_END_TOKEN_ID = hf_config.vision_end_token_id\n"
                "        self.IM_TOKEN_ID = hf_config.image_token_id\n"
            ),
            (
                "\n"
                "        super().__init__(hf_config, server_args, _processor, *args, **kwargs)\n"
                "\n"
                "        # Qwen4VLProcessor expands the media placeholders of the ids it is given.\n"
                "        self._hf_processor_takes_input_ids = (\n"
                '            type(_processor).__name__ == "Qwen4VLProcessor"\n'
                "        )\n"
                "        self.IM_START_TOKEN_ID = hf_config.vision_start_token_id\n"
                "        self.IM_END_TOKEN_ID = hf_config.vision_end_token_id\n"
                "        self.IM_TOKEN_ID = hf_config.image_token_id\n"
            ),
        ),
        (
            (
                "                do_sample_frames=False,\n"
                "            )\n"
                "\n"
                "        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(\n"
                "            base_output, self.mm_tokens, **processor_kwargs\n"
                "        )\n"
            ),
            (
                "                do_sample_frames=False,\n"
                "            )\n"
                "\n"
                "        if self._hf_processor_takes_input_ids and isinstance(\n"
                "            base_output.input_ids, list\n"
                "        ):\n"
                "            # Re-encoding the decoded prompt would turn control-token text in the\n"
                "            # messages into control ids; the processor prefers ids over the text.\n"
                '            processor_kwargs["input_ids"] = base_output.input_ids\n'
                "\n"
                "        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(\n"
                "            base_output, self.mm_tokens, **processor_kwargs\n"
                "        )\n"
            ),
        ),
    ],
    "sglang/srt/parser/reasoning_parser.py": [
        (
            (
                "            previous_content=previous_content,\n"
                "            thinks_internally=True,\n"
                '            reasoning_default="enable_thinking",\n'
                "            force_nonempty_content=force_nonempty_content,\n"
                "        )\n"
                "\n"
                "\n"
                "class Ernie5_5ReasoningDetector(BaseReasoningFormatDetector):\n"
            ),
            (
                "            previous_content=previous_content,\n"
                "            thinks_internally=True,\n"
                '            reasoning_default="enable_thinking",\n'
                "            force_nonempty_content=force_nonempty_content,\n"
                "        )\n"
                "\n"
                "\n"
                "class Qwen4ReasoningDetector(BaseReasoningFormatDetector):\n"
                '    """Reasoning of Qwen4: the prompt opens the think block and ``</think>`` closes it.\n'
                "\n"
                "    The generation prompt ends with ``<think>``, or with ``<think></think>`` when\n"
                "    thinking is off, so the output never opens a block itself: with thinking off\n"
                "    all of it is the answer, and with thinking on only ``</think>`` ends the\n"
                "    reasoning. A ``<think>`` or ``<tool_call>`` written inside either part is text.\n"
                '    """\n'
                "\n"
                "    def __init__(\n"
                "        self,\n"
                "        stream_reasoning: bool = True,\n"
                "        force_reasoning: bool = False,\n"
                "        continue_final_message: bool = False,\n"
                '        previous_content: str = "",\n'
                "        force_nonempty_content: bool = False,\n"
                "    ):\n"
                "        super().__init__(\n"
                '            "<think>",\n'
                '            "</think>",\n'
                "            think_excluded_tokens=[\n"
                '                "<tool_call>",\n'
                '                "</tool_call>",\n'
                '                "<|im_end|>",\n'
                '                "<|endoftext|>",\n'
                "            ],\n"
                "            force_reasoning=force_reasoning,\n"
                "            stream_reasoning=stream_reasoning,\n"
                "            continue_final_message=continue_final_message,\n"
                "            previous_content=previous_content,\n"
                "            thinks_internally=True,\n"
                '            reasoning_default="enable_thinking",\n'
                "            force_nonempty_content=force_nonempty_content,\n"
                "        )\n"
                "        # A continued assistant message never reopens the block either.\n"
                "        self._in_reasoning = force_reasoning and (\n"
                "            self.think_end_token not in self.previous_content\n"
                "        )\n"
                "        # An echoed opening token is dropped only at the very start of the output.\n"
                "        self._at_output_start = not self.previous_content\n"
                "\n"
                "    def _detect_and_parse_impl(self, text: str) -> StreamingParseResult:\n"
                "        if not self._in_reasoning:\n"
                "            return StreamingParseResult(normal_text=text)\n"
                "        if self._at_output_start:\n"
                "            text = text.removeprefix(self.think_start_token)\n"
                "        reasoning_text, _, normal_text = text.partition(self.think_end_token)\n"
                "        return StreamingParseResult(\n"
                "            reasoning_text=reasoning_text, normal_text=normal_text\n"
                "        )\n"
                "\n"
                "    def _strip_leading_think_start(self, text: str) -> str:\n"
                "        return text\n"
                "\n"
                "    def _parse_streaming_increment_impl(self, new_text: str) -> StreamingParseResult:\n"
                "        if not self._in_reasoning:\n"
                "            return StreamingParseResult(normal_text=new_text)\n"
                "        current_text = self._buffer + new_text\n"
                "        if self._at_output_start:\n"
                "            if (\n"
                "                self.think_start_token.startswith(current_text)\n"
                "                and current_text != self.think_start_token\n"
                "            ):\n"
                "                self._buffer = current_text\n"
                "                return StreamingParseResult()\n"
                "            current_text = current_text.removeprefix(self.think_start_token)\n"
                "            self._at_output_start = False\n"
                "\n"
                "        reasoning_text, end_token, normal_text = current_text.partition(\n"
                "            self.think_end_token\n"
                "        )\n"
                "        if end_token:\n"
                '            self._buffer = ""\n'
                "            self._in_reasoning = False\n"
                "            return StreamingParseResult(\n"
                "                reasoning_text=reasoning_text, normal_text=normal_text\n"
                "            )\n"
                "        if not self.stream_reasoning:\n"
                "            self._buffer = current_text\n"
                "            return StreamingParseResult()\n"
                "        holdback = self._ends_with_partial_token(current_text, self.think_end_token)\n"
                "        self._buffer = current_text[len(current_text) - holdback :]\n"
                "        return StreamingParseResult(\n"
                "            reasoning_text=current_text[: len(current_text) - holdback]\n"
                "        )\n"
                "\n"
                "\n"
                "class Ernie5_5ReasoningDetector(BaseReasoningFormatDetector):\n"
            ),
        ),
        (
            (
                '        "poolside_v1": _PoolsideV1Detector,\n'
                '        "qwen3": Qwen3Detector,\n'
                '        "qwen3-thinking": Qwen3Detector,\n'
                '        "ernie55": Ernie5_5ReasoningDetector,\n'
                '        "minimax": Qwen3Detector,\n'
                '        "minimax-append-think": MiniMaxAppendThinkDetector,\n'
            ),
            (
                '        "poolside_v1": _PoolsideV1Detector,\n'
                '        "qwen3": Qwen3Detector,\n'
                '        "qwen3-thinking": Qwen3Detector,\n'
                '        "qwen4": Qwen4ReasoningDetector,\n'
                '        "ernie55": Ernie5_5ReasoningDetector,\n'
                '        "minimax": Qwen3Detector,\n'
                '        "minimax-append-think": MiniMaxAppendThinkDetector,\n'
            ),
        ),
    ],
    "sglang/srt/parser/reasoning_parser_names.py": [
        (
            (
                '    "poolside_v1",\n'
                '    "qwen3",\n'
                '    "qwen3-thinking",\n'
                '    "minimax",\n'
                '    "minimax-append-think",\n'
                '    "minimax-m3",\n'
            ),
            (
                '    "poolside_v1",\n'
                '    "qwen3",\n'
                '    "qwen3-thinking",\n'
                '    "qwen4",\n'
                '    "minimax",\n'
                '    "minimax-append-think",\n'
                '    "minimax-m3",\n'
            ),
        ),
    ],
    "sglang/srt/parser/template_detection.py": [
        (
            (
                '            and ctx.has_text("reasoning_mode_token")\n'
                '            and ctx.has_text("no_think")\n'
                "        ),\n"
                "    ),\n"
                "    DetectionRule(\n"
                '        name="explicit_enable_thinking_default_false",\n'
            ),
            (
                '            and ctx.has_text("reasoning_mode_token")\n'
                '            and ctx.has_text("no_think")\n'
                "        ),\n"
                "    ),\n"
                "    DetectionRule(\n"
                '        name="qwen4_reasoning_effort",\n'
                "        value=ReasoningToggleConfig(\n"
                '            toggle_param="enable_thinking", default_enabled=True\n'
                "        ),\n"
                "        # Thinking is on unless enable_thinking is false or reasoning_effort is\n"
                '        # "off"; serving folds the effort into the toggle. Lambda because\n'
                "        # _is_qwen4 is defined below.\n"
                "        predicate=lambda ctx: _is_qwen4(ctx),\n"
                "    ),\n"
                "    DetectionRule(\n"
                '        name="explicit_enable_thinking_default_false",\n'
            ),
        ),
        (
            (
                '    return ctx.has_text("<function=") and ctx.has_text("<parameter=")\n'
                "\n"
                "\n"
                "def _is_qwen3(ctx):\n"
                "    return ctx.reasoning_config == ReasoningToggleConfig(\n"
                '        toggle_param="enable_thinking", default_enabled=True\n'
            ),
            (
                '    return ctx.has_text("<function=") and ctx.has_text("<parameter=")\n'
                "\n"
                "\n"
                "def _is_qwen4(ctx):\n"
                "    # The system line every Qwen4 prompt opens with, as rendered by the\n"
                "    # checkpoint's tokenizer-compat/chat_template.jinja.\n"
                "    return (\n"
                '        ctx.has_text("Reasoning effort is set to ")\n'
                '        and ctx.has_text("preserve_thinking")\n'
                "        and _is_qwen3_coder(ctx)\n"
                "    )\n"
                "\n"
                "\n"
                "def _is_qwen3(ctx):\n"
                "    return ctx.reasoning_config == ReasoningToggleConfig(\n"
                '        toggle_param="enable_thinking", default_enabled=True\n'
            ),
        ),
        (
            (
                "# ---------------------------------------------------------------------------\n"
                "\n"
                "REASONING_PARSER_RULES = (\n"
                '    DetectionRule(name="iquest_q1", value="iquest_q1", predicate=_is_iquest_q1),\n'
                '    DetectionRule(name="k2_horizon", value="k2_horizon", predicate=_is_k2_v3),\n'
                '    DetectionRule(name="apertus2509", value="apertus2509", predicate=_is_apertus2509),\n'
            ),
            (
                "# ---------------------------------------------------------------------------\n"
                "\n"
                "REASONING_PARSER_RULES = (\n"
                '    DetectionRule(name="qwen4", value="qwen4", predicate=_is_qwen4),\n'
                '    DetectionRule(name="iquest_q1", value="iquest_q1", predicate=_is_iquest_q1),\n'
                '    DetectionRule(name="k2_horizon", value="k2_horizon", predicate=_is_k2_v3),\n'
                '    DetectionRule(name="apertus2509", value="apertus2509", predicate=_is_apertus2509),\n'
            ),
        ),
        (
            (
                "# ---------------------------------------------------------------------------\n"
                "\n"
                "TOOL_CALL_PARSER_RULES = (\n"
                '    DetectionRule(name="iquest_q1", value="iquest_q1", predicate=_is_iquest_q1),\n'
                '    DetectionRule(name="gigachat35", value="gigachat35", predicate=_is_gigachat35),\n'
                '    DetectionRule(name="k2_horizon", value="k2_horizon", predicate=_is_k2_v3),\n'
            ),
            (
                "# ---------------------------------------------------------------------------\n"
                "\n"
                "TOOL_CALL_PARSER_RULES = (\n"
                '    DetectionRule(name="qwen4", value="qwen4", predicate=_is_qwen4),\n'
                '    DetectionRule(name="iquest_q1", value="iquest_q1", predicate=_is_iquest_q1),\n'
                '    DetectionRule(name="gigachat35", value="gigachat35", predicate=_is_gigachat35),\n'
                '    DetectionRule(name="k2_horizon", value="k2_horizon", predicate=_is_k2_v3),\n'
            ),
        ),
        (
            (
                "    return resolve_python_chat_template(config, template)\n"
                "\n"
                "\n"
                "def _architecture_auto_parsers(server_args, needs: Tuple[str, ...]) -> Dict[str, str]:\n"
                '    """The parsers the model architecture implies, for the fields still on auto."""\n'
                "    from sglang.srt.entrypoints.openai.chat_encoding import is_deepseek_v41_arch\n"
            ),
            (
                "    return resolve_python_chat_template(config, template)\n"
                "\n"
                "\n"
                '_QWEN4_MODEL_TYPES = ("qwen4", "qwen4_moe")\n'
                "\n"
                "\n"
                "def is_qwen4_checkpoint(config) -> bool:\n"
                '    text_config = getattr(config, "text_config", config)\n'
                "    return any(\n"
                "        value in _QWEN4_MODEL_TYPES\n"
                "        for value in (\n"
                '            getattr(config, "model_type", None),\n'
                '            getattr(text_config, "model_type", None),\n'
                '            getattr(text_config, "source_model_type", None),\n'
                "        )\n"
                "    )\n"
                "\n"
                "\n"
                "def _architecture_auto_parsers(server_args, needs: Tuple[str, ...]) -> Dict[str, str]:\n"
                '    """The parsers the model architecture implies, for the fields still on auto."""\n'
                "    from sglang.srt.entrypoints.openai.chat_encoding import is_deepseek_v41_arch\n"
            ),
        ),
        (
            (
                '        reasoning_parser, tool_call_parser = "minimax-m3", "minimax-m3"\n'
                '    elif arch == "MiniMaxM2ForCausalLM" or model_type == "minimax_m2":\n'
                '        reasoning_parser, tool_call_parser = "minimax", "minimax-m2"\n'
                "    else:\n"
                "        return {}\n"
                "\n"
            ),
            (
                '        reasoning_parser, tool_call_parser = "minimax-m3", "minimax-m3"\n'
                '    elif arch == "MiniMaxM2ForCausalLM" or model_type == "minimax_m2":\n'
                '        reasoning_parser, tool_call_parser = "minimax", "minimax-m2"\n'
                "    elif is_qwen4_checkpoint(config):\n"
                '        reasoning_parser, tool_call_parser = "qwen4", "qwen4"\n'
                "    else:\n"
                "        return {}\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/parser/template_manager.py": [
        (
            (
                "                    )\n"
                "                    logger.info(\n"
                '                        f"Using default HuggingFace chat template with detected content format: {self._jinja_template_content_format}"\n'
                "                    )\n"
                "                else:\n"
                "                    # Default to string content format if no template was found\n"
            ),
            (
                "                    )\n"
                "                    logger.info(\n"
                '                        f"Using default HuggingFace chat template with detected content format: {self._jinja_template_content_format}"\n'
                "                    )\n"
                "                elif (\n"
                "                    getattr(\n"
                '                        tokenizer_manager.model_config.hf_config, "model_type", None\n'
                "                    )\n"
                '                    == "qwen4_exp"\n'
                "                ):\n"
                '                    self._jinja_template_content_format = "openai"\n'
                "                    logger.info(\n"
                "                        \"No chat template found, using 'openai' content format \"\n"
                '                        "for the Qwen4 tokenizer"\n'
                "                    )\n"
                "                else:\n"
                "                    # Default to string content format if no template was found\n"
            ),
        ),
    ],
    "sglang/srt/configs/qwen4_exp.py": [
        (
            (
                "from transformers import PretrainedConfig\n"
                "\n"
                "from sglang.srt.configs.qwen3_next import Qwen3NextConfig\n"
            ),
            (
                "import copy\n"
                "from typing import Optional\n"
                "\n"
                "from transformers import PretrainedConfig\n"
                "\n"
                "from sglang.srt.configs.qwen3_next import Qwen3NextConfig\n"
            ),
        ),
        (
            (
                "        ple_offload_dir=None,\n"
                "        ple_embedding_dtype=None,\n"
                "        index_share_for_mtp_iteration=True,\n"
                "        rope_parameters=None,\n"
                "        layer_types=None,\n"
                "        **kwargs,\n"
            ),
            (
                "        ple_offload_dir=None,\n"
                "        ple_embedding_dtype=None,\n"
                "        index_share_for_mtp_iteration=True,\n"
                "        source_model_type=None,\n"
                "        rope_parameters=None,\n"
                "        layer_types=None,\n"
                "        **kwargs,\n"
            ),
        ),
        (
            (
                "        self.ple_embedding_dtype = ple_embedding_dtype\n"
                "        # Draft decode steps reuse the draft-extend indexer top-k (IndexShare).\n"
                "        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration\n"
                "\n"
                "    @property\n"
                "    def layers_block_type(self):\n"
            ),
            (
                "        self.ple_embedding_dtype = ple_embedding_dtype\n"
                "        # Draft decode steps reuse the draft-extend indexer top-k (IndexShare).\n"
                "        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration\n"
                "        self.source_model_type = source_model_type\n"
                "\n"
                "    @property\n"
                "    def layers_block_type(self):\n"
            ),
        ),
        (
            (
                '            self.text_config, "rope_parameters", {}\n'
                "        )\n"
                "        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)\n"
            ),
            (
                '            self.text_config, "rope_parameters", {}\n'
                "        )\n"
                "        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)\n"
                "\n"
                "\n"
                "class _Qwen4ConfigAlias(Qwen4ExpConfig):\n"
                "    @classmethod\n"
                "    def from_dict(cls, config_dict, **kwargs):\n"
                "        normalized = normalize_qwen4_config_dict(\n"
                '            {**config_dict, "model_type": cls.model_type}\n'
                "        )\n"
                "        return Qwen4ExpConfig.from_dict(normalized, **kwargs)\n"
                "\n"
                "\n"
                "class Qwen4MoeConfig(_Qwen4ConfigAlias):\n"
                '    model_type = "qwen4_moe"\n'
                "\n"
                "\n"
                "class Qwen4Config(_Qwen4ConfigAlias):\n"
                '    model_type = "qwen4"\n'
                "\n"
                "\n"
                "QWEN4_MODEL_TYPES = (Qwen4MoeConfig.model_type, Qwen4Config.model_type)\n"
                "_QWEN4_ARCHITECTURES = {\n"
                '    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",\n'
                '    "Qwen4ForConditionalGeneration": "Qwen4ExpForConditionalGeneration",\n'
                "}\n"
                "\n"
                "\n"
                "def normalize_qwen4_config_dict(config_dict: dict) -> Optional[dict]:\n"
                '    model_type = config_dict.get("model_type")\n'
                "    if model_type not in QWEN4_MODEL_TYPES:\n"
                "        return None\n"
                "    normalized = copy.deepcopy(config_dict)\n"
                '    normalized["model_type"] = Qwen4ExpConfig.model_type\n'
                '    normalized["architectures"] = [\n'
                "        _QWEN4_ARCHITECTURES.get(arch, arch)\n"
                '        for arch in normalized.get("architectures") or []\n'
                "    ]\n"
                '    text_config = normalized.get("text_config")\n'
                "    if isinstance(text_config, dict):\n"
                '        text_config["model_type"] = Qwen4ExpTextConfig.model_type\n'
                "    else:\n"
                "        text_config = normalized\n"
                '    text_config["source_model_type"] = model_type\n'
                '    if model_type == "qwen4" and not text_config.get("num_experts"):\n'
                '        text_config["num_experts"] = None\n'
                '    vision_config = normalized.get("vision_config")\n'
                "    if isinstance(vision_config, dict):\n"
                '        vision_config["model_type"] = Qwen4ExpVisionConfig.model_type\n'
                "    return normalized\n"
            ),
        ),
    ],
}

NEW_FILES: dict[str, str] = {
    "sglang/kernels/ops/attention/qsa_fp4_sparse_decode.py": (
        "# SPDX-License-Identifier: Apache-2.0\n"
        '"""QSA sparse decode/verify attention straight from the KV pool (FP4 or BF16).\n'
        "\n"
        "Each query row attends to the positions in its row of ``topk_indices`` (logical,\n"
        "block-expanded; out-of-range or negative entries are skipped). K/V are read from\n"
        "the FP4 pool through ``req_to_token`` and dequantized in registers, so no BF16\n"
        "copy of the selected rows is materialized. Split-K over the selected positions\n"
        "with an online softmax; a second kernel merges the splits.\n"
        '"""\n'
        "\n"
        "from __future__ import annotations\n"
        "\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n"
        "\n"
        "\n"
        "# (positions per split, positions per inner step); measured on RTX PRO 6000 at\n"
        "# 2,051 positions per row: FP4 8 rows 13.8 us, 4 rows 11.0 us; BF16 8 rows 22.1 us.\n"
        "# Each split rounds its probabilities to BF16, so batch-invariant mode keeps one tiling.\n"
        "def _tiling(rows: int, fp4: bool, batch_invariant: bool) -> tuple[int, int]:\n"
        "    return (64, 64) if fp4 and rows >= 8 and not batch_invariant else (32, 32)\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _e2m1_times_scale(nib, scale):\n"
        '    """Exact E2M1 nibble value (built from its bits) times an FP32 scale."""\n'
        "    e = (nib >> 1) & 3\n"
        "    m = nib & 1\n"
        "    bits = tl.where(e > 0, ((e + 126) << 23) | (m << 22), m * 0x3F000000)\n"
        "    bits = bits | ((nib & 8) << 28)\n"
        "    return bits.to(tl.float32, bitcast=True) * scale\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _load_fp4_rows(CODES, SCALES, kv_row, valid, HALF: tl.constexpr):\n"
        '    """Even/odd dimensions [BLOCK_N, HALF] of the selected FP4 rows, in BF16."""\n'
        "    cols = tl.arange(0, HALF)\n"
        "    vmask = valid[:, None]\n"
        "    byte = tl.load(\n"
        "        CODES + kv_row[:, None] * HALF + cols[None, :], mask=vmask, other=0\n"
        "    ).to(tl.int32)\n"
        "    sc_cols = tl.arange(0, HALF // 8)\n"
        "    sc = tl.load(\n"
        "        SCALES + kv_row[:, None] * (HALF // 8) + sc_cols[None, :], mask=vmask, other=0\n"
        "    )\n"
        "    sc = sc.to(tl.float8e4nv, bitcast=True).to(tl.float32)\n"
        "    sc = tl.reshape(\n"
        "        tl.broadcast_to(sc[:, :, None], (sc.shape[0], HALF // 8, 8)),\n"
        "        (sc.shape[0], HALF),\n"
        "    )\n"
        "    lo = _e2m1_times_scale(byte & 15, sc).to(tl.bfloat16)\n"
        "    hi = _e2m1_times_scale(byte >> 4, sc).to(tl.bfloat16)\n"
        "    return lo, hi\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _load_bf16_rows(POOL, kv_row, valid, HALF: tl.constexpr):\n"
        '    """Even/odd dimensions [BLOCK_N, HALF] of the selected BF16 rows."""\n'
        "    cols = tl.arange(0, HALF)\n"
        "    base = POOL + kv_row[:, None] * (2 * HALF)\n"
        "    vmask = valid[:, None]\n"
        "    even = tl.load(base + 2 * cols[None, :], mask=vmask, other=0.0)\n"
        "    odd = tl.load(base + 2 * cols[None, :] + 1, mask=vmask, other=0.0)\n"
        "    return even.to(tl.bfloat16), odd.to(tl.bfloat16)\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _qsa_fp4_split_kernel(\n"
        "    Q,\n"
        "    KC,\n"
        "    VC,\n"
        "    KS,\n"
        "    VS,\n"
        "    REQ_TO_TOKEN,\n"
        "    ROW_REQ,\n"
        "    IDX,\n"
        "    SEQ_LENS,\n"
        "    M_OUT,\n"
        "    L_OUT,\n"
        "    ACC_OUT,\n"
        "    scale,\n"
        "    stride_q_row,\n"
        "    req_stride,\n"
        "    idx_stride,\n"
        "    topk,\n"
        "    num_splits,\n"
        "    HEADS_KV: tl.constexpr,\n"
        "    GROUP: tl.constexpr,\n"
        "    GROUP_PAD: tl.constexpr,\n"
        "    D: tl.constexpr,\n"
        "    CHUNK: tl.constexpr,\n"
        "    BLOCK_N: tl.constexpr,\n"
        "    FP4: tl.constexpr,\n"
        "    PAGE: tl.constexpr,\n"
        "):\n"
        "    row = tl.program_id(0)\n"
        "    kvh = tl.program_id(1)\n"
        "    split = tl.program_id(2)\n"
        "    heads_q: tl.constexpr = HEADS_KV * GROUP\n"
        "    HALF: tl.constexpr = D // 2\n"
        "    g = tl.arange(0, GROUP_PAD)\n"
        "    half = tl.arange(0, HALF)\n"
        "    q_rows = Q + row * stride_q_row + (kvh * GROUP + g)[:, None] * D\n"
        "    gmask = (g < GROUP)[:, None]\n"
        "    # Even and odd dimensions pair with the low and high nibble of each code byte.\n"
        "    q_even = tl.load(q_rows + 2 * half[None, :], mask=gmask, other=0.0)\n"
        "    q_odd = tl.load(q_rows + 2 * half[None, :] + 1, mask=gmask, other=0.0)\n"
        "    length = tl.load(SEQ_LENS + row)\n"
        "    req = tl.load(ROW_REQ + row).to(tl.int64)\n"
        "\n"
        '    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)\n'
        "    l_i = tl.zeros((GROUP_PAD,), tl.float32)\n"
        "    acc_even = tl.zeros((GROUP_PAD, HALF), tl.float32)\n"
        "    acc_odd = tl.zeros((GROUP_PAD, HALF), tl.float32)\n"
        "    start = split * CHUNK\n"
        "    for n0 in range(0, CHUNK, BLOCK_N):\n"
        "        cols = start + n0 + tl.arange(0, BLOCK_N)\n"
        "        pos = tl.load(IDX + row * idx_stride + cols, mask=cols < topk, other=-1)\n"
        "        valid = (pos >= 0) & (pos < length)\n"
        "        slot = tl.load(\n"
        "            REQ_TO_TOKEN + req * req_stride + tl.where(valid, pos, 0),\n"
        "            mask=valid,\n"
        "            other=0,\n"
        "        ).to(tl.int64)\n"
        "        if PAGE == 0:\n"
        "            kv_row = slot * HEADS_KV + kvh\n"
        "        else:\n"
        "            # HND pool [pages, heads_kv, PAGE, D]: a page holds each head's rows together.\n"
        "            kv_row = ((slot // PAGE) * HEADS_KV + kvh) * PAGE + slot % PAGE\n"
        "        if FP4:\n"
        "            k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)\n"
        "        else:\n"
        "            k_lo, k_hi = _load_bf16_rows(KC, kv_row, valid, HALF)\n"
        "        s = tl.dot(q_even, tl.trans(k_lo)) + tl.dot(q_odd, tl.trans(k_hi))\n"
        '        s = tl.where(valid[None, :], s * scale, float("-inf"))\n'
        "        m_new = tl.maximum(m_i, tl.max(s, axis=1))\n"
        '        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)\n'
        "        p = tl.exp(s - m_safe[:, None])\n"
        "        alpha = tl.exp(m_i - m_safe)\n"
        "        l_i = l_i * alpha + tl.sum(p, axis=1)\n"
        "        if FP4:\n"
        "            v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)\n"
        "        else:\n"
        "            v_lo, v_hi = _load_bf16_rows(VC, kv_row, valid, HALF)\n"
        "        pb = p.to(tl.bfloat16)\n"
        "        acc_even = acc_even * alpha[:, None] + tl.dot(pb, v_lo)\n"
        "        acc_odd = acc_odd * alpha[:, None] + tl.dot(pb, v_hi)\n"
        "        m_i = m_new\n"
        "\n"
        "    head = kvh * GROUP + g\n"
        "    base = (row * heads_q + head).to(tl.int64) * num_splits + split\n"
        "    keep = g < GROUP\n"
        "    tl.store(M_OUT + base, m_i, mask=keep)\n"
        "    tl.store(L_OUT + base, l_i, mask=keep)\n"
        "    out_rows = ACC_OUT + base[:, None] * D\n"
        "    tl.store(out_rows + 2 * half[None, :], acc_even, mask=keep[:, None])\n"
        "    tl.store(out_rows + 2 * half[None, :] + 1, acc_odd, mask=keep[:, None])\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _qsa_fp4_merge_kernel(\n"
        "    M_OUT,\n"
        "    L_OUT,\n"
        "    ACC_OUT,\n"
        "    OUT,\n"
        "    num_splits,\n"
        "    D: tl.constexpr,\n"
        "    SPLITS_PAD: tl.constexpr,\n"
        "):\n"
        "    rh = tl.program_id(0).to(tl.int64)\n"
        "    s = tl.arange(0, SPLITS_PAD)\n"
        "    dims = tl.arange(0, D)\n"
        "    smask = s < num_splits\n"
        '    m = tl.load(M_OUT + rh * num_splits + s, mask=smask, other=float("-inf"))\n'
        "    l = tl.load(L_OUT + rh * num_splits + s, mask=smask, other=0.0)\n"
        "    m_max = tl.max(m, axis=0)\n"
        '    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)\n'
        "    w = tl.where(smask, tl.exp(m - m_safe), 0.0)\n"
        "    acc = tl.load(\n"
        "        ACC_OUT + (rh * num_splits + s)[:, None] * D + dims[None, :],\n"
        "        mask=smask[:, None],\n"
        "        other=0.0,\n"
        "    )\n"
        "    total = tl.sum(w * l, axis=0)\n"
        "    out = tl.sum(w[:, None] * acc, axis=0) / tl.where(total > 0, total, 1.0)\n"
        "    tl.store(OUT + rh * D + dims, out.to(OUT.dtype.element_ty))\n"
        "\n"
        "\n"
        "def qsa_fp4_sparse_decode(\n"
        "    q: torch.Tensor,\n"
        "    k_codes: torch.Tensor,\n"
        "    v_codes: torch.Tensor,\n"
        "    k_scales: torch.Tensor | None,\n"
        "    v_scales: torch.Tensor | None,\n"
        "    req_to_token: torch.Tensor,\n"
        "    row_requests: torch.Tensor,\n"
        "    topk_indices: torch.Tensor,\n"
        "    seq_lens: torch.Tensor,\n"
        "    scale: float,\n"
        "    batch_invariant: bool = False,\n"
        ") -> torch.Tensor:\n"
        '    """q [rows, heads_q, D] BF16; an FP4 pool as codes [slots, heads_kv, D/2] uint8\n'
        "    with scales [slots, heads_kv, D/16] E4M3 bytes, or a BF16 pool [slots, heads_kv,\n"
        "    D] or HND [pages, heads_kv, page, D] with scales None; topk_indices [rows, topk] int32 logical positions.\n"
        "    Returns [rows, heads_q, D] in q's dtype. batch_invariant fixes the split size\n"
        '    so a row\'s result does not depend on how many rows share the launch."""\n'
        "    if q.dtype != torch.bfloat16:\n"
        '        raise ValueError(f"qsa_fp4_sparse_decode needs BF16 queries, got {q.dtype}")\n'
        "    fp4 = k_scales is not None\n"
        "    rows, heads_q, dim = q.shape\n"
        "    hnd = k_codes.dim() == 4\n"
        "    if hnd and fp4:\n"
        '        raise ValueError("an FP4 pool must be [slots, heads_kv, D/2]")\n'
        "    heads_kv = k_codes.shape[1]\n"
        "    page = k_codes.shape[2] if hnd else 0\n"
        "    group = heads_q // heads_kv\n"
        "    topk = topk_indices.shape[1]\n"
        "    chunk, block_n = _tiling(rows, fp4, batch_invariant)\n"
        "    num_splits = triton.cdiv(topk, chunk)\n"
        "    m = torch.empty(\n"
        "        (rows * heads_q * num_splits,), dtype=torch.float32, device=q.device\n"
        "    )\n"
        "    l = torch.empty_like(m)\n"
        "    acc = torch.empty(\n"
        "        (rows * heads_q * num_splits, dim), dtype=torch.float32, device=q.device\n"
        "    )\n"
        "    out = torch.empty_like(q)\n"
        "    if rows == 0:\n"
        "        return out\n"
        "    _qsa_fp4_split_kernel[(rows, heads_kv, num_splits)](\n"
        "        q,\n"
        "        k_codes,\n"
        "        v_codes,\n"
        "        k_scales if fp4 else k_codes,\n"
        "        v_scales if fp4 else v_codes,\n"
        "        req_to_token,\n"
        "        row_requests,\n"
        "        topk_indices,\n"
        "        seq_lens,\n"
        "        m,\n"
        "        l,\n"
        "        acc,\n"
        "        scale,\n"
        "        q.stride(0),\n"
        "        req_to_token.stride(0),\n"
        "        topk_indices.stride(0),\n"
        "        topk,\n"
        "        num_splits,\n"
        "        HEADS_KV=heads_kv,\n"
        "        GROUP=group,\n"
        "        GROUP_PAD=max(16, triton.next_power_of_2(group)),\n"
        "        D=dim,\n"
        "        CHUNK=chunk,\n"
        "        BLOCK_N=block_n,\n"
        "        FP4=fp4,\n"
        "        PAGE=page,\n"
        "        num_warps=4,\n"
        "    )\n"
        "    _qsa_fp4_merge_kernel[(rows * heads_q,)](\n"
        "        m,\n"
        "        l,\n"
        "        acc,\n"
        "        out,\n"
        "        num_splits,\n"
        "        D=dim,\n"
        "        SPLITS_PAD=triton.next_power_of_2(num_splits),\n"
        "        num_warps=4,\n"
        "    )\n"
        "    return out\n"
    ),
    "sglang/kernels/ops/quantization/fp4_compressed_kv.py": (
        "from __future__ import annotations\n"
        "\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n"
        "from triton.language.extra import libdevice\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def fp4_quant_blocks(\n"
        "    v,\n"
        "    D: tl.constexpr,\n"
        "    BLK: tl.constexpr,\n"
        "    AMAX_FLOOR: tl.constexpr,\n"
        "    COMPRESSED_KV: tl.constexpr,\n"
        "):\n"
        "    vb = tl.reshape(v, (D // BLK, BLK))\n"
        "    amax = tl.max(tl.abs(vb), axis=1)\n"
        "    if COMPRESSED_KV:\n"
        "        scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)\n"
        "        scale = scale.to(tl.float8e4nv).to(tl.float32)\n"
        "        s = tl.div_rn(vb, scale[:, None])\n"
        "    else:\n"
        "        amax = tl.maximum(amax, AMAX_FLOOR) * (1.0 / 6.0)\n"
        "        # ceil_pow2 on the IEEE bits, exact at powers of two\n"
        "        bits = amax.to(tl.int32, bitcast=True)\n"
        "        expo = ((bits >> 23) & 0xFF) - 127\n"
        "        expo = expo + ((bits & 0x7FFFFF) != 0).to(tl.int32)\n"
        "        scale = ((expo + 127) << 23).to(tl.float32, bitcast=True)\n"
        "        s = vb / scale[:, None]\n"
        "    s = tl.minimum(tl.maximum(s, -6.0), 6.0)\n"
        "    mag = tl.abs(s)\n"
        "    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))\n"
        "    # torch.round is round-half-to-even; torch.sign(0) is 0\n"
        "    sgn = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))\n"
        "    q = libdevice.rint(mag / step) * step * sgn\n"
        "    return q, scale\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _store_fp4_row(x_ptr, codes_ptr, scales_ptr, src, dst, D: tl.constexpr):\n"
        "    v = tl.load(x_ptr + src + tl.arange(0, D))\n"
        "    q, scale = fp4_quant_blocks(v.to(tl.float32), D, 16, 0.0, True)\n"
        "    a = tl.abs(q)\n"
        "    mag = tl.where(a < 2.0, a * 2.0, tl.where(a < 4.0, a + 2.0, a * 0.5 + 4.0))\n"
        "    code = mag.to(tl.int32) | tl.where(q < 0, 8, 0)\n"
        "    lo, hi = tl.split(tl.reshape(code, (D // 2, 2)))\n"
        "    tl.store(\n"
        "        codes_ptr + dst * (D // 2) + tl.arange(0, D // 2), (lo | (hi << 4)).to(tl.uint8)\n"
        "    )\n"
        "    tl.store(\n"
        "        scales_ptr + dst * (D // 16) + tl.arange(0, D // 16),\n"
        "        scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True),\n"
        "    )\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def _store_compressed_kv_fp4_kernel(\n"
        "    k_ptr,\n"
        "    v_ptr,\n"
        "    loc_ptr,\n"
        "    k_codes_ptr,\n"
        "    k_scales_ptr,\n"
        "    v_codes_ptr,\n"
        "    v_scales_ptr,\n"
        "    k_stride_t,\n"
        "    k_stride_h,\n"
        "    v_stride_t,\n"
        "    v_stride_h,\n"
        "    H: tl.constexpr,\n"
        "    D: tl.constexpr,\n"
        "    HAS_V: tl.constexpr,\n"
        "):\n"
        "    r = tl.program_id(0)\n"
        "    t = (r // H).to(tl.int64)\n"
        "    h = r % H\n"
        "    dst = tl.load(loc_ptr + t).to(tl.int64) * H + h\n"
        "    _store_fp4_row(\n"
        "        k_ptr, k_codes_ptr, k_scales_ptr, t * k_stride_t + h * k_stride_h, dst, D\n"
        "    )\n"
        "    if HAS_V:\n"
        "        _store_fp4_row(\n"
        "            v_ptr, v_codes_ptr, v_scales_ptr, t * v_stride_t + h * v_stride_h, dst, D\n"
        "        )\n"
        "\n"
        "\n"
        "def _check_store(x, loc, codes, scales):\n"
        "    t, h, d = x.shape\n"
        "    assert x.stride(2) == 1 and d % 16 == 0 and d & (d - 1) == 0\n"
        "    assert loc.numel() == t and codes.dtype == scales.dtype == torch.uint8\n"
        "    assert codes.is_contiguous() and scales.is_contiguous()\n"
        "    assert codes.shape[1:] == (h, d // 2) and scales.shape[1:] == (h, d // 16)\n"
        "\n"
        "\n"
        "def store_compressed_kv_fp4(\n"
        "    x: torch.Tensor, loc: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor\n"
        ") -> None:\n"
        "    _check_store(x, loc, codes, scales)\n"
        "    t, h, d = x.shape\n"
        "    if t == 0:\n"
        "        return\n"
        "    _store_compressed_kv_fp4_kernel[(t * h,)](\n"
        "        x,\n"
        "        x,\n"
        "        loc,\n"
        "        codes,\n"
        "        scales,\n"
        "        codes,\n"
        "        scales,\n"
        "        x.stride(0),\n"
        "        x.stride(1),\n"
        "        x.stride(0),\n"
        "        x.stride(1),\n"
        "        H=h,\n"
        "        D=d,\n"
        "        HAS_V=False,\n"
        "        num_warps=4,\n"
        "    )\n"
        "\n"
        "\n"
        "def store_compressed_kv_fp4_pair(\n"
        "    k: torch.Tensor,\n"
        "    v: torch.Tensor,\n"
        "    loc: torch.Tensor,\n"
        "    k_codes: torch.Tensor,\n"
        "    k_scales: torch.Tensor,\n"
        "    v_codes: torch.Tensor,\n"
        "    v_scales: torch.Tensor,\n"
        ") -> None:\n"
        "    _check_store(k, loc, k_codes, k_scales)\n"
        "    _check_store(v, loc, v_codes, v_scales)\n"
        "    assert k.shape == v.shape\n"
        "    t, h, d = k.shape\n"
        "    if t == 0:\n"
        "        return\n"
        "    _store_compressed_kv_fp4_kernel[(t * h,)](\n"
        "        k,\n"
        "        v,\n"
        "        loc,\n"
        "        k_codes,\n"
        "        k_scales,\n"
        "        v_codes,\n"
        "        v_scales,\n"
        "        k.stride(0),\n"
        "        k.stride(1),\n"
        "        v.stride(0),\n"
        "        v.stride(1),\n"
        "        H=h,\n"
        "        D=d,\n"
        "        HAS_V=True,\n"
        "        num_warps=4,\n"
        "    )\n"
        "\n"
        "\n"
        "@triton.jit\n"
        "def dequant_compressed_kv_fp4(byte, high, scale_byte):\n"
        "    nib = tl.where(high, byte >> 4, byte & 15).to(tl.int32)\n"
        "    e = (nib >> 1) & 3\n"
        "    man = (nib & 1).to(tl.float32)\n"
        "    mag = tl.where(\n"
        "        e == 0, man * 0.5, (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32))\n"
        "    )\n"
        "    scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)\n"
        "    return tl.where((nib & 8) != 0, -mag, mag) * scale\n"
        "\n"
        "\n"
        "_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)\n"
        "\n"
        "\n"
        "def dequantize_compressed_kv_fp4(\n"
        "    codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16\n"
        ") -> torch.Tensor:\n"
        "    codes = codes.view(torch.uint8)\n"
        "    nibbles = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2).long()\n"
        "    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)\n"
        "    values = table[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)\n"
        "    scale = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)\n"
        "    return (values * scale).to(dtype)\n"
    ),
    "sglang/srt/function_call/qwen4_detector.py": (
        "import json\n"
        "import logging\n"
        "import re\n"
        "from functools import lru_cache\n"
        "from typing import Any, Collection, Literal, NamedTuple, Optional, Tuple, Union\n"
        "\n"
        "from jsonschema import Draft202012Validator\n"
        "from referencing import Registry\n"
        "from xgrammar import Grammar, StructuralTag\n"
        "from xgrammar.structural_tag import (\n"
        "    AnyTextFormat,\n"
        "    ConstStringFormat,\n"
        "    Format,\n"
        "    JSONSchemaFormat,\n"
        "    OrFormat,\n"
        "    RegexFormat,\n"
        "    SequenceFormat,\n"
        "    StarFormat,\n"
        "    TagFormat,\n"
        "    TriggeredTagsFormat,\n"
        ")\n"
        "\n"
        "from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice\n"
        "from sglang.srt.function_call.base_format_detector import BaseFormatDetector\n"
        "from sglang.srt.function_call.core_types import (\n"
        "    StreamingParseResult,\n"
        "    ToolCallItem,\n"
        "    ToolCallParseError,\n"
        "    _GetInfoFunc,\n"
        ")\n"
        "from sglang.srt.function_call.utils import _parse_finite_float, get_schema_properties\n"
        "\n"
        "try:\n"
        "    _regex = re._parser\n"
        "except AttributeError:  # Python < 3.11\n"
        "    import sre_parse as _regex\n"
        "\n"
        "logger = logging.getLogger(__name__)\n"
        "\n"
        'TOOL_CALL_OPEN = "<tool_call>"\n'
        'TOOL_CALL_CLOSE = "</tool_call>"\n'
        "\n"
        "# The call grammar is the one the Qwen4 checkpoint ships in encoding_qwen4.py /\n"
        "# qwen4_detector.py: markers count only on their own line, so the same markers\n"
        "# inside a parameter value stay part of the value. It is read by a scanner\n"
        "# rather than the checkpoint's regex, which backtracks cubically on repeated\n"
        "# unclosed function lines.\n"
        '_FUNCTION_HEADERS = ("\\n<function=", "\\r\\n<function=")\n'
        "_MAX_HEADER_LEN = max(len(header) for header in _FUNCTION_HEADERS)\n"
        '_CALL_END_RE = re.compile(rf"</function>\\r?\\n{re.escape(TOOL_CALL_CLOSE)}")\n'
        "# Characters of the body kept so closing lines split across chunks are found.\n"
        '_CALL_END_OVERLAP = len("</function>\\r\\n") + len(TOOL_CALL_CLOSE) - 1\n'
        '_PARAMETER_OPEN = "<parameter="\n'
        '_PARAMETER_CLOSE = "</parameter>"\n'
        '_THINK_OPEN = "<think>"\n'
        '_THINK_CLOSE = "</think>"\n'
        '# Where a parameter schema\'s reference to the whole parameters schema ("#")\n'
        "# points once the parameter is constrained on its own.\n"
        '_ROOT_SCHEMA_DEF = "__qwen4_parameters__"\n'
        "# Order-free matching of required parameters repeats the optional ones once\n"
        "# per gap of every order; past this many repeats the schema's order is used.\n"
        "_ORDER_FREE_BUDGET = 512\n"
        "# Longest string length bound written as a regex repetition.\n"
        "_MAX_PATTERN_LENGTH = 256\n"
        "# The most characters a pattern with an unbounded repetition may count before\n"
        "# it is left to validation (see ``_whole_text_pattern``).\n"
        "_MAX_COUNTED_WIDTH = 32\n"
        "\n"
        '_STRING_ONLY = frozenset({"string"})\n'
        "_JSON_TYPES = frozenset(\n"
        '    {"string", "integer", "number", "boolean", "object", "array", "null"}\n'
        ")\n"
        "_REJECTED = object()\n"
        "\n"
        "\n"
        "class _Block(NamedTuple):\n"
        '    """A ``<tool_call>`` block; ``body`` is None when the output ends inside it."""\n'
        "\n"
        "    name_line: str\n"
        "    body: Optional[str]\n"
        "\n"
        "\n"
        "def _resolve_local_ref(ref: Any, root_schema: Optional[dict]) -> Any:\n"
        '    """The schema a local ``$ref`` (``#``, ``#/$defs/X``, ``#/definitions/X``)\n'
        '    points to; None for any other reference."""\n'
        "    if not isinstance(ref, str) or root_schema is None:\n"
        "        return None\n"
        '    if ref == "#":\n'
        "        return root_schema\n"
        '    if not ref.startswith("#/"):\n'
        "        return None\n"
        "    target: Any = root_schema\n"
        '    for part in ref[2:].split("/"):\n'
        "        if not isinstance(target, dict):\n"
        "            return None\n"
        '        target = target.get(part.replace("~1", "/").replace("~0", "~"))\n'
        "    return target\n"
        "\n"
        "\n"
        "def _named_types(declared: Union[str, list]) -> Optional[frozenset[str]]:\n"
        "    names = {\n"
        "        str(name).lower()\n"
        "        for name in ([declared] if isinstance(declared, str) else declared)\n"
        "    }\n"
        "    if not names <= _JSON_TYPES:\n"
        "        # Not JSON Schema type names; nothing to check a value against.\n"
        "        return None\n"
        '    if "number" in names:\n'
        '        names.add("integer")\n'
        "    return frozenset(names)\n"
        "\n"
        "\n"
        "def _value_type(value: Any) -> str:\n"
        "    if value is None:\n"
        '        return "null"\n'
        "    if isinstance(value, bool):\n"
        '        return "boolean"\n'
        "    if isinstance(value, int):\n"
        '        return "integer"\n'
        "    if isinstance(value, float):\n"
        '        return "number"\n'
        "    if isinstance(value, str):\n"
        '        return "string"\n'
        '    return "object" if isinstance(value, dict) else "array"\n'
        "\n"
        "\n"
        "def _value_types(values: list) -> frozenset[str]:\n"
        '    """The types of the values an ``enum`` or ``const`` lists."""\n'
        "    types = {_value_type(value) for value in values}\n"
        '    if "number" in types:\n'
        '        types.add("integer")\n'
        "    return frozenset(types)\n"
        "\n"
        "\n"
        "def _schema_types(\n"
        "    schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()\n"
        ") -> Optional[frozenset[str]]:\n"
        '    """JSON types a parameter schema admits; None when it does not constrain\n'
        "    the type. Every keyword of the schema narrows the result, so a ``$ref`` is\n"
        "    read together with its siblings and ``allOf`` is the intersection of its\n"
        '    branches. A reference that cannot be resolved constrains nothing."""\n'
        "    if not isinstance(schema, dict):\n"
        "        return None\n"
        "    constraints: list[Optional[frozenset[str]]] = []\n"
        '    ref = schema.get("$ref")\n'
        "    if isinstance(ref, str) and ref not in open_refs:\n"
        "        constraints.append(\n"
        "            _schema_types(\n"
        "                _resolve_local_ref(ref, root_schema), root_schema, open_refs | {ref}\n"
        "            )\n"
        "        )\n"
        '    declared = schema.get("type")\n'
        "    if isinstance(declared, str) or (isinstance(declared, list) and declared):\n"
        "        constraints.append(_named_types(declared))\n"
        '    for union_key in ("anyOf", "oneOf"):\n'
        "        branches = schema.get(union_key)\n"
        "        if isinstance(branches, list) and branches:\n"
        "            admitted = [\n"
        "                _schema_types(branch, root_schema, open_refs) for branch in branches\n"
        "            ]\n"
        "            if None not in admitted:\n"
        "                constraints.append(frozenset().union(*admitted))\n"
        '    branches = schema.get("allOf")\n'
        "    if isinstance(branches, list):\n"
        "        constraints.extend(\n"
        "            _schema_types(branch, root_schema, open_refs) for branch in branches\n"
        "        )\n"
        '    if isinstance(schema.get("enum"), list) and schema["enum"]:\n'
        '        constraints.append(_value_types(schema["enum"]))\n'
        '    if "const" in schema:\n'
        '        constraints.append(_value_types([schema["const"]]))\n'
        "    constraints = [types for types in constraints if types is not None]\n"
        "    if constraints:\n"
        "        return frozenset.intersection(*constraints)\n"
        '    if "properties" in schema:\n'
        '        return frozenset({"object"})\n'
        '    if "items" in schema:\n'
        '        return frozenset({"array"})\n'
        "    return None\n"
        "\n"
        "\n"
        "def _admitted_value(value: Any, types: frozenset[str]) -> Any:\n"
        '    """``value`` as the type set admits it, or ``_REJECTED``."""\n'
        "    kind = _value_type(value)\n"
        '    if kind == "number":\n'
        '        if "number" in types:\n'
        "            return value\n"
        '        return int(value) if "integer" in types and value.is_integer() else _REJECTED\n'
        "    return value if kind in types else _REJECTED\n"
        "\n"
        "\n"
        "def _is_valid(value: Any, schema: dict, root_schema: Optional[dict]) -> bool:\n"
        "    try:\n"
        "        return (\n"
        "            Draft202012Validator(\n"
        "                root_schema if root_schema is not None else schema,\n"
        "                registry=Registry(),\n"
        "            )\n"
        "            .evolve(schema=schema)\n"
        "            .is_valid(value)\n"
        "        )\n"
        "    except Exception:\n"
        "        # The schema itself cannot be evaluated (such as an unresolvable\n"
        "        # reference); the type check already admitted the value.\n"
        "        return True\n"
        "\n"
        "\n"
        "def _decode_python_literal(\n"
        "    raw: str, types: frozenset[str], schema: dict, root_schema: Optional[dict]\n"
        ") -> Any:\n"
        '    """Fallback for Python-cased boolean/None literals (``True``, ``False``,\n'
        "    ``None``, and case-insensitive booleans such as ``TRUE``/``FALSE``) when\n"
        '    ``json.loads`` fails on a typed parameter."""\n'
        "    stripped = raw.strip()\n"
        "    lowered = stripped.lower()\n"
        '    if lowered in ("true", "false") and "boolean" in types:\n'
        '        candidate: Any = lowered == "true"\n'
        '    elif stripped == "None" and "null" in types:\n'
        "        candidate = None\n"
        "    else:\n"
        "        return raw\n"
        '    if "string" in types:\n'
        "        # Keep raw as a string whenever the schema admits it; only coerce when\n"
        '        # only the Python literal is valid (e.g. enum: [true, "yes"] or [null, "a"]).\n'
        "        if _is_valid(raw, schema, root_schema) or not _is_valid(\n"
        "            candidate, schema, root_schema\n"
        "        ):\n"
        "            return raw\n"
        "        return candidate\n"
        "    return candidate if _is_valid(candidate, schema, root_schema) else raw\n"
        "\n"
        "\n"
        "def _decode_value(raw: str, schema: Any, root_schema: Optional[dict]) -> Any:\n"
        '    """Decode one parameter value: JSON first, kept as the raw string whenever\n'
        "    the JSON value is not one the schema admits.\n"
        "\n"
        "    The checkpoint writes a string and the JSON text of the same characters\n"
        "    identically, so a schema that admits a string next to other types is\n"
        "    ambiguous. A number, boolean, object or array that validates against the\n"
        "    schema is taken as that value, whichever order the schema lists its types\n"
        "    in; ``null`` and a quoted string stay the raw string, as the checkpoint\n"
        "    reads them, while the schema admits that string.\n"
        "\n"
        "    When ``json.loads`` fails on a typed parameter, Python-cased booleans\n"
        "    (case-insensitive ``true``/``false``, e.g. ``True``/``False``/``TRUE``)\n"
        "    and ``None`` are decoded when the schema admits ``boolean`` or ``null``\n"
        "    respectively and the decoded value validates against the schema (including\n"
        "    ``const``/``enum``). Parameters typed as ``string`` only, untyped\n"
        "    parameters, and string unions that admit the raw text (such as\n"
        '    ``["string", "boolean"]`` or ``["string", "null"]``) keep the raw string.\n'
        '    """\n'
        "    types = _schema_types(schema, root_schema)\n"
        "    if types == _STRING_ONLY:\n"
        "        return raw\n"
        "    try:\n"
        "        # A non-finite number would serialize to NaN/Infinity, which is not JSON.\n"
        "        value = json.loads(\n"
        "            raw, parse_constant=_parse_finite_float, parse_float=_parse_finite_float\n"
        "        )\n"
        "    except (ValueError, RecursionError):\n"
        "        if types is None:\n"
        "            return raw\n"
        "        return _decode_python_literal(raw, types, schema, root_schema)\n"
        "    if types is None:\n"
        "        return value\n"
        '    if "string" in types:\n'
        "        if value is None or isinstance(value, str):\n"
        "            # The text itself, unless only the JSON value is one the schema\n"
        '            # admits (an enum that lists null but not "null").\n'
        "            if _is_valid(raw, schema, root_schema) or not _is_valid(\n"
        "                value, schema, root_schema\n"
        "            ):\n"
        "                return raw\n"
        "            return value\n"
        "        value = _admitted_value(value, types)\n"
        "        if value is _REJECTED or not _is_valid(value, schema, root_schema):\n"
        "            return raw\n"
        "        return value\n"
        "    if value is None:\n"
        '        return None if "null" in types else raw\n'
        "    value = _admitted_value(value, types)\n"
        "    return raw if value is _REJECTED else value\n"
        "\n"
        "\n"
        "def _function(name: str, tools: Optional[list[Tool]]) -> Optional[Any]:\n"
        "    for tool in tools or []:\n"
        '        if tool.type == "function" and tool.function.name == name:\n'
        "            return tool.function\n"
        "    return None\n"
        "\n"
        "\n"
        "def _parameter_key(line: str) -> Optional[str]:\n"
        '    if line.startswith(_PARAMETER_OPEN) and line.endswith(">"):\n'
        "        return line[len(_PARAMETER_OPEN) : -1]\n"
        "    return None\n"
        "\n"
        "\n"
        "def _malformed(reason: str) -> ToolCallParseError:\n"
        "    # The message reaches the client, so it never quotes the model's output.\n"
        "    return ToolCallParseError(\n"
        '        f"Malformed Qwen4 tool call: {reason}", error_type="malformed_tool_call"\n'
        "    )\n"
        "\n"
        "\n"
        "class _Parameters(NamedTuple):\n"
        "    values: dict[str, str]\n"
        "    repaired: bool\n"
        "    # Parameters the body never opens, though a line inside another value\n"
        "    # would open them: the body also reads as that parameter starting there.\n"
        "    embedded: set[str]\n"
        "\n"
        "\n"
        "def _parse_parameters(\n"
        "    body: str, declared: Collection[str], *, repair: bool, split: bool = False\n"
        ") -> _Parameters:\n"
        '    """Read every line of a function body into ``{key: raw value}``.\n'
        "\n"
        "    Without ``repair`` this is the checkpoint's format: each parameter ends at\n"
        "    its first ``</parameter>`` line and only blank lines are outside one. With\n"
        "    ``repair``, a parameter whose closing line is missing or misspelled is\n"
        "    closed where the body can only continue outside it: at the end of the\n"
        "    body and, with ``split``, at the opening line of a parameter in\n"
        "    ``declared`` not read yet. Anything else raises ToolCallParseError;\n"
        "    nothing is skipped.\n"
        '    """\n'
        '    lines = body.split("\\n")\n'
        '    if lines[-1] == "":\n'
        "        # The newline before </function>.\n"
        "        lines.pop()\n"
        "\n"
        "    def ends_parameter(index: int) -> bool:\n"
        '        """Whether the lines from ``index`` on are outside a parameter."""\n'
        "        while index < len(lines) and not lines[index].strip():\n"
        "            index += 1\n"
        "        return index == len(lines) or _parameter_key(lines[index]) is not None\n"
        "\n"
        "    values: dict[str, str] = {}\n"
        "    repaired = False\n"
        "    embedded: set[str] = set()\n"
        "    key: Optional[str] = None\n"
        "    value_lines: list[str] = []\n"
        "\n"
        "    def close_unterminated() -> None:\n"
        "        if not repair:\n"
        '            raise _malformed(f"a parameter has no {_PARAMETER_CLOSE} line")\n'
        "        if not value_lines:\n"
        '            raise _malformed("a parameter has no value and no closing line")\n'
        '        if value_lines[-1].startswith("</"):\n'
        "            raise _malformed(\n"
        '                f"a parameter ends with a closing line other than {_PARAMETER_CLOSE}"\n'
        "            )\n"
        '        values[key] = "\\n".join(value_lines)\n'
        "\n"
        "    for index, line in enumerate(lines):\n"
        "        if key is None:\n"
        "            key = _parameter_key(line)\n"
        "            if key is not None:\n"
        "                value_lines = []\n"
        "            elif line.strip():\n"
        '                raise _malformed("text outside a parameter")\n'
        "            continue\n"
        "        if line == _PARAMETER_CLOSE:\n"
        '            values[key] = "\\n".join(value_lines)\n'
        "            key = None\n"
        "            continue\n"
        "        if (\n"
        "            repair\n"
        "            and line.startswith(_PARAMETER_CLOSE[:-1])\n"
        "            and ends_parameter(index + 1)\n"
        "        ):\n"
        "            # A misspelled closing line such as </parameter1>.\n"
        "            if not value_lines:\n"
        '                raise _malformed("a parameter has no value")\n'
        '            values[key] = "\\n".join(value_lines)\n'
        "            repaired = True\n"
        "            key = None\n"
        "            continue\n"
        "        next_key = _parameter_key(line)\n"
        "        if (\n"
        "            next_key is not None\n"
        "            and next_key != key\n"
        "            and next_key in declared\n"
        "            and next_key not in values\n"
        "        ):\n"
        "            if split:\n"
        "                close_unterminated()\n"
        "                repaired = True\n"
        "                key, value_lines = next_key, []\n"
        "                continue\n"
        "            embedded.add(next_key)\n"
        "        value_lines.append(line)\n"
        "    if key is not None:\n"
        "        close_unterminated()\n"
        "        repaired = True\n"
        "    return _Parameters(values, repaired, embedded - set(values))\n"
        "\n"
        "\n"
        "def _read_arguments(\n"
        "    body: str, root_schema: Optional[dict]\n"
        ") -> tuple[dict[str, Any], bool]:\n"
        '    """The arguments of a function body, and whether reading them took a repair.\n'
        "\n"
        "    A body in the checkpoint's format is read as the checkpoint reads it. The\n"
        "    one exception is a required parameter the body never opens while a line\n"
        "    inside another value would open it: its predecessor was not closed, so the\n"
        "    body is read with that parameter starting there, if that reading\n"
        "    satisfies the function's schema. No other schema violation is a reason to\n"
        "    read a closed value differently.\n"
        '    """\n'
        "    if not body or body.isspace():\n"
        "        return {}, False\n"
        "    properties = get_schema_properties(root_schema)\n"
        '    additional = (root_schema or {}).get("additionalProperties")\n'
        "\n"
        "    def read(declared: Collection[str], **mode: bool) -> tuple[dict, _Parameters]:\n"
        "        parameters = _parse_parameters(body, declared, **mode)\n"
        "        arguments = {\n"
        "            key: _decode_value(\n"
        "                value,\n"
        "                # An undeclared parameter is an additional property.\n"
        "                properties[key] if key in properties else additional,\n"
        "                root_schema,\n"
        "            )\n"
        "            for key, value in parameters.values.items()\n"
        "        }\n"
        "        return arguments, parameters\n"
        "\n"
        "    reading = None\n"
        "    error: Optional[ToolCallParseError] = None\n"
        "    for repair in (False, True):\n"
        "        try:\n"
        "            reading = read(properties, repair=repair)\n"
        "            break\n"
        "        except ToolCallParseError as exc:\n"
        "            error = exc\n"
        "    if reading is None:\n"
        "        # No reading without cutting a value at another parameter's opening.\n"
        "        try:\n"
        "            arguments, parameters = read(properties, repair=True, split=True)\n"
        "        except ToolCallParseError:\n"
        "            raise error\n"
        "        return arguments, parameters.repaired\n"
        "    arguments, parameters = reading\n"
        "    unopened = parameters.embedded & _required_keys(root_schema, root_schema)\n"
        "    if unopened:\n"
        "        try:\n"
        "            split = read(unopened, repair=True, split=True)\n"
        "        except ToolCallParseError:\n"
        "            split = None\n"
        "        if split is not None and _is_valid(split[0], root_schema, root_schema):\n"
        "            return split[0], split[1].repaired\n"
        "    return arguments, parameters.repaired\n"
        "\n"
        "\n"
        "def _decode_block(\n"
        "    block: _Block, tools: Optional[list[Tool]]\n"
        ") -> tuple[dict[str, Any], bool]:\n"
        '    """The call a closed block describes, and whether its body was repaired."""\n'
        '    name_line = block.name_line.removesuffix("\\r")\n'
        '    name = name_line[:-1].strip() if name_line.endswith(">") else ""\n'
        "    if not name:\n"
        '        raise _malformed("the function line names no function")\n'
        "    function = _function(name, tools)\n"
        "    parameters = function.parameters if function is not None else None\n"
        "    root_schema = parameters if isinstance(parameters, dict) else None\n"
        '    arguments, repaired = _read_arguments(block.body.replace("\\r\\n", "\\n"), root_schema)\n'
        "    if (\n"
        "        function is not None\n"
        "        and function.strict\n"
        "        and root_schema is not None\n"
        "        and not _is_valid(arguments, root_schema, root_schema)\n"
        "    ):\n"
        "        # A strict function promises arguments of its schema, also where the\n"
        "        # grammar cannot express a constraint or no grammar was installed.\n"
        '        raise _malformed("the arguments do not match the function\'s strict schema")\n'
        '    return {"name": name, "arguments": arguments}, repaired\n'
        "\n"
        "\n"
        "def _one_of(formats: list[Format]) -> Format:\n"
        "    return formats[0] if len(formats) == 1 else OrFormat(elements=formats)\n"
        "\n"
        "\n"
        "def _refers_to_root(node: Any) -> bool:\n"
        "    if isinstance(node, dict):\n"
        '        return node.get("$ref") == "#" or any(map(_refers_to_root, node.values()))\n'
        "    return isinstance(node, list) and any(map(_refers_to_root, node))\n"
        "\n"
        "\n"
        "def _point_root_refs_at_def(node: Any) -> Any:\n"
        "    if isinstance(node, dict):\n"
        "        return {\n"
        "            key: (\n"
        '                f"#/$defs/{_ROOT_SCHEMA_DEF}"\n'
        '                if key == "$ref" and value == "#"\n'
        "                else _point_root_refs_at_def(value)\n"
        "            )\n"
        "            for key, value in node.items()\n"
        "        }\n"
        "    if isinstance(node, list):\n"
        "        return [_point_root_refs_at_def(item) for item in node]\n"
        "    return node\n"
        "\n"
        "\n"
        "def _standalone_schema(schema: dict, root_schema: dict) -> dict:\n"
        '    """``schema`` with what its local references need from ``root_schema``."""\n'
        "    standalone = dict(schema)\n"
        '    defs = dict(root_schema.get("$defs") or {})\n'
        "    if _refers_to_root(root_schema):\n"
        "        defs[_ROOT_SCHEMA_DEF] = {\n"
        "            key: value\n"
        "            for key, value in root_schema.items()\n"
        '            if key not in ("$defs", "definitions")\n'
        "        }\n"
        "    if defs:\n"
        '        standalone["$defs"] = defs\n'
        '    if isinstance(root_schema.get("definitions"), dict):\n'
        '        standalone["definitions"] = root_schema["definitions"]\n'
        "    return _point_root_refs_at_def(standalone)\n"
        "\n"
        "\n"
        "def _sequence(formats: list[Format]) -> Format:\n"
        "    if not formats:\n"
        '        return ConstStringFormat(value="")\n'
        "    return formats[0] if len(formats) == 1 else SequenceFormat(elements=formats)\n"
        "\n"
        "\n"
        "@lru_cache(maxsize=1024)\n"
        "def _compiles(pattern: str) -> bool:\n"
        "    try:\n"
        "        Grammar.from_regex(pattern)\n"
        "    except Exception:\n"
        "        return False\n"
        "    return True\n"
        "\n"
        "\n"
        "def _regex_cost(items: Any, repeated: bool = False) -> Optional[Tuple[int, int, bool]]:\n"
        '    """For one match of a parsed regex: the most variable repetitions (``*``,\n'
        "    ``+``, ``?``, ``{m,n}``) it goes through, the most characters its counted\n"
        "    parts cover (an unbounded repetition counts its minimum), and whether a\n"
        "    repetition in it is unbounded. None for a regex the grammar is not given\n"
        "    at all.\n"
        "\n"
        "    Not given are a variable repetition or an alternation inside a repetition,\n"
        "    and constructs whose meaning differs between the grammar and JSON Schema\n"
        "    (``.`` and newlines, lookarounds, backreferences, lazy repetition, flags).\n"
        '    """\n'
        "    repeats = width = 0\n"
        "    unbounded = False\n"
        "    for op, argument in items:\n"
        "        if op in (_regex.LITERAL, _regex.NOT_LITERAL, _regex.IN):\n"
        "            width += 1\n"
        "            continue\n"
        "        times = 1\n"
        "        if op is _regex.MAX_REPEAT:\n"
        "            low, high, body = argument\n"
        "            inner = _regex_cost(body, repeated or high > 1)\n"
        "            if low != high:\n"
        "                if repeated:\n"
        "                    return None\n"
        "                repeats += 1\n"
        "            unbounded = unbounded or high == _regex.MAXREPEAT\n"
        "            times = max(low, 1) if high == _regex.MAXREPEAT else high\n"
        "        elif op is _regex.SUBPATTERN:\n"
        "            _, add_flags, del_flags, body = argument\n"
        "            inner = None if add_flags or del_flags else _regex_cost(body, repeated)\n"
        "        elif op is _regex.BRANCH and not repeated:\n"
        "            costs = [_regex_cost(branch) for branch in argument[1]]\n"
        "            inner = None if None in costs else tuple(map(max, zip(*costs)))\n"
        "        else:\n"
        "            return None\n"
        "        if inner is None:\n"
        "            return None\n"
        "        repeats += inner[0]\n"
        "        width += inner[1] * times\n"
        "        unbounded = unbounded or inner[2]\n"
        "    return repeats, width, unbounded\n"
        "\n"
        "\n"
        "def _whole_text_pattern(pattern: str) -> Optional[str]:\n"
        '    """The regex between the anchors of ``^...$``; None for any other pattern\n'
        "    and for one the grammar should not match.\n"
        "\n"
        "    The grammar tracks every way a text matches, so what a pattern costs is\n"
        "    how many ways its repetitions can share a run of characters:\n"
        "\n"
        "    - Two variable repetitions in one match, however far apart, share it in\n"
        "      a number of ways that grows with its length: ``(a+)+`` and ``a*aa*aa*``\n"
        "      take seconds for a few kilobytes. A pattern has at most one.\n"
        "    - An unbounded repetition shares it with the counted characters around it\n"
        "      in as many ways as there are of those: ``a*a{4096}`` and ``a{1000,}``\n"
        "      take a second for 5,000 characters. Such a pattern counts at most\n"
        "      ``_MAX_COUNTED_WIDTH`` characters, and any other, whose text is no\n"
        "      longer than what it counts, at most ``_MAX_PATTERN_LENGTH``.\n"
        '    """\n'
        "    try:\n"
        "        parsed = _regex.parse(pattern)\n"
        "    except Exception:\n"
        "        return None\n"
        "    items = list(parsed)\n"
        "    if (\n"
        "        len(items) < 2\n"
        "        or items[0] != (_regex.AT, _regex.AT_BEGINNING)\n"
        "        or items[-1] != (_regex.AT, _regex.AT_END)\n"
        "        or parsed.state.flags & ~re.UNICODE\n"
        "    ):\n"
        "        return None\n"
        "    cost = _regex_cost(items[1:-1])\n"
        "    if cost is None:\n"
        "        return None\n"
        "    repeats, width, unbounded = cost\n"
        "    if repeats > 1 or width > (\n"
        "        _MAX_COUNTED_WIDTH if unbounded else _MAX_PATTERN_LENGTH\n"
        "    ):\n"
        "        return None\n"
        "    return pattern[1:-1]\n"
        "\n"
        "\n"
        "def _string_pattern(schema: dict) -> Optional[str]:\n"
        '    """A regex for the whole text of a string schema\'s ``pattern`` or length\n'
        "    bounds; None when it has none or they are not expressible, which leaves\n"
        '    them to the validation of the decoded call."""\n'
        '    pattern = schema.get("pattern")\n'
        '    min_length = schema.get("minLength")\n'
        '    max_length = schema.get("maxLength")\n'
        "    has_length = min_length is not None or max_length is not None\n"
        "    if isinstance(pattern, str) and not has_length:\n"
        "        # A JSON Schema pattern matches anywhere unless it is anchored.\n"
        "        regex = _whole_text_pattern(pattern)\n"
        "        if regex is None:\n"
        "            return None\n"
        "    elif pattern is None and has_length:\n"
        "        if not all(\n"
        "            bound is None\n"
        "            or (isinstance(bound, int) and 0 <= bound <= _MAX_PATTERN_LENGTH)\n"
        "            for bound in (min_length, max_length)\n"
        "        ) or (max_length is None and min_length > _MAX_COUNTED_WIDTH):\n"
        "            return None\n"
        '        upper = "" if max_length is None else max_length\n'
        '        regex = rf"[\\s\\S]{{{min_length or 0},{upper}}}"\n'
        "    else:\n"
        "        return None\n"
        "    return regex if _compiles(regex) else None\n"
        "\n"
        "\n"
        "def _as_text(value: Any) -> str:\n"
        '    """A value as the checkpoint writes it in a parameter."""\n'
        "    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)\n"
        "\n"
        "\n"
        "def _value_format(schema: Any, root_schema: dict) -> Optional[Format]:\n"
        '    """The text of a parameter value of ``schema``; None when no value\n'
        "    satisfies it. A value the decoder keeps as text is text here, any other\n"
        '    value is JSON of its schema."""\n'
        "    if schema is False:\n"
        "        return None\n"
        "    if not isinstance(schema, dict):\n"
        "        return AnyTextFormat()\n"
        '    choices = [schema["const"]] if "const" in schema else schema.get("enum")\n'
        "    if isinstance(choices, list):\n"
        "        texts = list(dict.fromkeys(_as_text(choice) for choice in choices))\n"
        "        return (\n"
        "            _one_of([ConstStringFormat(value=text) for text in texts])\n"
        "            if texts\n"
        "            else None\n"
        "        )\n"
        "    types = _schema_types(schema, root_schema)\n"
        '    if types is None or "string" in types:\n'
        "        pattern = _string_pattern(schema) if types == _STRING_ONLY else None\n"
        "        return AnyTextFormat() if pattern is None else RegexFormat(pattern=pattern)\n"
        "    if not types:\n"
        "        return None\n"
        "    return JSONSchemaFormat(json_schema=_standalone_schema(schema, root_schema))\n"
        "\n"
        "\n"
        "def _parameter_tag(key: str, content: Format) -> TagFormat:\n"
        "    return TagFormat(\n"
        '        begin=f"{_PARAMETER_OPEN}{key}>\\n", content=content, end="\\n</parameter>\\n"\n'
        "    )\n"
        "\n"
        "\n"
        "def _regex_literal(char: str) -> str:\n"
        '    return char if char.isalnum() or char == "_" else "\\\\" + char\n'
        "\n"
        "\n"
        "def _other_names_pattern(names: set[str]) -> str:\n"
        '    """A regex for every parameter name that is none of ``names``."""\n'
        "\n"
        "    def rest(suffixes: set[str]) -> str:\n"
        '        """What may follow a prefix shared by ``suffixes`` of the names."""\n'
        "        heads = sorted({suffix[0] for suffix in suffixes if suffix})\n"
        '        excluded = "".join("\\\\" + head if head in "\\\\]^-" else head for head in heads)\n'
        '        branches = [rf"[^>\\n{excluded}][^>\\n]*"]\n'
        "        for head in heads:\n"
        "            tails = {suffix[1:] for suffix in suffixes if suffix[:1] == head}\n"
        "            # The prefix itself is another name unless it is one of the names.\n"
        '            optional = "" if "" in tails else "?"\n'
        '            branches.append(f"{_regex_literal(head)}({rest(tails)}){optional}")\n'
        '        return "|".join(branches)\n'
        "\n"
        "    return rest(names)\n"
        "\n"
        "\n"
        "def _additional_parameter_format(names: set[str], content: Format) -> Optional[Format]:\n"
        '    """A parameter the schema does not declare: any name but the declared ones."""\n'
        "    pattern = _other_names_pattern(names)\n"
        "    if not _compiles(pattern):\n"
        "        return None\n"
        "    return SequenceFormat(\n"
        "        elements=[\n"
        "            ConstStringFormat(value=_PARAMETER_OPEN),\n"
        "            RegexFormat(pattern=pattern),\n"
        '            TagFormat(begin=">\\n", content=content, end="\\n</parameter>\\n"),\n'
        "        ]\n"
        "    )\n"
        "\n"
        "\n"
        "def _required_keys(\n"
        "    schema: Any, root_schema: Optional[dict], open_refs: frozenset[str] = frozenset()\n"
        ") -> set[str]:\n"
        '    """Keys the schema requires, through ``allOf`` and local references."""\n'
        "    if not isinstance(schema, dict):\n"
        "        return set()\n"
        '    required = schema.get("required")\n'
        "    keys = (\n"
        "        {key for key in required if isinstance(key, str)}\n"
        "        if isinstance(required, list)\n"
        "        else set()\n"
        "    )\n"
        '    ref = schema.get("$ref")\n'
        "    if isinstance(ref, str) and ref not in open_refs:\n"
        "        keys |= _required_keys(\n"
        "            _resolve_local_ref(ref, root_schema), root_schema, open_refs | {ref}\n"
        "        )\n"
        '    branches = schema.get("allOf")\n'
        "    if isinstance(branches, list):\n"
        "        for branch in branches:\n"
        "            keys |= _required_keys(branch, root_schema, open_refs)\n"
        "    return keys\n"
        "\n"
        "\n"
        "def _order_free_size(required: int) -> int:\n"
        '    """Gaps in the grammar that takes ``required`` parameters in any order."""\n'
        "    return 1 if required == 0 else 1 + required * _order_free_size(required - 1)\n"
        "\n"
        "\n"
        "def _in_any_order(required: list[Format], gap: list[Format]) -> list[Format]:\n"
        '    """Every order of ``required``, each written once, with ``gap`` (the\n'
        '    optional parameters) before, between and after them."""\n'
        "    if not required:\n"
        "        return gap\n"
        "    return [\n"
        "        *gap,\n"
        "        _one_of(\n"
        "            [\n"
        "                _sequence(\n"
        "                    [\n"
        "                        first,\n"
        "                        *_in_any_order(required[:index] + required[index + 1 :], gap),\n"
        "                    ]\n"
        "                )\n"
        "                for index, first in enumerate(required)\n"
        "            ]\n"
        "        ),\n"
        "    ]\n"
        "\n"
        "\n"
        "def _parameters_format(parameters: Any, strict: bool) -> Optional[Format]:\n"
        '    """The lines between a function line and ``</function>``; None when the\n'
        "    schema admits no call.\n"
        "\n"
        "    Each required parameter is written exactly once and the optional ones\n"
        "    anywhere around them. Parameters come in any order while the grammar that\n"
        "    tracks which required ones were written stays small; past that they follow\n"
        "    the schema's order.\n"
        '    """\n'
        "    if not strict or not isinstance(parameters, dict):\n"
        "        return StarFormat(content=_additional_parameter_format(set(), AnyTextFormat()))\n"
        "    properties = dict(get_schema_properties(parameters))\n"
        '    additional = parameters.get("additionalProperties")\n'
        "    additional_allowed = additional not in (None, False)\n"
        "    required_keys = _required_keys(parameters, parameters)\n"
        "    for key in required_keys - set(properties):\n"
        "        # Required and not declared: an additional property with a known name.\n"
        "        properties[key] = additional if additional_allowed else False\n"
        "    required: list[Format] = []\n"
        "    optional: list[Format] = []\n"
        "    for key, schema in properties.items():\n"
        "        content = (\n"
        "            _value_format(schema, parameters)\n"
        '            if key and ">" not in key and "\\n" not in key\n'
        "            else None\n"
        "        )\n"
        "        if content is not None:\n"
        "            tag = _parameter_tag(key, content)\n"
        "            (required if key in required_keys else optional).append(tag)\n"
        "        elif key in required_keys:\n"
        "            return None\n"
        "    if additional_allowed:\n"
        "        content = _value_format(additional, parameters)\n"
        "        other = content and _additional_parameter_format(set(properties), content)\n"
        "        if other is not None:\n"
        "            optional.append(other)\n"
        "    gap: list[Format] = [StarFormat(content=_one_of(optional))] if optional else []\n"
        "    if _order_free_size(len(required)) * (len(optional) + 1) <= _ORDER_FREE_BUDGET:\n"
        "        return _sequence(_in_any_order(required, gap))\n"
        "    return _sequence([*gap, *(part for tag in required for part in (tag, *gap))])\n"
        "\n"
        "\n"
        "def _call_tag(tool: Tool) -> Optional[TagFormat]:\n"
        "    function = tool.function\n"
        "    content = _parameters_format(function.parameters, bool(function.strict))\n"
        "    if content is None:\n"
        "        return None\n"
        "    return TagFormat(\n"
        '        begin=f"{TOOL_CALL_OPEN}\\n<function={function.name}>\\n",\n'
        "        content=content,\n"
        '        end=f"</function>\\n{TOOL_CALL_CLOSE}",\n'
        "    )\n"
        "\n"
        "\n"
        "class _CallScanner:\n"
        '    """Splits generated text into content and ``<tool_call>`` blocks.\n'
        "\n"
        "    Each character is read once: content is released as it arrives, and the\n"
        "    text of a block is collected in pieces until its closing lines arrive.\n"
        '    """\n'
        "\n"
        "    def __init__(self):\n"
        "        # Text not settled yet: a possible start of <tool_call>, of the\n"
        "        # function line after it, or of a call's closing lines.\n"
        '        self._held = ""\n'
        "        # Pieces of the block being read; None outside a block.\n"
        "        self._parts: Optional[list[str]] = None\n"
        "        self._name_line: Optional[str] = None\n"
        "\n"
        "    @staticmethod\n"
        "    def _function_name_start(data: str, start: int) -> Optional[int]:\n"
        '        """Where the function name starts when a function line follows\n'
        '        ``<tool_call>``; -1 when one does not, None when more text decides."""\n'
        "        for header in _FUNCTION_HEADERS:\n"
        "            if data.startswith(header, start):\n"
        "                return start + len(header)\n"
        "        if len(data) - start < _MAX_HEADER_LEN:\n"
        "            rest = data[start:]\n"
        "            if any(header.startswith(rest) for header in _FUNCTION_HEADERS):\n"
        "                return None\n"
        "        return -1\n"
        "\n"
        "    @staticmethod\n"
        "    def _partial_open_len(data: str, start: int) -> int:\n"
        "        for size in range(min(len(TOOL_CALL_OPEN) - 1, len(data) - start), 0, -1):\n"
        "            if data.endswith(TOOL_CALL_OPEN[:size]):\n"
        "                return size\n"
        "        return 0\n"
        "\n"
        "    def feed(self, text: str) -> list[Union[str, _Block]]:\n"
        "        events: list[Union[str, _Block]] = []\n"
        "        data = self._held + text\n"
        '        self._held = ""\n'
        "        pos = 0\n"
        "        while True:\n"
        "            if self._parts is None:\n"
        "                open_pos = data.find(TOOL_CALL_OPEN, pos)\n"
        "                if open_pos < 0:\n"
        "                    end = len(data) - self._partial_open_len(data, pos)\n"
        "                    if end > pos:\n"
        "                        events.append(data[pos:end])\n"
        "                    self._held = data[end:]\n"
        "                    return events\n"
        "                if open_pos > pos:\n"
        "                    events.append(data[pos:open_pos])\n"
        "                name_start = self._function_name_start(\n"
        "                    data, open_pos + len(TOOL_CALL_OPEN)\n"
        "                )\n"
        "                if name_start is None:\n"
        "                    self._held = data[open_pos:]\n"
        "                    return events\n"
        "                if name_start < 0:\n"
        "                    # Not followed by a function line: the tag is ordinary text.\n"
        "                    events.append(TOOL_CALL_OPEN)\n"
        "                    pos = open_pos + len(TOOL_CALL_OPEN)\n"
        "                    continue\n"
        "                self._parts = []\n"
        "                self._name_line = None\n"
        "                pos = name_start\n"
        "            if self._name_line is None:\n"
        '                newline = data.find("\\n", pos)\n'
        "                if newline < 0:\n"
        "                    self._parts.append(data[pos:])\n"
        "                    return events\n"
        "                self._parts.append(data[pos:newline])\n"
        '                self._name_line = "".join(self._parts)\n'
        "                self._parts = []\n"
        "                pos = newline + 1\n"
        "            call_end = _CALL_END_RE.search(data, pos)\n"
        "            if call_end is None:\n"
        "                # The end of the body may be the start of the closing lines.\n"
        "                settled = max(pos, len(data) - _CALL_END_OVERLAP)\n"
        "                self._parts.append(data[pos:settled])\n"
        "                self._held = data[settled:]\n"
        "                return events\n"
        "            self._parts.append(data[pos : call_end.start()])\n"
        '            events.append(_Block(self._name_line, "".join(self._parts)))\n'
        "            self._parts = None\n"
        "            pos = call_end.end()\n"
        "\n"
        "    def finish(self) -> list[Union[str, _Block]]:\n"
        '        """End of the output: what is still held is content, unless a call was\n'
        '        opened, which is then a block without a body."""\n'
        "        events: list[Union[str, _Block]] = []\n"
        "        if self._parts is not None or self._held.startswith(TOOL_CALL_OPEN):\n"
        '            events.append(_Block(self._name_line or "", None))\n'
        "        elif self._held:\n"
        "            events.append(self._held)\n"
        '        self._held = ""\n'
        "        self._parts = None\n"
        "        return events\n"
        "\n"
        "\n"
        "class Qwen4Detector(BaseFormatDetector):\n"
        '    """Detector for Qwen4\'s XML tool calls.\n'
        "\n"
        "    Format (``<tool_call>`` and ``</tool_call>`` are control tokens):\n"
        "\n"
        "        <tool_call>\n"
        "        <function=NAME>\n"
        "        <parameter=KEY>\n"
        "        VALUE\n"
        "        </parameter>\n"
        "        </function>\n"
        "        </tool_call>\n"
        "\n"
        "    A call is emitted whole once its closing lines arrive. A block that does\n"
        "    not become a call (the output ends inside it, or its body is not a list of\n"
        "    parameters) is never content and never a call: it is dropped,\n"
        "    ``parse_error`` describes it, and ``incomplete_tool_call_indices`` holds\n"
        "    the index an unfinished call would have had. Serving raises ``parse_error``\n"
        "    when the model ended the turn itself, and keeps ``length`` otherwise.\n"
        '    """\n'
        "\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.bot_token = TOOL_CALL_OPEN\n"
        "        self.eot_token = TOOL_CALL_CLOSE\n"
        "        self.parse_error: Optional[ToolCallParseError] = None\n"
        "        self.incomplete_tool_call_indices: set[int] = set()\n"
        "        self.repaired_tool_call_count = 0\n"
        "        self._scanner = _CallScanner()\n"
        "        # Text after a block is dropped while it is only whitespace.\n"
        "        self._after_block = False\n"
        "        self._held_space: list[str] = []\n"
        "\n"
        "    def has_tool_call(self, text: str) -> bool:\n"
        "        return TOOL_CALL_OPEN in text\n"
        "\n"
        "    def detect_and_parse(self, text: str, tools: list[Tool]) -> StreamingParseResult:\n"
        "        stream = type(self)()\n"
        "        results = [*stream.parse_streaming_segments(text, tools), stream.finish(tools)]\n"
        "        self.parse_error = stream.parse_error\n"
        "        self.incomplete_tool_call_indices = stream.incomplete_tool_call_indices\n"
        "        self.repaired_tool_call_count = stream.repaired_tool_call_count\n"
        "        return StreamingParseResult(\n"
        '            normal_text="".join(result.normal_text for result in results),\n'
        "            calls=[call for result in results for call in result.calls],\n"
        "        )\n"
        "\n"
        "    def _content(self, text: str) -> str:\n"
        "        if not self._after_block:\n"
        "            return text\n"
        "        if not text or text.isspace():\n"
        "            self._held_space.append(text)\n"
        '            return ""\n'
        '        text = "".join(self._held_space) + text\n'
        "        self._held_space = []\n"
        "        self._after_block = False\n"
        "        return text\n"
        "\n"
        "    def _call(self, block: _Block, tools: list[Tool]) -> Optional[ToolCallItem]:\n"
        "        self._after_block = True\n"
        "        self._held_space = []\n"
        "        if block.body is None:\n"
        "            error = ToolCallParseError(\n"
        '                "Incomplete Qwen4 tool call: the output ended inside a "\n'
        '                f"{TOOL_CALL_OPEN} block",\n'
        '                error_type="incomplete_tool_call",\n'
        "            )\n"
        "            self.incomplete_tool_call_indices.add(self.current_tool_id + 1)\n"
        "        else:\n"
        "            try:\n"
        "                call, repaired = _decode_block(block, tools)\n"
        "            except ToolCallParseError as exc:\n"
        "                error = exc\n"
        "            else:\n"
        "                self.current_tool_id += 1\n"
        "                self.repaired_tool_call_count += repaired\n"
        "                item = ToolCallItem(\n"
        "                    tool_index=self.current_tool_id,\n"
        '                    name=call["name"],\n'
        '                    parameters=json.dumps(call["arguments"], ensure_ascii=False),\n'
        "                )\n"
        "                self.prev_tool_call_arr.append(call)\n"
        "                self.streamed_args_for_tool.append(item.parameters)\n"
        "                return item\n"
        "        # Serving logs the error with its request when it raises it.\n"
        '        logger.debug("%s; the block is dropped", error)\n'
        "        self.parse_error = self.parse_error or error\n"
        "        return None\n"
        "\n"
        "    def _results(\n"
        "        self, events: list[Union[str, _Block]], tools: list[Tool]\n"
        "    ) -> list[StreamingParseResult]:\n"
        '        """Results in generation order; each is sent text first, then calls."""\n'
        "        results: list[tuple[list[str], list[ToolCallItem]]] = [([], [])]\n"
        "        for event in events:\n"
        "            if isinstance(event, _Block):\n"
        "                call = self._call(event, tools)\n"
        "                if call is not None:\n"
        "                    results[-1][1].append(call)\n"
        "                continue\n"
        "            text = self._content(event)\n"
        "            if text:\n"
        "                if results[-1][1]:\n"
        "                    results.append(([], []))\n"
        "                results[-1][0].append(text)\n"
        "        return [\n"
        '            StreamingParseResult(normal_text="".join(texts), calls=calls)\n'
        "            for texts, calls in results\n"
        "        ]\n"
        "\n"
        "    def parse_streaming_segments(\n"
        "        self, new_text: str, tools: list[Tool]\n"
        "    ) -> list[StreamingParseResult]:\n"
        "        return self._results(self._scanner.feed(new_text), tools)\n"
        "\n"
        "    def parse_streaming_increment(\n"
        "        self, new_text: str, tools: list[Tool]\n"
        "    ) -> StreamingParseResult:\n"
        "        results = self.parse_streaming_segments(new_text, tools)\n"
        "        return StreamingParseResult(\n"
        '            normal_text="".join(result.normal_text for result in results),\n'
        "            calls=[call for result in results for call in result.calls],\n"
        "        )\n"
        "\n"
        "    def finish(self, tools: list[Tool]) -> StreamingParseResult:\n"
        "        result = self._results(self._scanner.finish(), tools)[0]\n"
        "        self._held_space = []\n"
        "        return result\n"
        "\n"
        "    def supports_structural_tag(self) -> bool:\n"
        "        # This is the legacy begin/schema/end tag, which cannot express a body\n"
        "        # of parameter lines; get_structural_tag builds the Qwen4 grammar.\n"
        "        return False\n"
        "\n"
        "    def parses_required_natively(self) -> bool:\n"
        "        # A required call is in the same format and read by this detector; the\n"
        "        # JSON a json_schema constraint forces is not what the model was\n"
        "        # trained to emit for a call.\n"
        "        return True\n"
        "\n"
        "    def structure_info(self) -> _GetInfoFunc:\n"
        "        raise NotImplementedError(\n"
        '            "Qwen4 function and parameter tags are parsed natively; "\n'
        '            "legacy structural tags cannot represent them"\n'
        "        )\n"
        "\n"
        "    def get_structural_tag(\n"
        "        self,\n"
        "        tools: Optional[list[Tool]] = None,\n"
        '        tool_choice: Union[ToolChoice, Literal["auto", "required"]] = "auto",\n'
        "        thinking_mode: bool = False,\n"
        "        parallel_tool_calls: bool = True,\n"
        "    ) -> Optional[StructuralTag]:\n"
        '        """The grammar of Qwen4\'s own call format.\n'
        "\n"
        "        The checkpoint writes calls right after ``</think>`` and after each\n"
        "        other; up to two newlines before a call are accepted as well, since the\n"
        "        model also separates them that way.\n"
        '        """\n'
        "        if isinstance(tool_choice, ToolChoice):\n"
        "            tools = [\n"
        "                tool\n"
        "                for tool in tools or []\n"
        "                if tool.function.name == tool_choice.function.name\n"
        "            ]\n"
        '        elif tool_choice not in ("auto", "required"):\n'
        "            return None\n"
        "        tags = [tag for tag in map(_call_tag, tools or []) if tag is not None]\n"
        "        if not tags:\n"
        "            return None\n"
        "        calls: Format\n"
        '        if tool_choice == "auto":\n'
        "            calls = TriggeredTagsFormat(\n"
        '                triggers=[f"{TOOL_CALL_OPEN}\\n<function="],\n'
        "                tags=tags,\n"
        "                stop_after_first=not parallel_tool_calls,\n"
        "            )\n"
        "        else:\n"
        "            call = SequenceFormat(\n"
        '                elements=[RegexFormat(pattern="\\n{0,2}"), _one_of(tags)]\n'
        "            )\n"
        "            calls = (\n"
        "                SequenceFormat(elements=[call, StarFormat(content=call)])\n"
        "                if parallel_tool_calls\n"
        "                else call\n"
        "            )\n"
        "        if thinking_mode:\n"
        "            # The prompt ends with <think>, so the output starts in reasoning.\n"
        "            reasoning = TagFormat(\n"
        '                begin="",\n'
        "                content=AnyTextFormat(excludes=[_THINK_OPEN, _THINK_CLOSE]),\n"
        "                end=_THINK_CLOSE,\n"
        "            )\n"
        "            calls = SequenceFormat(elements=[reasoning, calls])\n"
        "        return StructuralTag(format=calls)\n"
    ),
}
