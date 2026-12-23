"""[dgxarley] Data for p80_muse_glimmer.py: (old, new) edits per file against SGLang v1.0.1.

Each `old` occurs exactly once after the preceding patches, each `new` not at all.
"""

EDITS: dict[str, list[tuple[str, str]]] = {
    "sglang/srt/configs/muse_glimmer.py": [
        (
            (
                "# ==============================================================================\n"
                "\n"
                "import math\n"
                "from typing import Any, Dict, List, Optional\n"
            ),
            (
                "# ==============================================================================\n"
                "\n"
                "import math\n"
                "import math\n"
                "from typing import Any, Dict, List, Optional\n"
            ),
        ),
        (
            (
                "        rope_theta: float = 10000.0,\n"
                "        head_dim: Optional[int] = None,\n"
                "        **kwargs,\n"
                "    ):\n"
                "        self.hidden_size = hidden_size\n"
                "        self.intermediate_size = intermediate_size\n"
            ),
            (
                "        rope_theta: float = 10000.0,\n"
                "        head_dim: Optional[int] = None,\n"
                "        use_ij_pos_encoding: bool = False,\n"
                "        video_compression_ratio: int = 1,\n"
                "        **kwargs,\n"
                "    ):\n"
                "        pool_factor = (\n"
                "            math.isqrt(video_compression_ratio) if video_compression_ratio >= 1 else 0\n"
                "        )\n"
                "        if video_compression_ratio < 1 or pool_factor * pool_factor != video_compression_ratio:\n"
                "            raise ValueError(\n"
                '                "`video_compression_ratio` must be a positive perfect square "\n'
                '                f"(e.g. 1, 4, 16), got {video_compression_ratio}."\n'
                "            )\n"
                "        self.hidden_size = hidden_size\n"
                "        self.intermediate_size = intermediate_size\n"
            ),
        ),
        (
            (
                "        self.pos_emb_width = pos_emb_width\n"
                "        self.rope_theta = rope_theta\n"
                "        super().__init__(**kwargs)\n"
                "\n"
            ),
            (
                "        self.pos_emb_width = pos_emb_width\n"
                "        self.rope_theta = rope_theta\n"
                "        self.use_ij_pos_encoding = use_ij_pos_encoding\n"
                "        self.video_compression_ratio = video_compression_ratio\n"
                "        super().__init__(**kwargs)\n"
                "\n"
            ),
        ),
    ],
    "sglang/srt/configs/muse_glimmer_processing.py": [
        (
            (
                "from typing import Optional\n"
                "\n"
                "import torch\n"
                "from transformers import AutoTokenizer\n"
                "from transformers.image_processing_backends import TorchvisionBackend\n"
            ),
            (
                "from typing import Optional\n"
                "\n"
                "import numpy as np\n"
                "import torch\n"
                "from PIL import Image as PILImage\n"
                "from transformers import AutoTokenizer\n"
                "from transformers.image_processing_backends import TorchvisionBackend\n"
            ),
        ),
        (
            (
                "\n"
                "\n"
                "class MuseGlimmerProcessor(ProcessorMixin):\n"
                '    """Expands one ``<|patch|>`` placeholder into an image\'s patch-token run."""\n'
                "\n"
                "    def __init__(\n"
            ),
            (
                "\n"
                "\n"
                "class MuseGlimmerVideoProcessor:\n"
                '    """Video preprocessor matching Muse Glimmer 1.0 (vcr=1) and 1.5 (vcr=4/16)."""\n'
                "\n"
                "    def __init__(\n"
                "        self,\n"
                "        patch_size: int = 14,\n"
                "        temporal_patch_size: int = 2,\n"
                "        merge_size: int = 2,\n"
                "        video_compression_ratio: int = 1,\n"
                "        max_video_frame_tokens: int = 144,\n"
                "        num_frames: int = 96,\n"
                "        fps: float = 2.0,\n"
                "        do_resize: bool = True,\n"
                "        do_rescale: bool = True,\n"
                "        rescale_factor: float = 1 / 255,\n"
                "        do_normalize: bool = True,\n"
                "        image_mean=None,\n"
                "        image_std=None,\n"
                "        **kwargs,\n"
                "    ):\n"
                "        pool_factor = (\n"
                "            math.isqrt(video_compression_ratio) if video_compression_ratio >= 1 else 0\n"
                "        )\n"
                "        if video_compression_ratio < 1 or pool_factor * pool_factor != video_compression_ratio:\n"
                "            raise ValueError(\n"
                '                "`video_compression_ratio` must be a positive perfect square "\n'
                '                f"(e.g. 1, 4, 16), got {video_compression_ratio}."\n'
                "            )\n"
                "        self.patch_size = int(patch_size)\n"
                "        self.temporal_patch_size = int(temporal_patch_size)\n"
                "        self.merge_size = int(merge_size)\n"
                "        self.video_compression_ratio = int(video_compression_ratio)\n"
                "        self.pool_factor = pool_factor\n"
                "        self.max_video_frame_tokens = int(max_video_frame_tokens)\n"
                "        self.num_frames = int(num_frames)\n"
                "        self.fps = float(fps)\n"
                "        self.do_resize = bool(do_resize)\n"
                "        self.do_rescale = bool(do_rescale)\n"
                "        self.rescale_factor = float(rescale_factor)\n"
                "        self.do_normalize = bool(do_normalize)\n"
                "        self.image_mean = (\n"
                "            list(image_mean) if image_mean is not None else list(IMAGENET_STANDARD_MEAN)\n"
                "        )\n"
                "        self.image_std = (\n"
                "            list(image_std) if image_std is not None else list(IMAGENET_STANDARD_STD)\n"
                "        )\n"
                "\n"
                "    def sample_frame_indices(\n"
                "        self,\n"
                "        total_frames: int,\n"
                "        avg_fps: float,\n"
                "        num_frames: Optional[int] = None,\n"
                "        fps: Optional[float] = None,\n"
                "    ) -> tuple[list[int], list[float]]:\n"
                '        """Uniformly sample an even multiple of ``temporal_patch_size`` frames."""\n'
                "        sampling_fps = float(fps if fps is not None else self.fps)\n"
                "        max_frames = int(num_frames if num_frames is not None else self.num_frames)\n"
                "        pt = self.temporal_patch_size\n"
                "        src_fps = float(avg_fps) if avg_fps and avg_fps > 0 else 24.0\n"
                "        n = int(total_frames * sampling_fps / src_fps)\n"
                "        n = min(max(pt, n), max_frames, total_frames)\n"
                "        n = max(pt, (n // pt) * pt)\n"
                "        indices = torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()\n"
                "        timestamps = [float(i) / src_fps for i in indices]\n"
                "        return indices, timestamps\n"
                "\n"
                "    def preprocess_video(\n"
                "        self,\n"
                "        video,\n"
                "        num_frames: Optional[int] = None,\n"
                "        fps: Optional[float] = None,\n"
                "        max_video_frame_tokens: Optional[int] = None,\n"
                "        video_compression_ratio: Optional[int] = None,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:\n"
                '        """Decode (if wrapper), resize, normalize, and temporally patchify one video.\n'
                "\n"
                "        Returns ``(pixel_values_videos, video_grid_thw, group_timestamps)``.\n"
                '        """\n'
                "        vcr = (\n"
                "            self.video_compression_ratio\n"
                "            if video_compression_ratio is None\n"
                "            else int(video_compression_ratio)\n"
                "        )\n"
                "        pool_factor = math.isqrt(vcr) if vcr >= 1 else 0\n"
                "        if vcr < 1 or pool_factor * pool_factor != vcr:\n"
                "            raise ValueError(\n"
                '                f"`video_compression_ratio` must be a positive perfect square, got {vcr}."\n'
                "            )\n"
                "        pt = self.temporal_patch_size\n"
                "        max_tokens = (\n"
                "            self.max_video_frame_tokens\n"
                "            if max_video_frame_tokens is None\n"
                "            else int(max_video_frame_tokens)\n"
                "        )\n"
                "        sampling_fps = float(fps if fps is not None else self.fps)\n"
                "\n"
                "        # Decode VideoDecoderWrapper or consume pre-decoded frames.\n"
                "        already_resized = False\n"
                '        if hasattr(video, "get_frames_at") and hasattr(video, "avg_fps"):\n'
                "            total_frames = len(video)\n"
                "            indices, frame_timestamps = self.sample_frame_indices(\n"
                "                total_frames=total_frames,\n"
                "                avg_fps=video.avg_fps,\n"
                "                num_frames=num_frames,\n"
                "                fps=sampling_fps,\n"
                "            )\n"
                "            # Chunk decoding to stay well under VideoDecoderWrapper's per-call\n"
                "            # MAX_DECODED_BYTES (1280 MiB) cap on long 720p/1080p/4K videos, and\n"
                "            # resize each chunk immediately so peak RAM stays bounded.\n"
                '            src_h, src_w = getattr(video, "frame_shape", (0, 0))\n'
                "            if src_h > 0 and src_w > 0:\n"
                "                frame_bytes = src_h * src_w * 3\n"
                "                chunk_frames = max(1, (256 << 20) // frame_bytes)\n"
                "                if self.do_resize:\n"
                "                    resized_h, resized_w = get_aspect_ratio_preserving_size(\n"
                "                        height=src_h,\n"
                "                        width=src_w,\n"
                "                        patch_size=self.patch_size * self.merge_size * pool_factor,\n"
                "                        max_tokens=max_tokens,\n"
                "                    )\n"
                "                    already_resized = True\n"
                "                else:\n"
                "                    resized_h, resized_w = src_h, src_w\n"
                "            else:\n"
                "                chunk_frames = 32\n"
                "                resized_h = resized_w = 0\n"
                "\n"
                "            pil_frames = []\n"
                "            for start_idx in range(0, len(indices), chunk_frames):\n"
                "                chunk = video.get_frames_at(indices[start_idx : start_idx + chunk_frames])\n"
                "                if isinstance(chunk, torch.Tensor):\n"
                "                    chunk = chunk.cpu().numpy()\n"
                "                for f in chunk:\n"
                '                    img = PILImage.fromarray(f.astype(np.uint8, copy=False)).convert("RGB")\n'
                "                    if already_resized:\n"
                "                        img = img.resize((resized_w, resized_h), PILImage.Resampling.LANCZOS)\n"
                "                    pil_frames.append(img)\n"
                "        elif isinstance(video, (np.ndarray, torch.Tensor)):\n"
                "            arr = video.cpu().numpy() if isinstance(video, torch.Tensor) else video\n"
                "            if arr.ndim == 4 and arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):\n"
                "                arr = np.transpose(arr, (0, 2, 3, 1))\n"
                "            pil_frames = [\n"
                '                PILImage.fromarray(f.astype(np.uint8, copy=False)).convert("RGB")\n'
                "                for f in arr\n"
                "            ]\n"
                "            frame_timestamps = [\n"
                "                float(i) / (sampling_fps if sampling_fps > 0 else 2.0)\n"
                "                for i in range(len(pil_frames))\n"
                "            ]\n"
                "        else:\n"
                "            pil_frames = [\n"
                '                f.convert("RGB")\n'
                "                if isinstance(f, PILImage.Image)\n"
                '                else PILImage.fromarray(np.asarray(f, dtype=np.uint8)).convert("RGB")\n'
                "                for f in video\n"
                "            ]\n"
                "            frame_timestamps = [\n"
                "                float(i) / (sampling_fps if sampling_fps > 0 else 2.0)\n"
                "                for i in range(len(pil_frames))\n"
                "            ]\n"
                "\n"
                "        if not pil_frames:\n"
                '            raise ValueError("Video must contain at least one frame.")\n'
                "\n"
                "        # Pad to a multiple of temporal_patch_size by repeating the final frame.\n"
                "        rem = len(pil_frames) % pt\n"
                "        if rem != 0:\n"
                "            pad = pt - rem\n"
                "            pil_frames.extend([pil_frames[-1]] * pad)\n"
                "            frame_timestamps.extend([frame_timestamps[-1]] * pad)\n"
                "\n"
                "        width, height = pil_frames[0].size\n"
                "        if self.do_resize and not already_resized:\n"
                "            resized_h, resized_w = get_aspect_ratio_preserving_size(\n"
                "                height=height,\n"
                "                width=width,\n"
                "                patch_size=self.patch_size * self.merge_size * pool_factor,\n"
                "                max_tokens=max_tokens,\n"
                "            )\n"
                "            pil_frames = [\n"
                "                f.resize((resized_w, resized_h), PILImage.Resampling.LANCZOS)\n"
                "                for f in pil_frames\n"
                "            ]\n"
                "        else:\n"
                "            resized_h, resized_w = height, width\n"
                "\n"
                "        # Convert to [T, C, H, W], rescale, normalize, and round to bf16 parity.\n"
                "        frames_np = np.stack([np.asarray(f, dtype=np.uint8) for f in pil_frames], axis=0)\n"
                "        tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2).to(torch.float32)\n"
                "        if self.do_rescale:\n"
                "            if math.isclose(self.rescale_factor, 1.0 / 255.0, rel_tol=1e-7):\n"
                "                tensor = tensor / 255.0\n"
                "            else:\n"
                "                tensor = tensor * self.rescale_factor\n"
                "        if self.do_normalize:\n"
                "            mean = torch.tensor(self.image_mean, dtype=torch.float32).view(1, 3, 1, 1)\n"
                "            std = torch.tensor(self.image_std, dtype=torch.float32).view(1, 3, 1, 1)\n"
                "            tensor = (tensor - mean) / std\n"
                "        tensor = tensor.to(torch.bfloat16)\n"
                "\n"
                "        grid_t = tensor.shape[0] // pt\n"
                "        grid_h = resized_h // self.patch_size\n"
                "        grid_w = resized_w // self.patch_size\n"
                "        p = self.patch_size\n"
                "        patches = tensor.view(grid_t, pt, 3, grid_h, p, grid_w, p)\n"
                "        patches = patches.permute(0, 3, 5, 1, 2, 4, 6).contiguous()\n"
                "        pixel_values_videos = patches.reshape(grid_t * grid_h * grid_w, pt * 3 * p * p)\n"
                "        video_grid_thw = torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long)\n"
                "        group_timestamps = [frame_timestamps[g * pt] for g in range(grid_t)]\n"
                "        return pixel_values_videos, video_grid_thw, group_timestamps\n"
                "\n"
                "\n"
                "class MuseGlimmerProcessor(ProcessorMixin):\n"
                '    """Expands ``<|patch|>`` and ``<|video|>`` placeholders into vision token runs."""\n'
                "\n"
                '    attributes = ["image_processor", "tokenizer"]\n'
                "\n"
                "    def __init__(\n"
            ),
        ),
        (
            (
                "        **kwargs,\n"
                "    ):\n"
                '        self.image_token = "<|patch|>"\n'
                "        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)\n"
                "\n"
                "        super().__init__(\n"
            ),
            (
                "        **kwargs,\n"
                "    ):\n"
                '        video_processor = kwargs.pop("video_processor", None)\n'
                '        self.image_token = "<|patch|>"\n'
                "        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)\n"
                '        self.video_token = "<|video|>"\n'
                "        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)\n"
                '        self.vid_start_token_id = tokenizer.convert_tokens_to_ids("<|vid_start|>")\n'
                '        self.vid_end_token_id = tokenizer.convert_tokens_to_ids("<|vid_end|>")\n'
                "        self.vid_frame_separator_token_id = tokenizer.convert_tokens_to_ids(\n"
                '            "<|vid_frame_separator|>"\n'
                "        )\n"
                "        self.video_processor = video_processor or MuseGlimmerVideoProcessor()\n"
                "\n"
                "        super().__init__(\n"
            ),
        ),
        (
            (
                "            **_load_image_processor_kwargs(pretrained_model_name_or_path, revision)\n"
                "        )\n"
                "        return cls(\n"
                "            image_processor=image_processor,\n"
                "            tokenizer=tokenizer,\n"
                "            chat_template=tokenizer.chat_template,\n"
                "        )\n"
                "\n"
            ),
            (
                "            **_load_image_processor_kwargs(pretrained_model_name_or_path, revision)\n"
                "        )\n"
                "        video_processor = MuseGlimmerVideoProcessor(\n"
                "            **_load_video_processor_kwargs(pretrained_model_name_or_path, revision)\n"
                "        )\n"
                "        return cls(\n"
                "            image_processor=image_processor,\n"
                "            tokenizer=tokenizer,\n"
                "            chat_template=tokenizer.chat_template,\n"
                "            video_processor=video_processor,\n"
                "        )\n"
                "\n"
            ),
        ),
        (
            ('        if key != "image_processor_type"\n    }\n'),
            (
                '        if key != "image_processor_type"\n'
                "    }\n"
                "\n"
                "\n"
                "def _load_video_processor_kwargs(model_path: str, revision: Optional[str]) -> dict:\n"
                '    """Read video_processor from processor_config.json with config.json vcr fallback."""\n'
                "    local = os.path.join(model_path, PROCESSOR_CONFIG_NAME)\n"
                "    config_file = (\n"
                "        local\n"
                "        if os.path.isfile(local)\n"
                "        else cached_file(model_path, PROCESSOR_CONFIG_NAME, revision=revision)\n"
                "    )\n"
                "    with open(config_file) as f:\n"
                "        config = json.load(f)\n"
                "    video_processor_config = {\n"
                "        key: value\n"
                '        for key, value in config.get("video_processor", {}).items()\n'
                '        if key != "video_processor_type"\n'
                "    }\n"
                '    if "video_compression_ratio" not in video_processor_config:\n'
                "        try:\n"
                '            local_cfg = os.path.join(model_path, "config.json")\n'
                "            cfg_file = (\n"
                "                local_cfg\n"
                "                if os.path.isfile(local_cfg)\n"
                '                else cached_file(model_path, "config.json", revision=revision)\n'
                "            )\n"
                "            with open(cfg_file) as f:\n"
                "                model_cfg = json.load(f)\n"
                '            vcr = model_cfg.get("vision_config", {}).get("video_compression_ratio")\n'
                "            if vcr is not None:\n"
                '                video_processor_config["video_compression_ratio"] = vcr\n'
                "        except Exception:\n"
                "            pass\n"
                "    return video_processor_config\n"
            ),
        ),
    ],
    "sglang/srt/layers/quantization/modelopt_quant.py": [
        (
            (
                "            ) or self.is_layer_excluded(prefix):\n"
                "                return None\n"
                '            if quant_algo == "NVFP4":\n'
                "                return ModelOptNvFp4EmbeddingMethod(self.nvfp4_config)\n"
                "            return None\n"
            ),
            (
                "            ) or self.is_layer_excluded(prefix):\n"
                "                return None\n"
                '            if quant_algo in ("NVFP4", "W4A16_NVFP4"):\n'
                "                return ModelOptNvFp4EmbeddingMethod(self.nvfp4_config)\n"
                "            return None\n"
            ),
        ),
    ],
    "sglang/srt/models/dflash.py": [
        (
            (
                "            or self.is_nemotron_35_draft\n"
                "            or (draft_config.has_own_lm_head and quant_config is not None)\n"
                "        )\n"
                "        self.own_lm_head = None\n"
            ),
            (
                "            or self.is_nemotron_35_draft\n"
                "            or (draft_config.has_own_lm_head and quant_config is not None)\n"
                "            or (isinstance(self, DFlash2DraftModel) and quant_config is not None)\n"
                "        )\n"
                "        self.own_lm_head = None\n"
            ),
        ),
        (
            (
                "                param = params_dict[resolved_name]\n"
                '                if resolved_name.endswith("fc.weight"):\n'
                "                    if self.is_nemotron_35_draft or self.own_lm_head is not None:\n"
                "                        expected_shape = (\n"
                "                            int(self.config.hidden_size),\n"
            ),
            (
                "                param = params_dict[resolved_name]\n"
                '                if resolved_name.endswith("fc.weight"):\n'
                "                    if self.quantizable:\n"
                "                        expected_shape = (\n"
                "                            int(self.config.hidden_size),\n"
            ),
        ),
    ],
    "sglang/srt/models/muse_glimmer.py": [
        (
            ("\nimport logging\nfrom array import array\nfrom typing import Iterable, List, Optional, Tuple\n"),
            (
                "\n"
                "import logging\n"
                "import math\n"
                "from array import array\n"
                "from typing import Iterable, List, Optional, Tuple\n"
            ),
        ),
        (
            (
                "\n"
                "def muse_glimmer_bilinear_pos_embed_lookup(\n"
                "    grid_thw: torch.Tensor, num_grid_per_side: int\n"
                ") -> Tuple[torch.Tensor, torch.Tensor]:\n"
                '    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""\n'
            ),
            (
                "\n"
                "def muse_glimmer_bilinear_pos_embed_lookup(\n"
                "    grid_thw: torch.Tensor,\n"
                "    num_grid_per_side: int,\n"
                "    use_ij_pos_encoding: bool = False,\n"
                ") -> Tuple[torch.Tensor, torch.Tensor]:\n"
                '    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""\n'
            ),
        ),
        (
            (
                "\n"
                "    for t, h, w in grid_thw.tolist():\n"
                "        # Matches the trainer reference, which samples the position grid with\n"
                '        # `meshgrid(pos_h, pos_w, indexing="xy")`: height and width swap roles.\n'
                "        t, h, w = int(t), int(w), int(h)\n"
                "        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5\n"
                "        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5\n"
            ),
            (
                "\n"
                "    for t, h, w in grid_thw.tolist():\n"
                '        # 1.0 samples the position grid with `meshgrid(pos_h, pos_w, indexing="xy")`\n'
                '        # (height and width swap roles); 1.5+ (`use_ij_pos_encoding=True`) uses `indexing="ij"`.\n'
                "        if use_ij_pos_encoding:\n"
                "            t, h, w = int(t), int(h), int(w)\n"
                "        else:\n"
                "            t, h, w = int(t), int(w), int(h)\n"
                "        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5\n"
                "        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5\n"
            ),
        ),
        (
            (
                "        super().__init__()\n"
                "        self.num_grid_per_side = config.pos_emb_height\n"
                "        self.patch_embedding = ReplicatedLinear(\n"
                "            config.patch_temporal * 3 * config.patch_size**2,\n"
            ),
            (
                "        super().__init__()\n"
                "        self.num_grid_per_side = config.pos_emb_height\n"
                '        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))\n'
                "        self.patch_embedding = ReplicatedLinear(\n"
                "            config.patch_temporal * 3 * config.patch_size**2,\n"
            ),
        ),
        (
            (
                "        embeddings, _ = self.patch_embedding(pixel_values)\n"
                "        indices, weights = muse_glimmer_bilinear_pos_embed_lookup(\n"
                "            grid_thw, self.num_grid_per_side\n"
                "        )\n"
                "        indices = indices.to(embeddings.device)\n"
            ),
            (
                "        embeddings, _ = self.patch_embedding(pixel_values)\n"
                "        indices, weights = muse_glimmer_bilinear_pos_embed_lookup(\n"
                "            grid_thw,\n"
                "            self.num_grid_per_side,\n"
                "            use_ij_pos_encoding=self.use_ij_pos_encoding,\n"
                "        )\n"
                "        indices = indices.to(embeddings.device)\n"
            ),
        ),
        (
            (
                "        self.merge_size = config.merge_size\n"
                "        self.patch_size = config.patch_size\n"
                "        # Square position grid; the window is the full extent of that grid.\n"
                "        self.window_size = config.pos_emb_height * config.patch_size\n"
            ),
            (
                "        self.merge_size = config.merge_size\n"
                "        self.patch_size = config.patch_size\n"
                '        self.video_compression_ratio = int(getattr(config, "video_compression_ratio", 1))\n'
                "        self.video_pool_factor = math.isqrt(self.video_compression_ratio)\n"
                "        # Square position grid; the window is the full extent of that grid.\n"
                "        self.window_size = config.pos_emb_height * config.patch_size\n"
            ),
        ),
        (
            (
                "        return torch.cat(outputs, dim=0)\n"
                "\n"
                "    def forward(\n"
                "        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor\n"
                "    ) -> torch.Tensor:\n"
                "        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)\n"
            ),
            (
                "        return torch.cat(outputs, dim=0)\n"
                "\n"
                "    def _pool_video_features(\n"
                "        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                '        """Average contiguous ``pool_factor x pool_factor`` blocks before pixel shuffle."""\n'
                "        dim = hidden_states.shape[-1]\n"
                "        pooled_chunks = []\n"
                "        offset = 0\n"
                "        for frames, height, width in grid_thw.tolist():\n"
                "            frames, height, width = int(frames), int(height), int(width)\n"
                "            if height % pool_factor != 0 or width % pool_factor != 0:\n"
                "                raise ValueError(\n"
                '                    f"Video patch grid ({height}, {width}) must be divisible by "\n'
                '                    f"pool_factor={pool_factor}."\n'
                "                )\n"
                "            n = frames * height * width\n"
                "            chunk = hidden_states[offset : offset + n]\n"
                "            chunk = (\n"
                "                chunk.view(\n"
                "                    frames,\n"
                "                    height // pool_factor,\n"
                "                    pool_factor,\n"
                "                    width // pool_factor,\n"
                "                    pool_factor,\n"
                "                    dim,\n"
                "                )\n"
                "                .float()\n"
                "                .mean(dim=(2, 4))\n"
                "                .to(hidden_states.dtype)\n"
                "                .reshape(-1, dim)\n"
                "            )\n"
                "            pooled_chunks.append(chunk)\n"
                "            offset += n\n"
                "        pooled_grid_thw = torch.stack(\n"
                "            [\n"
                "                grid_thw[:, 0],\n"
                "                grid_thw[:, 1] // pool_factor,\n"
                "                grid_thw[:, 2] // pool_factor,\n"
                "            ],\n"
                "            dim=-1,\n"
                "        )\n"
                "        return torch.cat(pooled_chunks, dim=0), pooled_grid_thw\n"
                "\n"
                "    def _forward_chunk(\n"
                "        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int = 1\n"
                "    ) -> torch.Tensor:\n"
                "        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)\n"
            ),
        ),
        (
            (
                "        hidden_states = hidden_states[permute_inv(window_index)]\n"
                "        hidden_states = self.ln_post(hidden_states)\n"
                "        return self.pixel_shuffle(hidden_states, grid_thw)\n"
                "\n"
                "\n"
            ),
            (
                "        hidden_states = hidden_states[permute_inv(window_index)]\n"
                "        hidden_states = self.ln_post(hidden_states)\n"
                "        if pool_factor > 1:\n"
                "            hidden_states, grid_thw = self._pool_video_features(\n"
                "                hidden_states, grid_thw, pool_factor\n"
                "            )\n"
                "        return self.pixel_shuffle(hidden_states, grid_thw)\n"
                "\n"
                "    def forward(\n"
                "        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int = 1\n"
                "    ) -> torch.Tensor:\n"
                "        max_patches_per_chunk = 16384\n"
                "        total_patches = int(pixel_values.shape[0])\n"
                "        if total_patches <= max_patches_per_chunk:\n"
                "            return self._forward_chunk(pixel_values, grid_thw, pool_factor=pool_factor)\n"
                "\n"
                "        # Each temporal group attends only to itself; chunk along temporal-group\n"
                "        # boundaries to bound peak VRAM on long videos without altering math.\n"
                "        outputs = []\n"
                "        offset = 0\n"
                "        for t, h, w in grid_thw.tolist():\n"
                "            t, h, w = int(t), int(h), int(w)\n"
                "            patches_per_group = h * w\n"
                "            groups_per_chunk = max(1, max_patches_per_chunk // patches_per_group)\n"
                "            rem = t\n"
                "            while rem > 0:\n"
                "                g = min(rem, groups_per_chunk)\n"
                "                n = g * patches_per_group\n"
                "                chunk_grid = torch.tensor([[g, h, w]], dtype=grid_thw.dtype)\n"
                "                outputs.append(\n"
                "                    self._forward_chunk(\n"
                "                        pixel_values[offset : offset + n],\n"
                "                        chunk_grid,\n"
                "                        pool_factor=pool_factor,\n"
                "                    )\n"
                "                )\n"
                "                offset += n\n"
                "                rem -= g\n"
                "        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)\n"
                "\n"
                "\n"
            ),
        ),
        (
            ("        return self.perception_emb_norm(features)\n\n    @torch.no_grad()\n    def forward(\n"),
            (
                "        return self.perception_emb_norm(features)\n"
                "\n"
                "    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:\n"
                "        pixel_values = torch.cat([item.feature for item in items], dim=0)\n"
                "        video_grid_thw = torch.cat([item.video_grid_thw for item in items], dim=0).cpu()\n"
                "        assert pixel_values.dim() == 2, pixel_values.dim()\n"
                "        assert video_grid_thw.dim() == 2, video_grid_thw.dim()\n"
                "\n"
                "        features = self.vision_tower(\n"
                "            pixel_values,\n"
                "            video_grid_thw,\n"
                "            pool_factor=self.vision_tower.video_pool_factor,\n"
                "        )\n"
                "        features = self.vision_adapter(features)\n"
                "        features, _ = self.vision_projection(features)\n"
                "        return self.perception_emb_norm(features)\n"
                "\n"
                "    @torch.no_grad()\n"
                "    def forward(\n"
            ),
        ),
        (
            (
                "        # Split q/k/v; one module holds one quant format.\n"
                "        self.unfused_qkv = quant_config is not None\n"
                "        if self.unfused_qkv:\n"
                "            if self.total_num_kv_heads < tp_size:\n"
                "                raise ValueError(\n"
                '                    "Muse Glimmer unfused q/k/v needs num_key_value_heads >= tp_size "\n'
                '                    f"(got {self.total_num_kv_heads} kv heads, tp_size={tp_size}); "\n'
                '                    "the KV-head replication QKVParallelLinear does is not "\n'
                '                    "reproduced here."\n'
                "                )\n"
                "            self.q_proj = ColumnParallelLinear(\n"
                "                config.hidden_size,\n"
            ),
            (
                "        # Split q/k/v; one module holds one quant format.\n"
                "        self.unfused_qkv = quant_config is not None\n"
                "        self.kv_head_replicated = (\n"
                "            self.unfused_qkv and self.total_num_kv_heads < tp_size\n"
                "        )\n"
                "        if self.unfused_qkv:\n"
                "            if self.kv_head_replicated:\n"
                "                # KV-head replication (same mapping QKVParallelLinear applies):\n"
                "                # each rank keeps the KV head its query heads attend to, so the\n"
                "                # K/V projections are replicated in full and sliced below.\n"
                "                self.kv_head_replicas = tp_size // self.total_num_kv_heads\n"
                "                self.kv_head_index = (\n"
                "                    get_parallel().tp_rank // self.kv_head_replicas\n"
                "                )\n"
                "                kv_proj_cls = ReplicatedLinear\n"
                "            else:\n"
                "                kv_proj_cls = ColumnParallelLinear\n"
                "            self.q_proj = ColumnParallelLinear(\n"
                "                config.hidden_size,\n"
            ),
        ),
        (
            (
                '                prefix=add_prefix("q_proj", prefix),\n'
                "            )\n"
                "            self.k_proj = ColumnParallelLinear(\n"
                "                config.hidden_size,\n"
                "                self.total_num_kv_heads * self.head_dim,\n"
            ),
            (
                '                prefix=add_prefix("q_proj", prefix),\n'
                "            )\n"
                "            self.k_proj = kv_proj_cls(\n"
                "                config.hidden_size,\n"
                "                self.total_num_kv_heads * self.head_dim,\n"
            ),
        ),
        (
            (
                '                prefix=add_prefix("k_proj", prefix),\n'
                "            )\n"
                "            self.v_proj = ColumnParallelLinear(\n"
                "                config.hidden_size,\n"
                "                self.total_num_kv_heads * self.head_dim,\n"
            ),
            (
                '                prefix=add_prefix("k_proj", prefix),\n'
                "            )\n"
                "            self.v_proj = kv_proj_cls(\n"
                "                config.hidden_size,\n"
                "                self.total_num_kv_heads * self.head_dim,\n"
            ),
        ),
        (
            (
                "            k, _ = self.k_proj(hidden_states)\n"
                "            v, _ = self.v_proj(hidden_states)\n"
                "        else:\n"
                "            qkv, _ = self.qkv_proj(hidden_states)\n"
            ),
            (
                "            k, _ = self.k_proj(hidden_states)\n"
                "            v, _ = self.v_proj(hidden_states)\n"
                "            if self.kv_head_replicated:\n"
                "                kv_offset = self.kv_head_index * self.head_dim\n"
                "                k = k[:, kv_offset : kv_offset + self.head_dim].contiguous()\n"
                "                v = v[:, kv_offset : kv_offset + self.head_dim].contiguous()\n"
                "        else:\n"
                "            qkv, _ = self.qkv_proj(hidden_states)\n"
            ),
        ),
    ],
    "sglang/srt/multimodal/processors/muse_glimmer.py": [
        (
            (
                "# limitations under the License.\n"
                "# ==============================================================================\n"
                '"""SGLang multimodal processor for Muse Glimmer (images)."""\n'
                "\n"
                "from typing import Dict, List, Union\n"
                "\n"
                "from sglang.srt.managers.req_types import MultimodalProcessorOutput\n"
                "from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration\n"
                "from sglang.srt.multimodal.processors.base_processor import (\n"
                "    BaseMultimodalProcessor as SGLangBaseProcessor,\n"
            ),
            (
                "# limitations under the License.\n"
                "# ==============================================================================\n"
                '"""SGLang multimodal processor for Muse Glimmer (images and videos)."""\n'
                "\n"
                "from typing import Dict, List, Union\n"
                "\n"
                "import torch\n"
                "\n"
                "from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput\n"
                "from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration\n"
                "from sglang.srt.multimodal.modality import Modality\n"
                "from sglang.srt.multimodal.processors.base_processor import (\n"
                "    BaseMultimodalProcessor as SGLangBaseProcessor,\n"
            ),
        ),
        (
            (
                "\n"
                "        self.image_token_id = _processor.image_token_id\n"
                "\n"
                "        self.mm_tokens = MultimodalSpecialTokens(\n"
                "            image_token=_processor.image_token,\n"
                "            image_token_id=self.image_token_id,\n"
                "        ).build(_processor)\n"
                "\n"
                "    async def process_mm_data_async(\n"
            ),
            (
                "\n"
                "        self.image_token_id = _processor.image_token_id\n"
                '        self.video_token_id = getattr(_processor, "video_token_id", None)\n'
                '        self.vid_start_token_id = getattr(_processor, "vid_start_token_id", None)\n'
                '        self.vid_end_token_id = getattr(_processor, "vid_end_token_id", None)\n'
                "        self.vid_frame_separator_token_id = getattr(\n"
                '            _processor, "vid_frame_separator_token_id", None\n'
                "        )\n"
                '        vision_cfg = getattr(hf_config, "vision_config", None)\n'
                '        self.merge_size = int(getattr(vision_cfg, "merge_size", 2))\n'
                "        self.video_compression_ratio = int(\n"
                '            getattr(vision_cfg, "video_compression_ratio", 1)\n'
                "        )\n"
                "\n"
                "        self.mm_tokens = MultimodalSpecialTokens(\n"
                "            image_token=_processor.image_token,\n"
                "            image_token_id=self.image_token_id,\n"
                '            video_token=getattr(_processor, "video_token", "<|video|>"),\n'
                "            video_token_id=self.video_token_id,\n"
                "        ).build(_processor)\n"
                "\n"
                "    def _preprocess_video_and_build_output(self, base_output):\n"
                "        tokenizer = self._processor.tokenizer\n"
                "        video_processor = self._processor.video_processor\n"
                "        image_processor = self._processor.image_processor\n"
                "\n"
                "        image_items: list[MultimodalDataItem] = []\n"
                "        image_token_counts: list[int] = []\n"
                "        merge_length = self.merge_size**2\n"
                "        if base_output.images:\n"
                '            img_out = image_processor(images=base_output.images, return_tensors="pt")\n'
                '            pixel_values = img_out["pixel_values"]\n'
                '            image_grid_thw = img_out["image_grid_thw"]\n'
                "            offset = 0\n"
                "            for idx in range(image_grid_thw.shape[0]):\n"
                "                grid = image_grid_thw[idx : idx + 1]\n"
                "                n_patches = int(grid.prod().item())\n"
                "                image_items.append(\n"
                "                    MultimodalDataItem(\n"
                "                        modality=Modality.IMAGE,\n"
                "                        feature=pixel_values[offset : offset + n_patches],\n"
                '                        model_specific_data={"image_grid_thw": grid},\n'
                "                    )\n"
                "                )\n"
                "                image_token_counts.append(n_patches // merge_length)\n"
                "                offset += n_patches\n"
                "\n"
                "        video_items: list[MultimodalDataItem] = []\n"
                "        video_meta: list[tuple[int, int, list[float]]] = []\n"
                "        video_merge_length = merge_length * self.video_compression_ratio\n"
                "        for video in base_output.videos:\n"
                "            pixel_values_videos, video_grid_thw, group_timestamps = (\n"
                "                video_processor.preprocess_video(\n"
                "                    video,\n"
                "                    video_compression_ratio=self.video_compression_ratio,\n"
                "                )\n"
                "            )\n"
                "            num_groups = int(video_grid_thw[0, 0].item())\n"
                "            tokens_per_group = int(video_grid_thw[0, 1:].prod().item()) // video_merge_length\n"
                "            video_items.append(\n"
                "                MultimodalDataItem(\n"
                "                    modality=Modality.VIDEO,\n"
                "                    feature=pixel_values_videos,\n"
                '                    model_specific_data={"video_grid_thw": video_grid_thw},\n'
                "                )\n"
                "            )\n"
                "            video_meta.append((num_groups, tokens_per_group, group_timestamps))\n"
                "\n"
                "        prompt_ids = base_output.input_ids\n"
                "        if prompt_ids is None:\n"
                "            prompt_ids = tokenizer.encode(base_output.input_text, add_special_tokens=False)\n"
                "        elif isinstance(prompt_ids, torch.Tensor):\n"
                "            prompt_ids = prompt_ids.tolist()\n"
                "\n"
                "        input_ids: list[int] = []\n"
                "        mm_items: list[MultimodalDataItem] = []\n"
                "        img_idx = 0\n"
                "        vid_idx = 0\n"
                "        for tok in prompt_ids:\n"
                "            if tok == self.image_token_id and img_idx < len(image_items):\n"
                "                n_toks = image_token_counts[img_idx]\n"
                "                start = len(input_ids)\n"
                "                input_ids.extend([self.image_token_id] * n_toks)\n"
                "                item = image_items[img_idx]\n"
                "                item.offsets = [(start, start + n_toks - 1)]\n"
                "                mm_items.append(item)\n"
                "                img_idx += 1\n"
                "            elif tok == self.video_token_id and vid_idx < len(video_items):\n"
                "                num_groups, tokens_per_group, group_ts = video_meta[vid_idx]\n"
                "                group_offsets: list[tuple[int, int]] = []\n"
                "                input_ids.append(self.vid_start_token_id)\n"
                "                for g in range(num_groups):\n"
                '                    ts_text = f"Time: {float(group_ts[g]):.1f}s"\n'
                "                    input_ids.extend(tokenizer.encode(ts_text, add_special_tokens=False))\n"
                "                    start = len(input_ids)\n"
                "                    input_ids.extend([self.video_token_id] * tokens_per_group)\n"
                "                    group_offsets.append((start, start + tokens_per_group - 1))\n"
                "                    input_ids.append(\n"
                "                        self.vid_frame_separator_token_id\n"
                "                        if g < num_groups - 1\n"
                "                        else self.vid_end_token_id\n"
                "                    )\n"
                "                item = video_items[vid_idx]\n"
                "                item.offsets = group_offsets\n"
                "                mm_items.append(item)\n"
                "                vid_idx += 1\n"
                "            else:\n"
                "                input_ids.append(tok)\n"
                "\n"
                "        if img_idx != len(image_items) or vid_idx != len(video_items):\n"
                "            raise ValueError(\n"
                '                "MuseGlimmer prompt media placeholders do not match provided media: "\n'
                '                f"images {img_idx}/{len(image_items)}, videos {vid_idx}/{len(video_items)}."\n'
                "            )\n"
                "\n"
                "        return MultimodalProcessorOutput(\n"
                "            input_ids=input_ids,\n"
                "            mm_items=mm_items,\n"
                "            im_token_id=self.image_token_id,\n"
                "            video_token_id=self.video_token_id,\n"
                "        )\n"
                "\n"
                "    async def process_mm_data_async(\n"
            ),
        ),
        (
            (
                "        **kwargs,\n"
                "    ):\n"
                "        base_output = await self.load_mm_data(\n"
                "            prompt=input_text,\n"
                "            image_data=image_data,\n"
                "            multimodal_tokens=self.mm_tokens,\n"
                "        )\n"
                "        mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(\n"
                "            base_output, self.mm_tokens\n"
                "        )\n"
                "        return MultimodalProcessorOutput(\n"
                "            input_ids=input_ids.tolist(),\n"
                "            mm_items=mm_items,\n"
                "            im_token_id=self.image_token_id,\n"
                "        )\n"
            ),
            (
                "        **kwargs,\n"
                "    ):\n"
                '        video_data = getattr(request_obj, "video_data", None)\n'
                "        if video_data is not None and not isinstance(video_data, list):\n"
                "            video_data = [video_data]\n"
                "\n"
                "        if not video_data:\n"
                "            base_output = await self.load_mm_data(\n"
                "                prompt=input_text,\n"
                "                image_data=image_data,\n"
                "                multimodal_tokens=self.mm_tokens,\n"
                "            )\n"
                "            mm_items, input_ids, _ = await self.process_and_combine_mm_data_async(\n"
                "                base_output, self.mm_tokens\n"
                "            )\n"
                "            return MultimodalProcessorOutput(\n"
                "                input_ids=input_ids.tolist(),\n"
                "                mm_items=mm_items,\n"
                "                im_token_id=self.image_token_id,\n"
                "            )\n"
                "\n"
                "        base_output = await self.load_mm_data(\n"
                "            prompt=input_text,\n"
                "            image_data=image_data,\n"
                "            video_data=video_data,\n"
                "            multimodal_tokens=self.mm_tokens,\n"
                "        )\n"
                "        if self.mm_processor_executor is None:\n"
                "            return self._preprocess_video_and_build_output(base_output)\n"
                "        return await self.mm_processor_executor.run(\n"
                "            self._preprocess_video_and_build_output, base_output\n"
                "        )\n"
            ),
        ),
    ],
}
