# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
# Modified: dgxarley p76 shipped as srt/configs/bienenelfe1_1.py; adds num_local_experts and rope_parameters handling.
# Derived from aleph_alpha_inference/config.py. License text: LICENSE.aleph-alpha next to this file.
# mypy: ignore-errors

from typing import Any

from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig


class Bienenelfe1_1Config(Qwen3MoeConfig):  # noqa: N801
    model_type = "bienenelfe1_1"

    def __post_init__(self, **kwargs: Any) -> None:
        super().__post_init__(**kwargs)
        local_experts = getattr(self, "num_local_experts", None)
        if local_experts:
            self.num_experts = local_experts
        if getattr(self, "rope_theta", None) is None:
            params = getattr(self, "rope_parameters", None) or {}
            self.rope_theta = params.get("rope_theta", 10000.0)


class Kolibri1_1Config(Bienenelfe1_1Config):  # noqa: N801
    model_type = "kolibri1_1"


BIENENELFE_CONFIG_CLASSES = [Bienenelfe1_1Config, Kolibri1_1Config]
