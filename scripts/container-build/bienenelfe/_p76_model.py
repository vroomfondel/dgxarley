# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Aleph Alpha GmbH
# SPDX-FileCopyrightText: Copyright 2026 The HuggingFace Inc. team
# SPDX-FileCopyrightText: Copyright 2026 The HunYuan team
# Modified: SGLang port of the Bienenelfe 1.1 model (dgxarley p76), structure of models/hunyuan_v3.py.
# Derived from aleph_alpha_inference/bienenelfe1.py and model/vllm_model.py (layout, weight mapping, routing) and the
# Transformers modular_bienenelfe1_1.py (attention semantics). License text: LICENSE.aleph-alpha next to this file.
# Shipped into SGLang as srt/models/bienenelfe1_1.py.
# mypy: ignore-errors

import logging
from functools import partial
from typing import Iterable, List, Optional, Tuple

import torch
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import post_experts_all_reduce
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_kv_layers, get_req_to_token_pool
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.bienenelfe1_1_ops import (
    RouteProjection,
    SparseSpec,
    bienenelfe_routing,
    checkpoint_param_name,
    indexed_attention,
    tp_heads,
)
from sglang.srt.runtime_context import get_parallel
from torch import nn
from transformers import PretrainedConfig

try:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        eager_on_graph,
    )
except ImportError:

    def eager_on_graph(fn):
        return fn


try:
    from sglang.srt.layers.attention.bienenelfe_sparse_layout import sparse_kernels_enabled
except ImportError:

    def sparse_kernels_enabled():
        return False


try:
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
except ImportError:
    KVWriteLoc = None

logger = logging.getLogger(__name__)


class _LayerHandle:
    def __init__(self, layer_id: int) -> None:
        self.layer_id = layer_id
        self.k_scale = None
        self.v_scale = None


class SparseState:
    """Pool masks of the latest indexer, one entry per request, valid within one forward."""

    def __init__(self) -> None:
        self.pools: List[Optional[torch.Tensor]] = []


def _sparse_spec(config: PretrainedConfig) -> SparseSpec:
    return SparseSpec(
        topk=config.index_topk,
        pool_size=config.index_pool_size,
        compression=config.index_compression,
        num_local=config.index_num_local_tokens,
        num_sink=config.index_num_sink_tokens,
        num_index_heads=config.index_num_heads,
        head_dim=config.head_dim,
    )


class Bienenelfe1_1MLP(nn.Module):  # noqa: N801
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        out, _ = self.down_proj(self.act_fn(gate_up))
        return out


class Bienenelfe1_1Router(nn.Module):  # noqa: N801
    def __init__(self, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.get_default_dtype()),
            requires_grad=False,
        )
        self.e_score_correction_bias = nn.Parameter(torch.zeros(num_experts, dtype=torch.float32), requires_grad=False)
        self.e_score_correction_bias.weight_loader = self.bias_weight_loader

    @staticmethod
    def bias_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight.to(torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.dtype == self.weight.dtype:
            return torch.mm(hidden_states, self.weight.t(), out_dtype=torch.float32)
        return torch.nn.functional.linear(hidden_states.float(), self.weight.float())


class Bienenelfe1_1MoE(nn.Module):  # noqa: N801
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate = Bienenelfe1_1Router(config.hidden_size, config.num_experts)
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.norm_topk_prob,
            custom_routing_function=partial(
                bienenelfe_routing,
                e_score_correction_bias=self.gate.e_score_correction_bias,
            ),
        )
        self.shared_experts = Bienenelfe1_1MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            quant_config=quant_config,
            reduce_results=False,
            prefix=add_prefix("shared_experts", prefix),
        )
        self.experts = FusedMoE(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
        )
        self.topk.bind_runner_backend(self.experts.runner_backend)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, shape[-1])
        router_logits = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        shared = self.shared_experts(hidden_states)
        routed = self.experts(hidden_states=hidden_states, topk_output=topk_output)
        return post_experts_all_reduce(routed + shared).view(shape)


class Bienenelfe1_1Attention(nn.Module):  # noqa: N801
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        sparse_state: SparseState,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        # Heads of this attention tensor-parallel rank.
        tp_size = get_parallel().attn_tp_size
        self.num_heads, self.num_kv_heads = tp_heads(config.num_attention_heads, config.num_key_value_heads, tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.is_indexed = config.layer_types[layer_id] == "indexed_attention"
        self.kv_source = config.kv_source_layers[layer_id]
        self.shares_kv = self.kv_source != layer_id
        self.is_pool_source = layer_id in config.index_layers
        self.sparse_state = sparse_state
        self.spec = _sparse_spec(config)

        if tp_size == 1:
            column_linear = row_linear = ReplicatedLinear
        else:
            column_linear = partial(ColumnParallelLinear, parallel_group="attn_tp")
            row_linear = partial(RowParallelLinear, parallel_group="attn_tp", reduce_results=True)
        total_q_size = config.num_attention_heads * self.head_dim
        total_kv_size = config.num_key_value_heads * self.head_dim

        self.q_proj = column_linear(
            config.hidden_size,
            total_q_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
        )
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        if not self.shares_kv:
            self.k_proj = column_linear(
                config.hidden_size,
                total_kv_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("k_proj", prefix),
            )
            self.v_proj = column_linear(
                config.hidden_size,
                total_kv_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("v_proj", prefix),
            )
            self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.o_proj = row_linear(
            total_q_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        if tp_size > 1:
            self._require_unquantized_projections(tp_size)

        self.route_proj = None
        if tp_size > 1 and self.is_indexed:
            self.route_proj = RouteProjection(
                config.hidden_size,
                self.spec.num_index_heads * self.head_dim,
                0 if self.shares_kv else self.head_dim,
            )

        if self.is_indexed:
            self.kv_handle = _LayerHandle(layer_id)
        else:
            rope_theta, rope_scaling = get_rope_config(config)
            self.rotary_emb = get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=config.max_position_embeddings,
                base=rope_theta,
                rope_scaling=rope_scaling,
                is_neox_style=True,
            )
            self.attn = RadixAttention(
                self.num_heads,
                self.head_dim,
                self.scaling,
                num_kv_heads=self.num_kv_heads,
                layer_id=layer_id,
                sliding_window_size=config.sliding_window - 1,
                prefix=add_prefix("attn", prefix),
            )

    def _require_unquantized_projections(self, tp_size: int) -> None:
        names = ("q_proj", "o_proj") if self.shares_kv else ("q_proj", "k_proj", "v_proj", "o_proj")
        for name in names:
            if not isinstance(getattr(self, name).quant_method, UnquantizedLinearMethod):
                raise ValueError(
                    f"Bienenelfe tensor parallel size {tp_size} requires unquantized attention projections, "
                    f"layer {self.layer_id} {name} is quantized (use tensor parallel size 1 for this checkpoint)"
                )

    def _route_heads(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        route_q, route_k = self.route_proj(hidden_states)
        route_q = self.q_norm(route_q.reshape(-1, self.head_dim)).view(hidden_states.shape[0], -1)
        if route_k is not None:
            route_k = self.k_norm(route_k)
        return route_q, route_k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        q = self.q_norm(q.reshape(-1, self.head_dim)).view(-1, self.q_size)
        k = v = None
        if not self.shares_kv:
            k, _ = self.k_proj(hidden_states)
            v, _ = self.v_proj(hidden_states)
            k = self.k_norm(k.reshape(-1, self.head_dim)).view(-1, self.kv_size)

        if self.is_indexed:
            attn_output = torch.empty_like(q)
            route_q = route_k = None
            if self.route_proj is not None:
                route_q, route_k = self._route_heads(hidden_states)
            self._indexed_attend(q, k, v, attn_output, forward_batch, route_q, route_k)
        else:
            q, k = self.rotary_emb(positions, q, k)
            attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output

    def _request_layout(self, batch: ForwardBatch, num_tokens: int) -> Tuple[List[int], List[int]]:
        if batch.forward_mode.is_decode():
            counts = [1] * num_tokens
        else:
            counts = [int(c) for c in batch.extend_seq_lens_cpu]
        seq_lens = batch.seq_lens[: len(counts)].tolist()
        return counts, [int(s) for s in seq_lens]

    def _write_kv(self, batch: ForwardBatch, k: torch.Tensor, v: torch.Tensor) -> None:
        loc = KVWriteLoc.for_batch(batch) if KVWriteLoc is not None else batch.out_cache_loc
        get_kv_layers().layer(self.layer_id).store(
            self.kv_handle,
            loc,
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
        )

    @eager_on_graph
    def _indexed_attend(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        out: torch.Tensor,
        batch: ForwardBatch,
        route_q: Optional[torch.Tensor] = None,
        route_k: Optional[torch.Tensor] = None,
    ) -> None:
        out.zero_()
        if sparse_kernels_enabled():
            from sglang.srt.layers.attention.bienenelfe_sparse_attn import kernel_indexed_attend

            kernel_indexed_attend(self, q, k, v, out, batch, route_q, route_k)
            return
        if k is not None:
            self._write_kv(batch, k, v)
        non_padded = getattr(batch, "global_num_token_non_padded_cpu", None)
        num_tokens = q.shape[0] if non_padded is None else min(q.shape[0], int(non_padded))
        if num_tokens == 0:
            return
        counts, seq_lens = self._request_layout(batch, num_tokens)
        key_buffer, value_buffer = get_kv_layers().read(self.kv_source).kv()
        if key_buffer.dtype != torch.bfloat16:
            raise ValueError("Bienenelfe indexed attention needs --kv-cache-dtype bfloat16")
        req_to_token = get_req_to_token_pool().req_to_token
        carried = self.sparse_state.pools
        new_pools: List[Optional[torch.Tensor]] = []
        offset = 0
        for i, (count, seq_len) in enumerate(zip(counts, seq_lens)):
            slots = req_to_token[batch.req_pool_indices[i], :seq_len].long()
            queries = q[offset : offset + count].view(count, self.num_heads, self.head_dim)
            keys = key_buffer[slots]
            route_queries = route_keys = None
            if route_q is not None and seq_len > self.spec.budget:
                route_queries = route_q[offset : offset + count].view(count, -1, self.head_dim)
                # Only attention TP rank 0 stores KV head 0.
                route_keys = keys[:, 0].contiguous()
                get_parallel().attn_tp_group.broadcast(route_keys, src=0)
            result, request_pool = indexed_attention(
                queries,
                keys,
                value_buffer[slots],
                seq_len - count,
                self.spec,
                self.scaling,
                self.is_pool_source,
                None if self.is_pool_source or i >= len(carried) else carried[i],
                route_queries,
                route_keys,
            )
            out[offset : offset + count] = result
            new_pools.append(request_pool)
            offset += count
        if self.is_pool_source:
            self.sparse_state.pools = new_pools


class Bienenelfe1_1DecoderLayer(nn.Module):  # noqa: N801
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        sparse_state: SparseState,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = Bienenelfe1_1Attention(
            config, layer_id, sparse_state, quant_config, add_prefix("self_attn", prefix)
        )
        if layer_id in config.mlp_only_layers:
            self.mlp = Bienenelfe1_1MLP(
                config.hidden_size,
                config.mlp_only_intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            self.mlp = Bienenelfe1_1MoE(config, layer_id, quant_config, add_prefix("mlp", prefix))
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(config.hidden_size, eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps)
        self.post_attn_norm = RMSNorm(config.hidden_size, eps)
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, forward_batch)
        hidden_states = self.post_attn_norm(hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.post_ffn_norm(self.mlp(hidden_states))
        return hidden_states, residual


class Bienenelfe1_1Model(nn.Module):  # noqa: N801
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.sparse_state = SparseState()
        self.layers = nn.ModuleList(
            [
                Bienenelfe1_1DecoderLayer(
                    config,
                    i,
                    self.sparse_state,
                    quant_config,
                    add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, forward_batch, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Bienenelfe1_1ForCausalLM(nn.Module):  # noqa: N801
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Bienenelfe1_1Model(config, quant_config, prefix=add_prefix("model", prefix))
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config)

    def get_attention_sliding_window_size(self) -> int:
        return self.config.sliding_window - 1

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(input_ids, hidden_states, self.lm_head, forward_batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        stacked_params_mapping = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )
        params_dict = dict(self.named_parameters())
        routes = {
            name: module.route_proj
            for name, module in self.named_modules()
            if isinstance(module, Bienenelfe1_1Attention) and module.route_proj is not None
        }
        route_sources = {f"{n}.{kind}_proj.weight": (p, kind) for n, p in routes.items() for kind in ("q", "k")}
        unmatched: List[str] = []
        loaded_count = 0
        loaded_params = set()

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            name = checkpoint_param_name(name)
            if name in route_sources:
                projection, kind = route_sources[name]
                projection.load(kind, loaded_weight)

            is_found = False
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name or "mlp.experts" in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded_count += 1
                loaded_params.add(mapped)
                is_found = True
                break
            if is_found:
                continue

            is_expert_weight = False
            for param_name, weight_name, expert_id, shard_id in expert_params_mapping:
                if weight_name not in name:
                    continue
                is_expert_weight = True
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                loaded_count += 1
                loaded_params.add(mapped)
                param = params_dict[mapped]
                param.weight_loader(
                    param,
                    loaded_weight,
                    mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
                break
            if is_expert_weight:
                if mapped not in params_dict:
                    unmatched.append(name)
                continue

            if name not in params_dict:
                unmatched.append(name)
                continue
            param = params_dict[name]
            getattr(param, "weight_loader", default_weight_loader)(param, loaded_weight)
            loaded_count += 1
            loaded_params.add(name)

        for name, projection in routes.items():
            if projection.loaded != projection.expected:
                raise ValueError(f"The checkpoint lacks the query or key projection of {name}")
            loaded_params.add(f"{name}.route_proj.weight")

        missing = sorted(set(params_dict) - loaded_params)
        logger.info(
            "Bienenelfe1_1: %d checkpoint tensors loaded into %d of %d parameters, %d parameters untouched, first: %s",
            loaded_count,
            len(loaded_params),
            len(params_dict),
            len(missing),
            missing[:8],
        )
        if unmatched:
            logger.warning(
                "Bienenelfe1_1: %d checkpoint tensors matched no parameter, first: %s", len(unmatched), unmatched[:8]
            )


class Kolibri1_1ForCausalLM(Bienenelfe1_1ForCausalLM):  # noqa: N801
    pass


EntryClass = [Bienenelfe1_1ForCausalLM, Kolibri1_1ForCausalLM]
