# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Qwen4-MoE Megatron-Bridge helpers, resharding, and convertor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rlinf.hybrid_engines.megatron.qwen4_bridge import (
    is_frozen_ple_state_key,
    normalize_vision_config,
)
from rlinf.utils.convertor.utils import Qwen4MoeConvertor, get_mg2hf_convertor
from rlinf.utils.resharding.mcore_weight_reshard import MegatronCoreWeightReshard
from rlinf.utils.resharding.reshard_config import ReshardConfig
from rlinf.utils.resharding.utils import (
    get_tp_gather_fn,
    get_tpe_gather_fn,
    tp_gather_fn_qwen4_moe,
    tpe_gather_fn_qwen3_moe,
)


def _mock_qwen4_model_config():
    return SimpleNamespace(
        hidden_size=2048,
        num_attention_heads=16,
        num_query_groups=2,
        kv_channels=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        num_moe_experts=32,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        ffn_hidden_size=512,
        share_embeddings_and_output_weights=False,
        moe_grouped_gemm=True,
    )


def _mock_qwen4_vision_dict():
    return {
        "num_heads": 16,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "spatial_merge_size": 2,
    }


def test_qwen4_bridge_helpers():
    assert is_frozen_ple_state_key(
        "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
    )
    assert is_frozen_ple_state_key(
        "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.layer_multipliers"
    )
    assert not is_frozen_ple_state_key(
        "language_model.decoder.layers.1.per_layer_embedding.key_proj.weight"
    )
    assert not is_frozen_ple_state_key(
        "language_model.decoder.layers.1.per_layer_embedding.conv1d.weight"
    )

    vc = normalize_vision_config(_mock_qwen4_vision_dict())
    assert vc.num_heads == 16
    assert vc.spatial_merge_size == 2


def test_qwen4_reshard_config_and_convertor_full_key_coverage():
    mcfg = _mock_qwen4_model_config()
    rcfg = ReshardConfig(
        model_type="qwen4_moe",
        model_config=mcfg,
        vision_config=_mock_qwen4_vision_dict(),
        reshard_tp_size=2,
        mg_ep_size=2,
        mg_tpe_size=1,
        moe_grouped_gemm="te",
        skip_frozen_ple_weights=True,
    )
    assert isinstance(rcfg._convertor, Qwen4MoeConvertor)
    assert get_mg2hf_convertor("qwen4_moe", rcfg).__class__ is Qwen4MoeConvertor
    assert get_tpe_gather_fn("qwen4_moe") is tpe_gather_fn_qwen3_moe
    assert get_tp_gather_fn("qwen4_moe") is tp_gather_fn_qwen4_moe

    # Build a synthetic TP=2-narrowed Megatron state dict covering every Qwen4 key family.
    tp = 2
    sd = {
        "language_model.embedding.word_embeddings.weight": torch.randn(100, 2048),
        "language_model.output_layer.weight": torch.randn(100, 2048),
        # GDN layer 0
        "language_model.decoder.layers.0.self_attention.in_proj.weight": torch.randn(
            (2 * 2048 + 2 * 4096 + 2 * 32) // tp, 2048
        ),
        "language_model.decoder.layers.0.self_attention.conv1d.weight": torch.randn(
            (2 * 2048 + 4096) // tp, 1, 4
        ),
        "language_model.decoder.layers.0.self_attention.A_log": torch.randn(32 // tp),
        "language_model.decoder.layers.0.self_attention.dt_bias": torch.randn(32 // tp),
        "language_model.decoder.layers.0.self_attention.out_norm.weight": torch.zeros(128),
        "language_model.decoder.layers.0.self_attention.out_proj.weight": torch.randn(
            2048, 4096 // tp
        ),
        # QSA layer 3
        "language_model.decoder.layers.3.self_attention.linear_qkv.weight": torch.randn(
            (1 * (2 * 8 + 2)) * 256, 2048
        ),
        "language_model.decoder.layers.3.self_attention.linear_proj.weight": torch.randn(
            2048, 16 * 256 // tp
        ),
        "language_model.decoder.layers.3.self_attention.q_layernorm.weight": torch.randn(256),
        "language_model.decoder.layers.3.self_attention.k_layernorm.weight": torch.randn(256),
        "language_model.decoder.layers.3.self_attention.indexer.index_qk_proj.weight": torch.randn(
            640, 2048
        ),
        "language_model.decoder.layers.3.self_attention.indexer.q_layernorm.weight": torch.randn(
            128
        ),
        "language_model.decoder.layers.3.self_attention.indexer.k_layernorm.weight": torch.randn(
            128
        ),
        # MoE router + routed expert + shared expert
        "language_model.decoder.layers.0.mlp.router.weight": torch.randn(32, 2048),
        "language_model.decoder.layers.0.mlp.experts.local_experts.0.linear_fc1.weight": torch.randn(
            1024 // tp, 2048
        ),
        "language_model.decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.weight": torch.randn(
            2048, 512 // tp
        ),
        "language_model.decoder.layers.0.mlp.shared_experts.gate_proj.weight": torch.randn(
            512 // tp, 2048
        ),
        "language_model.decoder.layers.0.mlp.shared_experts.up_proj.weight": torch.randn(
            512 // tp, 2048
        ),
        "language_model.decoder.layers.0.mlp.shared_experts.linear_fc2.weight": torch.randn(
            2048, 512 // tp
        ),
        "language_model.decoder.layers.0.mlp.shared_experts.gate_weight": torch.randn(
            1, 2048
        ),
        # Hyper-connections & final output mixer
        "language_model.decoder.layers.0.self_attention_hyper_connection.hc_norm.weight": torch.randn(
            8192
        ),
        "language_model.decoder.layers.0.self_attention_hyper_connection.input_mix_weight_down.weight": torch.randn(
            256, 8192
        ),
        "language_model.decoder.layers.0.self_attention_hyper_connection.input_mix_weight_up.weight": torch.randn(
            8192, 256
        ),
        "language_model.decoder.layers.0.self_attention_hyper_connection.block_inject_weight.weight": torch.randn(
            4, 8192
        ),
        "language_model.decoder.layers.0.mlp_hyper_connection.hc_norm.weight": torch.randn(
            8192
        ),
        "language_model.decoder.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": torch.randn(
            256, 8192
        ),
        "language_model.decoder.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": torch.randn(
            8192, 256
        ),
        "language_model.decoder.layers.0.mlp_hyper_connection.block_inject_weight.weight": torch.randn(
            4, 8192
        ),
        "language_model.decoder.final_norm.hc_norm.weight": torch.randn(8192),
        "language_model.decoder.final_norm.input_mix_weight_down.weight": torch.randn(
            256, 8192
        ),
        "language_model.decoder.final_norm.input_mix_weight_up.weight": torch.randn(
            8192, 256
        ),
        # Trainable PLE weights
        "language_model.decoder.layers.1.per_layer_embedding.key_proj.weight": torch.randn(
            8192, 2048
        ),
        "language_model.decoder.layers.1.per_layer_embedding.value_proj.weight": torch.randn(
            2048, 2048
        ),
        "language_model.decoder.layers.1.per_layer_embedding.norm_key.weight": torch.randn(
            8192
        ),
        "language_model.decoder.layers.1.per_layer_embedding.norm_query.weight": torch.randn(
            8192
        ),
        "language_model.decoder.layers.1.per_layer_embedding.norm_conv.weight": torch.randn(
            8192
        ),
        "language_model.decoder.layers.1.per_layer_embedding.conv1d.weight": torch.randn(
            8192, 1, 4
        ),
        # Vision tower sample
        "vision_model.patch_embed.proj.weight": torch.randn(1152, 3, 2, 16, 16),
        "vision_model.pos_embed.weight": torch.randn(2304 // tp, 1152),
        "vision_model.decoder.layers.0.self_attention.linear_qkv.weight": torch.randn(
            3 * 1152 // tp, 1152
        ),
        "vision_model.merger.linear_fc1.weight": torch.randn(4608 // tp, 4608),
    }

    hf = rcfg.convert_fn(sd)
    expected_keys = {
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.k_proj.weight",
        "model.language_model.layers.3.self_attn.v_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.3.self_attn.q_norm.weight",
        "model.language_model.layers.3.self_attn.k_norm.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "model.visual.patch_embed.proj.weight",
        "model.visual.pos_embed.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.merger.linear_fc1.weight",
    }
    assert expected_keys.issubset(hf.keys())
    # GDN out_norm zero-centered -> +1 offset applied
    assert torch.allclose(
        hf["model.language_model.layers.0.linear_attn.norm.weight"],
        torch.ones(128),
    )


def test_divide_model_to_bucket_skips_frozen_ple_only(monkeypatch):
    from megatron.core import parallel_state

    monkeypatch.setattr(
        parallel_state, "get_virtual_pipeline_model_parallel_world_size", lambda: None
    )
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(
        parallel_state, "get_pipeline_model_parallel_world_size", lambda: 1
    )

    class _FakeModel:
        def state_dict(self):
            return {
                "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight": torch.zeros(
                    64, 128
                ),
                "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.layer_multipliers": torch.zeros(
                    3, dtype=torch.int64
                ),
                "language_model.decoder.layers.1.per_layer_embedding.key_proj.weight": torch.zeros(
                    16, 16
                ),
                "language_model.output_layer.weight": torch.zeros(16, 16),
            }

    rcfg = ReshardConfig(
        model_type="qwen4_moe",
        model_config=_mock_qwen4_model_config(),
        vision_config=_mock_qwen4_vision_dict(),
        skip_frozen_ple_weights=True,
    )
    reshard = MegatronCoreWeightReshard(rcfg)
    buckets = reshard.divide_model_to_bucket([_FakeModel()])
    all_keys = {k for b in buckets for k in b}
    assert "language_model.output_layer.weight" in all_keys
    assert "language_model.decoder.layers.1.per_layer_embedding.key_proj.weight" in all_keys
    assert not any(".ple_embedding." in k for k in all_keys)
