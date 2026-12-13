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

"""Official Megatron-Bridge registration and helpers for Qwen4-MoE VLMs.

Upstream Megatron-LM (>=0.22) ships ``Qwen4ExpBridge`` registered for
``Qwen4ExpForConditionalGeneration`` (``model_type="qwen4_exp"``). Released
``Qwen/Qwen4-35B-A3B`` checkpoints declare
``architectures=["Qwen4MoeForConditionalGeneration"]`` and
``model_type="qwen4_moe"`` with an identical tensor layout and math definition.
This module registers a clean ``Qwen4MoeBridge(Qwen4ExpBridge)`` subclass via
``@MegatronModelBridge.register_bridge`` so ``AutoBridge.from_hf_pretrained``
resolves released Qwen4 checkpoints without patching upstream internals.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

_REGISTERED = False


def register_qwen4_moe_bridge() -> bool:
    """Idempotently register ``Qwen4MoeBridge`` on Megatron-Bridge if available.

    Returns:
        ``True`` if ``Qwen4ExpBridge`` is available in the installed Megatron-LM
        and ``Qwen4MoeBridge`` is registered; ``False`` on older Megatron-Bridge
        installations that do not ship ``qwen4_exp``.
    """
    global _REGISTERED
    if _REGISTERED:
        return True
    try:
        from megatron.bridge.conversion.model_bridge import MegatronModelBridge
        from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import (
            Qwen4ExpVLModel,
        )
        from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import (
            Qwen4ExpBridge,
        )
    except ImportError:
        return False

    @MegatronModelBridge.register_bridge(
        source="Qwen4MoeForConditionalGeneration",
        target=Qwen4ExpVLModel,
        model_type="qwen4_moe",
    )
    class Qwen4MoeBridge(Qwen4ExpBridge):
        """Bridge alias for released ``Qwen4MoeForConditionalGeneration`` checkpoints."""

    _REGISTERED = True
    return True


def is_qwen4_vl_model(model: torch.nn.Module) -> bool:
    """Return whether ``model`` (unwrapped) is a Megatron-Bridge ``Qwen4ExpVLModel``."""
    try:
        from megatron.bridge.models.qwen.qwen4_exp.modeling.vl_model import (
            Qwen4ExpVLModel,
        )
    except ImportError:
        return False
    while hasattr(model, "module"):
        model = model.module
    return isinstance(model, Qwen4ExpVLModel)


def normalize_vision_config(vision_config: Any) -> Any:
    """Expose dict-based Megatron-LM 0.22 ``vision_config`` with attribute access."""
    if isinstance(vision_config, dict):
        return SimpleNamespace(**vision_config)
    return vision_config


def is_frozen_ple_state_key(key: str) -> bool:
    """Return whether a Megatron state_dict key belongs to the frozen PLE n-gram table.

    In Qwen4-MoE, the ~20B-parameter Per-Layer Embedding n-gram table
    (``per_layer_embedding.ple_embedding.ngram_embedding.weight``) and its
    config-derived hash layout buffers (``layer_multipliers``,
    ``ngram_heads_vocab_sizes``, ``ngram_heads_offsets``) are frozen during RL
    and loaded directly from disk by SGLang (``load_format="auto"``). Skipping
    them during Actor->Rollout weight sync avoids ~40 GB of redundant
    collectives every training step, while the small trainable PLE projection,
    conv1d, and norm weights (``key_proj``, ``value_proj``, ``conv1d``,
    ``norm_*``) continue to synchronize normally.
    """
    return ".per_layer_embedding.ple_embedding." in key
