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

"""Build TP/CP-aligned ragged multimodal inputs for Megatron-Bridge VLMs."""

import torch


def _validate_no_literal_visual_tokens(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    model: torch.nn.Module,
) -> None:
    """Reject literal visual special tokens outside real image/video spans."""
    cfg_src = (
        model
        if (hasattr(model, "image_token_id") and hasattr(model, "vision_start_token_id"))
        else getattr(model, "model_config", None)
    )
    if cfg_src is None or not (
        hasattr(cfg_src, "image_token_id") and hasattr(cfg_src, "vision_start_token_id")
    ):
        return
    token_types = mm_token_type_ids.to(device=input_ids.device)
    active = attention_mask.bool()
    visual = input_ids == cfg_src.image_token_id
    video_token_id = getattr(cfg_src, "video_token_id", None)
    if video_token_id is not None:
        visual = visual | (input_ids == video_token_id)
    start = input_ids == cfg_src.vision_start_token_id
    actual_start = torch.zeros_like(start)
    actual_start[..., :-1] = token_types[..., 1:] != 0
    stray = active & ((visual & (token_types == 0)) | (start & ~actual_start))
    if bool(stray.any().item()):
        raise ValueError(
            "Found literal visual special token(s) outside real image spans; "
            "mask visual special tokens during sampling or sanitize literal media "
            "tokens before Megatron-Bridge training."
        )


def ragged_multimodal_inputs(
    batch: dict,
    model: torch.nn.Module,
    rows: list[torch.Tensor],
    *,
    aligned_mode: bool = True,
) -> dict:
    """Build TP/CP-aligned ragged multimodal forward inputs for a Bridge VLM."""
    from megatron.training.training import unwrap_model

    from rlinf.hybrid_engines.megatron import utils as megatron_utils
    from rlinf.hybrid_engines.megatron.qwen4_bridge import is_qwen4_vl_model
    from rlinf.utils.multimodal import (
        dense_token_inputs,
        materialize_aligned_multimodal_inputs,
    )

    model = unwrap_model(model)
    is_qwen4 = is_qwen4_vl_model(model)
    if not is_qwen4 and not megatron_utils.model_packs_inputs(model):
        raise ValueError(
            "Ragged multimodal training requires a Megatron-Bridge Qwen3VLModel "
            f"or Qwen4ExpVLModel, got {type(model).__name__}."
        )
    device = rows[0].device
    dense = dense_token_inputs(batch)
    media = materialize_aligned_multimodal_inputs(
        dense.get("multi_modal_inputs") or [],
        device,
        input_ids=dense["input_ids"],
        attention_mask=dense["attention_mask"],
        aligned_mode=aligned_mode,
    )
    raw_ids = dense["input_ids"].to(device)
    raw_mask = dense["attention_mask"].to(device)
    if is_qwen4:
        # Qwen4ExpVLModel consumes flattened THD packed rows directly and
        # computes 3D M-RoPE internally from input_ids + image_grid_thw +
        # packed_seq_params.
        packed_ids, packed_params = megatron_utils.preprocess_ragged_seqs(rows)
        forward_media = {
            k: v for k, v in media.items() if k != "mm_token_type_ids"
        }
        if "mm_token_type_ids" in media:
            token_types = media["mm_token_type_ids"]
            _validate_no_literal_visual_tokens(raw_ids, raw_mask, token_types, model)
            tt_rows = [
                token_types[i, raw_mask[i].bool()].to(device)
                for i in range(len(rows))
            ]
            packed_types, _ = megatron_utils.preprocess_ragged_seqs(tt_rows)
            if "pixel_values" in forward_media:
                forward_media["image_input_mask"] = packed_types == 1
            if "pixel_values_videos" in forward_media:
                forward_media["video_input_mask"] = packed_types == 2
        return dict(
            input_ids=packed_ids,
            attention_mask=None,
            position_ids=None,
            packed_seq_params=packed_params,
            **forward_media,
        )

    ids, aligned_mask, packed_params = megatron_utils.prepare_full_model_inputs(
        raw_ids, raw_mask
    )
    if "mm_token_type_ids" in media:
        token_types = media["mm_token_type_ids"]
        order = torch.sort(
            (~raw_mask.bool()).to(torch.int8), dim=1, stable=True
        ).indices
        token_types = token_types.gather(1, order)
        width = ids.shape[1]
        if token_types.shape[1] < width:
            token_types = torch.nn.functional.pad(
                token_types, (0, width - token_types.shape[1]), value=0
            )
        else:
            token_types = token_types[:, :width]
        media["mm_token_type_ids"] = token_types
        _validate_no_literal_visual_tokens(ids, aligned_mask, token_types, model)
    return dict(
        input_ids=ids,
        attention_mask=aligned_mask,
        position_ids=None,
        packed_seq_params=packed_params,
        **media,
    )
