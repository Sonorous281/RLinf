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

"""Pydantic-AI-faithful Qwen conversation (shared via RPent) and token-prefix history."""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

try:
    from robots.rl.protocol.conversation import (
        DEFAULT_IMAGE_TOKENS as _DEFAULT_IMAGE_TOKENS,
    )
    from robots.rl.protocol.conversation import (
        IMAGE_PLACEHOLDER_PREFIX,
        MERGE_SIZE,
        PATCH_SIZE,
        TOOL_RESPONSE_CLOSE,
        TOOL_RESPONSE_OPEN,
        CompactionConfig,
        EpisodeConversation,
        LogicalMessage,
        _parse_opening_cameras,
        _strip_message_images,
        _strip_message_thinking,
        find_safe_cutoff,
    )
    from robots.rl.protocol.conversation import (
        MAX_IMAGE_PIXELS as _SMART_RESIZE_MAX_PIXELS,
    )
    from robots.rl.protocol.conversation import (
        MIN_IMAGE_PIXELS as _SMART_RESIZE_MIN_PIXELS,
    )
    from robots.rl.protocol.conversation import (
        count_image_tokens as _image_tokens,
    )
    from robots.rl.protocol.conversation import (
        smart_resize_dimensions as _smart_resize_dimensions,
    )
    from robots.rl.protocol.validation import argument_hint as _argument_hint
except ModuleNotFoundError:
    # Standalone fallback when ``robots.rl.protocol`` is absent or when importing
    # legacy ``robots.rl`` fails in a training-only venv without simulator deps
    # (e.g., ``imageio`` or ``pydantic_ai`` in ``RPent@rpent-grpo-clean``).
    from rlinf.agents.rpent._fallback_conversation import (
        DEFAULT_IMAGE_TOKENS as _DEFAULT_IMAGE_TOKENS,
    )
    from rlinf.agents.rpent._fallback_conversation import (
        IMAGE_PLACEHOLDER_PREFIX,
        MERGE_SIZE,
        PATCH_SIZE,
        TOOL_RESPONSE_CLOSE,
        TOOL_RESPONSE_OPEN,
        CompactionConfig,
        EpisodeConversation,
        LogicalMessage,
        _parse_opening_cameras,
        _strip_message_images,
        _strip_message_thinking,
        find_safe_cutoff,
    )
    from rlinf.agents.rpent._fallback_conversation import (
        MAX_IMAGE_PIXELS as _SMART_RESIZE_MAX_PIXELS,
    )
    from rlinf.agents.rpent._fallback_conversation import (
        MIN_IMAGE_PIXELS as _SMART_RESIZE_MIN_PIXELS,
    )
    from rlinf.agents.rpent._fallback_conversation import (
        argument_hint as _argument_hint,
    )
    from rlinf.agents.rpent._fallback_conversation import (
        count_image_tokens as _image_tokens,
    )
    from rlinf.agents.rpent._fallback_conversation import (
        smart_resize_dimensions as _smart_resize_dimensions,
    )

from rlinf.agents.tokenization import AgenticTokenizer
from rlinf.workers.agent.agent_loop import AgentLoopOutput

IMAGE_DATA_PREFIX = "data:"
_PATCH_BLOCK = PATCH_SIZE * MERGE_SIZE
_LITERAL_VISUAL_MARKERS = (
    "<|vision_start|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_end|>",
)

__all__ = [
    "AppendOnlyHistory",
    "CompactionConfig",
    "EpisodeConversation",
    "IMAGE_DATA_PREFIX",
    "IMAGE_PLACEHOLDER_PREFIX",
    "LogicalMessage",
    "RenderedTurn",
    "TOOL_RESPONSE_CLOSE",
    "TOOL_RESPONSE_OPEN",
    "_DEFAULT_IMAGE_TOKENS",
    "_PATCH_BLOCK",
    "_SMART_RESIZE_MAX_PIXELS",
    "_SMART_RESIZE_MIN_PIXELS",
    "_argument_hint",
    "_image_tokens",
    "_normalize_message",
    "_parse_opening_cameras",
    "_smart_resize_dimensions",
    "_strip_message_images",
    "_strip_message_thinking",
    "build_turn_multimodal_inputs",
    "find_safe_cutoff",
    "merge_prefix_turns",
    "message_images",
    "template_messages",
]


def _sanitize_visual_markers(text: str) -> str:
    for marker in _LITERAL_VISUAL_MARKERS:
        if marker in text:
            text = text.replace(marker, "")
    return text


# ---------------------------------------------------------------------------
# Token-preserving append-only history & turn merging
# ---------------------------------------------------------------------------


def _image_bytes(part: dict[str, Any]) -> bytes | None:
    if part.get("type") != "image_url":
        return None
    url = (part.get("image_url") or {}).get("url")
    if not isinstance(url, str) or not url.startswith(IMAGE_DATA_PREFIX):
        raise ValueError(f"image parts must carry a base64 data URI, got {url!r}")
    _, _, payload = url.partition(",")
    return base64.b64decode(payload, validate=True)


def message_images(messages: Sequence[dict[str, Any]]) -> list[bytes]:
    images: list[bytes] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            images.extend(
                img for part in content if (img := _image_bytes(part)) is not None
            )
    return images


def _normalize_message(raw: dict[str, Any]) -> dict[str, Any]:
    """Shallow-normalize one message dict for chat templating without deep-copying blobs."""
    msg = dict(raw)
    if msg.get("role") == "assistant" and msg.get("reasoning_content") == "":
        msg.pop("reasoning_content", None)
    if msg.get("content") is None:
        msg["content"] = ""
    if msg.get("role") != "assistant":
        content = msg["content"]
        if isinstance(content, str):
            msg["content"] = _sanitize_visual_markers(content)
        elif isinstance(content, list):
            msg["content"] = [
                {**part, "text": _sanitize_visual_markers(part["text"])}
                if isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                else part
                for part in content
            ]
    if isinstance(msg["content"], list) or not msg.get("tool_calls"):
        return msg
    calls, malformed = [], []
    for call in msg["tool_calls"]:
        fn = call["function"]
        args = fn["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        if isinstance(args, dict):
            calls.append({**call, "function": {**fn, "arguments": args}})
        else:
            malformed.append(json.dumps(call, ensure_ascii=False))
    if malformed:
        msg["content"] = msg["content"] + "\n" + "\n".join(malformed)
    msg["tool_calls"] = calls
    return msg


def template_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_normalize_message(msg) for msg in messages]


@dataclass
class RenderedTurn:
    """Prompt token IDs, ordered raw image bytes, spans, and cached visual features."""

    input_ids: list[int]
    images: list[bytes] = field(default_factory=list)
    image_spans: list[list[int]] = field(default_factory=list)
    pixel_values: list[Any] = field(default_factory=list)
    image_grids: list[Any] = field(default_factory=list)
    prefix_length: int = 0


class AppendOnlyHistory:
    """Append newly added messages to previous sampled token IDs to preserve prefixes."""

    def __init__(self, tokenizer: AgenticTokenizer) -> None:
        self.tokenizer = tokenizer
        self._image_pad_id = tokenizer.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self._messages: list[dict[str, Any]] | None = None
        self._tools: list[dict[str, Any]] | None = None
        self._assistant_message: dict[str, Any] | None = None
        self._ids: list[int] | None = None
        self._rendered: RenderedTurn | None = None
        self._chain_id = 0

    @property
    def chain_id(self) -> int:
        return self._chain_id

    @property
    def token_length(self) -> int:
        return len(self._ids) if self._ids is not None else 0

    @contextmanager
    def request(self):
        prev = (self._rendered, self._chain_id)
        committed = False

        def _commit() -> None:
            nonlocal committed
            committed = True

        try:
            yield _commit
        finally:
            if not committed:
                self._rendered, self._chain_id = prev

    def _begin_chain(self) -> None:
        self._chain_id += 1
        self._rendered = None

    def _continues(
        self, messages: Sequence[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> bool:
        count = 0 if self._messages is None else len(self._messages)
        return (
            self._messages is not None
            and tools == self._tools
            and len(messages) > count + 1
            and list(messages[:count]) == self._messages
            and _normalize_message(messages[count]) == self._assistant_message
            and all(m.get("role") in {"user", "tool"} for m in messages[count + 1 :])
        )

    def render_turn(
        self,
        messages: Sequence[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        images: Sequence[bytes] | None = None,
        *,
        processor: Any | None = None,
        pixel_dtype: Any | None = None,
        image_cache: dict | None = None,
    ) -> RenderedTurn:
        """Render prompt IDs and optionally expand Qwen-VL image spans on CPU.

        When ``images`` is provided, raw PNG bytes are reused directly by reference
        without Base64 encoding/decoding or deep copying. When ``processor`` is
        supplied, each ``<|vision_start|><|image_pad|><|vision_end|>`` marker is
        pre-expanded into exact processor token spans so SGLang rollout and
        Megatron training share identical token IDs and ``mm_token_type_ids``.
        """
        continues = self._continues(messages, tools)
        delta_msgs = template_messages(
            messages[len(self._messages) + 1 :] if continues else messages
        )
        if continues:
            raw_increment = self.tokenizer.render_incremental(delta_msgs)
            old_images = (
                list(self._rendered.images) if self._rendered is not None else []
            )
            old_spans = (
                list(self._rendered.image_spans) if self._rendered is not None else []
            )
            old_pixels = (
                list(self._rendered.pixel_values)
                if self._rendered is not None
                else []
            )
            old_grids = (
                list(self._rendered.image_grids) if self._rendered is not None else []
            )
            prefix_length = len(self._ids)
            delta_images = (
                list(images[len(old_images) :])
                if images is not None
                else message_images(delta_msgs)
            )
        else:
            self._begin_chain()
            text = self.tokenizer.apply_chat_template(
                delta_msgs, tools=tools, tokenize=False, add_generation_prompt=True
            )
            raw_increment = self.tokenizer.tokenizer(
                text, add_special_tokens=False
            )["input_ids"]
            old_images, old_spans, old_pixels, old_grids, prefix_length = (
                [],
                [],
                [],
                [],
                0,
            )
            delta_images = (
                list(images) if images is not None else message_images(delta_msgs)
            )

        marker_positions = [
            i for i, tok in enumerate(raw_increment) if tok == self._image_pad_id
        ]
        if len(marker_positions) != len(delta_images):
            raise ValueError(
                f"Structured images ({len(delta_images)}) and <|image_pad|> markers ({len(marker_positions)}) disagree"
            )

        new_pixels: list[Any] = []
        new_grids: list[Any] = []
        if processor is not None and delta_images:
            from rlinf.hybrid_engines.sglang.multimodal.qwen_vl import (
                process_single_image,
            )

            vision_start_id = self.tokenizer.tokenizer.convert_tokens_to_ids(
                "<|vision_start|>"
            )
            vision_end_id = self.tokenizer.tokenizer.convert_tokens_to_ids(
                "<|vision_end|>"
            )
            expanded_inc: list[int] = []
            rel_spans: list[tuple[int, int]] = []
            img_iter = iter(delta_images)
            for pos, tok in enumerate(raw_increment):
                if tok != self._image_pad_id:
                    expanded_inc.append(tok)
                    continue
                if (
                    pos == 0
                    or pos + 1 >= len(raw_increment)
                    or raw_increment[pos - 1] != vision_start_id
                    or raw_increment[pos + 1] != vision_end_id
                ):
                    raise ValueError(
                        "Each <|image_pad|> marker must be wrapped by <|vision_start|> and <|vision_end|>"
                    )
                pixels, grid_thw, num_tokens = process_single_image(
                    next(img_iter),
                    processor,
                    dtype=pixel_dtype,
                    cache=image_cache,
                )
                start = len(expanded_inc)
                expanded_inc.extend([self._image_pad_id] * num_tokens)
                end = len(expanded_inc)
                rel_spans.append((start, end))
                new_pixels.append(pixels)
                new_grids.append(grid_thw)
            ids = (
                self.tokenizer.join_increment(self._ids, expanded_inc)
                if continues
                else expanded_inc
            )
            offset = len(ids) - len(expanded_inc)
            new_spans = [[offset + s, offset + e] for s, e in rel_spans]
        else:
            ids = (
                self.tokenizer.join_increment(self._ids, raw_increment)
                if continues
                else raw_increment
            )
            offset = len(ids) - len(raw_increment)
            new_spans = [[offset + pos, offset + pos + 1] for pos in marker_positions]

        self._rendered = RenderedTurn(
            input_ids=ids,
            images=old_images + delta_images,
            image_spans=[*old_spans, *new_spans],
            pixel_values=old_pixels + new_pixels,
            image_grids=old_grids + new_grids,
            prefix_length=prefix_length,
        )
        return self._rendered

    def record(
        self,
        messages: Sequence[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        prompt_ids: list[int],
        response_ids: list[int],
        assistant_message: dict[str, Any],
    ) -> None:
        # ``messages`` holds lightweight placeholder dicts (no Base64 blobs);
        # storing shallow list references avoids quadratic deepcopy overhead.
        self._messages = list(messages)
        self._tools = list(tools) if tools is not None else None
        self._assistant_message = _normalize_message(assistant_message)
        self._ids = [*prompt_ids, *response_ids]


def build_turn_multimodal_inputs(
    rendered: RenderedTurn, response_len: int
) -> dict[str, Any] | None:
    """Assemble aligned ``multi_modal_inputs`` metadata for one sampled turn."""
    if not rendered.pixel_values:
        return None
    import torch

    from rlinf.utils.multimodal import build_mm_token_type_ids

    seq_len = len(rendered.input_ids) + response_len
    return {
        "pixel_values": list(rendered.pixel_values),
        "image_grid_thw": torch.cat(rendered.image_grids, dim=0),
        "mm_token_type_ids": build_mm_token_type_ids(seq_len, rendered.image_spans),
    }


def merge_prefix_turns(
    turns: list[AgentLoopOutput], max_seq_length: int | None = None
) -> list[AgentLoopOutput]:
    """Fold consecutive append-only turns in the same chain up to ``max_seq_length``."""
    if max_seq_length is not None and max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be positive, got {max_seq_length}")
    merged: list[AgentLoopOutput] = []
    for turn in turns:
        mask = list(turn.response_mask or [1] * len(turn.response_ids))
        last = merged[-1] if merged else None
        p_len = len(last.prompt_ids) if last is not None else 0
        history_len = p_len + len(last.response_ids) if last is not None else 0
        if (
            last is not None
            and turn.extra_fields.get("chain_id") == last.extra_fields.get("chain_id")
            and len(turn.prompt_ids) >= history_len
            and (
                max_seq_length is None
                or len(turn.prompt_ids) + len(turn.response_ids) <= max_seq_length
            )
            and turn.prompt_ids[:p_len] == last.prompt_ids
            and turn.prompt_ids[p_len:history_len] == last.response_ids
        ):
            gap = len(turn.prompt_ids) - history_len
            if gap > 0:
                last.response_ids.extend(turn.prompt_ids[history_len:])
                last.response_mask.extend([0] * gap)
            last.response_ids.extend(turn.response_ids)
            last.response_mask.extend(mask)
            if last.response_logprobs is not None:
                if turn.response_logprobs is None:
                    last.response_logprobs = None
                else:
                    if gap > 0:
                        last.response_logprobs.extend([0.0] * gap)
                    last.response_logprobs.extend(turn.response_logprobs)
            if last.response_weight_versions is not None:
                if turn.response_weight_versions is None:
                    last.response_weight_versions = None
                else:
                    if gap > 0:
                        carried = (
                            last.response_weight_versions[-1]
                            if last.response_weight_versions
                            else (turn.version_start or 0)
                        )
                        last.response_weight_versions.extend([carried] * gap)
                    last.response_weight_versions.extend(turn.response_weight_versions)
            if turn.multi_modal_inputs is not None:
                last.multi_modal_inputs = turn.multi_modal_inputs
            if last.version_start is not None and turn.version_start is not None:
                last.version_start = min(last.version_start, turn.version_start)
            elif turn.version_start is not None:
                last.version_start = turn.version_start
            if last.version_end is not None and turn.version_end is not None:
                last.version_end = max(last.version_end, turn.version_end)
            elif turn.version_end is not None:
                last.version_end = turn.version_end
            last.response_text, last.is_end = turn.response_text, turn.is_end
            last.reward_score = turn.reward_score
            merged_calls = int(last.extra_fields.get("generate_calls", 1)) + int(
                turn.extra_fields.get("generate_calls", 1)
            )
            last.extra_fields = {
                **turn.extra_fields,
                "turn_ids": last.extra_fields["turn_ids"]
                + [turn.extra_fields.get("turn_id")],
                "generate_calls": merged_calls,
                **(
                    {"rollout_weight_versions": list(last.response_weight_versions)}
                    if last.response_weight_versions is not None
                    else {}
                ),
            }
            continue
        merged.append(
            replace(
                turn,
                prompt_ids=list(turn.prompt_ids),
                response_ids=list(turn.response_ids),
                response_mask=mask,
                response_logprobs=None
                if turn.response_logprobs is None
                else list(turn.response_logprobs),
                response_weight_versions=None
                if turn.response_weight_versions is None
                else list(turn.response_weight_versions),
                extra_fields={
                    **turn.extra_fields,
                    "turn_ids": [turn.extra_fields.get("turn_id")],
                    "generate_calls": int(turn.extra_fields.get("generate_calls", 1)),
                    **(
                        {"rollout_weight_versions": list(turn.response_weight_versions)}
                        if turn.response_weight_versions is not None
                        else {}
                    ),
                },
            )
        )
    return merged
