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

"""In-process RPent multi-turn agent loop for sync oversampling and async GRPO."""

from __future__ import annotations

import asyncio
import base64
import json
import random
import struct
import time
from collections import Counter
from contextlib import nullcontext
from typing import Any
from uuid import uuid4

import httpx
from omegaconf import DictConfig, OmegaConf

try:
    from robots.rl.protocol.sim_client import SimPoolClient, SimPoolClientError
except ModuleNotFoundError:
    _BINARY_EXECUTE_MEDIA_TYPE = "application/vnd.rpent.execute+octet-stream"

    class SimPoolClientError(RuntimeError):
        """Typed infrastructure error raised by fallback ``SimPoolClient``."""

        def __init__(self, message: str, *, kind: str) -> None:
            super().__init__(message)
            self.kind = kind

    def _retry_delay_s(attempt: int, base_s: float = 2.0, cap_s: float = 30.0) -> float:
        return min(cap_s, base_s * (2**attempt)) * random.uniform(0.8, 1.2)

    def _unpack_execute_response(payload: bytes) -> tuple[dict[str, Any], list[bytes]]:
        mv = memoryview(payload)
        total = len(mv)
        if total < 8:
            raise ValueError("Truncated binary execute response")
        (meta_len,) = struct.unpack_from("!I", mv, 0)
        pos = 4 + meta_len
        if pos + 4 > total:
            raise ValueError("Truncated binary execute metadata")
        meta = json.loads(bytes(mv[4:pos]).decode("utf-8"))
        (n_images,) = struct.unpack_from("!I", mv, pos)
        pos += 4
        images: list[bytes] = []
        for idx in range(n_images):
            if pos + 4 > total:
                raise ValueError(f"Truncated binary execute image header {idx}")
            (img_len,) = struct.unpack_from("!I", mv, pos)
            pos += 4
            if pos + img_len > total:
                raise ValueError(f"Truncated binary execute image {idx}")
            images.append(bytes(mv[pos : pos + img_len]))
            pos += img_len
        if pos != total:
            raise ValueError(
                f"Malformed binary execute response: {total - pos} trailing bytes"
            )
        return meta, images

    def _decode_binary_or_json_images(
        resp: httpx.Response,
    ) -> tuple[dict[str, Any], list[bytes]]:
        if _BINARY_EXECUTE_MEDIA_TYPE in resp.headers.get("content-type", ""):
            return _unpack_execute_response(resp.content)
        data = resp.json()
        images = [base64.b64decode(b64) for b64 in data.get("images_b64") or ()]
        return data, images

    class SimPoolClient:
        """Fallback async HTTP client compatible with legacy RPent SimPoolServer."""

        def __init__(
            self,
            http_client: httpx.AsyncClient,
            *,
            close_timeout_s: float = 30.0,
        ) -> None:
            self._client = http_client
            self._close_timeout_s = close_timeout_s

        async def open_session(
            self,
            endpoint: str,
            task: dict[str, Any],
            *,
            cohort_id: str | None = None,
            max_episode_steps: int = 10000,
            image_size: int | None = None,
            max_actions_per_call: int = 3,
            reasoning: bool = True,
            include_jaw_mm: bool = True,
            record_artifacts: bool = False,
            output_dir: str | None = None,
            max_infra_retries: int = 0,
            retry_base_s: float = 2.0,
            open_timeout_s: float | None = None,
        ) -> tuple[dict[str, Any], list[bytes]]:
            """Open a simulator session across ``fallback_seeds`` with binary/JSON decode."""
            base_seed = task.get("seed", task.get("init_state_id"))
            seeds = [base_seed, *(task.get("fallback_seeds") or ())]
            env_name = str(task.get("environment") or "")
            url = f"{endpoint.rstrip('/')}/sessions/open"
            last_exc: Exception | None = None
            post_kwargs: dict[str, Any] = {}
            if open_timeout_s is not None:
                post_kwargs["timeout"] = httpx.Timeout(
                    connect=30.0, read=float(open_timeout_s), write=120.0, pool=60.0
                )

            for infra_attempt in range(max_infra_retries + 1):
                for seed in seeds:
                    attempt_task = dict(task)
                    if seed is not None:
                        attempt_task["seed"] = seed
                        if "init_state_id" in attempt_task and env_name != "robodojo":
                            attempt_task["init_state_id"] = seed
                    payload: dict[str, Any] = {
                        "task": attempt_task,
                        "max_episode_steps": max_episode_steps,
                        "max_actions_per_call": max_actions_per_call,
                        "reasoning": reasoning,
                        "record_artifacts": record_artifacts,
                        "output_dir": (
                            output_dir if (record_artifacts and output_dir) else None
                        ),
                    }
                    if image_size is not None:
                        payload["image_size"] = int(image_size)
                    if include_jaw_mm:
                        payload["include_jaw_mm"] = True
                    if cohort_id is not None:
                        payload["cohort_id"] = cohort_id
                    try:
                        resp = await self._client.post(
                            url,
                            json=payload,
                            headers={"Accept": _BINARY_EXECUTE_MEDIA_TYPE},
                            **post_kwargs,
                        )
                        if resp.status_code >= 400:
                            raise httpx.HTTPStatusError(
                                f"HTTP {resp.status_code} on {url}: {resp.text[:300]}",
                                request=resp.request,
                                response=resp,
                            )
                        return _decode_binary_or_json_images(resp)
                    except (httpx.HTTPError, OSError, ValueError) as exc:
                        last_exc = exc
                if infra_attempt < max_infra_retries:
                    await asyncio.sleep(
                        _retry_delay_s(infra_attempt, base_s=retry_base_s)
                    )

            label = task.get("task_name") or task.get("suite") or env_name or "unknown"
            err_detail = (
                f"{type(last_exc).__name__}: {last_exc}"
                if last_exc is not None
                else "unknown error"
            )
            raise SimPoolClientError(
                f"SimPoolServer open failed for {label}: {err_detail}",
                kind="env_setup",
            ) from last_exc

        async def execute(
            self,
            endpoint: str,
            session_id: str,
            name: str,
            arguments: dict[str, Any],
        ) -> tuple[dict[str, Any], list[bytes]]:
            """Execute a single tool call over binary or JSON HTTP."""
            url = f"{endpoint.rstrip('/')}/sessions/{session_id}/execute"
            try:
                resp = await self._client.post(
                    url,
                    json={"name": name, "arguments": arguments},
                    headers={"Accept": _BINARY_EXECUTE_MEDIA_TYPE},
                )
                if resp.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code} on {url}: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                return _decode_binary_or_json_images(resp)
            except (httpx.HTTPError, OSError, ValueError) as exc:
                raise SimPoolClientError(
                    f"SimPoolServer execute failed ({name}): {type(exc).__name__}: {exc}",
                    kind="tool_infrastructure",
                ) from exc

        async def close_session(self, endpoint: str, session_id: str) -> None:
            """Best-effort close of a simulator session."""
            await self._client.post(
                f"{endpoint.rstrip('/')}/sessions/{session_id}/close",
                json={},
                timeout=self._close_timeout_s,
            )

        async def close_cohort(self, endpoint: str, cohort_id: str) -> dict[str, Any]:
            resp = await self._client.post(
                f"{endpoint.rstrip('/')}/cohorts/{cohort_id}/close",
                json={},
                timeout=self._close_timeout_s,
            )
            resp.raise_for_status()
            return resp.json()

        async def health(self, endpoint: str) -> dict[str, Any]:
            resp = await self._client.get(
                f"{endpoint.rstrip('/')}/health",
                timeout=self._close_timeout_s,
            )
            resp.raise_for_status()
            return resp.json()

        async def lifecycle(
            self, endpoint: str, action: str, *, timeout_s: float = 300.0
        ) -> dict[str, Any]:
            resp = await self._client.post(
                f"{endpoint.rstrip('/')}/pool/{action}",
                json={},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            return resp.json()


from rlinf.agents.rpent.cohort import SyncCohortCoordinator
from rlinf.agents.rpent.history import (
    AppendOnlyHistory,
    CompactionConfig,
    EpisodeConversation,
    build_turn_multimodal_inputs,
    merge_prefix_turns,
)
from rlinf.agents.rpent.simulators import episode_task, mixed_simulators
from rlinf.agents.tokenization import get_agentic_tokenizer
from rlinf.config import rollout_aligns_multimodal_inputs
from rlinf.data.schema.reasoning_requests import RolloutRequest
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.scheduler import Channel
from rlinf.utils.http_client import HTTPStatusError
from rlinf.utils.placement import ModelParallelComponentPlacement
from rlinf.utils.precision import torch_dtype_from_precision
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    GroupDiscarded,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)

_THINK_END = "</think>"
_RETRY_KINDS = ("env_setup", "model_transport", "tool_transport", "episode_timeout")
_MIN_RETRIED_EPISODES = 3


class RPentEpisodeError(GroupDiscarded):
    """Typed infrastructure error eligible for episode-level retry.

    Inherits from ``GroupDiscarded`` so that once retries are exhausted in
    continuous async mode (``group_id is not None``), the spoiled group is
    cleanly discarded and bounded by ``rollout_buffer.max_dropped_groups_per_step``
    instead of terminating the entire distributed training run.
    """

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(f"rpent_{kind}: {message}")
        self.kind = kind


class RPentAgentLoopWorker(MultiAgentLoopWorker):
    """Run RPent embodied episodes directly in-process over SimPoolServer HTTP."""

    def __init__(self, cfg: DictConfig, placement: ModelParallelComponentPlacement):
        super().__init__(cfg, placement)
        self.return_logprobs = (
            cfg.runner.task_type != "reasoning_eval" and cfg.rollout.return_logprobs
        )
        template_kwargs = cfg.agentloop.get("chat_template_kwargs")
        self._thinking_enabled = bool(
            (template_kwargs or {}).get("enable_thinking", True)
        )
        if self.tokenizer.eos_token_id is None:
            raise ValueError("RPent chat tokenizer must define an EOS token")
        self.agentic_tokenizer = get_agentic_tokenizer(
            self.tokenizer,
            cfg.agentloop.agentic_tokenizer,
            OmegaConf.to_container(template_kwargs, resolve=True)
            if template_kwargs
            else None,
        )
        self._compaction = CompactionConfig.from_cfg(
            OmegaConf.to_container(
                cfg.agentloop.get("history_compaction"), resolve=True
            )
            if cfg.agentloop.get("history_compaction") is not None
            else None
        )
        self._simulators = mixed_simulators(cfg)
        self._default_endpoint = (
            str(cfg.tools.rpent.remote_toolkit_endpoint).rstrip("/")
            if cfg.tools.rpent.get("remote_toolkit_endpoint")
            else None
        )
        ep_limit = cfg.tools.rpent.get("episodes_per_worker", None)
        self._episode_sem: asyncio.Semaphore | None = (
            asyncio.Semaphore(int(ep_limit))
            if ep_limit is not None and int(ep_limit) > 0
            else None
        )
        self._http: httpx.AsyncClient | None = None
        self._cohort_coord = SyncCohortCoordinator(self)
        precision = OmegaConf.select(
            cfg, "actor.model.precision", default=None
        ) or OmegaConf.select(cfg, "rollout.model.precision", default=None)
        self._pixel_dtype = (
            torch_dtype_from_precision(precision) if precision is not None else None
        )
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        visual_ids: set[int] = set()
        for tok in ("<|vision_start|>", "<|image_pad|>", "<|video_pad|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid != unk_id:
                visual_ids.add(tid)
        self._visual_special_token_ids: frozenset[int] = frozenset(visual_ids)

        self.extra_keys_turn = [
            "turn_id",
            "turn_ids",
            "tool_names",
            "generate_calls",
            "rollout_weight_versions",
        ]
        self._mask_truncated_turn = bool(
            cfg.agentloop.get("mask_truncated_turn", False)
        )
        self.extra_keys_traj = [
            "success",
            "truncated",
            "task",
            "environment",
            "init_state_id",
            "terminal",
            "termination_reason",
            "episode_id",
            "elapsed_s",
            "generate_s",
            "sim_execute_s",
            "chains",
            "turns",
            "infra_retries",
            "infra_retry_errors",
        ]

    def _coordinator(self) -> SyncCohortCoordinator:
        coord = getattr(self, "_cohort_coord", None)
        if coord is None:
            coord = SyncCohortCoordinator(self)
            self._cohort_coord = coord
        return coord

    @property
    def _cohort(self) -> dict[str, Any] | None:
        return self._coordinator().state

    @_cohort.setter
    def _cohort(self, value: dict[str, Any] | None) -> None:
        self._coordinator().state = value

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            read_timeout = float(
                self.cfg.tools.rpent.get(
                    "tool_timeout_s", self.cfg.agentloop.get("episode_timeout_s", 3600)
                )
            )
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=30.0, read=read_timeout, write=60.0, pool=60.0
                ),
                limits=httpx.Limits(
                    max_connections=512,
                    max_keepalive_connections=128,
                    keepalive_expiry=30.0,
                ),
                trust_env=False,
            )
        return self._http

    def _endpoint_for(self, task: dict[str, Any]) -> str:
        env = task.get("environment")
        if env in self._simulators:
            return self._simulators[env].endpoint
        if self._default_endpoint:
            return self._default_endpoint
        raise ValueError(
            f"No SimPoolServer endpoint configured for environment {env!r}"
        )

    def _output_budget(self, prompt_len: int) -> int:
        seq_limit = int(self.cfg.runner.seq_length)
        max_new = int(self.cfg.algorithm.sampling_params.max_new_tokens)
        return min(max_new, seq_limit - prompt_len)

    async def _open_session(
        self, client: httpx.AsyncClient, endpoint: str, task: dict[str, Any]
    ) -> tuple[dict[str, Any], list[bytes]]:
        """Open a simulator session, falling back across ``fallback_seeds`` if needed."""
        rpent = self.cfg.tools.rpent
        raw_image_size = rpent.get("image_size", None)
        image_size = None if raw_image_size is None else int(raw_image_size)
        sim_client = SimPoolClient(client)
        try:
            return await sim_client.open_session(
                endpoint,
                task,
                cohort_id=getattr(self, "_generation_cohort_id", None),
                max_episode_steps=int(rpent.get("max_episode_steps", 10000)),
                image_size=image_size,
                max_actions_per_call=int(rpent.get("max_actions_per_call", 3)),
                reasoning=self._thinking_enabled,
                include_jaw_mm=bool(rpent.get("include_jaw_mm", False)),
                record_artifacts=bool(rpent.get("record_artifacts", False)),
                output_dir=(
                    str(rpent.get("output_dir"))
                    if rpent.get("record_artifacts", False) and rpent.get("output_dir")
                    else None
                ),
                max_infra_retries=0,
            )
        except SimPoolClientError as exc:
            raise RPentEpisodeError(str(exc), kind="env_setup") from exc

    async def _close_session(
        self, client: httpx.AsyncClient, endpoint: str, session_id: str
    ) -> None:
        try:
            await SimPoolClient(client).close_session(endpoint, session_id)
        except Exception as exc:
            self.log_warning(f"Failed closing session {session_id}: {exc!r}")

    async def _parse_response(
        self, response_ids: list[int], tools: list[dict] | None, turn_idx: int
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Decode sampled tokens into text, parsed tool calls, and assistant wire dict."""
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=False)
        answer = response_text.removesuffix(self.tokenizer.eos_token or "")
        reasoning, found, after = answer.partition(_THINK_END)
        if not self._thinking_enabled:
            found = ""
        if found:
            answer = after
        else:
            reasoning = ""
        content, requests = await self.toolcall_parser(answer, tools=tools)
        calls = [
            {
                "id": f"call_{turn_idx}_{idx}",
                "name": item.name,
                "arguments": item.arguments,
            }
            for idx, item in enumerate(requests)
        ]
        tool_calls_wire = [
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": call["arguments"]},
            }
            for call in calls
        ]
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content.strip() or None,
        }
        if found:
            message["reasoning_content"] = reasoning.strip()
        if tool_calls_wire:
            message["tool_calls"] = tool_calls_wire
        return response_text, calls, message

    async def _sample_turn(
        self,
        *,
        episode_id: str,
        turn_idx: int,
        conv: EpisodeConversation,
        history: AppendOnlyHistory,
        weight_version: int | None,
    ) -> tuple[
        AgentLoopOutput | None,
        list[dict[str, Any]],
        dict[str, Any],
        str,
        int | None,
    ]:
        """Render prompt tokens, run span-aligned SGLang generation, and parse."""
        _ = episode_id
        max_new = int(self.cfg.algorithm.sampling_params.max_new_tokens)
        seq_limit = int(self.cfg.runner.seq_length)
        align_enabled = rollout_aligns_multimodal_inputs(self.cfg)

        for overflow_attempt in range(2):
            messages = conv.wire_messages()
            conv_images = conv.images()
            # Resolve cached_property ``processor`` on the event-loop thread before to_thread().
            proc = self.processor if (align_enabled and conv_images) else None
            with history.request() as commit_history:
                rendered = await asyncio.to_thread(
                    history.render_turn,
                    messages,
                    conv.tools,
                    conv_images,
                    processor=proc,
                    pixel_dtype=self._pixel_dtype,
                    image_cache=self._multimodal_image_cache,
                )
                prompt_ids, images = rendered.input_ids, rendered.images
                budget = self._output_budget(len(prompt_ids))
                if budget < max_new:
                    if overflow_attempt == 0 and conv.maybe_compact(
                        current_tokens=seq_limit, force=True
                    ):
                        continue
                    return None, [], {}, "context_length_exceeded", weight_version

                sampling_params = {
                    "max_new_tokens": budget,
                    "stop_token_ids": [self.tokenizer.eos_token_id],
                }
                try:
                    generated = await self.generate(
                        prompt_ids,
                        sampling_params=sampling_params,
                        image_data=images or None,
                        image_spans=rendered.image_spans
                        if (align_enabled and images)
                        else None,
                    )
                except (RuntimeError, HTTPStatusError) as exc:
                    msg = str(exc)
                    if "synchronous_oversample_drop" in msg:
                        raise asyncio.CancelledError(msg) from exc
                    if (
                        (
                            "context_length_exceeded" in msg
                            or "minimum_output_tokens" in msg
                        )
                        and overflow_attempt == 0
                        and conv.maybe_compact(current_tokens=seq_limit, force=True)
                    ):
                        continue
                    if (
                        "context_length_exceeded" in msg
                        or "minimum_output_tokens" in msg
                    ):
                        return None, [], {}, "context_length_exceeded", weight_version
                    raise RPentEpisodeError(
                        f"Rollout generate failed: {msg}", kind="model_transport"
                    ) from exc

                response_ids = generated["output_ids"]
                if (
                    align_enabled
                    and self._visual_special_token_ids
                    and self._visual_special_token_ids.intersection(response_ids)
                ):
                    raise RPentEpisodeError(
                        "Model sampled literal visual special token outside image spans",
                        kind="model_transport",
                    )

                multimodal = (
                    build_turn_multimodal_inputs(rendered, len(response_ids))
                    if (align_enabled and images and self.session_server_client is None)
                    else None
                )

                token_versions = generated.get("weight_versions")
                if self.cfg.runner.get("synchronous", True):
                    ver = generated.get("version_start")
                    if ver is None or ver != generated.get("version_end"):
                        raise RuntimeError(
                            "Synchronous RPent requires constant weight version across a turn"
                        )
                    if weight_version is not None and weight_version != ver:
                        raise RuntimeError(
                            f"Policy weight version drifted mid-episode: {weight_version} -> {ver}"
                        )
                    weight_version = ver
                    weight_versions = [ver] * len(response_ids)
                    turn_version_start = ver
                    turn_version_end = ver
                else:
                    weight_versions = (
                        token_versions
                        if isinstance(token_versions, list)
                        and len(token_versions) == len(response_ids)
                        else None
                    )
                    if weight_versions:
                        turn_version_start = min(weight_versions)
                        turn_version_end = max(weight_versions)
                    else:
                        turn_version_start = generated.get(
                            "version_start", generated.get("weight_version")
                        )
                        turn_version_end = generated.get(
                            "version_end", generated.get("weight_version")
                        )

                response_text, calls, message = await self._parse_response(
                    response_ids, conv.tools, turn_idx
                )
                history.record(messages, conv.tools, prompt_ids, response_ids, message)
                commit_history()

                raw_finish = generated.get("finish_reason", "stop")
                finish = (
                    str(raw_finish.get("type", "stop"))
                    if isinstance(raw_finish, dict)
                    else str(raw_finish)
                )
                turn_output = AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_text=response_text,
                    response_logprobs=generated.get("logprobs"),
                    response_weight_versions=weight_versions,
                    multi_modal_inputs=multimodal,
                    version_start=turn_version_start,
                    version_end=turn_version_end,
                    is_end=(finish == "stop"),
                    extra_fields={
                        "turn_id": turn_idx,
                        "tool_names": [call["name"] for call in calls],
                        "chain_id": history.chain_id,
                        "generate_calls": 1,
                        "gate_wait_s": max(
                            0.0, float(generated.get("gate_wait_s", 0.0) or 0.0)
                        ),
                        **(
                            {"rollout_weight_versions": list(weight_versions)}
                            if weight_versions is not None
                            else {}
                        ),
                    },
                )
                return turn_output, calls, message, finish, weight_version

        return None, [], {}, "context_length_exceeded", weight_version

    async def _run_episode(self, task: dict[str, Any]) -> MultiAgentLoopOutput:
        episode_id = uuid4().hex
        started = time.monotonic()
        endpoint = self._endpoint_for(task)
        client = self._client()
        sim_client = SimPoolClient(client)
        max_turns = int(self.cfg.agentloop.max_turns)
        episode_timeout_s = float(self.cfg.agentloop.get("episode_timeout_s", 7200))

        async with (
            self._episode_sem if self._episode_sem is not None else nullcontext()
        ):
            sim_open_started = time.monotonic()
            opened, initial_images = await self._open_session(client, endpoint, task)
            sim_execute_s = max(0.0, time.monotonic() - sim_open_started)
            generate_s = 0.0
            sid = opened["session_id"]
            conv = EpisodeConversation(
                system_prompt=opened["system_prompt"],
                user_message=opened["user_message"],
                initial_observation_text=opened["initial_observation"],
                tools=opened["tools"],
                environment=opened["environment"],
                compaction=self._compaction,
                initial_images=initial_images,
                initial_image_cameras=opened.get("image_cameras") or (),
                record_history=False,
            )
            history = AppendOnlyHistory(self.agentic_tokenizer)
            turns: list[AgentLoopOutput] = []
            retry_turns: list[AgentLoopOutput] = []
            weight_version: int | None = None
            done = bool(opened["done"])
            success = bool(opened["success"])
            truncated = bool(opened["truncated"])
            if success:
                reason = "success"
            elif truncated:
                reason = "environment_step_limit"
            elif done:
                reason = "terminated"
            else:
                reason = "planner_completed"
            est_at_last_record = 0
            active_elapsed_s = 0.0
            turn_active_start = time.monotonic()

            try:
                while not done and len(turns) < max_turns:
                    active_elapsed_s += max(0.0, time.monotonic() - turn_active_start)
                    if active_elapsed_s > episode_timeout_s:
                        raise RPentEpisodeError(
                            f"Episode {episode_id} exceeded active timeout {episode_timeout_s:.0f}s",
                            kind="episode_timeout",
                        )
                    if history.token_length > 0:
                        delta_est = max(0, conv.estimate_tokens() - est_at_last_record)
                        proactive_tokens: int | None = history.token_length + delta_est
                    else:
                        proactive_tokens = None
                    conv.maybe_compact(current_tokens=proactive_tokens)
                    sample_started = time.monotonic()
                    (
                        turn_output,
                        calls,
                        message,
                        finish,
                        weight_version,
                    ) = await self._sample_turn(
                        episode_id=episode_id,
                        turn_idx=len(turns),
                        conv=conv,
                        history=history,
                        weight_version=weight_version,
                    )
                    # Exclude collocated training pause time from episode active timeout:
                    # subtract explicit SessionServer gate wait time first (which preserves
                    # exact single-version stamps), and keep the cross-version cap for turns
                    # parked inside the engine across a weight sync.
                    sample_dt = max(0.0, time.monotonic() - sample_started)
                    gate_wait_s = (
                        max(
                            0.0,
                            float(
                                turn_output.extra_fields.get("gate_wait_s", 0.0) or 0.0
                            ),
                        )
                        if turn_output is not None and turn_output.extra_fields
                        else 0.0
                    )
                    active_sample_dt = max(0.0, sample_dt - gate_wait_s)
                    generate_s += active_sample_dt
                    if (
                        turn_output is not None
                        and turn_output.version_start is not None
                        and turn_output.version_end is not None
                        and turn_output.version_end > turn_output.version_start
                    ):
                        active_sample_dt = min(active_sample_dt, 120.0)
                    active_elapsed_s += active_sample_dt
                    turn_active_start = time.monotonic()
                    if turn_output is None:
                        reason = finish
                        break
                    turns.append(turn_output)
                    conv.append_assistant(
                        content=message.get("content"),
                        reasoning_content=message.get("reasoning_content"),
                        tool_calls=message.get("tool_calls"),
                    )
                    est_at_last_record = conv.estimate_tokens()
                    if finish == "length":
                        if self._mask_truncated_turn:
                            turn_output.response_mask = [0] * len(
                                turn_output.response_ids
                            )
                        reason = "response_truncated"
                        break
                    if not calls:
                        reason = "planner_completed"
                        break

                    err_kind, _err_msg, args, should_retry = conv.validate_or_retry(
                        calls
                    )
                    if err_kind is not None:
                        if should_retry:
                            # Defer masking until episode outcome is known: mask
                            # only when the episode succeeds so positive GRPO
                            # advantage never reinforces an invalid tool call,
                            # while failed episodes keep negative gradient on it.
                            retry_turns.append(turn_output)
                            continue
                        reason = err_kind
                        break

                    sim_step_started = time.monotonic()
                    try:
                        executed, images = await sim_client.execute(
                            endpoint, sid, calls[0]["name"], args
                        )
                    except SimPoolClientError as exc:
                        raise RPentEpisodeError(
                            f"Tool {calls[0]['name']} failed on {endpoint}: {exc}",
                            kind="tool_transport",
                        ) from exc
                    finally:
                        sim_execute_s += max(0.0, time.monotonic() - sim_step_started)

                    if executed.get("infrastructure_error"):
                        raise RPentEpisodeError(
                            str(executed["infrastructure_error"]),
                            kind="tool_transport",
                        )
                    conv.append_tool_result(
                        tool_name=calls[0]["name"],
                        tool_call_id=calls[0]["id"],
                        text=executed["text"],
                        images=images,
                    )
                    success = bool(executed["success"])
                    truncated = bool(executed["truncated"])
                    done = bool(executed["done"])
                else:
                    if not done and len(turns) >= max_turns:
                        reason = "request_limit"
                    elif success:
                        reason = "success"
                    elif truncated:
                        reason = "environment_step_limit"
                    elif done:
                        reason = "terminated"
            finally:
                sim_close_started = time.monotonic()
                try:
                    await asyncio.wait_for(
                        self._close_session(client, endpoint, sid), timeout=15.0
                    )
                except BaseException:
                    pass
                finally:
                    sim_execute_s += max(0.0, time.monotonic() - sim_close_started)

        if not turns:
            raise RPentEpisodeError(
                f"Episode {episode_id} ended with 0 sampled turns ({reason})",
                kind="env_setup",
            )

        if success and retry_turns:
            for turn_output in retry_turns:
                turn_output.response_mask = [0] * len(turn_output.response_ids)

        reward = float(success)
        for turn in turns:
            turn.reward_score = reward
        raw_seq_len = OmegaConf.select(self.cfg, "runner.seq_length", default=None)
        max_seq_len = None if raw_seq_len is None else int(raw_seq_len)
        output_turns = (
            merge_prefix_turns(turns, max_seq_length=max_seq_len)
            if (
                self.session_server_client is None
                and self.cfg.agentloop.get("merge_prefix_turns", True)
            )
            else turns
        )
        return MultiAgentLoopOutput(
            single_turn_outputs=output_turns,
            extra_fields={
                "success": success,
                "truncated": truncated,
                "task": task,
                "environment": opened["environment"],
                "init_state_id": opened.get("init_state_id"),
                "terminal": True,
                "termination_reason": "success" if success else reason,
                "episode_id": episode_id,
                "elapsed_s": time.monotonic() - started,
                "generate_s": generate_s,
                "sim_execute_s": sim_execute_s,
                "chains": len({t.extra_fields.get("chain_id") for t in turns}),
                "turns": len(turns),
            },
        )

    async def run_one_query(
        self, prompt_ids: list[int], answer: list[str]
    ) -> MultiAgentLoopOutput:
        task = episode_task(answer)
        retries = int(self.cfg.agentloop.get("max_infra_retries", 2))
        base_backoff = max(
            0.0, float(self.cfg.agentloop.get("infra_retry_backoff_s", 5.0))
        )
        errors: list[dict[str, str]] = []
        for attempt in range(retries + 1):
            try:
                result = await self._run_episode(task)
            except RPentEpisodeError as exc:
                errors.append(
                    {"type": type(exc).__name__, "kind": exc.kind, "message": str(exc)}
                )
                if attempt == retries:
                    runner_cfg = self.cfg.get("runner", None)
                    is_sync = (
                        True
                        if runner_cfg is None
                        else runner_cfg.get("synchronous", True)
                    )
                    if not is_sync:
                        self.log_warning(
                            f"Discarding async RPent group after {retries + 1} failed attempts "
                            f"({exc.kind}) for task={task.get('task_name') or task.get('suite')}: {exc}"
                        )
                        raise GroupDiscarded(reason=f"rpent_{exc.kind}") from exc
                    if getattr(self, "_logger", None) is not None:
                        self.log_warning(
                            f"RPent infrastructure retries exhausted ({retries + 1} attempts, "
                            f"kind={exc.kind}); propagating error: {exc!r}"
                        )
                    raise
                await self.roll_back_session_turns()
                delay = (
                    min(base_backoff * (2**attempt), 30.0) * random.uniform(0.8, 1.2)
                    if base_backoff > 0.0
                    else 0.0
                )
                self.log_warning(
                    f"Retrying RPent infrastructure failure ({attempt + 1}/{retries}) "
                    f"after {delay:.1f}s: {exc!r}"
                )
                if delay > 0.0:
                    await asyncio.sleep(delay)
                continue
            result.extra_fields["infra_retries"] = attempt
            result.extra_fields["infra_retry_errors"] = errors
            return result
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------
    # Synchronous oversampling orchestration (delegated to SyncCohortCoordinator)
    # ------------------------------------------------------------------

    async def run_agentloop_rollout(
        self, input_channel: Channel, output_channel: Channel
    ):
        request: RolloutRequest = await input_channel.get(async_op=True).async_wait()
        if request.cohort_id is None:
            await input_channel.put(request, async_op=True).async_wait()
            return await super().run_agentloop_rollout(input_channel, output_channel)
        return await self._run_synchronous_candidates(request, output_channel)

    async def _run_synchronous_candidates(
        self, request: RolloutRequest, candidate_channel: Channel
    ) -> dict[str, Any]:
        return await self._coordinator().run_candidates(request, candidate_channel)

    async def cancel_candidate_ids(
        self, cohort_id: str, candidate_ids: list[int]
    ) -> dict[str, Any]:
        """Cancel specific unselected candidate IDs early (e.g. when one simulator meets quota)."""
        return await self._coordinator().cancel_candidate_ids(cohort_id, candidate_ids)

    async def cancel_rollout_candidates(
        self, cohort_id: str, selected_ids: list[int]
    ) -> dict[str, Any]:
        """Cancel unselected candidates and await their simulator cleanup."""
        return await self._coordinator().cancel_candidates(cohort_id, selected_ids)

    async def admit_rollout_candidates(
        self, cohort_id: str, output_channel: Channel | None
    ) -> dict[str, Any]:
        """Emit selected candidate payloads and return metrics."""
        return await self._coordinator().admit_candidates(cohort_id, output_channel)

    # ------------------------------------------------------------------
    # Metrics and training metadata
    # ------------------------------------------------------------------

    def get_session_trajectory_extra_fields(
        self, output: MultiAgentLoopOutput, answer: Any
    ) -> dict | None:
        del answer
        return {"idx_to_sub_traj": [0] * len(output.single_turn_outputs)}

    def gen_extra_fields(self, task_results, answer):
        idx_to_sub_traj = [
            0 for result in task_results for _ in result.single_turn_outputs
        ]
        if self.session_server_client is not None:
            return None, None, None, {"idx_to_sub_traj": idx_to_sub_traj}
        turn, traj, _group, train = super().gen_extra_fields(task_results, answer)
        if turn and "rollout_weight_versions" in turn:
            vals = turn["rollout_weight_versions"]
            if any(v is None for v in vals):
                turn.pop("rollout_weight_versions", None)
        group = {"task": episode_task(answer)}
        train["idx_to_sub_traj"] = idx_to_sub_traj
        return turn, traj, group, train

    def _compute_episode_metrics(
        self,
        *,
        successes: list[Any],
        envs: list[Any],
        retry_errors: list[Any],
        turns: list[Any],
        chains: list[Any],
        elapsed_s: list[Any],
        generate_s: list[Any],
        sim_execute_s: list[Any],
        num_rows: int,
    ) -> dict[str, Any]:
        """Compute per-group RPent episode and timing metrics shared across transports."""
        counts = Counter(error["kind"] for errors in retry_errors for error in errors)
        episodes = len(successes)
        metrics: dict[str, Any] = {
            "__mean__/rpent/infra_retry_rate": (sum(map(bool, retry_errors)), episodes),
            "__sum__/rpent/infra_retry_attempts": sum(map(len, retry_errors)),
            "__sum__/rpent/infra_retry_episodes": sum(map(bool, retry_errors)),
            "__mean__/rpent/success_rate": (sum(successes), episodes),
            "__sum__/rpent/episodes": episodes,
            "__mean__/rpent/turns": (sum(turns), episodes),
            "__mean__/rpent/rows": (num_rows, episodes),
            "__mean__/rpent/chains": (sum(chains), episodes),
            "__mean__/rpent/time/episode_s": (sum(elapsed_s), episodes),
            "__mean__/rpent/time/generate_s": (sum(generate_s), episodes),
            "__mean__/rpent/time/sim_execute_s": (sum(sim_execute_s), episodes),
        }
        for env in sorted(set(envs)):
            env_succ = [s for s, e in zip(successes, envs, strict=True) if e == env]
            metrics[f"__mean__/rpent/{env}/success_rate"] = (
                sum(env_succ),
                len(env_succ),
            )
        for kind in _RETRY_KINDS:
            metrics[f"__mean__/rpent/infra_retries/{kind}"] = (counts[kind], episodes)
        return metrics

    def get_rollout_metrics(self, rollout_result: DynamicRolloutResult):
        traj = rollout_result.extra_fields_traj
        episodes = len(traj["success"])
        return self._compute_episode_metrics(
            successes=traj["success"],
            envs=traj["environment"],
            retry_errors=traj["infra_retry_errors"],
            turns=traj["turns"],
            chains=traj.get("chains") or [0] * episodes,
            elapsed_s=traj.get("elapsed_s") or [0.0] * episodes,
            generate_s=traj.get("generate_s") or [0.0] * episodes,
            sim_execute_s=traj.get("sim_execute_s") or [0.0] * episodes,
            num_rows=rollout_result.num_sequence,
        )

    def get_session_group_metrics(
        self, task_results: list[MultiAgentLoopOutput], answer: Any
    ) -> dict:
        del answer
        return self._compute_episode_metrics(
            successes=[r.extra_fields["success"] for r in task_results],
            envs=[r.extra_fields["environment"] for r in task_results],
            retry_errors=[
                r.extra_fields.get("infra_retry_errors", []) for r in task_results
            ],
            turns=[
                r.extra_fields.get("turns", len(r.single_turn_outputs))
                for r in task_results
            ],
            chains=[r.extra_fields.get("chains", 1) for r in task_results],
            elapsed_s=[r.extra_fields.get("elapsed_s", 0.0) for r in task_results],
            generate_s=[r.extra_fields.get("generate_s", 0.0) for r in task_results],
            sim_execute_s=[
                r.extra_fields.get("sim_execute_s", 0.0) for r in task_results
            ],
            num_rows=sum(len(r.single_turn_outputs) for r in task_results),
        )

    def post_process_metric(
        self, agent_metrics_list: list[dict], *, gather_workers: bool = True
    ) -> dict | None:
        metrics = super().post_process_metric(
            agent_metrics_list, gather_workers=gather_workers
        )
        if not metrics:
            return metrics
        threshold = self.cfg.agentloop.get("max_infra_retry_rate", 1.0)
        if metrics.get("rpent/infra_retry_rate", 0.0) > threshold:
            msg = (
                f"RPent infra retry rate {metrics['rpent/infra_retry_rate']:.2%} "
                f"exceeds {threshold:.2%} "
                f"({metrics['rpent/infra_retry_episodes']} episodes retried)"
            )
            if metrics["rpent/infra_retry_episodes"] >= _MIN_RETRIED_EPISODES:
                raise RuntimeError(msg)
            self.log_warning(msg)
        return metrics
