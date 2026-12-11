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

"""Unit tests for pure-infra Colocate Async v2 mechanisms:
- SessionServer single colocate forwarding gate (after async image prep & before retries)
- Post-sync version_start consistency and gate_wait_s exclusion from RPent episode timeout
- Pure-CPU Actor prepare_step_batch overlapping with rollout pause/offload
"""

from __future__ import annotations

import asyncio
import json
import struct
from types import SimpleNamespace

import aiohttp
import httpx
import torch
from omegaconf import OmegaConf

from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
from rlinf.workers.rollout.session_server.server_worker import (
    SessionServerWorker,
    _GroupState,
    _SessionState,
)


def test_session_server_single_forwarding_gate_and_post_sync_version():
    async def _run():
        server = object.__new__(SessionServerWorker)
        server._forward_gate = asyncio.Event()
        server._forward_gate.set()
        server._loaded_versions = [1]
        server._sampling_params = {"max_new_tokens": 16}
        server._return_logprob = False
        server._max_seq_length = 0
        server._minimum_output_tokens = 0
        server._multimodal_ctx = None
        server._verify_assembly = False
        server._routing_granularity = "trajectory"
        server._cfg = OmegaConf.create(
            {"rollout": {"record_token_weight_versions": False}}
        )
        server._metrics = {
            "session_server/gated_wait_count": 0,
            "session_server/prefix_rewritten": 0,
        }

        group = _GroupState(
            group_id=1, task_name="t", group_size=2, earliest_version=0
        )
        server._groups = {1: group}
        sess = _SessionState(session_id="s1", group_id=1, traj_index=0)

        forwarded_versions: list[int] = []

        async def _fake_forward(body, routing_key, task_name):
            forwarded_versions.append(min(server._loaded_versions))
            return {
                "text": "ok",
                "output_ids": [42],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "weight_version": str(min(server._loaded_versions)),
                },
            }

        async def _fake_emit(session, part):
            return None

        server._forward_generate = _fake_forward
        server._emit_part = _fake_emit

        await server.pause_forwarding()
        task = asyncio.create_task(
            server._generate_core(sess, [1, 2], None, None, None, None)
        )
        await asyncio.sleep(0.02)
        assert forwarded_versions == []

        await server.set_loaded_versions({0: 2})
        await server.resume_forwarding()

        res, err = await task
        assert err is None
        assert res["version_start"] == 2
        assert res["gate_wait_s"] > 0.0
        assert forwarded_versions == [2]
        assert server._metrics["session_server/gated_wait_count"] == 1

    asyncio.run(_run())


def test_session_server_gate_blocks_after_image_prep_and_during_retry(monkeypatch):
    """Gate must block requests that finish async image prep or retry backoff after pause_forwarding()."""

    async def _run():
        # Subtest 1: pause happens during async prepare_generate_turn (after request entered _generate_core)
        server = object.__new__(SessionServerWorker)
        server._forward_gate = asyncio.Event()
        server._forward_gate.set()
        server._loaded_versions = [5]
        server._sampling_params = {"max_new_tokens": 16}
        server._return_logprob = False
        server._max_seq_length = 0
        server._minimum_output_tokens = 0
        server._verify_assembly = False
        server._routing_granularity = "trajectory"
        server._cfg = OmegaConf.create(
            {"rollout": {"record_token_weight_versions": False}}
        )
        server._metrics = {
            "session_server/gated_wait_count": 0,
            "session_server/prefix_rewritten": 0,
        }
        group = _GroupState(
            group_id=1, task_name="t", group_size=2, earliest_version=5
        )
        server._groups = {1: group}
        sess = _SessionState(session_id="s1", group_id=1, traj_index=0)

        prep_started = asyncio.Event()
        allow_prep_finish = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _slow_prepare(forwarded):
            loop.call_soon_threadsafe(prep_started.set)
            fut = asyncio.run_coroutine_threadsafe(allow_prep_finish.wait(), loop)
            fut.result(timeout=5.0)
            return {"spans": [], "raw_images": [], "tensors": {}, "digests": []}

        server._multimodal_ctx = SimpleNamespace(prepare_generate_turn=_slow_prepare)
        forwarded_versions: list[int] = []

        async def _fake_forward(body, routing_key, task_name):
            forwarded_versions.append(min(server._loaded_versions))
            return {
                "text": "ok",
                "output_ids": [42],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "weight_version": str(min(server._loaded_versions)),
                },
            }

        async def _fake_emit(session, part):
            return None

        server._forward_generate = _fake_forward
        server._emit_part = _fake_emit

        task = asyncio.create_task(
            server._generate_core(
                sess, [1, 2], None, None, {"image_data": ["dummy"]}, None
            )
        )
        await prep_started.wait()
        await server.pause_forwarding()
        allow_prep_finish.set()
        await asyncio.sleep(0.03)
        assert forwarded_versions == []

        await server.set_loaded_versions({0: 6})
        await server.resume_forwarding()
        res, err = await task
        assert err is None
        assert res["version_start"] == 6
        assert res["gate_wait_s"] > 0.0
        assert forwarded_versions == [6]

        # Subtest 2: retry backoff crosses pause_forwarding() -> retry blocks & refreshes version_start
        server2 = object.__new__(SessionServerWorker)
        server2._forward_gate = asyncio.Event()
        server2._forward_gate.set()
        server2._loaded_versions = [6]
        server2._sampling_params = {"max_new_tokens": 16}
        server2._return_logprob = False
        server2._max_seq_length = 0
        server2._minimum_output_tokens = 0
        server2._multimodal_ctx = None
        server2._verify_assembly = False
        server2._routing_granularity = "trajectory"
        server2._generate_timeout_s = 10.0
        server2._per_task_generate_timeout_s = {}
        server2._cfg = OmegaConf.create(
            {"rollout": {"record_token_weight_versions": False}}
        )
        server2._metrics = {
            "session_server/gated_wait_count": 0,
            "session_server/prefix_rewritten": 0,
        }
        server2.log_warning = lambda *a, **kw: None
        server2._groups = {
            2: _GroupState(
                group_id=2, task_name="t", group_size=2, earliest_version=6
            )
        }
        sess2 = _SessionState(session_id="s2", group_id=2, traj_index=0)
        server2._emit_part = _fake_emit

        post_versions: list[int] = []
        attempt_count = 0

        async def _flaky_post(body, headers, timeout_s):
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count == 1:
                await server2.pause_forwarding()
                raise aiohttp.ClientConnectorError(
                    connection_key=SimpleNamespace(
                        ssl=None, host="127.0.0.1", port=80
                    ),
                    os_error=OSError("reset"),
                )
            post_versions.append(min(server2._loaded_versions))
            return {
                "text": "ok",
                "output_ids": [99],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "weight_version": str(min(server2._loaded_versions)),
                },
            }

        server2._post_generate = _flaky_post
        orig_sleep = asyncio.sleep

        async def _fast_sleep(_):
            await orig_sleep(0.01)

        monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

        task2 = asyncio.create_task(
            server2._generate_core(sess2, [1, 2], None, None, None, None)
        )
        await orig_sleep(0.04)
        assert post_versions == []

        await server2.set_loaded_versions({0: 7})
        await server2.resume_forwarding()
        res2, err2 = await task2
        assert err2 is None
        assert res2["version_start"] == 7
        assert res2["version_end"] == 7
        assert res2["gate_wait_s"] > 0.0
        assert post_versions == [7]

    asyncio.run(_run())


def test_rpent_episode_timeout_excludes_gate_wait_s():
    """Waiting behind SessionServer gate (version_start == version_end) must not eat episode timeout budget."""
    import rlinf.agents.rpent.agent_loop as rpent_mod
    from rlinf.workers.agent.agent_loop import AgentLoopOutput

    exec_calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sessions/open"):
            return httpx.Response(
                200,
                json={
                    "session_id": "s1",
                    "environment": "libero",
                    "system_prompt": "sys",
                    "user_message": "usr",
                    "initial_observation": "{}",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "view_env",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "done": False,
                    "success": False,
                    "truncated": False,
                },
            )
        if request.url.path.endswith("/execute"):
            exec_calls[0] += 1
            meta = json.dumps(
                {
                    "text": "step",
                    "done": exec_calls[0] >= 3,
                    "success": exec_calls[0] >= 3,
                    "truncated": False,
                }
            ).encode("utf-8")
            packed = struct.pack("!I", len(meta)) + meta + struct.pack("!I", 0)
            return httpx.Response(
                200,
                content=packed,
                headers={
                    "content-type": "application/vnd.rpent.execute+octet-stream"
                },
            )
        return httpx.Response(200, json={"closed": True})

    worker = rpent_mod.RPentAgentLoopWorker.__new__(rpent_mod.RPentAgentLoopWorker)
    worker.cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 1024, "synchronous": False},
            "agentloop": {
                "max_turns": 5,
                "episode_timeout_s": 7200.0,
                "merge_prefix_turns": False,
            },
            "tools": {"rpent": {"image_size": None, "include_jaw_mm": False}},
        }
    )
    worker._episode_sem = None
    worker._compaction = None
    worker._mask_truncated_turn = False
    worker._thinking_enabled = False
    worker.session_server_client = object()
    worker.agentic_tokenizer = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _tok: 999)
    )
    worker._endpoint_for = lambda _task: "http://sim:28561"

    fake_now = [0.0]

    def _fake_monotonic():
        return fake_now[0]

    async def _fake_sample_turn(*, episode_id, turn_idx, conv, history, weight_version):
        del episode_id, conv, history, weight_version
        calls = [{"id": f"c{turn_idx}", "name": "view_env", "arguments": "{}"}]
        msg = {"role": "assistant", "content": "ok", "tool_calls": calls}
        if turn_idx == 0:
            fake_now[0] += 6900.0
            out = AgentLoopOutput(
                prompt_ids=[1, 2],
                response_ids=[10, 11],
                version_start=4,
                version_end=4,
                extra_fields={"turn_id": 0, "chain_id": 0, "gate_wait_s": 0.0},
            )
            return out, calls, msg, "stop", 4
        if turn_idx == 1:
            fake_now[0] += 310.0
            out = AgentLoopOutput(
                prompt_ids=[1, 2, 10, 11, 3],
                response_ids=[20, 21],
                version_start=5,
                version_end=5,
                extra_fields={"turn_id": 1, "chain_id": 0, "gate_wait_s": 300.0},
            )
            return out, calls, msg, "stop", 5
        fake_now[0] += 5.0
        out = AgentLoopOutput(
            prompt_ids=[1, 2, 10, 11, 3, 20, 21, 4],
            response_ids=[30, 31],
            version_start=5,
            version_end=5,
            extra_fields={"turn_id": 2, "chain_id": 0, "gate_wait_s": 0.0},
        )
        return out, calls, msg, "stop", 5

    worker._sample_turn = _fake_sample_turn

    orig_monotonic = rpent_mod.time.monotonic
    rpent_mod.time.monotonic = _fake_monotonic
    try:

        async def _run():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as client:
                worker._client = lambda: client
                return await worker._run_episode({"environment": "libero", "seed": 0})

        out = asyncio.run(_run())
    finally:
        rpent_mod.time.monotonic = orig_monotonic

    assert out.extra_fields["success"] is True
    assert len(out.single_turn_outputs) == 3
    assert abs(out.extra_fields["generate_s"] - 6915.0) < 1e-6


def test_prepare_step_batch_cpu_only_defers_advantage_computation():
    actor = object.__new__(MAMegatronActor)
    dummy_batch = {"rollout_logprobs": [torch.zeros(3)]}
    dummy_results = [SimpleNamespace()]
    calls = {"get_step_batch": 0, "adv": 0}

    def _get_step_batch(ch):
        calls["get_step_batch"] += 1
        return dummy_batch, dummy_results

    def _compute_adv(b):
        calls["adv"] += 1
        b["advantages"] = [torch.ones(3)]
        return b

    actor.get_step_batch = _get_step_batch
    actor.compute_advantages_and_returns = _compute_adv

    actor.prepare_step_batch(input_channel="ch", payload_channels=None)
    assert calls == {"get_step_batch": 1, "adv": 0}
    assert actor._prepared_step_batch is not None
    b, r, elapsed = actor._prepared_step_batch
    assert b is dummy_batch and r is dummy_results and elapsed >= 0.0
