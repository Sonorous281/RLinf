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

"""Unit tests for simplified Colocate Async v2 mechanisms:
- Single max_inflight_age admission guard paired with max_inflight_episodes (RolloutBuffer)
- SessionServer single colocate forwarding gate & post-sync version_start consistency
- Per-token / per-row max_token_staleness masking & CPU prepare_step_batch
- Config validation for max_inflight_age and max_token_staleness
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from rlinf.config import _validate_async_agent_cfg
from rlinf.data.schema.reasoning_results import DynamicRolloutResult, GroupMetadata
from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
from rlinf.workers.rollout.session_server.server_worker import (
    SessionServerWorker,
    _GroupState,
    _SessionState,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBuffer


class _DummyDataset(Dataset):
    def __init__(self, n: int = 32):
        self._n = n

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int):
        return {
            "prompt": torch.tensor([1, 2, 3], dtype=torch.long),
            "length": 3,
            "answer": "ok",
        }


def _make_buffer_cfg(
    *,
    rollout_batch_size: int = 4,
    group_size: int = 2,
    max_inflight_groups: int = 12,
    max_inflight_episodes: int = 16,
    max_buffered_groups: int = 16,
    max_inflight_age: int | None = None,
    min_groups_per_task: dict | None = None,
    max_groups_per_task: dict | None = None,
    max_inflight_per_task: dict | None = None,
):
    cfg = {
        "data": {
            "rollout_batch_size": rollout_batch_size,
            "shuffle": False,
            "seed": 0,
            "num_workers": 0,
        },
        "algorithm": {
            "group_size": group_size,
            "max_num_gen_batches": 1,
        },
        "rollout_buffer": {
            "max_inflight_groups": max_inflight_groups,
            "max_inflight_episodes": max_inflight_episodes,
            "max_buffered_groups": max_buffered_groups,
            "max_dropped_groups_per_step": 100,
            "max_inflight_age": max_inflight_age,
            "min_groups_per_task": min_groups_per_task,
            "max_groups_per_task": max_groups_per_task,
            "max_inflight_per_task": max_inflight_per_task,
        },
    }
    return OmegaConf.create(cfg)


def _meta(gid: int, version: int = 0) -> GroupMetadata:
    return GroupMetadata(
        group_id=gid,
        earliest_version=version,
        completion_version=version,
        rewards=[0.0, 1.0],
        num_gen_tokens=16,
        num_generate_calls=2,
    )


def test_max_inflight_age_blocks_when_aging_group_exists_and_never_deadlocks():
    cfg = _make_buffer_cfg(
        rollout_batch_size=4,
        group_size=2,
        max_inflight_groups=10,
        max_inflight_episodes=20,
        max_buffered_groups=14,
        max_inflight_age=2,
    )
    buf = RolloutBuffer(cfg, _DummyDataset())
    buf.set_loaded_versions({0: 0})

    gids = [buf.issue_group(i, None)[0] for i in range(4)]
    assert buf.aging_inflight_groups(2) == 0
    assert buf._admission_block_reason() is None

    # Advance policy to version 1 -> age=1 < max_inflight_age=2 -> still admissible!
    buf.set_loaded_versions({0: 1})
    assert buf.aging_inflight_groups(2) == 0
    assert buf._admission_block_reason() is None

    # Advance policy to version 2 -> age=2 >= 2 and total_live=4 >= 4 -> age_guard!
    buf.set_loaded_versions({0: 2})
    assert buf.aging_inflight_groups(2) == 4
    assert buf._admission_block_reason() == "age_guard"

    # Equal-reward drop reduces total_live to 3 < rollout_batch_size(4) -> deadlock guard opens!
    buf.drop_group(gids[0], "equal_reward", max_dropped=10, already_buffered=False)
    assert buf._admission_block_reason() is None

    # Replacement issued at version 2 restores total_live=4, while gids[1..3] still have age=2 -> age_guard!
    buf.issue_group(99, None)
    assert buf.aging_inflight_groups(2) == 3
    assert buf._admission_block_reason() == "age_guard"

    # Once the 3 old groups finish, aging_inflight_groups(2) drops to 0 -> unblocked!
    for gid in gids[1:]:
        buf.record_result(None, _meta(gid, version=0))
    assert buf.aging_inflight_groups(2) == 0
    assert buf._admission_block_reason() is None

    metrics = buf.get_step_metrics()
    assert metrics["aging_inflight_groups"] == 0
    assert "admission_wait_age_guard" in metrics


def test_max_inflight_age_respects_uncovered_multitask_floors():
    cfg = _make_buffer_cfg(
        rollout_batch_size=4,
        group_size=2,
        max_inflight_groups=10,
        max_inflight_episodes=20,
        max_buffered_groups=14,
        max_inflight_age=1,
        min_groups_per_task={"a": 2, "b": 2},
        max_inflight_per_task={"a": 6, "b": 6},
    )
    buf = RolloutBuffer(cfg, _DummyDataset())
    buf.set_loaded_versions({0: 0})

    # Task "a" issues 4 groups at v0; task "b" has 0 (< floor 2).
    for i in range(4):
        buf.issue_group(i, "a")
    buf.set_loaded_versions({0: 1})

    # Even though total_live=4 and 4 aging groups exist, task "b" floor is uncovered -> must admit!
    assert buf._all_task_floors_covered() is False
    assert buf._admission_block_reason() is None

    # Once task "b" issues 2 groups to cover its floor, age_guard activates cleanly.
    buf.issue_group(10, "b")
    buf.issue_group(11, "b")
    assert buf._all_task_floors_covered() is True
    assert buf._admission_block_reason() == "age_guard"


def test_max_inflight_age_respects_max_groups_per_task_cap():
    """Age guard must use per-task batch caps so a slow capped task never starves an under-quota task."""
    cfg = _make_buffer_cfg(
        rollout_batch_size=4,
        group_size=2,
        max_inflight_groups=10,
        max_inflight_episodes=20,
        max_buffered_groups=14,
        max_inflight_age=2,
        max_groups_per_task={"a": 2, "b": 2},
        max_inflight_per_task={"a": 6, "b": 6},
    )
    buf = RolloutBuffer(cfg, _DummyDataset())
    buf.set_loaded_versions({0: 0})

    # Task "a": 2 completed (fills its batch cap of 2) + 1 aging in-flight at v0.
    a0, _ = buf.issue_group(0, "a")
    a1, _ = buf.issue_group(1, "a")
    _a_slow, _ = buf.issue_group(2, "a")
    buf.record_result("a", _meta(a0, version=0))
    buf.record_result("a", _meta(a1, version=0))

    # Task "b": only 1 completed and 0 in-flight -> capped live capacity = min(3, 2) + min(1, 2) = 3 < 4.
    b0, _ = buf.issue_group(10, "b")
    buf.record_result("b", _meta(b0, version=0))

    buf.set_loaded_versions({0: 2})
    assert buf.aging_inflight_groups(2) == 1
    assert buf._live_capacity_covers_batch() is False
    # Must NOT pause admission while task "b" still needs 1 group to complete the batch.
    assert buf._admission_block_reason() is None

    # Once task "b" admits its 2nd group, capped live capacity = 2 + 2 = 4 -> age_guard activates.
    buf.issue_group(11, "b")
    assert buf._live_capacity_covers_batch() is True
    assert buf._admission_block_reason() == "age_guard"


def test_session_server_gate_blocks_after_image_prep_and_during_retry(monkeypatch):
    """Gate must block requests that finish async image prep or retry backoff after pause_forwarding()."""
    import aiohttp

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
        server._cfg = OmegaConf.create({"rollout": {"record_token_weight_versions": False}})
        server._metrics = {
            "session_server/gated_wait_count": 0,
            "session_server/prefix_rewritten": 0,
        }
        group = _GroupState(group_id=1, task_name="t", group_size=2, earliest_version=5)
        server._groups = {1: group}
        sess = _SessionState(session_id="s1", group_id=1, traj_index=0)

        prep_started = asyncio.Event()
        allow_prep_finish = asyncio.Event()
        loop = asyncio.get_running_loop()

        def _slow_prepare(forwarded):
            loop.call_soon_threadsafe(prep_started.set)
            # Wait synchronously in worker thread until test pauses the gate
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
        # Even though image prep finished after pause_forwarding(), request MUST NOT forward!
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
        server2._cfg = OmegaConf.create({"rollout": {"record_token_weight_versions": False}})
        server2._metrics = {
            "session_server/gated_wait_count": 0,
            "session_server/prefix_rewritten": 0,
        }
        server2.log_warning = lambda *a, **kw: None
        server2._groups = {
            2: _GroupState(group_id=2, task_name="t", group_size=2, earliest_version=6)
        }
        sess2 = _SessionState(session_id="s2", group_id=2, traj_index=0)
        server2._emit_part = _fake_emit

        post_versions: list[int] = []
        attempt_count = 0

        async def _flaky_post(body, headers, timeout_s):
            nonlocal attempt_count
            attempt_count += 1
            if attempt_count == 1:
                # Close gate right before transient failure triggers retry backoff
                await server2.pause_forwarding()
                raise aiohttp.ClientConnectorError(
                    connection_key=SimpleNamespace(ssl=None, host="127.0.0.1", port=80),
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
        # Retry must remain blocked while gate is closed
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
    import json
    import struct

    import httpx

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
                headers={"content-type": "application/vnd.rpent.execute+octet-stream"},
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
            # Turn 1: waited 300s at SessionServer gate across training pause, then generated in 10s on v5
            fake_now[0] += 310.0
            out = AgentLoopOutput(
                prompt_ids=[1, 2, 10, 11, 3],
                response_ids=[20, 21],
                version_start=5,
                version_end=5,
                extra_fields={"turn_id": 1, "chain_id": 0, "gate_wait_s": 300.0},
            )
            return out, calls, msg, "stop", 5
        # Turn 2: reaches loop-top active_elapsed_s check (6910s <= 7200s; would have timed out at 7210s!)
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

    # Active elapsed time at turn 2 check = 6900 + (310 - 300) = 6910s <= 7200s (total 6915s).
    assert out.extra_fields["success"] is True
    assert len(out.single_turn_outputs) == 3
    assert abs(out.extra_fields["generate_s"] - 6915.0) < 1e-6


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
        server._cfg = OmegaConf.create({"rollout": {"record_token_weight_versions": False}})
        server._metrics = {
            "session_server/gated_wait_count": 0,
            "session_server/prefix_rewritten": 0,
        }

        group = _GroupState(group_id=1, task_name="t", group_size=2, earliest_version=0)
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
        assert forwarded_versions == [2]
        assert server._metrics["session_server/gated_wait_count"] == 1

    asyncio.run(_run())


def test_max_token_staleness_mask_per_token_and_row_fallback():
    res_tok = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        idx_to_traj=[0],
        prompt_lengths=[2],
        response_lengths=[4],
        input_ids=[[10, 11, 12, 13, 14, 15]],
        rewards=[1.0],
        is_end=[True],
        version_start=[0],
        version_end=[3],
        extra_fields_turn={"rollout_weight_versions": [[0, 1, 2, 3]]},
    )
    res_row = DynamicRolloutResult(
        num_sequence=2,
        group_size=1,
        idx_to_traj=[0, 0],
        prompt_lengths=[2, 2],
        response_lengths=[2, 2],
        input_ids=[[1, 2, 3, 4], [5, 6, 7, 8]],
        rewards=[1.0, 1.0],
        is_end=[False, True],
        version_start=[0, 2],
        version_end=[0, 2],
    )
    batch = {
        "response_mask": [
            torch.tensor([False, False, True, True, True, True]),
            torch.tensor([False, False, True, True]),
            torch.tensor([False, False, True, True]),
        ]
    }
    masked, total = MAMegatronActor._apply_max_token_staleness_mask(
        batch, [res_tok, res_row], version=3, max_token_staleness=1
    )
    assert total == 8
    assert batch["response_mask"][0].tolist() == [False, False, False, False, True, True]
    assert batch["response_mask"][1].tolist() == [False, False, False, False]
    assert batch["response_mask"][2].tolist() == [False, False, True, True]
    assert masked == 4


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
    # Must NOT call compute_advantages_and_returns() (which moves tensors to GPU) before offload completes!
    assert calls == {"get_step_batch": 1, "adv": 0}
    assert actor._prepared_step_batch is not None
    b, r, elapsed = actor._prepared_step_batch
    assert b is dummy_batch and r is dummy_results and elapsed >= 0.0


def test_config_validation_colocate_async_v2_keys():
    placement = SimpleNamespace(
        is_collocated=True,
        is_disaggregated=False,
        rollout_num_model_instances=4,
        actor_dp_size=16,
    )
    base = OmegaConf.create(
        {
            "runner": {"async_mode": True, "synchronous": False},
            "data": {"rollout_batch_size": 32},
            "actor": {
                "training_backend": "megatron",
                "offload_weight": True,
                "offload_grad": True,
                "offload_optimizer": True,
            },
            "rollout": {
                "rollout_backend": "sglang",
                "pause_mode": "retract",
                "max_running_requests": 128,
                "sglang": {"backend_type": "server"},
            },
            "algorithm": {
                "group_size": 8,
                "recompute_logprobs": False,
                "importance_sampling_fix": False,
                "max_token_staleness": 2,
                "down_sampling": {"do_down_sampling": False},
            },
            "agentloop": {
                "task_name": "rpent",
                "max_actor_accept_staleness": 3,
                "is_dynamic_rollout_batch": True,
            },
            "rollout_buffer": {
                "max_inflight_groups": 96,
                "max_buffered_groups": 128,
                "max_dropped_groups_per_step": 100,
                "max_inflight_age": 2,
            },
        }
    )
    _validate_async_agent_cfg(base, placement)

    bad_age = OmegaConf.merge(base, {"rollout_buffer": {"max_inflight_age": 0}})
    with pytest.raises(ValueError, match="max_inflight_age"):
        _validate_async_agent_cfg(bad_age, placement)

    bad_tok = OmegaConf.merge(base, {"algorithm": {"max_token_staleness": -1}})
    with pytest.raises(ValueError, match="max_token_staleness"):
        _validate_async_agent_cfg(bad_tok, placement)
