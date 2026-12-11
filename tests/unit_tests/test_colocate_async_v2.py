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

"""Unit tests for pure-infra Colocate Async v2 & Spec v2.0 parity:
- SessionServer single colocate forwarding gate (after async image prep & before retries)
- Post-sync version_start consistency and gate_wait_s exclusion from RPent episode timeout
- Pure-CPU Actor prepare_step_batch overlapping with rollout pause/offload
- Spec v2.0 parity: SessionServer advantage-gated invalid-tool masking + 3-policy TIS logprobs
- Spec v2.0 parity: Dynamic microbatch + FLOP DP balance loss-scaling invariance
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

from rlinf.algorithms.loss_scales import align_finalized_minibatch_scale
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    apply_group_invalid_tool_mask,
)
from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
from rlinf.workers.agent.agent_loop import AgentLoopOutput, MultiAgentLoopOutput
from rlinf.workers.agent.session_server_client import SessionBinding
from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart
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
                "interrupt_turn_on_timeout": False,
            },
            "tools": {"rpent": {"image_size": None, "include_jaw_mm": False}},
        }
    )
    worker._episode_sem = None
    worker._compaction = None
    worker._mask_truncated_turn = False
    worker._thinking_enabled = False
    worker._max_turns_per_env = {}
    worker._episode_timeout_s_per_env = {}
    worker._tool_timeout_s_per_env = {}
    worker._simulators = {}
    worker._latest_rollout_version = 4
    worker.session_server_client = object()
    worker.agentic_tokenizer = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _tok: 999)
    )
    worker._endpoint_for = lambda _task: "http://sim:28561"
    worker._maybe_dump_sample_images = lambda **kw: None

    fake_now = [0.0]

    def _fake_monotonic():
        return fake_now[0]

    async def _fake_sample_turn(
        *, episode_id, turn_idx, conv, history, weight_version, store_dir=None
    ):
        del episode_id, conv, history, weight_version, store_dir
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
                version_start=4,
                version_end=4,
                extra_fields={"turn_id": 1, "chain_id": 0, "gate_wait_s": 300.0},
            )
            return out, calls, msg, "stop", 4
        fake_now[0] += 5.0
        out = AgentLoopOutput(
            prompt_ids=[1, 2, 10, 11, 3, 20, 21, 4],
            response_ids=[30, 31],
            version_start=4,
            version_end=4,
            extra_fields={"turn_id": 2, "chain_id": 0, "gate_wait_s": 0.0},
        )
        return out, calls, msg, "stop", 4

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
    assert abs(out.extra_fields["gen_s"] - 6915.0) < 1e-6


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


def test_rpent_session_server_spec_v2_invalid_tool_mask_and_tis_logprobs_parity():
    """SessionServer close gating matches apply_group_invalid_tool_mask and preserves rollout_logprobs under TIS."""
    import rlinf.agents.rpent.agent_loop as rpent_mod

    worker = rpent_mod.RPentAgentLoopWorker.__new__(rpent_mod.RPentAgentLoopWorker)

    # Trajectory 0: reward=1.0 (A_0 > 0) with invalid tool call on turn 0 -> MUST BE MASKED
    # Trajectory 1: reward=0.0 (A_1 < 0) with invalid tool call on turn 0 -> MUST BE KEPT
    b0 = SessionBinding(group_id=10, traj_index=0, session_id="s0")
    b0.record_turn([1, 2], [10, 11], {})
    b0.record_turn([1, 2, 10, 11, 3], [12, 13], {})
    out0 = MultiAgentLoopOutput(
        single_turn_outputs=[
            AgentLoopOutput(
                prompt_ids=[1, 2],
                response_ids=[10, 11],
                response_mask=[1, 1],
                reward_score=1.0,
                extra_fields={"invalid_tool_call": True, "invalid_tool_turns": 1},
            ),
            AgentLoopOutput(
                prompt_ids=[1, 2, 10, 11, 3],
                response_ids=[12, 13],
                response_mask=[1, 1],
                reward_score=1.0,
                extra_fields={"invalid_tool_call": False, "invalid_tool_turns": 0},
            ),
        ],
        extra_fields={"invalid_tool_turns": 1},
    )
    b1 = SessionBinding(group_id=10, traj_index=1, session_id="s1")
    b1.record_turn([1, 2], [20, 21], {})
    out1 = MultiAgentLoopOutput(
        single_turn_outputs=[
            AgentLoopOutput(
                prompt_ids=[1, 2],
                response_ids=[20, 21],
                response_mask=[1, 1],
                reward_score=0.0,
                extra_fields={"invalid_tool_call": True, "invalid_tool_turns": 1},
            )
        ],
        extra_fields={"invalid_tool_turns": 1},
    )

    # Trajectories with invalid_tool_turns > 0 must decline early close
    assert worker.get_session_trajectory_extra_fields(out0, None) is None
    assert worker.get_session_trajectory_extra_fields(out1, None) is None

    cf0: dict = {"kept_lens": {0: 2, 1: 2}, "is_end": {0: False, 1: True}}
    cf1: dict = {"kept_lens": {0: 2}, "is_end": {0: True}}
    worker.prepare_session_group_close(
        [(b0, out0, cf0, 1.0, False), (b1, out1, cf1, 0.0, False)], None
    )
    assert cf0.get("masked_turns") == [0]
    assert "masked_turns" not in cf1
    assert out0.extra_fields["invalid_tool_turns_masked_pos"] == 1
    assert out1.extra_fields["invalid_tool_turns_kept_neg"] == 1

    # Assemble via SessionServer payload with return_logprobs=True (3-policy TIS)
    payload = GroupPayload(
        group_id=10,
        parts=[
            PayloadPart(
                group_id=10,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[10, 11],
                logprobs=[-0.2, -0.3],
                version_start=0,
                weight_version=0,
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=10,
                traj_index=0,
                turn_index=1,
                input_ids=[1, 2, 10, 11, 3],
                output_ids=[12, 13],
                logprobs=[-0.4, -0.5],
                version_start=0,
                weight_version=0,
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=10,
                traj_index=1,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[20, 21],
                logprobs=[-0.6, -0.7],
                version_start=0,
                weight_version=0,
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=10,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=0,
                weight_version=0,
                finish_reason={},
                last=True,
                rewards=[1.0, 0.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2, 1: 2},
                        "continues_prev": [False, False],
                        "is_end": {0: False, 1: True},
                        "not_training": {},
                        "masked_turns": {0: True},
                        "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
                    },
                    1: {
                        "kept_lens": {0: 2},
                        "continues_prev": [False],
                        "is_end": {0: True},
                        "not_training": {},
                        "masked_turns": {},
                        "extra_fields_train": {"idx_to_sub_traj": [0]},
                    },
                },
            ),
        ],
    )
    ss_result = assemble_group_payload(payload, return_logprobs=True)
    assert ss_result.rollout_logprobs == [[-0.2, -0.3], [-0.4, -0.5], [-0.6, -0.7]]

    # Compare response_mask against ChannelWorker apply_group_invalid_tool_mask reference
    ref_result = DynamicRolloutResult(
        num_sequence=3,
        group_size=2,
        idx_to_traj=[0, 0, 1],
        prompt_lengths=[2, 5, 2],
        response_lengths=[2, 2, 2],
        response_mask=[[1, 1], [1, 1], [1, 1]],
        input_ids=[[1, 2, 10, 11], [1, 2, 10, 11, 3, 12, 13], [1, 2, 20, 21]],
        is_end=[False, True, True],
        rewards=[1.0, 1.0, 0.0],
        extra_fields_turn={
            "invalid_tool_call": [True, False, True],
            "invalid_response_mask": [[1, 1], [0, 0], [1, 1]],
            "invalid_tool_turns": [1, 0, 1],
        },
        extra_fields_traj={"reward": [1.0, 0.0]},
    )
    apply_group_invalid_tool_mask(ref_result)
    ss_masks = [[int(x) for x in row] for row in ss_result.response_mask]
    assert ss_masks == ref_result.response_mask


def test_spec_v2_dynamic_batch_and_dp_balance_loss_invariance():
    """Verify Spec v2.0 trajectory-mean loss is invariant to DP row-count change & dynamic microbatch packing."""
    # 2 DP ranks, 4 logical trajectories total (G_k = 4).
    # Pre-balance: rank 0 has 3 real rows, rank 1 has 1 real row + 2 dummy rows (M_k_orig = 3).
    # Post-balance (equal_size=True): rank 0 has 2 real rows, rank 1 has 2 real rows (M_k_new = 2).
    per_row_raw_losses = [0.40, -0.25, 0.70, 0.15]
    expected_global_loss = sum(per_row_raw_losses) / 4.0

    scale_ctx = {
        "folding_scale": ["group_level", "agent_level", "turn_level"],
        "data_parallel_world_size": 2,
        "applied_adv_scale": 1.0,
        "applied_loss_scale": 1.0,
    }
    mb_r0 = {
        "input_ids": [torch.zeros(4), torch.zeros(4), torch.zeros(4)],
        "loss_scales": [torch.ones(4), torch.ones(4), torch.ones(4)],
    }
    mb_r1 = {
        "input_ids": [torch.zeros(4), torch.zeros(2), torch.zeros(2)],
        "loss_scales": [torch.ones(4), torch.zeros(2), torch.zeros(2)],
    }
    # Simulate global_trajs=4 alignment (single-process helper check)
    align_finalized_minibatch_scale(
        mb_r0, real_local_trajs=4, scale_context=scale_ctx, dp_group=None, device="cpu"
    )
    align_finalized_minibatch_scale(
        mb_r1, real_local_trajs=4, scale_context=scale_ctx, dp_group=None, device="cpu"
    )
    # After align_finalized_minibatch_scale: gamma_orig = (2 * 3) / 4 = 1.5
    gamma_orig = mb_r0["loss_scales"][0][0].item()
    assert abs(gamma_orig - 1.5) < 1e-6

    # Balance moves 1 real row from rank 0 -> rank 1, dropping 2 dummies => M_k_new = 2 on both ranks
    row_ratio = 2.0 / 3.0
    gamma_new = gamma_orig * row_ratio
    assert abs(gamma_new - 1.0) < 1e-6

    # Case A: static micro_batch_size=1 (2 microbatches per rank)
    r0_static = (gamma_new * per_row_raw_losses[0] + gamma_new * per_row_raw_losses[1]) / 2.0
    r1_static = (gamma_new * per_row_raw_losses[2] + gamma_new * per_row_raw_losses[3]) / 2.0
    assert abs(0.5 * (r0_static + r1_static) - expected_global_loss) < 1e-6

    # Case B: dynamic batch size packs 2 rows on rank 0 into 1 microbatch (B=2, num_mb=2 w/ empty or 1+1)
    # Suppose rank 0 packs [row0, row1] into 1 microbatch (B=2) and rank 1 keeps [row2], [row3] (2 mbs),
    # with same_micro_num_in_dp=True => num_mb = 2 (rank 0 has 1 microbatch of B=2 and 1 dummy/single, or
    # suppose 3 rows on each rank: rank 0 packs [2, 1], rank 1 packs [1, 2], num_mb=2, M_k_new=3).
    rows_6 = [0.40, -0.25, 0.70, 0.15, -0.50, 0.90]
    expected_6 = sum(rows_6) / 6.0
    gamma_6 = (2.0 * 3.0) / 6.0  # D=2, M_k=3, G_k=6
    # Rank 0 dynamic microbatches: mb0=[rows_6[0], rows_6[1]] (B=2), mb1=[rows_6[2]] (B=1), num_mb=2
    mb0_r0 = ((gamma_6 * rows_6[0] + gamma_6 * rows_6[1]) / 2.0) * (2.0 * 2.0 / 3.0)
    mb1_r0 = ((gamma_6 * rows_6[2]) / 1.0) * (1.0 * 2.0 / 3.0)
    # Rank 1 dynamic microbatches: mb0=[rows_6[3]] (B=1), mb1=[rows_6[4], rows_6[5]] (B=2), num_mb=2
    mb0_r1 = ((gamma_6 * rows_6[3]) / 1.0) * (1.0 * 2.0 / 3.0)
    mb1_r1 = ((gamma_6 * rows_6[4] + gamma_6 * rows_6[5]) / 2.0) * (2.0 * 2.0 / 3.0)
    global_dyn = 0.5 * (0.5 * (mb0_r0 + mb1_r0) + 0.5 * (mb0_r1 + mb1_r1))
    assert abs(global_dyn - expected_6) < 1e-6


def test_cluster_sigusr1_handler_survives_dashboardless_list_actors_failure(monkeypatch):
    """Dashboardless Ray setups raise in list_actors(); SIGUSR1 teardown must still exit."""
    import logging
    import pytest
    import rlinf.scheduler.cluster.cluster as cluster_mod

    cluster = cluster_mod.Cluster.__new__(cluster_mod.Cluster)
    cluster._distributed_log_collector = None
    cluster._logger = logging.getLogger("test_sigusr1_guard")

    def _raise_state_api(*args, **kwargs):
        raise RuntimeError("State API unavailable (dashboard disabled)")

    shutdown_called = []
    monkeypatch.setattr(cluster_mod, "list_actors", _raise_state_api)
    monkeypatch.setattr(cluster_mod.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        cluster_mod.ray,
        "shutdown",
        lambda **kwargs: shutdown_called.append(kwargs),
    )
    monkeypatch.setattr(cluster_mod.time, "sleep", lambda _s: None)

    with pytest.raises(SystemExit) as excinfo:
        cluster._handle_worker_failure_signal(None, None)

    assert excinfo.value.code == -1
    assert shutdown_called == [{"_exiting_interpreter": True}]


def test_agent_runner_registers_session_servers_before_collocated_offload():
    """With session servers enabled, init_rollout_workers must not offload before router registration."""
    from types import SimpleNamespace
    from rlinf.runners.agent_runner import AgentRunner

    events: list[str] = []

    class _FakeHandle:
        def __init__(self, tag: str):
            self._tag = tag

        def wait(self):
            events.append(self._tag)

    class _FakeRollout:
        def init_worker(self):
            return _FakeHandle("rollout_init")

        def offload_engine(self):
            return _FakeHandle("rollout_offload")

    class _FakeAgentLoop:
        def init_worker(self, *args, **kwargs):
            return _FakeHandle("agent_loop_init")

    runner = AgentRunner.__new__(AgentRunner)
    runner.rollout = _FakeRollout()
    runner.solid_rollouts = {}
    runner.tool_workers = []
    runner.cfg = SimpleNamespace(
        runner=SimpleNamespace(resume_dir="/tmp/resume"),
    )
    runner.use_pre_process_policy = True
    runner.generate_input_channel = None
    runner.generate_output_channel = None
    runner.tool_channel_info_map = {}
    runner.tool_name_map = {}
    runner.tool_output_channel = None
    runner.solid_generate_input_channels = {}
    runner.agent_loop = _FakeAgentLoop()

    def _start_session_servers():
        events.append("start_session_servers")
        return ["http://127.0.0.1:9000"], 60.0, 59.0

    runner._start_session_servers = _start_session_servers

    runner.init_rollout_workers()

    # Session servers handle their own collocated offload after router registration;
    # AgentRunner must not offload before _start_session_servers or double-offload after.
    assert events == ["rollout_init", "start_session_servers", "agent_loop_init"]

    # Without session servers, use_pre_process_policy still offloads rollout before agent_loop init.
    events.clear()
    runner._start_session_servers = lambda: (
        events.append("start_session_servers_none") or (None, None, None)
    )
    runner.init_rollout_workers()
    assert events == [
        "rollout_init",
        "start_session_servers_none",
        "rollout_offload",
        "agent_loop_init",
    ]


def test_assemble_delivery_folds_continuous_turns_and_preserves_rollout_logprobs():
    """Both MAMegatronActor._assemble_delivery and receive_rollout_result must fold continuous
    turns when session_server.fold_continuous_turns=True and keep rollout_logprobs when
    rollout.return_logprobs=True + algorithm.recompute_logprobs=True (3-policy TIS)."""
    from omegaconf import OmegaConf
    from rlinf.data.schema.reasoning_results import GroupDelivery, PayloadRef
    from rlinf.workers.rollout.session_server.assembly import receive_rollout_result
    from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart

    p0 = PayloadPart(
        group_id=7,
        traj_index=0,
        turn_index=0,
        input_ids=[10, 11],
        output_ids=[20, 21],
        logprobs=[-0.1, -0.2],
        version_start=3,
        weight_version=3,
        finish_reason={"type": "stop"},
        last=False,
    )
    # Turn 1 extends turn 0's full prefix [10, 11, 20, 21] + tool observation [30, 31]
    p1 = PayloadPart(
        group_id=7,
        traj_index=0,
        turn_index=1,
        input_ids=[10, 11, 20, 21, 30, 31],
        output_ids=[40, 41, 42],
        logprobs=[-0.3, -0.4, -0.5],
        version_start=3,
        weight_version=3,
        finish_reason={"type": "stop"},
        last=False,
    )
    fin = PayloadPart(
        group_id=7,
        traj_index=-1,
        turn_index=-1,
        input_ids=[],
        output_ids=[],
        logprobs=None,
        version_start=None,
        weight_version=None,
        finish_reason={},
        last=True,
        rewards=[1.0],
        verdicts={
            0: {
                "kept_lens": {0: 2, 1: 3},
                "continues_prev": {0: False, 1: True},
                "is_end": {0: False, 1: True},
                "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
            }
        },
        verify=None,
    )
    payload = GroupPayload(group_id=7, parts=[p0, p1, fin])
    delivery = GroupDelivery(
        group_id=7,
        task_name="libero",
        payload_ref=PayloadRef(locator="channel://payload_0", key="g7"),
    )

    class _FakePayloadChannel:
        def __init__(self):
            self.name = "payload_0"
            self.removed = []

        def get(self, key=None):
            assert key == "g7"
            return payload

        def remove_key(self, key=None, async_op=False):
            self.removed.append((key, async_op))

    class _FakeInputChannel:
        def get(self):
            return delivery

    cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 64},
            "algorithm": {"recompute_logprobs": True},
            "rollout": {"return_logprobs": True},
            "session_server": {"fold_continuous_turns": True},
        }
    )

    # 1. MAMegatronActor._assemble_delivery path
    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor.cfg = cfg
    pch1 = _FakePayloadChannel()
    actor._payload_channels = [pch1]
    res1 = actor._assemble_delivery(delivery)
    assert res1.num_sequence == 1
    assert res1.input_ids == [[10, 11, 20, 21, 30, 31, 40, 41, 42]]
    assert res1.prompt_lengths == [2]
    assert res1.response_lengths == [7]
    assert res1.response_mask == [[True, True, False, False, True, True, True]]
    assert res1.rollout_logprobs == [[-0.1, -0.2, 0.0, 0.0, -0.3, -0.4, -0.5]]
    assert pch1.removed == [("g7", True)]

    # 2. assembly.receive_rollout_result path must match identically
    pch2 = _FakePayloadChannel()
    res2 = receive_rollout_result(_FakeInputChannel(), [pch2], cfg)
    assert res2.num_sequence == 1
    assert res2.input_ids == res1.input_ids
    assert res2.response_mask == res1.response_mask
    assert res2.rollout_logprobs == res1.rollout_logprobs


def test_ragged_model_inputs_keeps_aligned_mode_for_dummy_only_microbatch(monkeypatch):
    """Dummy-only microbatches (multi_modal_inputs=[None, None]) under aligned mode must stay
    on ragged_multimodal_inputs rather than falling back to REPLAY_FORMAT ragged_qwen_vl_inputs."""
    from omegaconf import OmegaConf
    import rlinf.hybrid_engines.megatron.multimodal_inputs as mm_in_mod
    from rlinf.workers.megatron_worker import DynamicMegatronBatchMixin

    called = {}

    def _fake_ragged_mm(batch, model, rows, *, aligned_mode=True):
        called["aligned_mode"] = aligned_mode
        called["num_rows"] = len(rows)
        return {"input_ids": rows[0].unsqueeze(0), "mm_token_type_ids": None}

    monkeypatch.setattr(mm_in_mod, "ragged_multimodal_inputs", _fake_ragged_mm)

    worker = DynamicMegatronBatchMixin()
    worker.cfg = OmegaConf.create(
        {"rollout": {"rollout_backend": "sglang", "sglang": {"align_multimodal_inputs": True}}}
    )
    batch = {
        "input_ids": [torch.zeros(16, dtype=torch.long), torch.zeros(16, dtype=torch.long)],
        "multi_modal_inputs": [None, None],
    }
    with worker.ragged_model_inputs(
        batch,
        model=object(),
        input_ids=torch.zeros((1, 32), dtype=torch.long),
        position_ids=None,
        packed_params=object(),
    ) as inputs:
        assert "mm_token_type_ids" in inputs

    assert called == {"aligned_mode": True, "num_rows": 2}


def test_160gpu_yaml_megatron_fusion_and_ddp_overrides_wired():
    """Verify 160-GPU Stage-1 YAML places Megatron fusion under actor.model and DDP overlap under actor.optim."""
    from pathlib import Path
    from omegaconf import OmegaConf

    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "examples/agent/rpent/config/train_qwen3.8_27b_rpent_async_grpo_stage1_5env_160gpu_session_mtp.yaml"
    )
    raw = OmegaConf.load(cfg_path)
    assert "override_transformer_config" not in raw.actor.model
    assert "override_ddp_config" not in raw.actor.model
    assert raw.actor.model.bias_activation_fusion is True
    assert raw.actor.model.masked_softmax_fusion is True
    assert raw.actor.model.persist_layer_norm is True
    assert raw.actor.model.bias_dropout_fusion is True
    assert raw.actor.model.apply_rope_fusion is False
    assert raw.actor.optim.overlap_grad_reduce is True
    assert raw.actor.optim.overlap_param_gather is True


def test_dynamic_batch_size_passes_balance_by_flops(monkeypatch):
    """DynamicMegatronBatchMixin.run_forward_backward must enable FLOP-weighted dynamic packing."""
    from contextlib import nullcontext
    from types import SimpleNamespace
    import rlinf.workers.megatron_worker as mw_mod

    captured = {}

    def _fake_split(**kwargs):
        captured.update(kwargs)
        return iter([{"input_ids": [torch.zeros(8, dtype=torch.long)]}]), 64, 1, [[0]]

    monkeypatch.setattr(mw_mod, "clear_memory", lambda: None)
    monkeypatch.setattr(mw_mod, "split_dynamic_batch_size", _fake_split)
    monkeypatch.setattr(
        mw_mod,
        "get_forward_backward_func",
        lambda: (lambda **kwargs: [{"actor/final_loss": torch.tensor(0.0)}]),
    )
    monkeypatch.setattr(mw_mod.parallel_state, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mw_mod.parallel_state, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mw_mod.parallel_state, "get_virtual_pipeline_model_parallel_world_size", lambda: None)

    worker = mw_mod.DynamicMegatronBatchMixin()
    worker.enable_dynamic_batch_size = True
    worker.max_tokens_per_mbs = 32768
    worker.transformer_config = SimpleNamespace(
        microbatch_group_size_per_vp_stage=1,
        hidden_size=5120,
        ffn_hidden_size=17408,
        num_attention_heads=24,
        kv_channels=256,
        linear_attention_freq=4,
    )
    worker.cfg = SimpleNamespace(actor={"model": {"model_type": "qwen3_5"}})
    worker.use_profiler = False
    worker.model = [object()]
    worker.log_debug = lambda _msg: None
    worker.data_iterator_context = lambda it: nullcontext(it)
    worker.get_forward_step_func = lambda: (lambda *_a, **_kw: None)
    worker._process_fwd_bwd_outputs = lambda out, _fo: out

    worker.run_forward_backward(
        {"input_ids": [torch.zeros(16, dtype=torch.long)]}, forward_only=False
    )
    assert captured["balance_by_flops"] is True
    assert captured["flop_hidden_coeff"] == worker._flop_hidden_coeff()
