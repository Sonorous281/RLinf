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

"""Spec v2.0 Phase 4 & Phase 5 comprehensive RLinf unit tests."""

from __future__ import annotations

import asyncio
import csv
import importlib.util
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker
from rlinf.agents.rpent.history import fold_prefix_turn, merge_prefix_turns
from rlinf.agents.rpent.simulators import SIMULATOR_DEFAULTS, mixed_simulators
from rlinf.agents.tool_call.parsers import Qwen35ToolCallParser
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupMetadata,
    apply_group_invalid_tool_mask,
)
from rlinf.workers.agent.agent_loop import AgentLoopOutput
from rlinf.workers.rollout_buffer.difficulty_sampler import (
    DifficultySamplerConfig,
    HierarchicalDifficultySampler,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBuffer

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = str((_REPO_ROOT / "examples" / "agent" / "rpent" / "config").resolve())
_PREPARE_TASKS_PATH = _REPO_ROOT / "examples" / "agent" / "rpent" / "prepare_tasks.py"


def _load_prepare_tasks_mod():
    spec = importlib.util.spec_from_file_location("rpent_prepare_tasks_v2", _PREPARE_TASKS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_min_worker(
    *,
    env_name: str = "robolab",
    max_turns: int = 5,
    max_output_retries: int = 0,
    max_parallel_read_calls: int = 8,
    merge_turns: bool = False,
) -> RPentAgentLoopWorker:
    cfg = OmegaConf.create(
        {
            "runner": {"synchronous": False, "async_mode": True, "seq_length": 4096},
            "algorithm": {"group_size": 4, "sampling_params": {"max_new_tokens": 128}},
            "data": {"rollout_batch_size": 1, "sampling_batch_size": 1},
            "agentloop": {
                "max_turns": max_turns,
                "max_output_retries": max_output_retries,
                "merge_prefix_turns": merge_turns,
                "process_reward_envs": ["robolab"],
                "process_reward_cap": 0.5,
                "truncation_penalty": -0.1,
                "protocol_penalty": -0.1,
                "interrupt_turn_on_timeout": False,
            },
            "tools": {
                "rpent": {
                    "max_parallel_read_calls": max_parallel_read_calls,
                    "tool_timeout_s": 5.0,
                    "open_timeout_s": 5.0,
                    "queue_timeout_s": 5.0,
                }
            },
            "env": {
                "rpent": {
                    env_name: {
                        "endpoint": f"http://{env_name}.invalid:28568",
                        "train_data_paths": f"/tmp/{env_name}.jsonl",
                    }
                }
            },
        }
    )
    worker = object.__new__(RPentAgentLoopWorker)
    worker.cfg = cfg
    worker._simulators = mixed_simulators(cfg)
    worker._episode_sem = None
    worker._compaction = None
    worker._thinking_enabled = True
    worker._latest_rollout_version = 0
    worker._interrupt_turn_on_timeout = False
    worker._max_output_retries = max_output_retries
    worker._protocol_penalty = -0.1
    worker._truncation_penalty = -0.1
    worker._max_parallel_read_calls = max_parallel_read_calls
    worker._process_reward_envs = frozenset({"robolab"})
    worker._process_reward_cap = 0.5
    worker._episode_timeout_s_per_env = {}
    worker._tool_timeout_s_per_env = {}
    worker._max_turns_per_env = {"robouniverse": 50}
    worker.toolcall_parser = Qwen35ToolCallParser()
    worker.tokenizer = SimpleNamespace(decode=lambda ids, **_kw: ids, eos_token="")
    worker.agentic_tokenizer = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 0)
    )
    worker.log_warning = lambda _: None
    return worker


# ---------------------------------------------------------------------------
# [P1-2+] Fine-grained empty-tool classification & RL zero-retry -0.1 penalty
# ---------------------------------------------------------------------------


def test_malformed_xml_and_missing_think_classified_as_tool_syntax_malformed() -> None:
    from robots.rl.protocol.validation import classify_empty_tool_calls

    worker = _make_min_worker()
    cases = [
        ("<think>plan</think><tool_call><function=view_env>", "unclosed_tool_call"),
        (
            "<think>plan</think><tool_call><function=view_env></function></tool_call>"
            "<tool_call><function=view_env>",
            "unclosed_tool_call",
        ),
        (
            "<think>plan</think><tool_call><function=view_env>"
            "<parameter=camera>wrist</parameter><parameter=camera>wrist</parameter>"
            "</function></tool_call>",
            "duplicate_parameter",
        ),
        (
            "<think>never closed thought<tool_call><function=view_env></function></tool_call>",
            "missing_think_end",
        ),
    ]
    for raw_text, expected_diag in cases:
        content, calls, message, parse_diag = asyncio.run(
            worker._parse_response_with_diag(raw_text, tools=None, turn_idx=0)
        )
        # Missing </think> MUST block any embedded <tool_call> from executing!
        if expected_diag == "missing_think_end":
            assert calls == []
            assert parse_diag == "missing_think_end"
        err_kind, subtype, _ = classify_empty_tool_calls(
            raw_text,
            thinking_enabled=True,
            parse_diag=parse_diag,
        )
        assert err_kind == "tool_syntax_malformed"
        assert subtype == expected_diag


def test_plain_text_reply_classified_as_plain_text_early_exit() -> None:
    from robots.rl.protocol.validation import classify_empty_tool_calls

    worker = _make_min_worker()
    raw_text = "<think>Looks done to me.</think>I have completed placing the block."
    _, calls, _, parse_diag = asyncio.run(
        worker._parse_response_with_diag(raw_text, tools=None, turn_idx=0)
    )
    assert calls == []
    err_kind, subtype, _ = classify_empty_tool_calls(
        raw_text,
        thinking_enabled=True,
        parse_diag=parse_diag,
    )
    assert err_kind == "plain_text_early_exit"
    assert subtype == "plain_text_early_exit"


@pytest.mark.parametrize("env_name", ["robolab", "robopaint"])
def test_rl_zero_retry_terminates_immediately_zeros_progress_and_assigns_minus_0_1(
    env_name: str,
) -> None:
    worker = _make_min_worker(env_name=env_name, max_turns=6, max_output_retries=0)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_actions",
                "parameters": {
                    "type": "object",
                    "properties": {"step": {"type": "number"}},
                    "required": ["step"],
                    "additionalProperties": False,
                },
            },
        }
    ]

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sessions/open":
            return httpx.Response(
                200,
                json={
                    "session_id": "s0",
                    "environment": env_name,
                    "system_prompt": "SYS",
                    "user_message": "GO",
                    "initial_observation": '{"step": 0}',
                    "tools": tools,
                    "done": False,
                    "success": False,
                },
            )
        if request.url.path.endswith("/execute"):
            return httpx.Response(
                200,
                json={
                    "text": '{"ok": true}',
                    "done": False,
                    "success": False,
                    "progress_score": 0.5,
                },
            )
        return httpx.Response(200, json={"closed": True})

    async def fake_sample_turn(*, turn_idx: int, **_):
        if turn_idx == 0:
            t = AgentLoopOutput(
                prompt_ids=[1, 2],
                response_ids=[10, 11],
                response_mask=[1, 1],
                response_text="<think>act</think>",
                extra_fields={"turn_id": 0, "generate_calls": 1},
            )
            c = [{"id": "c0", "name": "execute_actions", "arguments": {"step": 1.0}}]
            return t, c, {"content": "", "tool_calls": c}, "stop", 0
        # Turn 1: plain text early exit (0 tool calls)
        t = AgentLoopOutput(
            prompt_ids=[1, 2, 10, 11, 99],
            response_ids=[20, 21, 22],
            response_mask=[1, 1, 1],
            response_text="<think>done</think>All finished!",
            extra_fields={"turn_id": 1, "generate_calls": 1},
        )
        return t, [], {"content": "All finished!"}, "stop", 0

    worker._sample_turn = fake_sample_turn

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            return await worker.run_one_query(
                [1, 2], [json.dumps({"environment": env_name, "task_name": "T", "seed": 0})]
            )

    out = asyncio.run(_run())
    assert out.extra_fields["turns"] == 2
    assert out.extra_fields["termination_reason"] == "plain_text_early_exit"
    assert out.extra_fields["progress_score"] == 0.0
    assert out.extra_fields["task_reward"] == 0.0
    assert out.extra_fields["reward"] == pytest.approx(-0.1)
    assert out.single_turn_outputs[1].extra_fields["invalid_tool_call"] is True
    assert out.single_turn_outputs[1].extra_fields["invalid_response_mask"] == [1, 1, 1]


def test_episode_cumulative_retry_limit_never_resets_after_valid_turn() -> None:
    from robots.rl.protocol.conversation import EpisodeConversation

    tools = [
        {
            "type": "function",
            "function": {
                "name": "view_env",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }
    ]
    conv = EpisodeConversation(
        environment="robolab",
        system_prompt="SYS",
        user_message="GO",
        initial_observation_text="{}",
        initial_images=(),
        tools=tools,
        max_output_retries=1,
    )
    # Turn 1: invalid -> uses retry 1/1 (should_retry=True)
    _, _, _, retry1 = conv.validate_or_retry_batch([{"id": "1", "name": "bad_tool", "arguments": {}}])
    assert retry1 is True and conv.output_retries == 1

    # Turn 2: valid call + append_tool_result -> MUST NOT reset output_retries!
    err, _, parsed, _ = conv.validate_or_retry_batch([{"id": "2", "name": "view_env", "arguments": {}}])
    assert err is None and parsed == [{}]
    conv.append_assistant(
        content="",
        tool_calls=[
            {"id": "2", "type": "function", "function": {"name": "view_env", "arguments": "{}"}}
        ],
    )
    conv.append_tool_result(tool_name="view_env", tool_call_id="2", text='{"step": 0}', images=())
    assert conv.output_retries == 1

    # Turn 3: invalid again -> output_retries == 2 > 1 -> should_retry is False!
    _, _, _, retry3 = conv.record_protocol_error_or_retry("plain_text_early_exit", "no tool")
    assert retry3 is False and conv.output_retries == 2


# ---------------------------------------------------------------------------
# [Feat-1] Multi-tool /execute_batch in RLinf AgentLoop & History Prefix
# ---------------------------------------------------------------------------


def test_multi_tool_turn_preserves_append_only_history_prefix_and_safe_cutoff() -> None:
    worker = _make_min_worker(env_name="robolab", max_turns=2, max_parallel_read_calls=8, merge_turns=True)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "segment",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "camera": {"type": "string", "enum": ["overview", "wrist"]},
                    },
                    "required": ["prompt"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "back_project",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mask_id": {"type": "string"},
                        "camera": {"type": ["string", "null"], "enum": ["overview", "wrist", None]},
                        "step": {"type": ["integer", "null"]},
                    },
                    "required": ["mask_id"],
                    "additionalProperties": False,
                },
            },
        },
    ]
    hit_paths: list[str] = []

    def transport(request: httpx.Request) -> httpx.Response:
        hit_paths.append(request.url.path)
        if request.url.path == "/sessions/open":
            return httpx.Response(
                200,
                json={
                    "session_id": "s-batch",
                    "environment": "robolab",
                    "system_prompt": "SYS",
                    "user_message": "GO",
                    "initial_observation": json.dumps(
                        {"step": 0, "images": [{"camera": "overview"}, {"camera": "wrist"}]}
                    ),
                    "image_cameras": ["overview", "wrist"],
                    "tools": tools,
                    "done": False,
                    "success": False,
                },
            )
        if request.url.path.endswith("/execute_batch"):
            body = json.loads(request.content)
            assert len(body["calls"]) == 2
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "text": json.dumps(
                                {"mask_id": "m_0_overview_1", "step": 0, "camera": "overview"}
                            ),
                            "done": False,
                            "success": False,
                        },
                        {
                            "text": json.dumps(
                                {"mask_id": "m_0_wrist_2", "step": 0, "camera": "wrist"}
                            ),
                            "done": False,
                            "success": False,
                        },
                    ]
                },
            )
        if request.url.path.endswith("/execute"):
            return httpx.Response(
                200,
                json={
                    "text": json.dumps({"xyz_cm": [42.0, 0.0, 5.0]}),
                    "done": True,
                    "success": True,
                    "truncated": False,
                },
            )
        return httpx.Response(200, json={"closed": True})

    async def fake_sample_turn(*, turn_idx: int, **_):
        if turn_idx == 0:
            calls = [
                {"id": "c0", "name": "segment", "arguments": {"prompt": "mug", "camera": "overview"}},
                {"id": "c1", "name": "segment", "arguments": {"prompt": "mug", "camera": "wrist"}},
            ]
            t = AgentLoopOutput(
                prompt_ids=[1, 2],
                response_ids=[10, 11, 12],
                response_mask=[1, 1, 1],
                extra_fields={"turn_id": 0, "chain_id": 0, "generate_calls": 1},
            )
            return t, calls, {"content": "", "tool_calls": calls}, "stop", 0
        # Turn 1: back_project using m_0_overview_1 committed from Turn 0's batch!
        calls = [
            {
                "id": "c2",
                "name": "back_project",
                "arguments": {"mask_id": "m_0_overview_1", "camera": "overview", "step": 0},
            }
        ]
        t = AgentLoopOutput(
            prompt_ids=[1, 2, 10, 11, 12, 90, 91],  # 2-token multi-tool response gap!
            response_ids=[20, 21],
            response_mask=[1, 1],
            extra_fields={"turn_id": 1, "chain_id": 0, "generate_calls": 1},
        )
        return t, calls, {"content": "", "tool_calls": calls}, "stop", 0

    worker._sample_turn = fake_sample_turn

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            return await worker.run_one_query(
                [1, 2], [json.dumps({"environment": "robolab", "task_name": "Mug", "seed": 0})]
            )

    out = asyncio.run(_run())
    assert "/sessions/s-batch/execute_batch" in hit_paths
    assert out.extra_fields["success"] is True
    assert out.extra_fields["parallel_read_turns"] == 1
    assert out.extra_fields["parallel_read_calls_total"] == 2
    assert len(out.single_turn_outputs) == 1
    assert out.single_turn_outputs[0].response_mask == [1, 1, 1, 0, 0, 1, 1]


# ---------------------------------------------------------------------------
# [P1-1, P1-4, P2-2, P2-3] RolloutBuffer, Invalid Mask Cohesion, History Fold
# ---------------------------------------------------------------------------


def test_reject_equal_reward_drops_all_zero_task_reward_group_with_truncation_or_protocol_penalties() -> None:
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

    cfg = OmegaConf.create(
        {
            "data": {"rollout_batch_size": 1, "shuffle": False, "seed": 42, "num_workers": 0},
            "algorithm": {
                "group_size": 4,
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {"reject_equal_reward": True},
                },
            },
            "rollout_buffer": {
                "max_inflight_groups": 4,
                "max_buffered_groups": 8,
            },
        }
    )
    buf = RolloutBuffer(cfg, [{"prompt": "p", "answer": "{}"}])
    gid1, _ = buf.issue_group(0, "default")
    gid2, _ = buf.issue_group(0, "default")

    meta_all_fail = GroupMetadata(
        group_id=gid1,
        rewards=[0.0, 0.0, -0.1, -0.1],
        earliest_version=0,
        completion_version=0,
        num_gen_tokens=4,
        num_generate_calls=4,
        task_rewards=[0.0, 0.0, 0.0, 0.0],
    )
    meta_genuine_signal = GroupMetadata(
        group_id=gid2,
        rewards=[0.25, 0.0, -0.1, 0.0],
        earliest_version=0,
        completion_version=0,
        num_gen_tokens=4,
        num_generate_calls=4,
        task_rewards=[0.25, 0.0, 0.0, 0.0],
    )

    items = [meta_all_fail, meta_genuine_signal]

    class StopAfterTwo(Exception):
        pass

    class FakeAgentOutChannel:
        def get(self, async_op: bool = True):
            async def _wait():
                if not items:
                    raise StopAfterTwo
                return items.pop(0)

            return SimpleNamespace(async_wait=_wait)

    worker = object.__new__(RolloutBufferWorker)
    worker.buffer = buf
    worker.reject_equal_reward = True
    worker.max_dropped_groups_per_step = 10
    worker.max_actor_accept_staleness = None
    worker._payload_channels = []

    with pytest.raises(StopAfterTwo):
        asyncio.run(worker._run_receive(FakeAgentOutChannel(), SimpleNamespace()))

    assert buf._step_dropped_by_reason.get("equal_reward") == 1
    assert gid1 not in buf._task("default")["buffer"]
    assert gid2 in buf._task("default")["buffer"]


def test_from_trajectory_group_applies_invalid_tool_mask_cohesively_and_idempotently() -> None:
    r_pos = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        group_id=10,
        idx_to_traj=[0],
        input_ids=[[1, 2, 10, 11, 99, 20, 21]],
        prompt_lengths=[2],
        response_lengths=[5],
        response_mask=[[1, 1, 0, 1, 1]],
        is_end=[True],
        rewards=[1.0],
        extra_fields_turn={
            "invalid_tool_call": [True],
            "invalid_response_mask": [[0, 0, 0, 1, 1]],
            "only_on_t0": [123],
            "shared_turn_key": [7],
        },
        extra_fields_traj={
            "reward": [1.0],
            "shared_traj_key": ["a"],
            "only_traj0": ["x"],
        },
    )
    r_neg = DynamicRolloutResult(
        num_sequence=1,
        group_size=1,
        group_id=11,
        idx_to_traj=[0],
        input_ids=[[1, 2, 30, 31]],
        prompt_lengths=[2],
        response_lengths=[2],
        response_mask=[[1, 1]],
        is_end=[True],
        rewards=[-0.1],
        extra_fields_turn={
            "invalid_tool_call": [True],
            "invalid_response_mask": [[1, 1]],
            "shared_turn_key": [8],
        },
        extra_fields_traj={
            "reward": [-0.1],
            "shared_traj_key": ["b"],
        },
    )

    res = DynamicRolloutResult.from_trajectory_group([r_pos, r_neg], group_id=99)
    # Positive trajectory's invalid tokens [20, 21] masked to 0; negative trajectory's kept as 1!
    assert res.response_mask[0] == [1, 1, 0, 0, 0]
    assert res.response_mask[1] == [1, 1]
    assert res.extra_fields_group["sampling_group"][0]["candidate_ids"] == [10, 11]
    # Intersection of heterogeneous extra_fields keys never crashes!
    assert "shared_traj_key" in res.extra_fields_traj
    assert "only_traj0" not in res.extra_fields_traj

    # Idempotence: calling apply_group_invalid_tool_mask again is a strict no-op
    mask_before = [list(m) for m in res.response_mask]
    apply_group_invalid_tool_mask(res)
    assert res.response_mask == mask_before


def test_difficulty_sampler_binarizes_robopaint_at_0_5_and_adapts_robouniverse_skill_buckets() -> None:
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import (
        _sampler_outcome_rewards,
    )

    assert _sampler_outcome_rewards("robopaint", [0.12, 0.49, 0.50, 0.83]) == [
        0.0,
        0.0,
        1.0,
        1.0,
    ]
    assert _sampler_outcome_rewards("robolab", [0.12, 0.50]) == [0.12, 0.50]

    # HierarchicalDifficultySampler parses RoboUniverse `<robot>:<skill_family>` buckets cleanly
    ru_dataset = [
        {
            "prompt": "Pick block",
            "answer": json.dumps(
                {
                    "environment": "robouniverse",
                    "case": f"000{i}_pick_place",
                    "robot": "franka" if i < 4 else "agilex",
                    "task_name": ("franka:pick_place" if i < 4 else "agilex:bimanual_handover"),
                }
            ),
            "query_id": f"ru-{i}",
        }
        for i in range(8)
    ]
    sampler = HierarchicalDifficultySampler(
        ru_dataset, DifficultySamplerConfig(enabled=True)
    )
    assert set(sampler._subtask_to_indices.keys()) == {
        "franka:pick_place",
        "agilex:bimanual_handover",
    }


def test_fold_prefix_turn_and_merge_prefix_turns_handle_all_mixed_none_combinations() -> None:
    def _turn(p, r, lp, wv):
        ef = {"turn_id": 0, "chain_id": 0, "generate_calls": 1}
        if wv is not None:
            ef["rollout_weight_versions"] = list(wv)
        return AgentLoopOutput(
            prompt_ids=list(p),
            response_ids=list(r),
            response_mask=[1] * len(r),
            response_logprobs=None if lp is None else list(lp),
            response_weight_versions=None if wv is None else list(wv),
            version_start=5,
            version_end=5,
            extra_fields=ef,
        )

    combos = [
        ([-0.1, -0.2], None, [5, 5], None),
        (None, [-0.3, -0.4], None, [6, 6]),
        ([], [-0.3, -0.4], [], [6, 6]),
    ]
    for lp0, lp1, wv0, wv1 in combos:
        t0_a = _turn([1, 2], [10, 11] if lp0 is not None and len(lp0) > 0 else ([10, 11] if lp0 is None else []), lp0, wv0)
        p1 = list(t0_a.prompt_ids) + list(t0_a.response_ids) + [99]
        t1_a = _turn(p1, [20, 21], lp1, wv1)

        t0_b = _turn(t0_a.prompt_ids, t0_a.response_ids, lp0, wv0)
        t1_b = _turn(t1_a.prompt_ids, t1_a.response_ids, lp1, wv1)

        acc: list[AgentLoopOutput] = []
        fold_prefix_turn(acc, t0_a, max_scored_tokens=128)
        fold_prefix_turn(acc, t1_a, max_scored_tokens=128)
        batch_merged = merge_prefix_turns([t0_b, t1_b], max_scored_tokens=128)

        assert len(acc) == len(batch_merged) == 1
        row = acc[0]
        if lp0 is None or lp1 is None:
            assert row.response_logprobs is None
            assert batch_merged[0].response_logprobs is None
        if wv0 is None or wv1 is None:
            assert row.response_weight_versions is None
            assert "rollout_weight_versions" not in row.extra_fields
            assert "rollout_weight_versions" not in batch_merged[0].extra_fields
        else:
            assert len(row.response_weight_versions) == len(row.response_ids)


# ---------------------------------------------------------------------------
# [RU-P1-2, RU-P1-5, RU-RL-Opt-1] RoboUniverse RL Strict Depth Gate & Finalize
# ---------------------------------------------------------------------------


def test_robouniverse_rl_strict_depth_gate_and_agentloop_finalize_and_simulator_port() -> None:
    assert "robouniverse" in SIMULATOR_DEFAULTS
    assert SIMULATOR_DEFAULTS["robouniverse"].port == 28568

    # 1. Request-limit normal exit calls execute("finish", finalize=True):
    #    verdict="inconclusive" -> 0.0; verdict="success" -> 1.0; protocol failure -> NEVER calls finalize!
    for verdict, protocol_fail, expected_reward, expect_finalize in [
        ("success", False, 1.0, True),
        ("inconclusive", False, 0.0, True),
        ("success", True, -0.1, False),
    ]:
        worker = _make_min_worker(env_name="robouniverse", max_turns=1, max_output_retries=0)
        worker._max_turns_per_env = {"robouniverse": 1}
        finalize_called = False
        open_payloads: list[dict] = []

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "view_env",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
                },
            }
        ]

        def transport(request: httpx.Request) -> httpx.Response:
            nonlocal finalize_called
            if request.url.path == "/sessions/open":
                open_payloads.append(json.loads(request.content))
                return httpx.Response(
                    200,
                    json={
                        "session_id": "ru-1",
                        "environment": "robouniverse",
                        "system_prompt": "SYS",
                        "user_message": "GO",
                        "initial_observation": '{"step": 0}',
                        "tools": tools,
                        "done": False,
                        "success": False,
                    },
                )
            if request.url.path.endswith("/execute"):
                body = json.loads(request.content)
                if body.get("finalize") is True:
                    finalize_called = True
                    return httpx.Response(
                        200,
                        json={
                            "text": json.dumps({"verdict": verdict, "env_steps": 50}),
                            "done": True,
                            "success": verdict == "success",
                            "truncated": False,
                        },
                    )
                return httpx.Response(200, json={"text": '{"step": 0}', "done": False, "success": False})
            return httpx.Response(200, json={"closed": True})

        async def fake_sample_turn(**_):
            if protocol_fail:
                t = AgentLoopOutput(
                    prompt_ids=[1],
                    response_ids=[2],
                    response_mask=[1],
                    response_text="<think>quit</think>done",
                    extra_fields={"turn_id": 0, "generate_calls": 1},
                )
                return t, [], {"content": "done"}, "stop", 0
            c = [{"id": "c0", "name": "view_env", "arguments": {}}]
            t = AgentLoopOutput(
                prompt_ids=[1],
                response_ids=[2],
                response_mask=[1],
                extra_fields={"turn_id": 0, "generate_calls": 1},
            )
            return t, c, {"content": "", "tool_calls": c}, "stop", 0

        worker._sample_turn = fake_sample_turn

        async def _run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
                worker._http = http
                return await worker.run_one_query(
                    [1],
                    [json.dumps({"environment": "robouniverse", "case": "000001_pick", "seed": 0})],
                )

        out = asyncio.run(_run())
        assert open_payloads[0]["task"]["require_rgbd_cartesian"] is True
        assert finalize_called is expect_finalize
        assert out.extra_fields["reward"] == pytest.approx(expected_reward)


# ---------------------------------------------------------------------------
# [Stage123 & Splits] All Stage 1/2/3 YAMLs + prepare_tasks.py Zero-Overlap Splits
# ---------------------------------------------------------------------------


def test_all_80_72_88_168gpu_stage123_configs_satisfy_pear_quotas_and_robouniverse_replacement() -> None:
    stage1_cfgs = [
        "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_64gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_72gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_88gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage1_4env_88gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage1_4env_168gpu",
    ]
    stage23_cfgs = [
        ("train_qwen3.8_27b_rpent_async_grpo_stage2_7env_72gpu", 180),
        ("train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu", 180),
        ("train_qwen3.8_27b_rpent_async_grpo_stage2_7env_88gpu", 180),
        ("train_qwen3.8_27b_rpent_async_grpo_stage2_6env_88gpu", 180),
        ("train_qwen3.8_27b_rpent_async_grpo_stage2_6env_168gpu", 180),
        ("train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_72gpu", 260),
        ("train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_80gpu", 260),
        ("train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_88gpu", 260),
        ("train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_88gpu", 260),
        ("train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_168gpu", 260),
    ]

    with initialize_config_dir(config_dir=_CONFIG_DIR, version_base="1.1"):
        for name in stage1_cfgs:
            cfg = compose(config_name=name)
            sims = mixed_simulators(cfg)
            assert int(cfg.runner.max_steps) == 80
            assert bool(cfg.rollout_buffer.difficulty_sampler.enabled) is False
            assert "robodojo" not in sims and "robouniverse" not in sims
            assert str(cfg.env.rpent.maniskill.train_data_paths).endswith(
                "maniskill/stage1_singlearm_train.jsonl"
            )
            assert str(cfg.env.rpent.libero.train_data_paths).endswith(
                "libero/stage1_train.jsonl"
            )
            assert int(cfg.agentloop.max_output_retries) == 0
            assert int(cfg.tools.rpent.max_parallel_read_calls) == 8
            assert list(cfg.agentloop.process_reward_envs) == ["robolab"]
            _assert_quota_invariants(cfg)

        for name, expected_steps in stage23_cfgs:
            cfg = compose(config_name=name)
            sims = mixed_simulators(cfg)
            assert int(cfg.runner.max_steps) == expected_steps
            assert bool(cfg.rollout_buffer.difficulty_sampler.enabled) is True
            assert "robouniverse" in sims and "robodojo" not in sims
            assert sims["robouniverse"].endpoint.endswith(":28568")
            assert str(cfg.env.rpent.libero.train_data_paths).endswith(
                "libero/stage23_train.jsonl"
            )
            assert int(cfg.agentloop.max_turns_per_env.robouniverse) == 50
            _assert_quota_invariants(cfg)

        # Spot-check exact 80-GPU Spec 5.2.1..5.2.3 table totals
        s1_80 = compose(config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu")
        assert sum(s1_80.rollout_buffer.min_groups_per_task.values()) == 96
        assert sum(s1_80.rollout_buffer.max_groups_per_task.values()) == 154
        assert int(s1_80.rollout_buffer.max_inflight_groups) == 98
        assert sum(s1_80.rollout_buffer.max_buffered_per_task.values()) == 220

        s2_80 = compose(config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu")
        assert sum(s2_80.rollout_buffer.min_groups_per_task.values()) == 90
        assert sum(s2_80.rollout_buffer.max_groups_per_task.values()) == 164
        assert int(s2_80.rollout_buffer.max_inflight_groups) == 86
        assert sum(s2_80.rollout_buffer.max_buffered_per_task.values()) == 246

        s3_80 = compose(config_name="train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_80gpu")
        assert sum(s3_80.rollout_buffer.min_groups_per_task.values()) == 90
        assert sum(s3_80.rollout_buffer.max_groups_per_task.values()) == 162
        assert int(s3_80.rollout_buffer.max_inflight_groups) == 84
        assert sum(s3_80.rollout_buffer.max_buffered_per_task.values()) == 244


def _assert_quota_invariants(cfg) -> None:
    rb = cfg.rollout_buffer
    assert int(cfg.data.sampling_batch_size) == int(rb.max_inflight_groups)
    assert sum(rb.max_inflight_per_task.values()) == int(rb.max_inflight_groups)
    assert sum(rb.max_buffered_per_task.values()) <= int(rb.max_buffered_groups)
    for t, min_g in rb.min_groups_per_task.items():
        assert rb.max_buffered_per_task[t] >= min_g, f"{t}: buf < min"
    non_isaac_max = sum(
        v for k, v in rb.max_groups_per_task.items() if k not in {"robolab", "robouniverse"}
    )
    isaac_min = sum(
        rb.min_groups_per_task.get(k, 0) for k in ("robolab", "robouniverse")
    )
    assert non_isaac_max + isaac_min >= int(cfg.data.rollout_batch_size)


def test_prepare_tasks_maniskill_splits_20_singlearm_and_22_full_tasks(tmp_path: Path) -> None:
    prep = _load_prepare_tasks_mod()
    tasks_map = {f"SingleArmTask{i}-v1": f"Task {i}" for i in range(20)}
    tasks_map["TwoRobotPickCube-v1"] = "Dual pick"
    tasks_map["TwoRobotStackCube-v1"] = "Dual stack"
    cat_path = tmp_path / "maniskill_catalog.json"
    cat_path.write_text(json.dumps({"tasks": tasks_map}))
    out_dir = tmp_path / "out_ms"

    args = SimpleNamespace(
        maniskill_catalog=cat_path,
        seeds="0-49",
        split="train",
        output_dir=out_dir,
    )
    prep.write_maniskill_tasks(args)

    s1_rows = [
        json.loads(line)
        for line in (out_dir / "stage1_singlearm_train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    full_rows = [
        json.loads(line)
        for line in (out_dir / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(s1_rows) == 1000
    assert len(full_rows) == 1100
    s1_envs = {json.loads(r["answer"])["task_name"] for r in s1_rows}
    assert "TwoRobotPickCube-v1" not in s1_envs
    assert "TwoRobotStackCube-v1" not in s1_envs


def test_liberopro_zero_torch_resolution_skips_4_empty_tasks_and_enforces_seed_0_39_vs_40_49_split(
    monkeypatch, tmp_path: Path
) -> None:
    prep = _load_prepare_tasks_mod()

    empty_pairs = {
        ("libero_spatial_task", 3),
        ("libero_spatial_task", 7),
        ("libero_10_task", 2),
        ("libero_10_object", 4),
    }

    class FakeBench:
        def __init__(self, suite_name: str) -> None:
            self._suite = suite_name
            self.n_tasks = 10

        def get_task(self, tid: int):
            return SimpleNamespace(language=f"{self._suite} task {tid}")

        def get_task_init_states(self, tid: int):
            if (self._suite, tid) in empty_pairs:
                return np.zeros((0, 8), dtype=np.float64)
            rng = np.random.default_rng(abs(hash((self._suite, tid))) % (2**31))
            return rng.normal(size=(50, 8))

    fake_bench_mod = SimpleNamespace(
        get_benchmark=lambda suite: (lambda: FakeBench(suite))
    )
    monkeypatch.setitem(sys.modules, "liberopro", SimpleNamespace(liberopro=SimpleNamespace(benchmark=fake_bench_mod)))
    monkeypatch.setitem(sys.modules, "liberopro.liberopro", SimpleNamespace(benchmark=fake_bench_mod))

    out_dir = tmp_path / "out_libero"
    # Stage 1: 15 suites -> 148 valid tasks x 40 seeds = 5,920 rows
    prep.write_libero_tasks(
        SimpleNamespace(
            libero_config_path=None,
            libero_type="pro",
            suites=list(prep.LIBERO_PRO_STAGE1_15_SUITES),
            seeds="0-39",
            output_dir=out_dir,
            split="stage1_train",
        )
    )
    # Stage 2/3: 20 suites -> 196 valid tasks x 40 seeds = 7,840 rows
    prep.write_libero_tasks(
        SimpleNamespace(
            libero_config_path=None,
            libero_type="pro",
            suites=list(prep.LIBERO_PRO_ALL_20_SUITES),
            seeds="0-39",
            output_dir=out_dir,
            split="stage23_train",
        )
    )
    # Held-out Eval: 20 suites -> 196 valid tasks x 10 seeds (40..49) = 1,960 rows
    prep.write_libero_tasks(
        SimpleNamespace(
            libero_config_path=None,
            libero_type="pro",
            suites=list(prep.LIBERO_PRO_ALL_20_SUITES),
            seeds="40-49",
            output_dir=out_dir,
            split="eval_heldout",
        )
    )

    s1_lines = (out_dir / "stage1_train.jsonl").read_text().splitlines()
    s23_lines = (out_dir / "stage23_train.jsonl").read_text().splitlines()
    eval_lines = (out_dir / "eval_heldout.jsonl").read_text().splitlines()
    assert len(s1_lines) == 5920
    assert len(s23_lines) == 7840
    assert len(eval_lines) == 1960

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert len(manifest["skipped_empty_tasks"]) == 4

    train_triples = {
        (a["suite"], a["task"], a["seed"])
        for a in (json.loads(json.loads(line)["answer"]) for line in s23_lines)
    }
    eval_triples = {
        (a["suite"], a["task"], a["seed"])
        for a in (json.loads(json.loads(line)["answer"]) for line in eval_lines)
    }
    assert train_triples.isdisjoint(eval_triples)

    # Also verify dynamic LIBERO_TYPE lookup in rlinf.envs.sim.libero.utils
    from rlinf.envs.sim.libero.utils import get_libero_type

    old_val = os.environ.get("LIBERO_TYPE")
    try:
        os.environ["LIBERO_TYPE"] = "standard"
        assert get_libero_type() == "standard"
        os.environ["LIBERO_TYPE"] = "pro"
        assert get_libero_type() == "pro"
    finally:
        if old_val is None:
            os.environ.pop("LIBERO_TYPE", None)
        else:
            os.environ["LIBERO_TYPE"] = old_val


def test_prepare_tasks_robolab_and_robouniverse_have_zero_eval_overlap(
    tmp_path: Path,
) -> None:
    prep = _load_prepare_tasks_mod()

    # 1. RoboLab train (0..19, 2400 rows) vs eval_heldout (1000..1009, 1200 rows)
    rl_cat = tmp_path / "robolab_catalog.json"
    rl_cat.write_text(
        json.dumps(
            {
                "task_count": 120,
                "source_revision": "rev1",
                "source_metadata_sha256": "0" * 64,
                "tasks": {
                    f"RLTask_{i}": {"instruction": f"Do {i}"} for i in range(120)
                },
            }
        )
    )
    rl_train_out = tmp_path / "rl_train"
    rl_eval_out = tmp_path / "rl_eval"
    prep.write_robolab_tasks(
        SimpleNamespace(robolab_catalog=rl_cat, seeds="0-19", split="train", output_dir=rl_train_out)
    )
    prep.write_robolab_tasks(
        SimpleNamespace(robolab_catalog=rl_cat, seeds="1000-1009", split="eval_heldout", output_dir=rl_eval_out)
    )
    rl_train_pairs = {
        (a["task_name"], a["seed"])
        for a in (
            json.loads(json.loads(line)["answer"])
            for line in (rl_train_out / "train.jsonl").read_text().splitlines()
        )
    }
    rl_eval_pairs = {
        (a["task_name"], a["seed"])
        for a in (
            json.loads(json.loads(line)["answer"])
            for line in (rl_eval_out / "eval_heldout.jsonl").read_text().splitlines()
        )
    }
    assert len(rl_train_pairs) == 2400
    assert len(rl_eval_pairs) == 1200
    assert rl_train_pairs.isdisjoint(rl_eval_pairs)

    # 2. RoboUniverse zero heldout500 overlap + RGB-D/Cartesian admission filter
    ru_root = tmp_path / "ru_data"
    (ru_root / "splits").mkdir(parents=True)
    (ru_root / "tasks").mkdir(parents=True)

    heldout_csv = ru_root / "splits" / "heldout500.csv"
    with heldout_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "robot"])
        w.writeheader()
        w.writerow({"case": "000999_heldout_eval", "robot": "franka"})

    # Direct overlap assertion helper MUST immediately raise AssertionError!
    with pytest.raises(AssertionError, match="000999_heldout_eval"):
        prep.validate_zero_heldout_overlap(
            {"000001_pick_place", "000999_heldout_eval"}, {"000999_heldout_eval"}
        )

    def _make_ru_zip(case_id: str, *, robot: str, valid_depth: bool, valid_kin: bool) -> None:
        zp = ru_root / "tasks" / f"{case_id}.zip"
        joint_names = (
            [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
            if robot == "franka"
            else [f"left_joint{i}" for i in range(1, 7)]
            + ["left_joint7", "left_joint8"]
            + [f"right_joint{i}" for i in range(1, 7)]
            + ["right_joint7", "right_joint8"]
        )
        if not valid_kin:
            joint_names = ["custom_non_cartesian_slider"]
        lo = [0.0] * len(joint_names)
        hi = [0.04 if "finger" in j or "joint7" in j or "joint8" in j else 1.5 for j in joint_names]
        env_spec = {
            "task_id": case_id,
            "observation": {
                "cameras": [
                    {"id": "external", "depth": valid_depth},
                    {"id": "wrist", "depth": True},
                ]
            },
            "action": {"names": joint_names, "lower": lo, "upper": hi},
        }
        calib = {
            "external": {"K": [[500, 0, 320], [0, 500, 180], [0, 0, 1]]},
            "wrist": {"K": [[400, 0, 320], [0, 400, 180], [0, 0, 1]]},
        }
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr("environment/sim/workspace/env_spec.json", json.dumps(env_spec))
            zf.writestr("environment/sim/workspace/camera_calibration.json", json.dumps(calib))
            zf.writestr("instruction.md", f"Solve {case_id}")

    _make_ru_zip("000001_pick_place", robot="franka", valid_depth=True, valid_kin=True)
    _make_ru_zip("agx8000__ep_01", robot="agilex", valid_depth=True, valid_kin=True)
    _make_ru_zip("000002_no_depth", robot="franka", valid_depth=False, valid_kin=True)
    _make_ru_zip("000003_no_kin", robot="franka", valid_depth=True, valid_kin=False)

    cat_csv = ru_root / "catalog.csv"
    with cat_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "robot", "archive"])
        w.writeheader()
        for cid, rob in [
            ("000999_heldout_eval", "franka"),
            ("000001_pick_place", "franka"),
            ("agx8000__ep_01", "agilex"),
            ("000002_no_depth", "franka"),
            ("000003_no_kin", "franka"),
        ]:
            w.writerow({"case": cid, "robot": rob, "archive": f"tasks/{cid}.zip"})

    ru_out = tmp_path / "ru_out"
    prep.write_robouniverse_tasks(
        SimpleNamespace(
            robouniverse=cat_csv,
            robouniverse_heldout=heldout_csv,
            robouniverse_probe_report=None,
            robouniverse_strict_input=False,
            robouniverse_skip_zip_inspect=False,
            shuffle_seed=20260409,
            split="train",
            output_dir=ru_out,
        )
    )
    train_rows = [
        json.loads(line)
        for line in (ru_out / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(train_rows) == 2
    cases_out = {json.loads(r["answer"])["case"] for r in train_rows}
    assert cases_out == {"000001_pick_place", "agx8000__ep_01"}
    for r in train_rows:
        ans = json.loads(r["answer"])
        assert ans["reuse_runtime"] is True
        assert ans["record_artifacts"] is False
        assert ":" in ans["task_name"]
    manifest = json.loads((ru_out / "manifest.json").read_text())
    excluded_ids = {e["case"] for e in manifest["excluded_cases"]}
    assert excluded_ids == {"000002_no_depth", "000003_no_kin"}


def test_stage3_mastered_weight_030_vs_stage2_015() -> None:
    stage3_names = [
        "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_72gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_80gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_88gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_88gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_168gpu",
    ]
    stage2_names = [
        "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_72gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_88gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage2_6env_88gpu",
        "train_qwen3.8_27b_rpent_async_grpo_stage2_6env_168gpu",
    ]
    with initialize_config_dir(config_dir=_CONFIG_DIR, version_base=None):
        for cfg_name in stage3_names:
            cfg = compose(config_name=cfg_name)
            ds_cfg = DifficultySamplerConfig.from_cfg(
                cfg.rollout_buffer.difficulty_sampler
            )
            assert ds_cfg.enabled is True
            assert ds_cfg.mastered_weight == pytest.approx(0.30), cfg_name
        for cfg_name in stage2_names:
            cfg = compose(config_name=cfg_name)
            ds_cfg = DifficultySamplerConfig.from_cfg(
                cfg.rollout_buffer.difficulty_sampler
            )
            assert ds_cfg.enabled is True
            assert ds_cfg.mastered_weight == pytest.approx(0.15), cfg_name


def test_difficulty_sampler_debiased_ema_4bucket_funnel_subsuites_and_state_dict_compat() -> None:
    cfg = DifficultySamplerConfig(
        enabled=True,
        ema_alpha=0.3,
        frontier_low=0.10,
        frontier_high=0.85,
        cold_zero_threshold=3,
    )

    # 1. LIBERO mixed dataset: 4 base + pro perturbations + libero_10 long-horizon family + unvisited
    libero_rows = [
        {"answer": json.dumps({"environment": "libero", "suite": "libero_spatial", "task": 0})},
        {"answer": json.dumps({"environment": "libero", "suite": "libero_10", "task": 1})},
        {"answer": json.dumps({"environment": "libero", "suite": "libero_spatial_swap", "task": 2})},
        {"answer": json.dumps({"environment": "libero", "suite": "libero_10_lan", "task": 3})},
        {"answer": json.dumps({"environment": "libero", "suite": "libero_goal_object", "task": 4})},
        {"answer": json.dumps({"environment": "libero", "suite": "libero_object", "task": 5})},
    ]
    sampler = HierarchicalDifficultySampler(libero_rows, cfg, seed=7)

    # Empty state check
    m0 = sampler.metrics(current_step=0)
    assert m0["population_ema_mean"] == 0.0
    assert m0["mastered_subtasks"] == 0.0
    assert m0["frontier_subtasks"] == 0.0
    assert m0["stretch_subtasks"] == 0.0
    assert m0["cold_zero_subtasks"] == 0.0
    assert m0["visited_subtasks"] == 0.0
    assert m0["total_subtasks"] == 6.0
    assert m0["mastered_ratio"] == 0.0
    assert m0["subsuite_ema/base"] == 0.0
    assert m0["subsuite_ema/pro"] == 0.0
    assert m0["subsuite_ema/libero_10"] == 0.0

    # Visit 5 of 6 subtasks covering all 4 mutually exclusive buckets:
    # idx 0 (libero_spatial:t0): mastered (1.0 > 0.85)
    sampler.record_outcome(0, [1.0, 1.0], current_step=1)
    # idx 1 (libero_10:t1): frontier (0.50 in [0.10, 0.85])
    sampler.record_outcome(1, [1.0, 0.0], current_step=1)
    # idx 2 (libero_spatial_swap:t2): stretch (0.05 < 0.10, not cold-zero)
    sampler.record_outcome(2, [0.10, 0.0], current_step=1)
    # idx 3 (libero_10_lan:t3): stretch (p=0.0, zero_streak=1 < 3)
    sampler.record_outcome(3, [0.0, 0.0], current_step=1)
    # idx 4 (libero_goal_object:t4): cold_zero (p=0.0, zero_streak=3 >= 3)
    for step in (1, 2, 3):
        sampler.record_outcome(4, [0.0, 0.0], current_step=step)
    # idx 5 (libero_object:t5) remains unvisited

    m1 = sampler.metrics(current_step=2)
    assert m1["mastered_subtasks"] == 1.0
    assert m1["frontier_subtasks"] == 1.0
    assert m1["stretch_subtasks"] == 2.0
    assert m1["cold_zero_subtasks"] == 1.0
    assert (
        m1["mastered_subtasks"]
        + m1["frontier_subtasks"]
        + m1["stretch_subtasks"]
        + m1["cold_zero_subtasks"]
        == m1["visited_subtasks"]
        == 5.0
    )
    assert m1["total_subtasks"] == 6.0
    assert m1["mastered_ratio"] == pytest.approx(1.0 / 6.0)
    assert m1["population_ema_mean"] == pytest.approx((1.0 + 0.5 + 0.05 + 0.0 + 0.0) / 5.0)
    assert m1["subsuite_ema/base"] == pytest.approx((1.0 + 0.5) / 2.0)
    assert m1["subsuite_ema/pro"] == pytest.approx((0.05 + 0.0 + 0.0) / 3.0)
    assert m1["subsuite_ema/libero_10"] == pytest.approx((0.5 + 0.0) / 2.0)

    # Verify strict state_dict schema backward compatibility (no extra keys persisted)
    sd = sampler.state_dict()
    assert set(sd.keys()) == {
        "rng_state",
        "task_ema",
        "task_visits",
        "task_zero_streak",
        "sample_equal_streak",
        "sample_cooldown_until",
        "total_sampled",
    }
    restored = HierarchicalDifficultySampler(libero_rows, cfg, seed=99)
    restored.load_state_dict(sd)
    assert restored.metrics(current_step=2) == m1

    # 2. RoboPaint (stage1 / stage2 / stage3) & RoboUniverse (franka / agilex) subsuite EMAs
    paint_rows = [
        {"answer": json.dumps({"environment": "robopaint", "task_name": "stage1_line_0", "stage": 1})},
        {"answer": json.dumps({"environment": "robopaint", "task_name": "stage2-twemoji_1", "stage": 2})},
        {"answer": json.dumps({"environment": "robopaint", "task_name": "starry_night", "reference_image": "stage3/starry_night.png"})},
    ]
    paint_sampler = HierarchicalDifficultySampler(paint_rows, cfg, seed=3)
    paint_sampler.record_outcome(0, [1.0, 1.0], current_step=1)
    paint_sampler.record_outcome(1, [1.0, 0.0], current_step=1)
    paint_sampler.record_outcome(2, [0.0, 0.0], current_step=1)
    mp = paint_sampler.metrics(current_step=1)
    assert mp["subsuite_ema/stage1"] == pytest.approx(1.0)
    assert mp["subsuite_ema/stage2"] == pytest.approx(0.5)
    assert mp["subsuite_ema/stage3"] == pytest.approx(0.0)
    assert "subsuite_ema/franka" not in mp

    ru_rows = [
        {"answer": json.dumps({"environment": "robouniverse", "task_name": "franka:pick_place", "robot": "franka"})},
        {"answer": json.dumps({"environment": "robouniverse", "task_name": "agilex:bimanual_handover", "robot": "agilex"})},
    ]
    ru_sampler = HierarchicalDifficultySampler(ru_rows, cfg, seed=5)
    ru_sampler.record_outcome(0, [0.75, 0.75], current_step=1)
    ru_sampler.record_outcome(1, [0.25, 0.25], current_step=1)
    mru = ru_sampler.metrics(current_step=1)
    assert mru["subsuite_ema/franka"] == pytest.approx(0.75)
    assert mru["subsuite_ema/agilex"] == pytest.approx(0.25)


def test_rollout_buffer_ipw_unbiased_reward_and_equal_drop_split() -> None:
    from torch.utils.data import ConcatDataset, Dataset

    class _ListDS(Dataset):
        def __init__(self, items: list[dict]) -> None:
            self.data = items

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, idx: int) -> dict:
            return self.data[idx]

    libero_ds = _ListDS(
        [
            {"prompt": "p0", "answer": json.dumps({"environment": "libero", "suite": "libero_spatial", "task": 0}), "query_id": "l0"},
            {"prompt": "p1", "answer": json.dumps({"environment": "libero", "suite": "libero_goal", "task": 1}), "query_id": "l1"},
            {"prompt": "p2", "answer": json.dumps({"environment": "libero", "suite": "libero_10_swap", "task": 2}), "query_id": "l2"},
        ]
    )
    paint_ds = _ListDS(
        [
            {"prompt": "r0", "answer": json.dumps({"environment": "robopaint", "task_name": "stage2_icon_0", "stage": 2}), "query_id": "r0"},
            {"prompt": "r1", "answer": json.dumps({"environment": "robopaint", "task_name": "stage3_art_1", "stage": 3}), "query_id": "r1"},
        ]
    )
    cfg = OmegaConf.create(
        {
            "data": {"rollout_batch_size": 2, "shuffle": False, "num_workers": 0, "seed": 1},
            "algorithm": {"max_num_gen_batches": 1},
            "rollout_buffer": {
                "max_inflight_groups": 8,
                "max_buffered_groups": 16,
                "min_groups_per_task": {"libero": 1, "robopaint": 1},
                "max_inflight_per_task": {"libero": 4, "robopaint": 4},
                "difficulty_sampler": {
                    "enabled": True,
                    "mastered_weight": 0.30,
                    "frontier_weight": 1.0,
                    "cold_zero_weight": 0.10,
                    "cold_zero_threshold": 2,
                },
            },
        }
    )
    buf = RolloutBuffer(cfg, ConcatDataset([libero_ds, paint_ds]))
    lib_sampler = buf.task_samplers["libero"]
    # Pre-condition subtask buckets BEFORE issue_group so issue weights w_g are heterogeneous:
    # sample 0 -> mastered (w = 0.30)
    lib_sampler.record_outcome(0, [1.0, 1.0], current_step=0)
    # sample 1 -> frontier (w = 1.00)
    lib_sampler.record_outcome(1, [0.5, 0.5], current_step=0)
    # sample 2 -> cold_zero (w = 0.10 after 2 zero drops)
    lib_sampler.record_outcome(2, [0.0, 0.0], current_step=0)
    lib_sampler.record_outcome(2, [0.0, 0.0], current_step=0)

    assert lib_sampler.sample_weight(0) == pytest.approx(0.30)
    assert lib_sampler.sample_weight(1) == pytest.approx(1.00)
    assert lib_sampler.sample_weight(2) == pytest.approx(0.10)

    # Issue 3 libero groups + 1 robopaint group:
    gid_mastered, _ = buf.issue_group(0, "libero")     # w = 0.30 -> equal_positive drop [1.0, 1.0]
    gid_frontier, _ = buf.issue_group(1, "libero")     # w = 1.00 -> buffered [1.0, 0.0] (with -0.1 penalty in rewards)
    gid_coldzero, _ = buf.issue_group(2, "libero")     # w = 0.10 -> equal_zero drop [0.0, 0.0]
    gid_paint, _ = buf.issue_group(0, "robopaint")     # w = 1.00 -> buffered [0.60, 0.40] (pass >=0.5: [1.0, 0.0])

    # 1) All-1s equal_reward drop on mastered subtask (mean_r = 1.0, w = 0.30)
    buf.drop_group(
        gid_mastered,
        "equal_reward",
        max_dropped=10,
        already_buffered=False,
        rewards=[1.0, 1.0],
    )
    # 2) All-0s equal_reward drop on cold-zero subtask (mean_r = 0.0, w = 0.10)
    buf.drop_group(
        gid_coldzero,
        "equal_reward",
        max_dropped=10,
        already_buffered=False,
        rewards=[0.0, 0.0],
    )
    # 3) Buffered frontier group: rewards include -0.1 protocol penalty, task_rewards are clean [1.0, 0.0]
    buf.record_result(
        None,
        GroupMetadata(
            group_id=gid_frontier,
            task_name="libero",
            rewards=[1.0, -0.1],
            task_rewards=[1.0, 0.0],
            earliest_version=0,
            completion_version=0,
            num_gen_tokens=16,
            num_generate_calls=2,
        ),
    )
    # 4) Buffered robopaint group: continuous visual scores [0.80, 0.40] -> mean 0.60, pass_rate (>=0.5) 0.50
    buf.record_result(
        None,
        GroupMetadata(
            group_id=gid_paint,
            task_name="robopaint",
            rewards=[0.80, 0.40],
            task_rewards=[0.80, 0.40],
            earliest_version=0,
            completion_version=0,
            num_gen_tokens=16,
            num_generate_calls=2,
        ),
    )

    m = buf.get_step_metrics()
    # Equal-reward direction split: 1 positive drop + 1 zero drop out of 4 total received groups (3 libero, 1 robopaint)
    assert m["dropped_equal_positive"] == 1
    assert m["dropped_equal_zero"] == 1
    assert m["equal_positive_drop_rate"] == pytest.approx(1.0 / 4.0)
    assert m["equal_zero_drop_rate"] == pytest.approx(1.0 / 4.0)
    assert m["equal_positive_drop_rate"] + m["equal_zero_drop_rate"] == pytest.approx(
        m["equal_reward_drop_rate"]
    )
    assert m["equal_positive_drop_rate/libero"] == pytest.approx(1.0 / 3.0)
    assert m["equal_zero_drop_rate/libero"] == pytest.approx(1.0 / 3.0)
    assert m["equal_positive_drop_rate/robopaint"] == 0.0
    assert m["equal_zero_drop_rate/robopaint"] == 0.0

    # Horvitz-Thompson IPW unbiased task reward on libero:
    # numer = 1.0 / 0.30 + 0.5 / 1.00 + 0.0 / 0.10
    # denom = 1.0 / 0.30 + 1.0 / 1.00 + 1.0 / 0.10
    expected_lib_num = (1.0 / 0.30) + (0.5 / 1.00) + (0.0 / 0.10)
    expected_lib_den = (1.0 / 0.30) + (1.0 / 1.00) + (1.0 / 0.10)
    assert m["ipw_unbiased_task_reward/libero"] == pytest.approx(
        expected_lib_num / expected_lib_den
    )
    # RoboPaint: raw continuous mean = (0.80 + 0.40) / 2 = 0.60; binarized (>=0.5) pass rate = (1 + 0) / 2 = 0.50
    assert m["ipw_unbiased_task_reward/robopaint"] == pytest.approx(0.60)
    assert m["ipw_unbiased_pass_rate/robopaint"] == pytest.approx(0.50)
    assert m["ipw_unbiased_task_reward"] == pytest.approx(
        (expected_lib_num + 0.60 / 1.0) / (expected_lib_den + 1.0 / 1.0)
    )

    # Verify AsyncAgentRunner prefix whitelist forwards all new buffer metrics
    import inspect

    from rlinf.runners.async_agent_runner import AsyncAgentRunner

    runner_src = inspect.getsource(AsyncAgentRunner)
    for prefix in ("ipw_unbiased_", "equal_positive_drop_rate", "equal_zero_drop_rate"):
        assert prefix in runner_src

    # Verify step counter reset after drain
    m_after = buf.get_step_metrics()
    assert m_after["dropped_equal_positive"] == 0
    assert m_after["dropped_equal_zero"] == 0
    assert m_after["equal_positive_drop_rate"] == 0.0
    assert m_after["equal_zero_drop_rate"] == 0.0
    assert m_after["ipw_unbiased_task_reward"] == 0.0
    assert m_after["ipw_unbiased_task_reward/libero"] == 0.0
    assert m_after["ipw_unbiased_task_reward/robopaint"] == 0.0
    assert m_after["ipw_unbiased_pass_rate/robopaint"] == 0.0

    # Verify fallback w_g = 1.0 when difficulty_sampler.enabled = False
    cfg_no_ds = OmegaConf.merge(
        cfg, {"rollout_buffer": {"difficulty_sampler": {"enabled": False}}}
    )
    buf_no_ds = RolloutBuffer(cfg_no_ds, ConcatDataset([libero_ds, paint_ds]))
    g0, _ = buf_no_ds.issue_group(0, "libero")
    g1, _ = buf_no_ds.issue_group(1, "libero")
    buf_no_ds.drop_group(
        g0, "equal_reward", max_dropped=10, already_buffered=False, rewards=[1.0, 1.0]
    )
    buf_no_ds.record_result(
        None,
        GroupMetadata(
            group_id=g1,
            task_name="libero",
            rewards=[0.0, 1.0],
            task_rewards=[0.0, 1.0],
            earliest_version=0,
            completion_version=0,
            num_gen_tokens=8,
            num_generate_calls=1,
        ),
    )
    m_no_ds = buf_no_ds.get_step_metrics()
    assert m_no_ds["ipw_unbiased_task_reward/libero"] == pytest.approx(0.75)


def test_stage2_to_stage3_checkpoint_resume_prunes_retired_subtasks_and_resets_shifted_cooldowns(
    tmp_path: Path,
) -> None:
    from torch.utils.data import ConcatDataset, Dataset

    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

    class _ListDS(Dataset):
        def __init__(self, items: list[dict]) -> None:
            self.data = items

        def __len__(self) -> int:
            return len(self.data)

        def __getitem__(self, idx: int) -> dict:
            return self.data[idx]

    libero_rows = [
        {
            "prompt": "l0",
            "answer": json.dumps({"environment": "libero", "suite": "libero_spatial", "task": 0}),
            "query_id": "l0",
        },
        {
            "prompt": "l1",
            "answer": json.dumps({"environment": "libero", "suite": "libero_10_swap", "task": 1}),
            "query_id": "l1",
        },
    ]
    s2_paint_rows = [
        {"prompt": "p0", "answer": json.dumps({"environment": "robopaint", "task_name": "stage1_a", "stage": 1}), "query_id": "s1a"},
        {"prompt": "p1", "answer": json.dumps({"environment": "robopaint", "task_name": "stage1_b", "stage": 1}), "query_id": "s1b"},
        {"prompt": "p2", "answer": json.dumps({"environment": "robopaint", "task_name": "stage2_a", "stage": 2}), "query_id": "s2a"},
        {"prompt": "p3", "answer": json.dumps({"environment": "robopaint", "task_name": "stage2_b", "stage": 2}), "query_id": "s2b"},
    ]
    s3_paint_rows = [
        {"prompt": "p2", "answer": json.dumps({"environment": "robopaint", "task_name": "stage2_a", "stage": 2}), "query_id": "s2a"},
        {"prompt": "p3", "answer": json.dumps({"environment": "robopaint", "task_name": "stage2_b", "stage": 2}), "query_id": "s2b"},
        {"prompt": "p4", "answer": json.dumps({"environment": "robopaint", "task_name": "stage3_a", "stage": 3}), "query_id": "s3a"},
        {"prompt": "p5", "answer": json.dumps({"environment": "robopaint", "task_name": "stage3_b", "stage": 3}), "query_id": "s3b"},
    ]

    def _make_worker(paint_rows: list[dict], mastered_weight: float) -> RolloutBufferWorker:
        cfg = OmegaConf.create(
            {
                "data": {"rollout_batch_size": 2, "shuffle": False, "num_workers": 0, "seed": 1},
                "algorithm": {"group_size": 2, "max_num_gen_batches": 1},
                "rollout_buffer": {
                    "max_inflight_groups": 8,
                    "max_buffered_groups": 16,
                    "max_dropped_groups_per_step": 16,
                    "min_groups_per_task": {"libero": 1, "robopaint": 1},
                    "max_inflight_per_task": {"libero": 4, "robopaint": 4},
                    "difficulty_sampler": {
                        "enabled": True,
                        "mastered_weight": mastered_weight,
                        "frontier_weight": 1.0,
                        "cold_zero_weight": 0.10,
                        "cold_zero_threshold": 2,
                    },
                },
            }
        )
        w = object.__new__(RolloutBufferWorker)
        w.cfg = cfg
        w.buffer = RolloutBuffer(cfg, ConcatDataset([_ListDS(libero_rows), _ListDS(paint_rows)]))
        w._pending_fetch = None
        w.log_info = lambda *_: None
        w.log_warning = lambda *_: None
        return w

    w_s2 = _make_worker(s2_paint_rows, mastered_weight=0.15)
    w_s2.buffer.release_step = 180
    # In Stage 2: master both libero[0] and all 4 robopaint tasks (putting indices 2,3 in cooldown until step 182)
    for step in (178, 179, 180):
        w_s2.buffer.task_samplers["libero"].record_outcome(0, [1.0, 1.0], current_step=step)
        for idx in range(4):
            w_s2.buffer.task_samplers["robopaint"].record_outcome(idx, [1.0, 1.0], current_step=step)
    assert w_s2.buffer.task_samplers["robopaint"].sample_weight(2) == pytest.approx(0.15)

    ckpt_dir = tmp_path / "ckpt_step_180"
    asyncio.run(w_s2.save_checkpoint(str(ckpt_dir)))

    # Transition to Stage 3 (mastered_weight=0.30, robopaint=S2+S3) and load Stage 2 checkpoint
    w_s3 = _make_worker(s3_paint_rows, mastered_weight=0.30)
    asyncio.run(w_s3.load_checkpoint(str(ckpt_dir), start_step=180))

    # 1. Invariant dataset (`libero`) keeps both EMA and cooldown, and applies new mastered_weight=0.30!
    lib_s3 = w_s3.buffer.task_samplers["libero"]
    assert lib_s3.sample_weight(0) == pytest.approx(0.30)
    assert lib_s3._sample_cooldown_until.get(0, 0) > 180

    # 2. Sliding curriculum (`robopaint` S1+S2 -> S2+S3):
    paint_s3 = w_s3.buffer.task_samplers["robopaint"]
    # Overlapping stage2_a/stage2_b (now at indices 0, 1) keep mastered EMA and get new weight 0.30
    assert paint_s3.sample_weight(0) == pytest.approx(0.30)
    assert paint_s3.sample_weight(1) == pytest.approx(0.30)
    # Brand-new stage3_a/stage3_b (at indices 2, 3) are unvisited frontier (1.0) and NOT in shifted cooldown!
    assert paint_s3.sample_weight(2) == pytest.approx(1.0)
    assert paint_s3.sample_weight(3) == pytest.approx(1.0)
    assert paint_s3._sample_cooldown_until == {}
    assert paint_s3._sample_equal_streak == {}

    # Visit stage3_a (1.0) and stage3_b (0.0) in Stage 3: funnel & mastered_ratio MUST stay bounded <= 1.0!
    paint_s3.record_outcome(2, [1.0, 1.0], current_step=181)
    paint_s3.record_outcome(3, [0.0, 0.0], current_step=181)
    m_s3 = paint_s3.metrics(current_step=181)
    assert m_s3["total_subtasks"] == 4.0
    assert m_s3["visited_subtasks"] == 4.0
    assert m_s3["mastered_subtasks"] == 3.0
    assert m_s3["stretch_subtasks"] == 1.0
    assert m_s3["mastered_ratio"] == pytest.approx(3.0 / 4.0)
    assert m_s3["population_ema_mean"] == pytest.approx(0.75)
    assert "subsuite_ema/stage1" not in m_s3
    assert m_s3["subsuite_ema/stage2"] == pytest.approx(1.0)
    assert m_s3["subsuite_ema/stage3"] == pytest.approx(0.5)


def test_difficulty_sampler_supports_concat_dataset_and_dataset_item_dataclasses() -> None:
    import torch
    from torch.utils.data import ConcatDataset, Dataset

    from rlinf.data.datasets.common.item import DatasetItem

    class _DatasetItemOnlyDS(Dataset):
        def __init__(self, suite: str, task_id: int) -> None:
            self._ans = json.dumps({"environment": "libero", "suite": suite, "task": task_id})

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> DatasetItem:
            return DatasetItem(
                prompt=torch.tensor([1, 2], dtype=torch.int64),
                length=2,
                answer=[self._ans],
                idx=idx,
            )

    concat_ds = ConcatDataset(
        [
            _DatasetItemOnlyDS("libero_10_swap", 2),
            _DatasetItemOnlyDS("libero_spatial", 0),
        ]
    )
    sampler = HierarchicalDifficultySampler(
        concat_ds, DifficultySamplerConfig(enabled=True), seed=11
    )
    assert sampler._subtasks == ["libero_10_swap:t2", "libero_spatial:t0"]
    sampler.record_outcome(0, [1.0, 0.0], current_step=1)
    sampler.record_outcome(2, [1.0, 1.0], current_step=1)
    m = sampler.metrics(current_step=1)
    assert m["total_subtasks"] == 2.0
    assert m["visited_subtasks"] == 2.0
    assert m["subsuite_ema/base"] == pytest.approx(1.0)
    assert m["subsuite_ema/pro"] == pytest.approx(0.5)
    assert m["subsuite_ema/libero_10"] == pytest.approx(0.5)


def test_compute_rpent_episode_reward_zeros_progress_and_task_reward_on_abnormal_or_truncated_exit() -> None:
    from rlinf.agents.rpent.agent_loop import compute_rpent_episode_reward

    # 1. Response truncation MUST zero progress_score and task_reward even when abnormal_termination is omitted
    r_trunc = compute_rpent_episode_reward(
        native_success=False,
        response_truncated=True,
        turn_response_lengths=[8192],
        environment="robolab",
        progress_score=0.5,
        process_reward_envs=frozenset({"robolab"}),
        process_reward_cap=0.5,
        truncation_penalty=-0.1,
    )
    assert r_trunc["progress_score"] == 0.0
    assert r_trunc["task_reward"] == 0.0
    assert r_trunc["reward"] == pytest.approx(-0.1)

    # 2. Protocol failure MUST zero progress_score and task_reward and apply -0.1
    r_proto = compute_rpent_episode_reward(
        native_success=False,
        response_truncated=False,
        turn_response_lengths=[256],
        environment="robolab",
        progress_score=0.5,
        process_reward_envs=frozenset({"robolab"}),
        process_reward_cap=0.5,
        truncation_penalty=-0.1,
        protocol_failed=True,
    )
    assert r_proto["progress_score"] == 0.0
    assert r_proto["task_reward"] == 0.0
    assert r_proto["reward"] == pytest.approx(-0.1)

    # 3. Abnormal physical termination (e.g. dropped out of workspace / context_length_exceeded) MUST zero both
    r_abn = compute_rpent_episode_reward(
        native_success=False,
        response_truncated=False,
        turn_response_lengths=[256],
        environment="robolab",
        progress_score=0.5,
        process_reward_envs=frozenset({"robolab"}),
        process_reward_cap=0.5,
        truncation_penalty=-0.1,
        abnormal_termination=True,
    )
    assert r_abn["progress_score"] == 0.0
    assert r_abn["task_reward"] == 0.0
    assert r_abn["reward"] == 0.0

    # 4. Normal step/turn budget exhaustion preserves milestone progress_score
    r_norm = compute_rpent_episode_reward(
        native_success=False,
        response_truncated=False,
        turn_response_lengths=[256],
        environment="robolab",
        progress_score=0.5,
        process_reward_envs=frozenset({"robolab"}),
        process_reward_cap=0.5,
        truncation_penalty=-0.1,
    )
    assert r_norm["progress_score"] == pytest.approx(0.5)
    assert r_norm["task_reward"] == pytest.approx(0.25)
    assert r_norm["reward"] == pytest.approx(0.25)


