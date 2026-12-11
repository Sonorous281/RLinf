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


def test_prepare_step_batch_cpu_stores_and_is_consumed():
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
    assert calls == {"get_step_batch": 1, "adv": 1}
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
