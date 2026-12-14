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

"""Unit tests for PR #30 P0/P2 fixes, 176-GPU Hydra configs, and RolloutBuffer 1.3x brake."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, Dataset

from rlinf.config import (
    _validate_async_agent_cfg,
    validate_rpent_async_cfg,
    validate_session_server_cfg,
)
from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupDelivery,
    GroupMetadata,
    PayloadRef,
    apply_group_invalid_tool_mask,
)
from rlinf.runners.async_agent_runner import AsyncAgentRunner
from rlinf.utils.data_iter_utils import get_iterator_dynamic
from rlinf.utils.distributed import (
    balance_dynamic_actor_batch,
    unbalance_dynamic_row_tensors,
)
from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)
from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart
from rlinf.workers.rollout.session_server.server_worker import SessionServerWorker
from rlinf.workers.rollout_buffer.rollout_buffer_worker import (
    RolloutBuffer,
    RolloutBufferWorker,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RPENT_CFG_DIR = REPO_ROOT / "examples" / "agent" / "rpent" / "config"


# ---------------------------------------------------------------------------
# P0-1: fold_continuous_turns + return_logprobs + max_scored_tokens parity
# ---------------------------------------------------------------------------


class _FakePayloadChannel:
    def __init__(self, name: str, payloads: dict[int, GroupPayload]):
        self.name = name
        self._payloads = dict(payloads)
        self.removed_keys: list[int] = []

    def get(self, key: int):
        return self._payloads[key]

    def remove_key(self, key: int, async_op: bool = False):
        del async_op
        self.removed_keys.append(key)
        self._payloads.pop(key, None)


class _FakeDeliveryChannel:
    def __init__(self, item):
        self._item = item

    def get(self):
        return self._item


def test_p0_1_actor_receive_folds_continuous_turns_with_tis_logprobs_and_max_scored_tokens():
    """MAMegatronActor._receive_rollout_result must fold continuous turns using
    agentloop.max_scored_tokens and carry rollout_logprobs under 3-Policy TIS
    (recompute_logprobs=True, rollout.return_logprobs=True), matching the
    Channel path token-for-token including positive-advantage invalid-tool masking.
    """
    # Trajectory 0 (reward=1.0, above group mean 0.5 -> positive advantage):
    #   Turn 0: prompt=[1,2], output=[10,11], invalid_tool_call -> masked (0 scored tokens)!
    #   Turn 1: prompt=[1,2,10,11,3], output=[12,13], valid -> folds with Turn 0 (scored 0+2 <= 4)
    #   Turn 2: prompt=[1,2,10,11,3,12,13,4,5], output=[14,15,16] -> scored 2+3=5 > max_scored=4 -> starts new folded row!
    # Trajectory 1 (reward=0.0, below group mean 0.5 -> negative advantage):
    #   Turn 0: prompt=[1,2], output=[20,21], invalid_tool_call -> kept unmasked (2 scored tokens)!
    #   Turn 1: prompt=[1,2,20,21,6], output=[22,23], valid -> folds with Turn 0 (scored 2+2 <= 4)
    payload = GroupPayload(
        group_id=42,
        parts=[
            PayloadPart(
                group_id=42,
                traj_index=0,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[10, 11],
                logprobs=[-0.1, -0.2],
                version_start=3,
                weight_version=3,
                token_weight_versions=[3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=42,
                traj_index=0,
                turn_index=1,
                input_ids=[1, 2, 10, 11, 3],
                output_ids=[12, 13],
                logprobs=[-0.3, -0.4],
                version_start=3,
                weight_version=3,
                token_weight_versions=[3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=42,
                traj_index=0,
                turn_index=2,
                input_ids=[1, 2, 10, 11, 3, 12, 13, 4, 5],
                output_ids=[14, 15, 16],
                logprobs=[-0.5, -0.6, -0.7],
                version_start=3,
                weight_version=3,
                token_weight_versions=[3, 3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=42,
                traj_index=1,
                turn_index=0,
                input_ids=[1, 2],
                output_ids=[20, 21],
                logprobs=[-0.8, -0.9],
                version_start=3,
                weight_version=3,
                token_weight_versions=[3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=42,
                traj_index=1,
                turn_index=1,
                input_ids=[1, 2, 20, 21, 6],
                output_ids=[22, 23],
                logprobs=[-1.0, -1.1],
                version_start=3,
                weight_version=3,
                token_weight_versions=[3, 3],
                finish_reason={"type": "stop"},
            ),
            PayloadPart(
                group_id=42,
                traj_index=-1,
                turn_index=-1,
                input_ids=[],
                output_ids=[],
                logprobs=None,
                version_start=3,
                weight_version=3,
                finish_reason={},
                last=True,
                rewards=[1.0, 0.0],
                verdicts={
                    0: {
                        "kept_lens": {0: 2, 1: 2, 2: 3},
                        "continues_prev": [False, True, True],
                        "is_end": {0: False, 1: False, 2: True},
                        "not_training": {},
                        "masked_turns": {0: True},
                        "extra_fields_train": {"idx_to_sub_traj": [0, 0, 0]},
                    },
                    1: {
                        "kept_lens": {0: 2, 1: 2},
                        "continues_prev": [False, True],
                        "is_end": {0: False, 1: True},
                        "not_training": {},
                        "masked_turns": {},
                        "extra_fields_train": {"idx_to_sub_traj": [0, 0]},
                    },
                },
            ),
        ],
    )

    payload_ch = _FakePayloadChannel("payload_0", {42: payload})
    delivery = GroupDelivery(
        group_id=42,
        task_name="libero",
        payload_ref=PayloadRef(locator="channel://payload_0", key=42),
    )

    actor = MAMegatronActor.__new__(MAMegatronActor)
    actor._payload_channels = [payload_ch]
    actor.cfg = OmegaConf.create(
        {
            "runner": {"seq_length": 65536},
            "agentloop": {"max_scored_tokens": 4},
            "algorithm": {"recompute_logprobs": True},
            "rollout": {"return_logprobs": True},
            "session_server": {"fold_continuous_turns": True},
        }
    )

    result = actor._receive_rollout_result(_FakeDeliveryChannel(delivery))
    assert payload_ch.removed_keys == [42]

    # 5 raw turns fold into 3 sequences:
    #   row 0: traj 0 turns 0+1 (scored 0+2=2 <= 4, total len 7 <= 65536)
    #   row 1: traj 0 turn 2    (scored 2+3=5 > max_scored_tokens=4 -> split!)
    #   row 2: traj 1 turns 0+1 (scored 2+2=4 <= 4, total len 7 <= 65536)
    assert result.num_sequence == 3
    assert result.group_id == 42
    assert result.task_name == "libero"
    assert result.idx_to_traj == [0, 0, 1]
    assert result.input_ids == [
        [1, 2, 10, 11, 3, 12, 13],
        [1, 2, 10, 11, 3, 12, 13, 4, 5, 14, 15, 16],
        [1, 2, 20, 21, 6, 22, 23],
    ]
    assert result.prompt_lengths == [2, 9, 2]
    assert result.response_lengths == [5, 3, 5]
    # Exact token-level response_mask parity:
    #   row 0: turn 0 masked [F, F], tool gap [F], turn 1 valid [T, T]
    #   row 1: turn 2 valid [T, T, T]
    #   row 2: turn 0 negative-adv unmasked [T, T], tool gap [F], turn 1 valid [T, T]
    assert result.response_mask == [
        [False, False, False, True, True],
        [True, True, True],
        [True, True, False, True, True],
    ]
    # Exact rollout_logprobs preserved under recompute_logprobs=True + return_logprobs=True
    assert result.rollout_logprobs == [
        [-0.1, -0.2, 0.0, -0.3, -0.4],
        [-0.5, -0.6, -0.7],
        [-0.8, -0.9, 0.0, -1.0, -1.1],
    ]
    # Sampled token weight versions aligned with valid (unmasked) response tokens
    assert result.extra_fields_turn["rollout_weight_versions"] == [
        [3, 3],
        [3, 3, 3],
        [3, 3, 3, 3],
    ]
    assert result.extra_fields_turn["generate_calls"] == [2, 1, 2]

    # Cross-check against Channel path apply_group_invalid_tool_mask reference
    channel_ref = DynamicRolloutResult(
        num_sequence=3,
        group_size=2,
        idx_to_traj=[0, 0, 1],
        prompt_lengths=[2, 9, 2],
        response_lengths=[5, 3, 5],
        response_mask=[[1, 1, 0, 1, 1], [1, 1, 1], [1, 1, 0, 1, 1]],
        input_ids=list(result.input_ids),
        is_end=[False, True, True],
        rewards=[1.0, 1.0, 0.0],
        extra_fields_turn={
            "invalid_tool_call": [True, False, True],
            "invalid_response_mask": [[1, 1, 0, 0, 0], [0, 0, 0], [1, 1, 0, 0, 0]],
            "invalid_tool_turns": [1, 0, 1],
        },
        extra_fields_traj={"reward": [1.0, 0.0]},
    )
    apply_group_invalid_tool_mask(channel_ref)
    assert [[int(x) for x in m] for m in result.response_mask] == channel_ref.response_mask


# ---------------------------------------------------------------------------
# P0-2: SessionServer task_rewards passthrough -> RolloutBuffer reject & IPW
# ---------------------------------------------------------------------------


class _DummyDataset(Dataset):
    def __init__(self, n: int = 16, task_prefix: str = "task"):
        self._items = [
            {
                "idx": i,
                "prompt": [1, 2, 3 + i],
                "answer": json.dumps({"environment": task_prefix, "task_id": i}),
            }
            for i in range(n)
        ]

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index: int):
        return self._items[index]


class _AsyncQueueChannel:
    def __init__(self):
        self.items: list = []

    def put(self, item, async_op: bool = False):
        self.items.append(item)

        class _Done:
            async def async_wait(self_inner):
                return None

        return _Done()

    def remove_key(self, key, async_op: bool = False):
        del key, async_op

        class _Done:
            async def async_wait(self_inner):
                return None

        return _Done()


def test_p0_2_session_server_propagates_task_rewards_to_rollout_buffer():
    """SessionServer must carry task_rewards into GroupMetadata so RolloutBuffer:
    1) rejects all-zero groups that include a -0.1 protocol penalty and counts dropped_equal_zero;
    2) computes RoboPaint binary >= 0.5 sampler EMA and IPW unbiased task reward from
       unpenalized task_rewards rather than penalized rewards.
    """

    async def _run():
        # 1) Verify MultiAgentLoopWorker._trajectory_task_reward & client reward() pass task_reward
        loop_worker = MultiAgentLoopWorker.__new__(MultiAgentLoopWorker)
        out_penalized = MultiAgentLoopOutput(
            single_turn_outputs=[
                AgentLoopOutput(
                    prompt_ids=[1, 2],
                    response_ids=[3],
                    reward_score=-0.1,
                    is_end=True,
                )
            ],
            extra_fields={"task_reward": 0.0, "reward": -0.1},
        )
        out_paint = MultiAgentLoopOutput(
            single_turn_outputs=[
                AgentLoopOutput(
                    prompt_ids=[1, 2],
                    response_ids=[3],
                    reward_score=0.45,
                    is_end=True,
                )
            ],
            extra_fields={"task_reward": 0.55, "reward": 0.45},
        )
        assert loop_worker._trajectory_task_reward(out_penalized) == 0.0
        assert loop_worker._trajectory_task_reward(out_paint) == pytest.approx(0.55)
        assert loop_worker._trajectory_task_reward(None) is None

        # 2) Drive SessionServerWorker _create_session -> _close_session -> _reward for an 8-traj group
        # with penalized rewards [0,0,0,0,0,0,0,-0.1] and task_rewards [0]*8.
        server = object.__new__(SessionServerWorker)
        server._cfg = OmegaConf.create(
            {
                "algorithm": {"group_size": 8, "loss_scales": []},
                "rollout": {"record_token_weight_versions": False},
            }
        )
        server._expected_group_size = 8
        server._verify_assembly = False
        server._notify_trajectory_finished = False
        server._payload_put_timeout_s = 10.0
        server._groups = {}
        server._sessions = {}
        server._reported_groups = {}
        server._reported_sessions = {}
        server._next_payload_shard = 0
        server._metrics = {
            "session_server/prefix_continuous": 0,
            "session_server/prefix_underreported": 0,
            "session_server/prefix_rewritten": 0,
        }
        out_ch = _AsyncQueueChannel()
        server._agent_output_channel = out_ch

        class _FakeWriter:
            num_shards = 1

            async def put(self, shard, group_id, part, await_completion=True, weight=0):
                del shard, group_id, part, await_completion, weight
                return True

            def channel_for(self, shard):
                return SimpleNamespace(name=f"payload_{shard}")

        server._payload_writer = _FakeWriter()

        # Verify SessionServerClient.reward passes task_reward in JSON body
        from rlinf.workers.agent.session_server_client import SessionServerClient

        recorded_posts: list[tuple[str, dict]] = []

        async def _fake_checked_post(group_id, path, body, **kwargs):
            del group_id, kwargs
            recorded_posts.append((path, dict(body)))
            sid = path.split("/")[2]
            resp = await server._reward(sid, body)
            return json.loads(resp.body)

        client = SessionServerClient.__new__(SessionServerClient)
        client._checked_post = _fake_checked_post

        # Group 0: all-zero task_rewards, one -0.1 protocol penalty -> MUST be dropped_equal_zero!
        sids_g0 = []
        for traj_idx in range(8):
            resp = await server._create_session(
                {
                    "group_id": 0,
                    "traj_index": traj_idx,
                    "group_size": 8,
                    "task_name": "libero",
                }
            )
            sid = json.loads(resp.body)["session_id"]
            sids_g0.append(sid)
            sess = server._sessions[sid]
            from rlinf.workers.rollout.session_server.turns import TurnRecord

            sess.turns.append(
                TurnRecord(input_len=2, output_len=1, stopped_normally=True)
            )
            close_resp = await server._close_session(
                sid, {"kept_lens": {"0": 1}, "is_end": {"0": True}}
            )
            assert close_resp.status_code == 200

        penalized_rewards = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1]
        for traj_idx, (sid, rew) in enumerate(zip(sids_g0, penalized_rewards)):
            done = await client.reward(0, sid, rew, task_reward=0.0)
            assert done == (traj_idx == 7)

        assert len(out_ch.items) == 1
        meta_g0: GroupMetadata = out_ch.items[0]
        assert meta_g0.rewards == penalized_rewards
        assert meta_g0.task_rewards == [0.0] * 8

        # Group 1: RoboPaint group with length-penalized reward [0.45, 0.80, ...]
        # where unpenalized task_rewards are [0.55, 0.90, ...] (all >= 0.5 pass!)
        sids_g1 = []
        for traj_idx in range(8):
            resp = await server._create_session(
                {
                    "group_id": 1,
                    "traj_index": traj_idx,
                    "group_size": 8,
                    "task_name": "robopaint",
                }
            )
            sid = json.loads(resp.body)["session_id"]
            sids_g1.append(sid)
            sess = server._sessions[sid]
            from rlinf.workers.rollout.session_server.turns import TurnRecord

            sess.turns.append(
                TurnRecord(input_len=2, output_len=1, stopped_normally=True)
            )
            await server._close_session(
                sid, {"kept_lens": {"0": 1}, "is_end": {"0": True}}
            )

        paint_penalized = [0.45, 0.80, 0.45, 0.80, 0.45, 0.80, 0.45, 0.80]
        paint_raw = [0.55, 0.90, 0.55, 0.90, 0.55, 0.90, 0.55, 0.90]
        for sid, rew, raw_r in zip(sids_g1, paint_penalized, paint_raw):
            await client.reward(1, sid, rew, task_reward=raw_r)

        assert len(out_ch.items) == 2
        meta_g1: GroupMetadata = out_ch.items[1]
        assert meta_g1.task_rewards == paint_raw

        # 3) Feed both GroupMetadata into RolloutBufferWorker._run_receive logic
        buf_cfg = OmegaConf.create(
            {
                "data": {"rollout_batch_size": 4, "shuffle": False, "num_workers": 0},
                "algorithm": {
                    "group_size": 8,
                    "down_sampling": {
                        "do_down_sampling": True,
                        "down_sampling_config": {"reject_equal_reward": True},
                    },
                },
                "agentloop": {"max_actor_accept_staleness": 4},
                "rollout_buffer": {
                    "max_inflight_groups": 8,
                    "max_buffered_groups": 16,
                    "max_dropped_groups_per_step": 10,
                    "min_groups_per_task": {"libero": 1, "robopaint": 1},
                    "max_groups_per_task": {"libero": 3, "robopaint": 3},
                    "max_inflight_per_task": {"libero": 4, "robopaint": 4},
                    "difficulty_sampler": {"enabled": True, "ema_alpha": 1.0},
                },
            }
        )
        ds = ConcatDataset([_DummyDataset(8, "libero"), _DummyDataset(8, "robopaint")])
        buf = RolloutBuffer(buf_cfg, ds)
        gid0, _ = buf.issue_group(0, "libero")
        gid1, _ = buf.issue_group(0, "robopaint")
        assert gid0 == 0 and gid1 == 1

        # Drive RolloutBufferWorker receive loop for exactly 2 items
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        worker.buffer = buf
        worker.reject_equal_reward = True
        worker.max_dropped_groups_per_step = 10
        worker.max_actor_accept_staleness = 4
        worker._payload_channels = [SimpleNamespace(name="payload_0", remove_key=_AsyncQueueChannel().remove_key)]

        class _TwoItemCh:
            def __init__(self, items):
                self._it = iter(items)

            def get(self, async_op=True):
                del async_op
                try:
                    val = next(self._it)
                except StopIteration:
                    val = StopAsyncIteration

                class _Waiter:
                    async def async_wait(self_inner):
                        if val is StopAsyncIteration:
                            raise asyncio.CancelledError
                        return val

                return _Waiter()

        with pytest.raises(asyncio.CancelledError):
            await worker._run_receive(_TwoItemCh([meta_g0, meta_g1]), _AsyncQueueChannel())

        metrics = buf.get_step_metrics()
        # Group 0 (libero [0,0,0,0,0,0,0,-0.1], task_rewards=[0]*8) dropped as equal_zero!
        assert metrics["dropped_equal_reward"] == 1
        assert metrics["dropped_equal_zero"] == 1
        assert metrics["dropped_equal_positive"] == 0
        assert buf._task_buffered("libero") == 0
        # Group 1 (robopaint) kept; binary pass rate uses task_rewards >= 0.5 -> 1.0 (not 0.5 from 0.45!)
        assert buf._task_buffered("robopaint") == 1
        assert metrics["ipw_unbiased_task_reward/robopaint"] == pytest.approx(
            sum(paint_raw) / len(paint_raw)
        )
        assert metrics["ipw_unbiased_pass_rate/robopaint"] == pytest.approx(1.0)
        # Difficulty sampler EMA on robopaint sample 0 recorded binary pass=1.0 (since all 8 task_rewards >= 0.5)
        paint_sampler = buf.task_samplers["robopaint"]
        paint_subtask = paint_sampler._idx_to_subtask[0]
        assert paint_sampler._task_ema[paint_subtask] == pytest.approx(1.0)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# P0-3: Real Hydra compose & validation of Base TP=4 + 176-GPU S1/S2/S3 YAMLs
# ---------------------------------------------------------------------------


def test_p0_3_hydra_compose_base_tp4_and_176gpu_configs(monkeypatch):
    """Hydra compose must verify:
    - train_qwen3.8_27b_rpent_async_base.yaml sets rollout.tensor_parallel_size == 4
      and leaves base SGLang / legacy Channel fields untouched;
    - all three *_176gpu.yaml configs pass validate_rpent_async_cfg + validate_session_server_cfg;
    - flat Megatron fusion/DDP keys & expandable_segments:False are active;
    - rpent_infra=channel_legacy falls back cleanly to legacy Channel path;
    - exact 176-GPU quotas, max_ready_buffer_factor=1.3, and Q3 flags hold.
    """
    import rlinf.config as config_mod
    from rlinf.agents.rpent.simulators import mixed_simulators
    from rlinf.runners.rpent_runner import validate_sim_pool_capacity
    from rlinf.workers.rollout.sglang_server_args import validate_sglang_config

    def _fake_placement(cfg, _cluster):
        tp = int(cfg.actor.model.tensor_model_parallel_size)
        cp = int(cfg.actor.model.context_parallel_size)
        pp = int(cfg.actor.model.pipeline_model_parallel_size)
        r_tp = int(cfg.rollout.tensor_parallel_size)
        return SimpleNamespace(
            is_collocated=True,
            is_disaggregated=False,
            placement_mode=SimpleNamespace(name="COLLOCATED"),
            actor_dp_size=128 // (tp * cp * pp),
            rollout_num_model_instances=128 // r_tp,
        )

    monkeypatch.setattr(config_mod, "Cluster", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(config_mod, "ModelParallelComponentPlacement", _fake_placement)

    with initialize_config_dir(version_base="1.1", config_dir=str(RPENT_CFG_DIR)):
        base_cfg = compose(config_name="train_qwen3.8_27b_rpent_async_base")
        assert base_cfg.rollout.tensor_parallel_size == 4
        assert base_cfg.tools.rpent.store_images_on_disk is True
        assert base_cfg.rollout.sglang.disable_overlap_schedule is True
        assert base_cfg.rollout.sglang.disable_fast_image_processor is True
        assert base_cfg.get("session_server", None) is None

        seven_pool_episodes = {
            "robouniverse": 368,
            "robolab": 152,
            "robotwin": 352,
            "maniskill": 304,
            "libero": 272,
            "metaworld": 192,
            "robopaint": 240,
        }
        expected_stages = [
            (
                "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu",
                80,
                False,
                None,
                {
                    "robolab": 12,
                    "maniskill": 8,
                    "libero": 18,
                    "metaworld": 12,
                    "robopaint": 16,
                },
                {
                    "robolab": 30,
                    "maniskill": 34,
                    "libero": 34,
                    "metaworld": 24,
                    "robopaint": 34,
                },
                {
                    "robolab": 520,
                    "maniskill": 400,
                    "libero": 432,
                    "metaworld": 288,
                    "robopaint": 408,
                },
                {
                    "robolab": 108,
                    "maniskill": 96,
                    "libero": 88,
                    "metaworld": 64,
                    "robopaint": 80,
                },
                2048,
            ),
            (
                "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_176gpu",
                130,
                True,
                0.15,
                {
                    "robouniverse": 10,
                    "robolab": 8,
                    "robotwin": 12,
                    "maniskill": 8,
                    "libero": 10,
                    "metaworld": 4,
                    "robopaint": 8,
                },
                {
                    "robouniverse": 36,
                    "robolab": 20,
                    "robotwin": 36,
                    "maniskill": 18,
                    "libero": 20,
                    "metaworld": 10,
                    "robopaint": 18,
                },
                seven_pool_episodes,
                {
                    "robouniverse": 96,
                    "robolab": 56,
                    "robotwin": 80,
                    "maniskill": 72,
                    "libero": 64,
                    "metaworld": 42,
                    "robopaint": 52,
                },
                1880,
            ),
            (
                "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_176gpu",
                150,
                True,
                0.30,
                {
                    "robouniverse": 10,
                    "robolab": 8,
                    "robotwin": 12,
                    "maniskill": 8,
                    "libero": 10,
                    "metaworld": 4,
                    "robopaint": 8,
                },
                {
                    "robouniverse": 36,
                    "robolab": 22,
                    "robotwin": 36,
                    "maniskill": 18,
                    "libero": 20,
                    "metaworld": 10,
                    "robopaint": 18,
                },
                seven_pool_episodes,
                {
                    "robouniverse": 96,
                    "robolab": 56,
                    "robotwin": 80,
                    "maniskill": 72,
                    "libero": 64,
                    "metaworld": 42,
                    "robopaint": 52,
                },
                1880,
            ),
        ]

        for (
            cfg_name,
            max_steps,
            sampler_enabled,
            mastered_weight,
            exp_min,
            exp_max,
            exp_episodes,
            exp_buf,
            total_episodes,
        ) in expected_stages:
            cfg = compose(config_name=cfg_name)
            validate_rpent_async_cfg(cfg)
            validate_session_server_cfg(cfg)
            validate_sglang_config(
                cfg.rollout.sglang, session_server_enabled=cfg.session_server.enable
            )

            assert cfg.runner.max_steps == max_steps
            assert cfg.data.rollout_batch_size == 128
            assert cfg.rollout_buffer.max_inflight_groups is None
            assert not cfg.rollout_buffer.get("max_inflight_per_task")
            assert cfg.rollout_buffer.max_buffered_groups == 512
            assert cfg.rollout_buffer.max_ready_buffer_factor == pytest.approx(1.3)
            assert cfg.rollout_buffer.get("max_inflight_episodes") is None
            assert not cfg.rollout_buffer.get("max_inflight_episodes_per_task")
            assert cfg.rollout_buffer.difficulty_sampler.enabled is sampler_enabled
            if mastered_weight is not None:
                assert cfg.rollout_buffer.difficulty_sampler.mastered_weight == pytest.approx(
                    mastered_weight
                )
            assert dict(cfg.rollout_buffer.min_groups_per_task) == exp_min
            assert dict(cfg.rollout_buffer.max_groups_per_task) == exp_max
            assert dict(cfg.rollout_buffer.max_buffered_per_task) == exp_buf
            assert sum(exp_episodes.values()) == total_episodes
            assert sum(exp_buf.values()) <= 512
            assert sum(exp_max.values()) >= 128
            sims = mixed_simulators(cfg)
            ds = ConcatDataset([_DummyDataset(128, name) for name in sims])
            buf = RolloutBuffer(cfg, ds)
            assert not buf.max_inflight_per_task
            assert buf.max_inflight_episodes_per_task == exp_episodes
            for env_name, episodes in exp_episodes.items():
                assert int(cfg.env.rpent[env_name].sampling_episodes) == episodes
                assert int(cfg.env.rpent[env_name].rollout_episodes) == exp_min[env_name] * 8

            # P0-3 flat Megatron fusion/DDP keys & CUDA 13 allocator fix
            assert cfg.actor.model.get("override_transformer_config", None) is None
            assert cfg.actor.model.get("override_ddp_config", None) is None
            assert cfg.actor.model.persist_layer_norm is True
            assert cfg.actor.model.bias_activation_fusion is True
            assert cfg.actor.model.bias_dropout_fusion is True
            assert cfg.actor.model.masked_softmax_fusion is True
            assert cfg.actor.model.apply_rope_fusion is False
            assert cfg.actor.model.gradient_accumulation_fusion is True
            assert cfg.actor.model.attention_backend == "fused"
            assert cfg.actor.optim.overlap_grad_reduce is True
            assert cfg.actor.optim.overlap_param_gather is True
            assert cfg.actor.optim.optimizer_enable_pin is True
            assert cfg.actor.megatron.ddp_pad_buckets_for_high_nccl_busbw is True
            assert cfg.actor.env_vars.PYTORCH_ALLOC_CONF == "expandable_segments:True"
            assert (
                cfg.actor.env_vars.PYTORCH_CUDA_ALLOC_CONF == "expandable_segments:True"
            )
            assert cfg.runner.logprob_max_tokens_per_mbs == 65536
            assert cfg.actor.env_vars.CUDNN_FRONTEND_CUDART_LIB_NAME == "libcudart.so.13"
            assert cfg.actor.env_vars.NCCL_NVLS_ENABLE == "0"

            # SessionServer + TP=4 + per-trajectory early close flags
            assert cfg.rollout.tensor_parallel_size == 4
            assert cfg.session_server.enable is True
            assert cfg.session_server.num_servers == 16
            assert cfg.session_server.fold_continuous_turns is True
            assert cfg.session_server.verify_assembly is False
            assert cfg.session_server.early_close_trajectories is True
            assert cfg.session_server.notify_trajectory_finished is True

            # Verify 8-node 63-GPU (2,106w) physical pool capacity passes validate_sim_pool_capacity
            if "robouniverse" in sims:
                phys_workers_2106 = {
                    "robouniverse": 384,
                    "robolab": 160,
                    "robotwin": 370,
                    "maniskill": 390,
                    "libero": 310,
                    "metaworld": 246,
                    "robopaint": 246,
                }
                ep_by_url = {
                    spec.endpoint: phys_workers_2106[name]
                    for name, spec in sims.items()
                }
                statuses = validate_sim_pool_capacity(
                    simulators=sims,
                    default_endpoint=None,
                    sampling_groups=sum(spec.sampling_groups for spec in sims.values()),
                    group_size=8,
                    num_agent_workers=128,
                    episodes_per_worker=None,
                    fetch_health=lambda url: {
                        "ok": True,
                        "workers_total": ep_by_url[url],
                        "workers_idle": ep_by_url[url],
                        "active_sessions": 0,
                    },
                )
                assert statuses["robouniverse"]["required"] == 368
                assert statuses["robolab"]["required"] == 152

        # Omitted notification flags should also follow the pool budgets.
        defaults = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_176gpu",
            overrides=[
                "~session_server.early_close_trajectories",
                "~session_server.notify_trajectory_finished",
            ],
        )
        validate_rpent_async_cfg(defaults)
        validate_session_server_cfg(defaults)
        assert defaults.session_server.early_close_trajectories
        assert defaults.session_server.notify_trajectory_finished

        # 1-flag fallback to legacy Channel path
        monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        legacy_cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu",
            overrides=["rpent_infra=channel_legacy"],
        )
        validate_rpent_async_cfg(legacy_cfg)
        assert legacy_cfg.get("session_server", None) is None
        assert legacy_cfg.tools.rpent.store_images_on_disk is True
        assert legacy_cfg.rollout.tensor_parallel_size == 4
        assert legacy_cfg.actor.model.attention_backend == "auto"
        for role in (legacy_cfg.rollout, legacy_cfg.agentloop, legacy_cfg.actor):
            resolved_env = OmegaConf.to_container(role.env_vars, resolve=True)
            assert resolved_env["PYTORCH_ALLOC_CONF"] == "expandable_segments:False"
            assert (
                resolved_env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"
            )
            assert resolved_env["NCCL_NVLS_ENABLE"] == "0"

        # 160gpu_session_mtp also uses flat Megatron model/optim keys & cu13 runtime hardening
        cfg_160 = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_5env_160gpu_session_mtp"
        )
        assert cfg_160.actor.model.get("override_transformer_config", None) is None
        assert cfg_160.actor.model.get("override_ddp_config", None) is None
        assert cfg_160.actor.model.attention_backend == "fused"
        assert cfg_160.actor.model.bias_dropout_fusion is True
        assert cfg_160.actor.optim.overlap_grad_reduce is True
        assert cfg_160.actor.optim.overlap_param_gather is True
        for role in (
            cfg_160.rollout,
            cfg_160.agentloop,
            cfg_160.session_server,
            cfg_160.actor,
        ):
            resolved_160 = OmegaConf.to_container(role.env_vars, resolve=True)
            assert resolved_160["PYTORCH_ALLOC_CONF"] == "expandable_segments:False"
            assert (
                resolved_160["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False"
            )
            assert resolved_160["CUDNN_FRONTEND_CUDART_LIB_NAME"] == "libcudart.so.13"
            assert resolved_160["NCCL_NVLS_ENABLE"] == "0"
            assert resolved_160["RLINF_PATH_ENV_MERGE_MODE"] == "override"


def test_env_inheritance_never_falls_back_to_reason_or_system_cuda(monkeypatch):
    """Exported RPENT_PATH / CUDA_HOME / LD_LIBRARY_PATH must propagate to all Ray
    worker env_vars under BOTH sgl0522_session_mtp and channel_legacy fallback,
    never silently falling back to /opt/venv/reason or /usr/local/cuda.
    """
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    cfg_dir = Path(__file__).parents[2] / "examples/agent/rpent/config"
    custom_path = "/dev/shm/rpent_h100/envs/rlinf_sgl0522/bin:/dev/shm/rpent_h100/envs/cuda13_home/bin:/usr/bin:/bin"
    custom_cuda = "/dev/shm/rpent_h100/envs/cuda13_home"
    custom_ld = "/dev/shm/rpent_h100/envs/cuda13_home/lib64:/dev/shm/rpent_h100/envs/cu13_cudnn/lib"

    monkeypatch.setenv("RPENT_PATH", custom_path)
    monkeypatch.setenv("CUDA_HOME", custom_cuda)
    monkeypatch.setenv("RPENT_LD_LIBRARY_PATH", custom_ld)

    with initialize_config_dir(config_dir=str(cfg_dir), version_base="1.1"):
        for cfg_name, overrides in (
            ("train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu", []),
            (
                "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu",
                ["rpent_infra=channel_legacy"],
            ),
            ("train_qwen3.8_27b_rpent_async_grpo_stage1_5env_160gpu_session_mtp", []),
        ):
            cfg = compose(config_name=cfg_name, overrides=overrides)
            roles = [cfg.agentloop, cfg.rollout, cfg.actor]
            if cfg.get("session_server", None) is not None:
                roles.append(cfg.session_server)
            for role in roles:
                resolved = OmegaConf.to_container(role.env_vars, resolve=True)
                assert resolved["PATH"] == custom_path
                assert "/opt/venv/reason" not in resolved["PATH"]
                assert "/usr/local/cuda" not in resolved["PATH"]
                assert resolved["CUDA_HOME"] == custom_cuda
                assert "/usr/local/cuda" not in resolved["CUDA_HOME"]
                assert resolved["LD_LIBRARY_PATH"] == custom_ld

        # When only LD_LIBRARY_PATH (not RPENT_LD_LIBRARY_PATH) is exported,
        # sgl0522_session_mtp, channel_legacy, and 160gpu_session_mtp must preserve LD_LIBRARY_PATH.
        monkeypatch.delenv("RPENT_LD_LIBRARY_PATH", raising=False)
        monkeypatch.setenv("LD_LIBRARY_PATH", custom_ld)
        for cfg_name, overrides in (
            ("train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu", []),
            (
                "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu",
                ["rpent_infra=channel_legacy"],
            ),
            ("train_qwen3.8_27b_rpent_async_grpo_stage1_5env_160gpu_session_mtp", []),
        ):
            cfg = compose(config_name=cfg_name, overrides=overrides)
            roles = [cfg.agentloop, cfg.rollout, cfg.actor]
            if cfg.get("session_server", None) is not None:
                roles.append(cfg.session_server)
            for role in roles:
                resolved = OmegaConf.to_container(role.env_vars, resolve=True)
                assert resolved["LD_LIBRARY_PATH"] == custom_ld


# ---------------------------------------------------------------------------
# P0-4: recompute_logprobs DP balance equal_size=True, pad_rows=True + slice
# ---------------------------------------------------------------------------


def _p0_4_worker(rank: int, world_size: int, init_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        dp_group = dist.group.WORLD
        # Skewed lengths across 2 DP ranks:
        #   rank 0 has 1 huge row (len=9000) and 4 short rows (len=200) -> 5 rows
        #   rank 1 has 4 huge rows (len=9000) -> 4 rows (total_real=9, odd!)
        # With max_tokens_per_mbs=10000:
        #   Unbalanced/equal_size=False can assign e.g. 2 rows to rank 1 and 7 to rank 0,
        #   or 1 huge row to rank A while rank B needs 3 microbatches -> len < k AssertionError!
        # With equal_size=True, pad_rows=True, divisor=1:
        #   rank 0 gets 5 real rows, rank 1 gets 4 real rows + 1 dummy row (5 rows each),
        #   get_iterator_dynamic(..., same_micro_num_in_dp=True) ALWAYS succeeds, and
        #   tail-slicing recomputed[:len(plan.partitions[rank])] + unbalance_dynamic_row_tensors
        #   matches per-row reference bit-for-bit!
        if rank == 0:
            lens = [9000, 200, 200, 200, 200]
        else:
            lens = [9000, 9000, 9000, 9000]

        batch = {
            "input_ids": [
                torch.full((n,), rank * 100 + i + 1, dtype=torch.long)
                for i, n in enumerate(lens)
            ],
            "response_mask": [torch.ones(n, dtype=torch.bool) for n in lens],
            "prompt_lengths": torch.tensor([n // 2 for n in lens], dtype=torch.long),
            "response_lengths": torch.tensor(
                [n - n // 2 for n in lens], dtype=torch.long
            ),
        }

        # Deterministic per-row "forward" function: row_out[t] = float(input_ids[t]) * 0.25 + t * 1e-4
        def _fake_forward_row(ids: torch.Tensor) -> torch.Tensor:
            idx = torch.arange(len(ids), dtype=torch.float32)
            return ids.float() * 0.25 + idx * 1e-4

        ref_outputs = [_fake_forward_row(row) for row in batch["input_ids"]]

        # First prove why old equal_size=False, pad_rows=False triggers AssertionError in
        # get_iterator_dynamic on an extreme skew (1 huge row on rank 0 vs 4 medium rows on rank 1):
        from rlinf.utils.data_iter_utils import (
            get_seqlen_balanced_partitions,
            get_seqlen_BFD_partitions,
        )

        skew_lens = [12000] if rank == 0 else [6100, 6100]
        skew_batch = {
            "input_ids": [torch.ones(n, dtype=torch.long) for n in skew_lens],
            "response_mask": [torch.ones(n, dtype=torch.bool) for n in skew_lens],
            "prompt_lengths": torch.tensor([1] * len(skew_lens), dtype=torch.long),
            "response_lengths": torch.tensor(
                [n - 1 for n in skew_lens], dtype=torch.long
            ),
        }
        old_bal, _ = balance_dynamic_actor_batch(
            skew_batch,
            dp_group,
            balance_by_flops=True,
            equal_size=False,
            divisor=1,
            pad_rows=False,
            return_plan=True,
        )
        old_seq_lens = [len(r) for r in old_bal["input_ids"]]
        local_mbs = torch.tensor(
            [len(get_seqlen_BFD_partitions(old_seq_lens, 12000))], dtype=torch.int64
        )
        dist.all_reduce(local_mbs, op=dist.ReduceOp.MAX, group=dp_group)
        global_mbs = int(local_mbs.item())
        crashed = torch.tensor(0, dtype=torch.int32)
        try:
            get_seqlen_balanced_partitions(
                seqlen_list=old_seq_lens,
                k_partitions=global_mbs,
                equal_size=False,
            )
        except AssertionError:
            crashed.fill_(1)
        dist.all_reduce(crashed, op=dist.ReduceOp.MAX, group=dp_group)
        assert crashed.item() == 1, (
            "Expected old equal_size=False, pad_rows=False to trigger AssertionError "
            "(len(seqlen_list) < k_partitions)"
        )

        # Now test the P0-4 fix on BOTH the odd-count batch AND the extreme skew batch!
        for test_batch, expected in (
            (batch, ref_outputs),
            (skew_batch, [_fake_forward_row(r) for r in skew_batch["input_ids"]]),
        ):
            balanced, plan = balance_dynamic_actor_batch(
                test_batch,
                dp_group,
                balance_by_flops=True,
                equal_size=True,
                divisor=1,
                pad_rows=True,
                return_plan=True,
            )
            # Both DP ranks must have identical row counts after padding
            local_n = torch.tensor(len(balanced["input_ids"]), dtype=torch.int64)
            counts = [torch.zeros_like(local_n) for _ in range(world_size)]
            dist.all_gather(counts, local_n, group=dp_group)
            assert len({c.item() for c in counts}) == 1

            # Dynamic microbatch packing with same_micro_num_in_dp=True MUST succeed
            mb_iter, dbs_indices, _num_mbs = get_iterator_dynamic(
                balanced,
                max_tokens_per_mbs=12000,
                dp_group=dp_group,
                same_micro_num_in_dp=True,
                seq_len_effective=torch.tensor(
                    [len(r) for r in balanced["input_ids"]], dtype=torch.long
                ),
            )
            packed_outs = []
            for mb in mb_iter:
                packed_outs.extend(_fake_forward_row(r) for r in mb["input_ids"])
            flat_idx = sum(dbs_indices, [])
            recomputed = [None] * len(packed_outs)
            for orig_i, row_out in zip(flat_idx, packed_outs, strict=True):
                recomputed[orig_i] = row_out

            # P0-4 tail slice before unbalance
            recomputed = recomputed[: len(plan.partitions[rank])]
            restored = unbalance_dynamic_row_tensors(recomputed, plan, dp_group)

            assert len(restored) == len(expected)
            for got_row, exp_row in zip(restored, expected, strict=True):
                assert torch.equal(got_row, exp_row)
    finally:
        dist.destroy_process_group()


def test_p0_4_recompute_logprobs_dp_balance_equal_size_pad_and_slice(tmp_path):
    """Multi-rank Gloo verification that equal_size=True, pad_rows=True + tail slice
    eliminates the get_iterator_dynamic AssertionError and restores logprobs bit-for-bit.
    """
    init_file = str(tmp_path / "p0_4_gloo_init")
    mp.spawn(_p0_4_worker, args=(2, init_file), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# Component 2: RolloutBuffer fast-pool stockpiling brake (max_ready_buffer_factor)
# ---------------------------------------------------------------------------


def _make_two_task_buffer(
    *,
    factor: float | None = 1.3,
    fast_max: int = 10,
    slow_min: int = 4,
    slow_max: int = 10,
) -> RolloutBuffer:
    cfg_dict = {
        "data": {"rollout_batch_size": 16, "shuffle": False, "num_workers": 0},
        "algorithm": {"group_size": 8},
        "rollout_buffer": {
            "max_inflight_groups": 32,
            "max_buffered_groups": 64,
            "min_groups_per_task": {"fast": 4, "slow": slow_min},
            "max_groups_per_task": {"fast": fast_max, "slow": slow_max},
            "max_inflight_per_task": {"fast": 16, "slow": 16},
            "max_buffered_per_task": {"fast": 40, "slow": 40},
        },
    }
    if factor is not None:
        cfg_dict["rollout_buffer"]["max_ready_buffer_factor"] = factor
    ds = ConcatDataset([_DummyDataset(32, "fast"), _DummyDataset(32, "slow")])
    return RolloutBuffer(OmegaConf.create(cfg_dict), ds)


def _complete_group(buf: RolloutBuffer, gid: int, task_name: str) -> None:
    meta = GroupMetadata(
        group_id=gid,
        task_name=task_name,
        rewards=[1.0, 0.0] * 4,
        task_rewards=[1.0, 0.0] * 4,
        earliest_version=0,
        completion_version=0,
        num_gen_tokens=16,
        num_generate_calls=8,
    )
    buf.record_result(None, meta)


def test_rollout_buffer_ready_brake_stops_fast_pool_without_blocking_slow_or_release():
    """Fast pool runs at full inflight while buf < ceil(1.3 * max_grp), brakes immediately
    once buf >= ceil(1.3 * max_grp), and never blocks slow pool inflight or can_release().
    """
    buf = _make_two_task_buffer(factor=1.3, fast_max=10, slow_min=4, slow_max=10)
    assert buf.max_ready_buffer_factor == pytest.approx(1.3)
    brake_threshold = math.ceil(10 * 1.3)  # 13

    # Satisfy slow pool's inflight cap partially and fill fast pool to 12 ready (< 13)
    for i in range(brake_threshold - 1):
        gid, _ = buf.issue_group(i, "fast")
        _complete_group(buf, gid, "fast")
    assert buf._task_buffered("fast") == 12

    # Satisfy slow pool's floor in-flight (4) + fill slow up to its inflight cap (16)
    slow_gids = []
    for i in range(16):
        gid, _ = buf.issue_group(i, "slow")
        slow_gids.append(gid)

    # With fast at buf=12 (< 13) and slow at inflight=16 (capped), fast MUST still be admitted
    # up to its full inflight cap!
    chosen, reason = buf.select_next_task()
    assert chosen == "fast"
    assert reason is None
    extra_fast_gid, _ = buf.issue_group(99, "fast")

    # Complete that fast group so buf("fast") == 13 == ceil(1.3 * 10) -> BRAKE ENGAGES!
    _complete_group(buf, extra_fast_gid, "fast")
    assert buf._task_buffered("fast") == brake_threshold

    # Fast must now be blocked by buffer brake (slow is still at inflight=16 cap)
    chosen, reason = buf.select_next_task()
    assert chosen is None
    assert reason == "buffer_full"

    # Complete 1 slow group -> slow inflight drops to 15 (< 16), slow MUST be admitted immediately!
    _complete_group(buf, slow_gids[0], "slow")
    chosen, reason = buf.select_next_task()
    assert chosen == "slow"
    assert reason is None

    # Complete 3 more slow groups so slow reaches min=4 (capped total = 10 + 4 = 14 < 16),
    # then 2 more so capped total = 10 + 6 = 16 == rollout_batch_size -> can_release() is True!
    for gid in slow_gids[1:4]:
        _complete_group(buf, gid, "slow")
    assert buf.can_release() is False
    for gid in slow_gids[4:6]:
        _complete_group(buf, gid, "slow")
    assert buf.can_release() is True
    released = buf.release_groups()
    assert len(released) == 16
    # After release, fast buffer dropped (10 taken -> 3 remaining < 13), so fast unbrakes!
    assert buf._task_buffered("fast") == brake_threshold - 10
    chosen_after, reason_after = buf.select_next_task()
    assert chosen_after is not None and reason_after is None


def test_rollout_buffer_ready_brake_avoids_ieee754_over_ceil():
    """IEEE 754 float noise (e.g. 50 * 1.1 == 55.00000000000001) must brake at 55, not 56."""
    cfg = OmegaConf.create(
        {
            "data": {"rollout_batch_size": 60, "shuffle": False, "num_workers": 0},
            "algorithm": {"group_size": 8},
            "rollout_buffer": {
                "max_inflight_groups": 120,
                "max_buffered_groups": 200,
                "max_ready_buffer_factor": 1.1,
                "min_groups_per_task": {"fast": 10, "slow": 10},
                "max_groups_per_task": {"fast": 50, "slow": 50},
                "max_inflight_per_task": {"fast": 60, "slow": 60},
                "max_buffered_per_task": {"fast": 100, "slow": 100},
            },
        }
    )
    ds = ConcatDataset([_DummyDataset(120, "fast"), _DummyDataset(120, "slow")])
    buf = RolloutBuffer(cfg, ds)
    for i in range(60):
        buf.issue_group(i, "slow")
    for i in range(54):
        gid, _ = buf.issue_group(i, "fast")
        _complete_group(buf, gid, "fast")
    # At 54 (< 55), fast is still admissible
    chosen, reason = buf.select_next_task()
    assert chosen == "fast" and reason is None
    gid55, _ = buf.issue_group(54, "fast")
    _complete_group(buf, gid55, "fast")
    # At 55 == exact ceil(50 * 1.1), fast must brake (not allow a 56th group)
    chosen, reason = buf.select_next_task()
    assert chosen is None and reason == "buffer_full"


@pytest.mark.parametrize("bad_factor", [0.99, 0.0, -1.5, float("nan"), float("inf"), True])
def test_rollout_buffer_ready_brake_validation_rejects_invalid_factors(
    bad_factor, monkeypatch
):
    with pytest.raises(ValueError, match="max_ready_buffer_factor"):
        _make_two_task_buffer(factor=bad_factor)

    # Also verify _validate_async_agent_cfg rejects bad factor
    import rlinf.config as config_mod

    monkeypatch.setattr(config_mod, "version", lambda _pkg: "0.5.22")
    placement = SimpleNamespace(
        is_disaggregated=False,
        is_collocated=True,
        placement_mode=SimpleNamespace(name="COLLOCATED"),
        rollout_num_model_instances=1,
        actor_dp_size=1,
    )
    cfg = OmegaConf.create(
        {
            "runner": {"max_steps": 10},
            "data": {"rollout_batch_size": 4},
            "algorithm": {"group_size": 8, "recompute_logprobs": True},
            "actor": {
                "training_backend": "megatron",
                "offload_weight": True,
                "offload_grad": True,
                "offload_optimizer": True,
            },
            "rollout": {
                "rollout_backend": "sglang",
                "pause_mode": "retract",
                "max_running_requests": 16,
                "sglang": {"backend_type": "server"},
            },
            "agentloop": {"task_name": "rpent", "max_actor_accept_staleness": 4},
            "rollout_buffer": {
                "max_inflight_groups": 8,
                "max_buffered_groups": 16,
                "max_dropped_groups_per_step": 10,
                "max_ready_buffer_factor": bad_factor,
            },
        }
    )
    with pytest.raises(ValueError, match="max_ready_buffer_factor"):
        _validate_async_agent_cfg(cfg, placement)


# ---------------------------------------------------------------------------
# P2: 27B M4 MFU config.json parsing & multi-minibatch token aggregation
# ---------------------------------------------------------------------------


def test_p2_m4_mfu_resolves_27b_hf_config_and_sums_minibatches(tmp_path):
    """AsyncAgentRunner._resolve_mfu_model_dims must parse text_config from config.json
    when mbridge=True leaves actor.model without explicit num_layers/hidden_size.
    """
    hf_dir = tmp_path / "Qwen3.8-27B"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5",
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "num_hidden_layers": 64,
                    "hidden_size": 5120,
                    "intermediate_size": 17408,
                    "vocab_size": 248320,
                    "num_attention_heads": 24,
                    "num_key_value_heads": 4,
                    "head_dim": 256,
                    "full_attention_interval": 4,
                },
            }
        ),
        encoding="utf-8",
    )

    runner = AsyncAgentRunner.__new__(AsyncAgentRunner)
    runner.cfg = OmegaConf.create(
        {
            "rollout": {"model": {"model_path": str(hf_dir)}},
            "actor": {"model": {"model_type": "qwen3_5"}},
        }
    )
    dims = runner._resolve_mfu_model_dims()
    assert dims == (64, 5120, 17408, 248320, 24, 4, 256, True, 16)
    # Cached on second call even if file disappears
    (hf_dir / "config.json").unlink()
    assert runner._resolve_mfu_model_dims() == dims

    # Verify AsyncAgentRunner sums tokens & computes MFU across ALL n_minibatches
    actor_training_metrics = [
        {
            "actor/train_total_tokens": 120_000.0,
            "actor/train_quad_seqlen_sum": 1.2e9,
            "actor/train_resp_tokens": 12_000.0,
            "actor/phase/fwd_bwd_s": 10.0,
        },
        {
            "actor/train_total_tokens": 180_000.0,
            "actor/train_quad_seqlen_sum": 1.8e9,
            "actor/train_resp_tokens": 18_000.0,
            "actor/phase/fwd_bwd_s": 15.0,
        },
    ]
    total_toks, quad_sum, resp_toks = AsyncAgentRunner._sum_train_token_stats(
        actor_training_metrics
    )
    assert total_toks == pytest.approx(300_000.0)
    assert quad_sum == pytest.approx(3.0e9)
    assert resp_toks == pytest.approx(30_000.0)
    mfu_both = AsyncAgentRunner._compute_train_mfu_metrics(
        mfu_dims=dims,
        actor_training_metrics=actor_training_metrics,
        total_train_toks=total_toks,
        quad_seqlen_sum=quad_sum,
        resp_toks=resp_toks,
        actor_gpus=16,
        train_s=40.0,
    )
    mfu_last_only = AsyncAgentRunner._compute_train_mfu_metrics(
        mfu_dims=dims,
        actor_training_metrics=[actor_training_metrics[-1]],
        total_train_toks=180_000.0,
        quad_seqlen_sum=1.8e9,
        resp_toks=18_000.0,
        actor_gpus=16,
        train_s=40.0,
    )
    # Summing both minibatches yields exactly 300k/180k = 5/3x higher total MFU than [-1] only
    assert mfu_both["m4/train_mfu_total"] == pytest.approx(
        mfu_last_only["m4/train_mfu_total"] * (300_000.0 / 180_000.0)
    )
    assert mfu_both["m4/train_mfu_fwd_bwd"] > 0.0


def test_p0_2_session_server_leaves_task_rewards_none_for_legacy_callers():
    """When callers omit task_reward, GroupMetadata.task_rewards must remain None."""

    async def _run():
        from rlinf.workers.rollout.session_server.turns import TurnRecord

        server = object.__new__(SessionServerWorker)
        server._cfg = OmegaConf.create(
            {
                "algorithm": {"group_size": 2, "loss_scales": []},
                "rollout": {"record_token_weight_versions": False},
            }
        )
        server._expected_group_size = 2
        server._verify_assembly = False
        server._notify_trajectory_finished = False
        server._payload_put_timeout_s = 10.0
        server._groups = {}
        server._sessions = {}
        server._reported_groups = {}
        server._reported_sessions = {}
        server._next_payload_shard = 0
        server._metrics = {
            "session_server/prefix_continuous": 0,
            "session_server/prefix_underreported": 0,
            "session_server/prefix_rewritten": 0,
        }
        out_ch = _AsyncQueueChannel()
        server._agent_output_channel = out_ch

        class _FakeWriter:
            num_shards = 1

            async def put(self, shard, group_id, part, await_completion=True, weight=0):
                del shard, group_id, part, await_completion, weight
                return True

            def channel_for(self, shard):
                return SimpleNamespace(name=f"payload_{shard}")

        server._payload_writer = _FakeWriter()
        sids = []
        for idx in range(2):
            resp = await server._create_session(
                {
                    "group_id": 99,
                    "traj_index": idx,
                    "group_size": 2,
                    "task_name": "legacy",
                }
            )
            sid = json.loads(resp.body)["session_id"]
            sids.append(sid)
            server._sessions[sid].turns.append(
                TurnRecord(input_len=2, output_len=1, stopped_normally=True)
            )
            await server._close_session(
                sid, {"kept_lens": {"0": 1}, "is_end": {"0": True}}
            )

        await server._reward(sids[0], {"reward": 1.0})
        await server._reward(sids[1], {"reward": 0.0})
        assert len(out_ch.items) == 1
        meta: GroupMetadata = out_ch.items[0]
        assert meta.rewards == [1.0, 0.0]
        assert meta.task_rewards is None

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Per-trajectory early close + TrajectoryFinished + max_inflight_episodes_per_task
# ---------------------------------------------------------------------------


def _make_fake_session_server(
    *, group_size: int = 8, notify_trajectory_finished: bool = True
) -> tuple[SessionServerWorker, _AsyncQueueChannel, list[PayloadPart]]:
    server = object.__new__(SessionServerWorker)
    server._cfg = OmegaConf.create(
        {
            "algorithm": {"group_size": group_size, "loss_scales": []},
            "rollout": {"record_token_weight_versions": False},
        }
    )
    server._expected_group_size = group_size
    server._verify_assembly = False
    server._notify_trajectory_finished = notify_trajectory_finished
    server._payload_put_timeout_s = 10.0
    server._groups = {}
    server._sessions = {}
    server._reported_groups = {}
    server._reported_sessions = {}
    server._next_payload_shard = 0
    server._metrics = {
        "session_server/prefix_continuous": 0,
        "session_server/prefix_underreported": 0,
        "session_server/prefix_rewritten": 0,
        "session_server/payload_write_failed": 0,
    }
    out_ch = _AsyncQueueChannel()
    server._agent_output_channel = out_ch
    written_parts: list[PayloadPart] = []

    class _RecordingWriter:
        num_shards = 1

        async def put(self, shard, group_id, part, await_completion=True, weight=0):
            del shard, group_id, await_completion, weight
            written_parts.append(part)
            return True

        async def remove_key(self, shard, group_id):
            del shard, group_id
            return None

        def channel_for(self, shard):
            return SimpleNamespace(name=f"payload_{shard}")

    server._payload_writer = _RecordingWriter()
    return server, out_ch, written_parts


def _make_single_item_drain_channel(items: list):
    class _DrainCh:
        def __init__(self, seq):
            self._it = iter(seq)

        def get(self, async_op=True):
            del async_op
            try:
                val = next(self._it)
            except StopIteration:
                val = StopAsyncIteration

            class _Waiter:
                async def async_wait(self_inner):
                    if val is StopAsyncIteration:
                        raise asyncio.CancelledError
                    return val

            return _Waiter()

    return _DrainCh(items)


def test_early_close_notify_trajectory_finished_wakes_admission_under_per_task_episode_cap():
    """With early_close_trajectories + notify_trajectory_finished + max_inflight_episodes_per_task,
    closing clean trajectories immediately emits TrajectoryFinished, decrements active_episodes,
    and wakes select_next_task() to admit a new group without waiting for sibling stragglers.
    """
    from rlinf.data.schema.reasoning_results import TrajectoryFinished
    from rlinf.workers.rollout.session_server.turns import TurnRecord

    async def _run():
        buf_cfg = OmegaConf.create(
            {
                "data": {"rollout_batch_size": 4, "shuffle": False, "num_workers": 0},
                "algorithm": {"group_size": 8},
                "rollout_buffer": {
                    "max_inflight_groups": 8,
                    "max_buffered_groups": 16,
                    "max_dropped_groups_per_step": 10,
                    "min_groups_per_task": {"robouniverse": 2},
                    "max_groups_per_task": {"robouniverse": 4},
                    "max_inflight_per_task": {"robouniverse": 4},
                    "max_inflight_episodes_per_task": {"robouniverse": 16},
                    "max_buffered_per_task": {"robouniverse": 8},
                },
            }
        )
        ds = ConcatDataset([_DummyDataset(16, "robouniverse")])
        buf = RolloutBuffer(buf_cfg, ds)
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        worker.buffer = buf
        worker.reject_equal_reward = False
        worker.max_dropped_groups_per_step = 10
        worker.max_actor_accept_staleness = None
        worker._payload_channels = []

        server, out_ch, _ = _make_fake_session_server(
            group_size=8, notify_trajectory_finished=True
        )

        # Issue 2 groups -> 16 active episodes == max_inflight_episodes_per_task["robouniverse"]
        gid0, _ = buf.issue_group(0, "robouniverse")
        gid1, _ = buf.issue_group(1, "robouniverse")
        assert buf._task_inflight("robouniverse") == 2
        assert buf._task_active_episodes("robouniverse") == 16
        # Group cap (4) still has room, but episode cap (16) blocks a 3rd group!
        assert buf.select_next_task() == (None, "episode_limit")

        # Create 8 sessions for each of gid0 and gid1
        sids: dict[int, list[str]] = {gid0: [], gid1: []}
        for gid in (gid0, gid1):
            for tidx in range(8):
                resp = await server._create_session(
                    {
                        "group_id": gid,
                        "traj_index": tidx,
                        "group_size": 8,
                        "task_name": "robouniverse",
                    }
                )
                sid = json.loads(resp.body)["session_id"]
                server._sessions[sid].turns.append(
                    TurnRecord(input_len=2, output_len=1, stopped_normally=True)
                )
                sids[gid].append(sid)

        # Close 4 clean trajectories in gid0 and 4 in gid1 while 4 stragglers keep running in each
        for gid in (gid0, gid1):
            for tidx in range(4):
                close_resp = await server._close_session(
                    sids[gid][tidx],
                    {
                        "kept_lens": {"0": 1},
                        "is_end": {"0": True},
                        "verdict": {"extra_fields_train": {"idx_to_sub_traj": [0]}},
                    },
                )
                assert close_resp.status_code == 200
                rew_resp = await server._reward(
                    sids[gid][tidx], {"reward": 1.0, "task_reward": 1.0}
                )
                assert json.loads(rew_resp.body)["group_complete"] is False

        assert len(out_ch.items) == 8
        assert all(isinstance(it, TrajectoryFinished) for it in out_ch.items)

        # Clear admission event and drain the 8 TrajectoryFinished events through _run_receive
        buf._admission_event.clear()
        with pytest.raises(asyncio.CancelledError):
            await worker._run_receive(
                _make_single_item_drain_channel(list(out_ch.items)),
                _AsyncQueueChannel(),
            )
        assert buf._admission_event.is_set()
        assert buf._task_inflight("robouniverse") == 2
        assert buf._task_active_episodes("robouniverse") == 8

        # Admission unblocks immediately even though neither gid0 nor gid1 finished all 8 trajs!
        assert buf.select_next_task() == ("robouniverse", None)
        gid2, _ = buf.issue_group(2, "robouniverse")
        assert gid2 == 2
        assert buf._task_inflight("robouniverse") == 3
        assert buf._task_active_episodes("robouniverse") == 16
        assert buf.select_next_task() == (None, "episode_limit")

        # Finish remaining 4 stragglers of gid0 -> GroupMetadata arrives, active_episodes stays exact (12)
        out_ch.items.clear()
        for tidx in range(4, 8):
            await server._close_session(
                sids[gid0][tidx],
                {
                    "kept_lens": {"0": 1},
                    "is_end": {"0": True},
                    "verdict": {"extra_fields_train": {"idx_to_sub_traj": [0]}},
                },
            )
            rew_resp = await server._reward(
                sids[gid0][tidx], {"reward": 0.0, "task_reward": 0.0}
            )
            assert json.loads(rew_resp.body)["group_complete"] is (tidx == 7)

        assert isinstance(out_ch.items[-1], GroupMetadata)
        with pytest.raises(asyncio.CancelledError):
            await worker._run_receive(
                _make_single_item_drain_channel(list(out_ch.items)),
                _AsyncQueueChannel(),
            )
        # gid0 (0 left) + gid1 (4 left) + gid2 (8 left) == 12 exact!
        assert buf._task_inflight("robouniverse") == 2
        assert buf._task_buffered("robouniverse") == 1
        assert buf._task_active_episodes("robouniverse") == 12

    asyncio.run(_run())


def test_early_close_mixed_invalid_tool_trajectory_defers_and_gates_without_duplicate_close():
    """With early_close_trajectories=True, clean trajectories close immediately, while
    invalid-tool trajectories defer to prepare_session_group_close() for advantage-gated
    masking against the full group mean with ZERO duplicate /close or /reward calls.
    """
    from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker
    from rlinf.workers.agent.session_server_client import SessionBinding
    from rlinf.workers.rollout.session_server.turns import TurnRecord

    async def _run():
        server, out_ch, written_parts = _make_fake_session_server(
            group_size=4, notify_trajectory_finished=True
        )
        close_calls: list[tuple[str, list[int] | None]] = []
        reward_calls: list[tuple[str, float, float | None]] = []

        class _DirectClient:
            async def close(
                self,
                group_id,
                session_id,
                kept_lens,
                extra_fields_train,
                verify_result,
                *,
                is_end=None,
                masked_turns=None,
                rewritten_turns=None,
            ):
                del group_id, verify_result
                close_calls.append((session_id, list(masked_turns) if masked_turns else None))
                body = {
                    "kept_lens": {str(k): v for k, v in (kept_lens or {}).items()},
                    "is_end": {str(k): v for k, v in (is_end or {}).items()},
                    "verdict": {"extra_fields_train": dict(extra_fields_train or {})},
                    "masked_turns": list(masked_turns or []),
                    "rewritten_turns": list(rewritten_turns or []),
                }
                resp = await server._close_session(session_id, body)
                assert resp.status_code == 200

            async def reward(self, group_id, session_id, reward, *, task_reward=None):
                del group_id
                reward_calls.append((session_id, float(reward), task_reward))
                body = {"reward": float(reward)}
                if task_reward is not None:
                    body["task_reward"] = float(task_reward)
                resp = await server._reward(session_id, body)
                assert resp.status_code == 200
                return json.loads(resp.body)["group_complete"]

        worker = RPentAgentLoopWorker.__new__(RPentAgentLoopWorker)
        worker.cfg = OmegaConf.create(
            {"session_server": {"early_close_trajectories": True}}
        )
        worker._verify_assembly = False
        worker.session_server_client = _DirectClient()

        # 4 trajectories in group 7 (mean reward = (1.0 + 0.0 + 1.0 - 0.1) / 4 = 0.475):
        #   traj 0: reward=1.0, clean -> early close!
        #   traj 1: reward=0.0, clean -> early close!
        #   traj 2: reward=1.0, invalid_tool_turns=1 (adv > 0) -> deferred, turn 0 MASKED!
        #   traj 3: reward=-0.1, invalid_tool_turns=1 (adv < 0) -> deferred, turn 0 KEPT!
        specs = [
            (0, 1.0, 1.0, False),
            (1, 0.0, 0.0, False),
            (2, 1.0, 1.0, True),
            (3, -0.1, 0.0, True),
        ]
        sid_by_traj: dict[int, str] = {}
        outputs_by_traj: dict[int, MultiAgentLoopOutput] = {}

        async def _fake_run_session_query(
            input_ids, answer, group_id, traj_index, task_name, group_size
        ):
            del input_ids, answer
            _, rew, task_rew, has_inv = specs[traj_index]
            resp = await server._create_session(
                {
                    "group_id": group_id,
                    "traj_index": traj_index,
                    "group_size": group_size,
                    "task_name": task_name,
                }
            )
            sid = json.loads(resp.body)["session_id"]
            sid_by_traj[traj_index] = sid
            server._sessions[sid].turns.append(
                TurnRecord(input_len=2, output_len=2, stopped_normally=True)
            )
            binding = SessionBinding(
                group_id=group_id, traj_index=traj_index, session_id=sid
            )
            binding.record_turn([1, 2], [10, 11], {})
            turn_extra = (
                {"invalid_tool_call": True, "invalid_tool_turns": 1}
                if has_inv
                else {"invalid_tool_call": False, "invalid_tool_turns": 0}
            )
            out = MultiAgentLoopOutput(
                single_turn_outputs=[
                    AgentLoopOutput(
                        prompt_ids=[1, 2],
                        response_ids=[10, 11],
                        reward_score=rew,
                        is_end=True,
                        extra_fields=turn_extra,
                    )
                ],
                extra_fields={
                    "reward": rew,
                    "task_reward": task_rew,
                    "invalid_tool_turns": 1 if has_inv else 0,
                },
            )
            outputs_by_traj[traj_index] = out
            return binding, out, {"kept_lens": {0: 2}, "is_end": {0: True}}, rew

        worker._run_session_query = _fake_run_session_query
        worker.get_session_group_metrics = lambda task_results, answer: {}

        await worker._run_session_server_group(
            [1, 2], "{}", group_size=4, group_id=7, task_name="robouniverse"
        )

        # Every session was closed and rewarded EXACTLY ONCE (zero duplicate closes!)
        assert sorted(sid for sid, _ in close_calls) == sorted(sid_by_traj.values())
        assert len(close_calls) == 4
        assert len(reward_calls) == 4

        # Clean trajectories (0, 1) closed BEFORE deferred invalid-tool trajectories (2, 3)
        close_order = [sid for sid, _ in close_calls]
        assert set(close_order[:2]) == {sid_by_traj[0], sid_by_traj[1]}
        assert close_order[2:] == [sid_by_traj[2], sid_by_traj[3]]

        # Positive-advantage invalid traj 2 got masked_turns=[0]; negative-advantage traj 3 stayed unmasked
        masked_by_sid = dict(close_calls)
        assert masked_by_sid[sid_by_traj[0]] is None
        assert masked_by_sid[sid_by_traj[1]] is None
        assert masked_by_sid[sid_by_traj[2]] == [0]
        assert masked_by_sid[sid_by_traj[3]] is None

        assert outputs_by_traj[2].extra_fields["invalid_tool_turns_masked_pos"] == 1
        assert outputs_by_traj[2].extra_fields["invalid_tool_turns_kept_neg"] == 0
        assert outputs_by_traj[3].extra_fields["invalid_tool_turns_masked_pos"] == 0
        assert outputs_by_traj[3].extra_fields["invalid_tool_turns_kept_neg"] == 1

        # Finalized PayloadPart verdicts carry exact masked_turns for actor training
        finalize_parts = [p for p in written_parts if getattr(p, "last", False)]
        assert len(finalize_parts) == 1
        verdicts = finalize_parts[0].verdicts
        assert verdicts[0]["masked_turns"] == {}
        assert verdicts[1]["masked_turns"] == {}
        assert verdicts[2]["masked_turns"] == {0: True}
        assert verdicts[3]["masked_turns"] == {}
        assert isinstance(out_ch.items[-1], GroupMetadata)
        assert out_ch.items[-1].task_rewards == [1.0, 0.0, 1.0, 0.0]

    asyncio.run(_run())


def test_early_close_duplicate_close_retry_and_midgroup_abort_drop_zero_episode_leak():
    """Verify zero active_episodes leak or double-decrement across:
    1) duplicate /close HTTP retries on SessionServer + duplicate TrajectoryFinished delivery;
    2) mid-group /abort after partial early closes;
    3) equal_reward drop_group after all trajectories closed early.
    """
    from rlinf.data.schema.reasoning_results import DiscardedGroup, TrajectoryFinished
    from rlinf.workers.rollout.session_server.turns import TurnRecord

    async def _run():
        buf_cfg = OmegaConf.create(
            {
                "data": {"rollout_batch_size": 4, "shuffle": False, "num_workers": 0},
                "algorithm": {
                    "group_size": 8,
                    "down_sampling": {
                        "do_down_sampling": True,
                        "down_sampling_config": {"reject_equal_reward": True},
                    },
                },
                "rollout_buffer": {
                    "max_inflight_groups": 8,
                    "max_buffered_groups": 16,
                    "max_dropped_groups_per_step": 10,
                    "min_groups_per_task": {"robouniverse": 1},
                    "max_groups_per_task": {"robouniverse": 4},
                    "max_inflight_per_task": {"robouniverse": 4},
                    "max_inflight_episodes_per_task": {"robouniverse": 24},
                },
            }
        )
        ds = ConcatDataset([_DummyDataset(16, "robouniverse")])
        buf = RolloutBuffer(buf_cfg, ds)
        worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
        worker.buffer = buf
        worker.reject_equal_reward = True
        worker.max_dropped_groups_per_step = 10
        worker.max_actor_accept_staleness = None
        worker._payload_channels = [
            SimpleNamespace(name="payload_0", remove_key=_AsyncQueueChannel().remove_key)
        ]

        server, out_ch, _ = _make_fake_session_server(
            group_size=8, notify_trajectory_finished=True
        )

        # --- Case 1 & 2: Group 0 has 3 early closes (including a duplicate /close retry) then /abort ---
        gid0, _ = buf.issue_group(0, "robouniverse")
        assert buf._task_active_episodes("robouniverse") == 8
        sids0 = []
        for tidx in range(8):
            resp = await server._create_session(
                {
                    "group_id": gid0,
                    "traj_index": tidx,
                    "group_size": 8,
                    "task_name": "robouniverse",
                }
            )
            sid = json.loads(resp.body)["session_id"]
            server._sessions[sid].turns.append(
                TurnRecord(input_len=2, output_len=1, stopped_normally=True)
            )
            sids0.append(sid)

        close_body = {
            "kept_lens": {"0": 1},
            "is_end": {"0": True},
            "verdict": {"extra_fields_train": {"idx_to_sub_traj": [0]}},
        }
        for tidx in range(3):
            assert (await server._close_session(sids0[tidx], close_body)).status_code == 200
        # Duplicate /close HTTP retry on traj 1 must be a no-op (no extra TrajectoryFinished!)
        assert (await server._close_session(sids0[1], close_body)).status_code == 200
        assert len(out_ch.items) == 3

        # Even if a duplicate TrajectoryFinished(gid0, 1) arrives at RolloutBuffer, it must not double-decrement
        with pytest.raises(asyncio.CancelledError):
            await worker._run_receive(
                _make_single_item_drain_channel(
                    list(out_ch.items) + [TrajectoryFinished(group_id=gid0, traj_index=1)]
                ),
                _AsyncQueueChannel(),
            )
        assert buf._task_active_episodes("robouniverse") == 5

        # Mid-group abort discards gid0 -> remaining 5 active episodes released cleanly to exact 0!
        out_ch.items.clear()
        abort_resp = await server._abort(gid0, {"reason": "rpent_tool_transport"})
        assert abort_resp.status_code == 200
        assert len(out_ch.items) == 1 and isinstance(out_ch.items[0], DiscardedGroup)
        with pytest.raises(asyncio.CancelledError):
            await worker._run_receive(
                _make_single_item_drain_channel(list(out_ch.items)),
                _AsyncQueueChannel(),
            )
        assert buf._task_inflight("robouniverse") == 0
        assert buf._task_active_episodes("robouniverse") == 0
        assert buf.active_episodes() == 0
        assert gid0 not in buf.tasks["robouniverse"]["finished_trajs"]
        # Late TrajectoryFinished after group already dropped must be safely ignored
        assert buf.record_trajectory_finished(gid0, 4) is False
        assert buf._task_active_episodes("robouniverse") == 0

        # --- Case 3: Group 1 closes all 8 trajs early, then drops as equal_reward -> exact 0 ---
        out_ch.items.clear()
        gid1, _ = buf.issue_group(1, "robouniverse")
        assert buf._task_active_episodes("robouniverse") == 8
        for tidx in range(8):
            resp = await server._create_session(
                {
                    "group_id": gid1,
                    "traj_index": tidx,
                    "group_size": 8,
                    "task_name": "robouniverse",
                }
            )
            sid = json.loads(resp.body)["session_id"]
            server._sessions[sid].turns.append(
                TurnRecord(input_len=2, output_len=1, stopped_normally=True)
            )
            assert (await server._close_session(sid, close_body)).status_code == 200
            assert (
                await server._reward(sid, {"reward": 0.0, "task_reward": 0.0})
            ).status_code == 200

        assert isinstance(out_ch.items[-1], GroupMetadata)
        with pytest.raises(asyncio.CancelledError):
            await worker._run_receive(
                _make_single_item_drain_channel(list(out_ch.items)),
                _AsyncQueueChannel(),
            )
        assert buf._task_inflight("robouniverse") == 0
        assert buf._task_buffered("robouniverse") == 0
        assert buf._task_active_episodes("robouniverse") == 0
        assert buf.active_episodes() == 0
        metrics = buf.get_step_metrics()
        assert metrics["dropped_equal_zero"] == 1
        assert metrics["dropped_rpent_tool_transport"] == 1

    asyncio.run(_run())
