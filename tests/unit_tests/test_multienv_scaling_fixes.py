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

"""Regression tests for Phase B (multi-env GRPO fixes + DifficultyAwareSampler) and Phase D (Stage 1-3 configs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, Dataset

from rlinf.agents.rpent.history import merge_prefix_turns
from rlinf.agents.rpent.simulators import mixed_simulators
from rlinf.algorithms.loss_scales import agent_scale, group_scale, turn_scale
from rlinf.data.schema.actor_batch import partition_group_minibatches
from rlinf.data.schema.reasoning_results import GroupMetadata
from rlinf.workers.agent.agent_loop import AgentLoopOutput
from rlinf.workers.rollout_buffer.difficulty_sampler import (
    DifficultySamplerConfig,
    HierarchicalDifficultySampler,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBuffer


class _TaskDataset(Dataset):
    def __init__(self, prefix: str, subtasks: list[str], n_per_subtask: int = 8):
        self.rows = []
        idx = 0
        for st in subtasks:
            for k in range(n_per_subtask):
                self.rows.append(
                    {
                        "idx": idx,
                        "prompt": [1, 2, 3],
                        "query_id": f"{prefix}:{st}-{k}",
                        "answer": json.dumps({"task_name": st, "seed": k}),
                    }
                )
                idx += 1

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


# ---------------------------------------------------------------------------
# Phase B.1 & B.2: n_minibatches=2 Unit Loss == 1.0 & Group-Level Shuffle
# ---------------------------------------------------------------------------


def test_n_minibatches_2_unit_loss_equals_1_and_group_shuffle_preserves_zero_sum():
    # 4 groups x 8 trajectories = 32 trajectories, split into 2 minibatches of 16
    group_size = 8
    n_groups = 4
    n_minibatches = 2
    total_trajs = n_groups * group_size
    # Verify ma_megatron_actor_worker no longer divides actor_global_batch_size by n_minibatches
    actor_src = (
        Path(__file__).resolve().parents[2]
        / "rlinf/workers/actor/ma_megatron_actor_worker.py"
    ).read_text()
    assert "self.cfg.data.rollout_batch_size" in actor_src
    assert 'self.cfg.algorithm.get("group_size", 1)' in actor_src
    assert "// self.cfg.algorithm.n_minibatches" not in actor_src

    # Build DynamicActorBatch split across 2 minibatches and verify exact unit loss == 1.0
    # under Megatron's per-sequence mean aggregation (mean over num_seq in each minibatch):
    # total_step_loss = sum_{mb=0..1} [ (1 / N_mb) * sum_{row in mb} (1 / T_row) * sum_t scale_row ]
    # With actor_global_batch_size = total_trajs (NOT / n_minibatches), each trajectory contributes
    # 1 / total_trajs, so summing across BOTH minibatches gives 1.0 exactly!
    rows_adv: list[torch.Tensor] = []
    rows_mask: list[torch.Tensor] = []
    idx_to_traj: list[int] = []
    idx_to_sub_traj: list[int] = []
    group_ids: list[int] = []
    for g in range(n_groups):
        for m in range(group_size):
            n_tok = 4 + (g + m) % 5
            rows_adv.append(torch.ones(n_tok, dtype=torch.float32))
            rows_mask.append(torch.ones(n_tok, dtype=torch.bool))
            idx_to_traj.append(g * group_size + m)
            idx_to_sub_traj.append(0)
            group_ids.append(g)

    # Check exact unit loss across the 2 minibatches (16 trajectories per minibatch)
    half = total_trajs // n_minibatches
    total_unit_loss = 0.0
    for mb_idx in range(n_minibatches):
        sl = slice(mb_idx * half, (mb_idx + 1) * half)
        mb_batch: dict[str, Any] = {
            "advantages": [t.clone() for t in rows_adv[sl]],
            "loss_scales": [torch.ones_like(t) for t in rows_adv[sl]],
            "response_mask": [t.clone() for t in rows_mask[sl]],
            "idx_to_traj": list(idx_to_traj[sl]),
            "extra:idx_to_sub_traj": torch.tensor(idx_to_sub_traj[sl], dtype=torch.long),
        }
        ctx = {
            "folding_scale": [],
            "actor_global_batch_size": total_trajs,
            "data_parallel_world_size": 1,
        }
        mb_batch = group_scale(ctx, mb_batch)
        mb_batch = agent_scale(ctx, mb_batch)
        mb_batch = turn_scale(ctx, mb_batch)
        # Megatron averages token-mean loss across rows in the minibatch (dividing by num_seq)
        mb_mean = sum(
            float((a * s).mean().item())
            for a, s in zip(mb_batch["advantages"], mb_batch["loss_scales"], strict=True)
        ) / len(mb_batch["advantages"])
        total_unit_loss += mb_mean
    assert total_unit_loss == pytest.approx(1.0, abs=1e-6)

    # Group-level shuffle keeps every 8-traj group intact in one minibatch
    zero_sum_adv = [
        torch.full((4 + i % 5,), 1.0 if (i % group_size) < 4 else -1.0)
        for i in range(total_trajs)
    ]
    input_ids = [torch.arange(4 + i % 5, dtype=torch.long) for i in range(total_trajs)]
    full_batch: dict[str, Any] = {
        "input_ids": input_ids,
        "advantages": zero_sum_adv,
        "response_mask": rows_mask,
        "idx_to_traj": idx_to_traj,
        "extra:group_id": group_ids,
    }
    mb_step0 = partition_group_minibatches(
        full_batch,
        idx_to_traj=idx_to_traj,
        group_size=group_size,
        num_splits=n_minibatches,
        shuffle=True,
        shuffle_seed=1234,
    )
    assert len(mb_step0) == 2
    for mb in mb_step0:
        gids = mb["extra:group_id"]
        # Every group present in this minibatch has all 8 trajectories
        for g in set(gids):
            assert gids.count(g) == group_size
        # Per-trajectory mean advantage sums to exactly 0.0 inside each minibatch!
        traj_means = [float(a.mean().item()) for a in mb["advantages"]]
        assert sum(traj_means) == pytest.approx(0.0, abs=1e-6)

    # Different step seeds produce different group orderings
    orders = {
        tuple(
            partition_group_minibatches(
                full_batch,
                idx_to_traj=idx_to_traj,
                group_size=group_size,
                num_splits=2,
                shuffle=True,
                shuffle_seed=100 + s * 1009,
            )[0]["extra:group_id"]
        )
        for s in range(6)
    }
    assert len(orders) > 1


# ---------------------------------------------------------------------------
# Phase B.3 & B.4: RolloutBuffer Floor-Pinning, 1280 Decoupling, Quota Validation,
#                  and Toggleable HierarchicalDifficultySampler
# ---------------------------------------------------------------------------


def _make_async_buffer_cfg(
    *,
    sampler_enabled: bool = False,
    min_groups: dict[str, int] | None = None,
    max_groups: dict[str, int] | None = None,
    max_inflight: dict[str, int] | None = None,
    max_buffered_per_task: dict[str, int] | None = None,
    max_dropped_groups_per_step: int = 8,
    max_equal_reward_drops_per_step: int = 100,
):
    min_groups = min_groups or {"fast": 4, "slow": 4}
    max_groups = max_groups or {"fast": 6, "slow": 6}
    max_inflight = max_inflight or {"fast": 6, "slow": 6}
    max_buffered_per_task = max_buffered_per_task or {"fast": 10, "slow": 10}
    return OmegaConf.create(
        {
            "runner": {"async_mode": True},
            "algorithm": {"group_size": 8},
            "data": {
                "rollout_batch_size": 8,
                "sampling_batch_size": 12,
                "seed": 42,
                "num_workers": 0,
                "shuffle": True,
            },
            "rollout_buffer": {
                "max_inflight_groups": 12,
                "max_buffered_groups": 20,
                "max_dropped_groups_per_step": max_dropped_groups_per_step,
                "max_equal_reward_drops_per_step": max_equal_reward_drops_per_step,
                "min_groups_per_task": min_groups,
                "max_groups_per_task": max_groups,
                "max_inflight_per_task": max_inflight,
                "max_buffered_per_task": max_buffered_per_task,
                "difficulty_sampler": {
                    "enabled": sampler_enabled,
                    "ema_alpha": 0.5,
                    "frontier_low": 0.10,
                    "frontier_high": 0.85,
                    "frontier_weight": 1.0,
                    "stretch_weight": 0.45,
                    "mastered_weight": 0.15,
                    "cold_zero_weight": 0.10,
                    "cold_zero_threshold": 2,
                    "max_cooldown_steps": 8,
                },
            },
        }
    )


def test_rollout_buffer_prevents_floor_pinning_and_decouples_equal_reward_drops():
    cfg = _make_async_buffer_cfg(max_dropped_groups_per_step=4)
    ds = ConcatDataset(
        [
            _TaskDataset("fast", ["f1", "f2"], n_per_subtask=16),
            _TaskDataset("slow", ["s1", "s2"], n_per_subtask=16),
        ]
    )
    buf = RolloutBuffer(cfg, ds)

    # Simulate 10 consecutive equal-reward drops (> max_dropped_groups_per_step=4):
    # MUST NOT raise RuntimeError!
    gid = 0
    for _ in range(10):
        task, reason = buf.select_next_task()
        assert task is not None and reason is None
        buf.issue_group(gid, task)
        buf.drop_group(
            gid,
            reason="equal_reward",
            max_dropped=4,
            already_buffered=False,
            task_name=task,
            rewards=[0.0, 0.0],
        )
        gid += 1

    # Simulate fast env completing 10 groups before slow env finishes a single one:
    # Fast env must hit max_buffered_per_task and NEVER starve slow env's inflight slots!
    fast_buffered = 0
    for _ in range(25):
        task, reason = buf.select_next_task()
        if task is None:
            break
        buf.issue_group(gid, task)
        if task == "fast":
            buf.record_result(
                {"reward": 0.5},
                GroupMetadata(
                    group_id=gid,
                    task_name="fast",
                    rewards=[1.0, 0.0],
                    earliest_version=0,
                    completion_version=0,
                    num_gen_tokens=1,
                    num_generate_calls=1,
                ),
            )
            fast_buffered += 1
        gid += 1

    # Slow env MUST still have its full concurrency admitted (not pinned to 0 or 1!)
    assert buf._task_inflight("slow") == 6
    assert buf._task_buffered("fast") <= 10

    # Meanwhile, infra_error drops MUST still trip max_dropped_groups_per_step circuit breaker
    with pytest.raises(RuntimeError, match="non-equal-reward groups"):
        for _ in range(6):
            buf.issue_group(gid, "slow")
            buf.drop_group(
                gid,
                reason="infra_error",
                max_dropped=4,
                already_buffered=False,
                task_name="slow",
            )
            gid += 1


def test_rollout_buffer_strict_rpent_quota_key_validation():
    bad_cfg = OmegaConf.create(
        {
            "runner": {"async_mode": True},
            "algorithm": {"group_size": 8},
            "data": {"rollout_batch_size": 8, "sampling_batch_size": 8, "seed": 1},
            "env": {
                "rpent": {
                    "libero": {
                        "endpoint": "http://127.0.0.1:28561",
                        "train_data_paths": "a.jsonl",
                        "rollout_episodes": 32,
                        "sampling_episodes": 32,
                    },
                    "robolab": {
                        "endpoint": "http://127.0.0.1:28564",
                        "train_data_paths": "b.jsonl",
                        "rollout_episodes": 32,
                        "sampling_episodes": 32,
                    },
                }
            },
            "rollout_buffer": {
                "max_inflight_groups": 8,
                "max_buffered_groups": 16,
                # Missing 'robolab'! Previously silently turned into floor=0, cap=None.
                "min_groups_per_task": {"libero": 4},
                "max_inflight_per_task": {"libero": 4, "robolab": 4},
            },
        }
    )
    ds = ConcatDataset([_TaskDataset("libero", ["t1"]), _TaskDataset("robolab", ["t2"])])
    with pytest.raises(ValueError, match="must match env.rpent"):
        RolloutBuffer(bad_cfg, ds)


def test_hierarchical_difficulty_sampler_toggle_and_checkpoint_roundtrip():
    ds = _TaskDataset("env", ["frontier_t", "mastered_t", "cold_zero_t"], n_per_subtask=4)
    cfg = DifficultySamplerConfig(
        enabled=True,
        ema_alpha=0.8,
        frontier_weight=1.0,
        mastered_weight=0.15,
        cold_zero_weight=0.05,
        cold_zero_threshold=2,
        max_cooldown_steps=8,
    )
    sampler = HierarchicalDifficultySampler(ds, cfg, seed=7)

    # Feed outcomes: frontier ~ 0.5, mastered = 1.0 x4, cold_zero = 0.0 x4
    for idx in range(4):
        sampler.record_outcome(idx, rewards=[1.0, 0.0], current_step=1)
    for idx in range(4, 8):
        for _ in range(4):
            sampler.record_outcome(idx, rewards=[1.0, 1.0], current_step=1)
    for idx in range(8, 12):
        for _ in range(4):
            sampler.record_outcome(idx, rewards=[0.0, 0.0], current_step=1)

    # Sample 400 draws and verify frontier_t dominates mastered_t & cold_zero_t
    counts = {"frontier_t": 0, "mastered_t": 0, "cold_zero_t": 0}
    for _ in range(400):
        sample_idx = sampler.sample_index(current_step=2)
        st = json.loads(ds[sample_idx]["answer"])["task_name"]
        counts[st] += 1
    assert counts["frontier_t"] > counts["mastered_t"] * 2
    assert counts["frontier_t"] > counts["cold_zero_t"] * 2

    # Checkpoint round-trip preserves exact EMA and cooldown state
    state = sampler.state_dict()
    restored = HierarchicalDifficultySampler(ds, cfg, seed=7)
    restored.load_state_dict(state)
    assert restored.state_dict() == state

    # Verify RolloutBuffer honors both enabled=False (uniform) and enabled=True
    buf_off = RolloutBuffer(
        _make_async_buffer_cfg(sampler_enabled=False),
        ConcatDataset([ds, ds]),
    )
    assert buf_off.difficulty_sampler_cfg.enabled is False
    assert not buf_off.task_samplers

    buf_on = RolloutBuffer(
        _make_async_buffer_cfg(sampler_enabled=True),
        ConcatDataset([ds, ds]),
    )
    assert buf_on.difficulty_sampler_cfg.enabled is True
    assert set(buf_on.task_samplers.keys()) == {"fast", "slow"}


# ---------------------------------------------------------------------------
# Phase B.5: Token-Level Weight Versions Propagation Through Prefix Merging
# ---------------------------------------------------------------------------


def test_append_only_history_merges_rollout_weight_versions_and_generate_calls():
    t0 = AgentLoopOutput(
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5],
        response_mask=[1, 1],
        response_logprobs=[-0.1, -0.2],
        response_weight_versions=[10, 10],
        version_start=10,
        version_end=10,
        response_text="t0",
        is_end=False,
        extra_fields={"chain_id": 0, "turn_id": 0, "generate_calls": 1},
    )
    t1 = AgentLoopOutput(
        prompt_ids=[1, 2, 3, 4, 5, 6],
        response_ids=[7, 8, 9],
        response_mask=[1, 1, 1],
        response_logprobs=[-0.3, -0.4, -0.5],
        response_weight_versions=[11, 11, 11],
        version_start=11,
        version_end=11,
        response_text="t1",
        is_end=True,
        extra_fields={"chain_id": 0, "turn_id": 1, "generate_calls": 1},
    )
    merged = merge_prefix_turns([t0, t1], max_seq_length=64)
    assert len(merged) == 1
    row = merged[0]
    assert row.response_ids == [4, 5, 6, 7, 8, 9]
    assert row.response_mask == [1, 1, 0, 1, 1, 1]
    assert row.response_weight_versions == [10, 10, 10, 11, 11, 11]
    assert row.extra_fields["rollout_weight_versions"] == [10, 10, 10, 11, 11, 11]
    assert row.extra_fields["generate_calls"] == 2
    assert row.version_start == 10 and row.version_end == 11


# ---------------------------------------------------------------------------
# Phase D: Stage 1, Stage 2, and Stage 3 88-GPU Configs Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_name,expected_envs,expected_sampler,expected_mw_cap",
    [
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_4env_88gpu",
            ["robolab", "maniskill", "libero", "metaworld"],
            False,
            28,
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage2_6env_88gpu",
            ["robolab", "robotwin", "robodojo", "maniskill", "libero", "metaworld"],
            True,
            16,
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_88gpu",
            ["robolab", "robotwin", "robodojo", "maniskill", "libero", "metaworld"],
            True,
            8,
        ),
    ],
)
def test_three_stage_88gpu_configs_validate_end_to_end(
    config_name: str,
    expected_envs: list[str],
    expected_sampler: bool,
    expected_mw_cap: int,
):
    cfg_dir = str(
        Path(__file__).resolve().parents[2] / "examples/agent/rpent/config"
    )
    with initialize_config_dir(config_dir=cfg_dir, version_base="1.1"):
        cfg = compose(config_name=config_name)

    sims = mixed_simulators(cfg)
    assert list(sims.keys()) == expected_envs
    assert cfg.rollout_buffer.difficulty_sampler.enabled is expected_sampler
    assert int(cfg.rollout_buffer.max_groups_per_task.metaworld) == expected_mw_cap
    assert cfg.agentloop.mask_truncated_turn is False
    assert cfg.actor.model.freeze_vision_model is True
    assert cfg.actor.model.freeze_vision_projection is True
    assert int(cfg.algorithm.n_minibatches) == 2

    # RolloutBuffer initializes cleanly with strict env.rpent quota validation
    datasets = [_TaskDataset(name, [f"{name}_t0"], n_per_subtask=16) for name in expected_envs]
    buf = RolloutBuffer(cfg, ConcatDataset(datasets))
    assert buf.task_names_order == expected_envs
    task, reason = buf.select_next_task()
    assert task in expected_envs and reason is None


def test_difficulty_sampler_rollout_buffer_worker_with_dataset_items():
    """RolloutBufferWorker + HierarchicalDifficultySampler must support DatasetItem datasets."""
    import asyncio

    import torch
    from torch.utils.data import Dataset

    from rlinf.data.datasets.common.item import DatasetItem
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import (
        RolloutBufferWorker,
    )

    class _ItemDataset(Dataset):
        def __init__(self, task_prefix: str):
            self._items = [
                DatasetItem(
                    prompt=torch.tensor([1, 2, 3], dtype=torch.long),
                    length=3,
                    answer=json.dumps(
                        {"environment": task_prefix, "task_name": st, "seed": i}
                    ),
                    idx=i,
                )
                for i, st in enumerate(["t_alpha", "t_beta", "t_alpha", "t_beta"])
            ]

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

    # Single-task RolloutBufferWorker with DifficultySampler enabled on DatasetItem dataset
    single_cfg = _make_async_buffer_cfg(sampler_enabled=True)
    single_cfg.data.rollout_batch_size = 2
    for k in (
        "min_groups_per_task",
        "max_groups_per_task",
        "max_inflight_per_task",
        "max_buffered_per_task",
    ):
        del single_cfg.rollout_buffer[k]
    single_worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
    single_worker.cfg = single_cfg
    single_worker.buffer = RolloutBuffer(single_cfg, _ItemDataset("libero"))
    single_worker._pending_fetch = None
    assert single_worker.buffer.single_sampler._subtasks == ["t_alpha", "t_beta"]
    single_batch = asyncio.run(single_worker._next_batch())
    assert single_batch["prompt"].shape == (1, 3)
    assert len(single_batch["idx"]) == 1

    # Multi-task RolloutBufferWorker with DifficultySampler enabled on DatasetItem ConcatDataset
    multi_cfg = _make_async_buffer_cfg(sampler_enabled=True)
    multi_worker = RolloutBufferWorker.__new__(RolloutBufferWorker)
    multi_worker.cfg = multi_cfg
    multi_worker.buffer = RolloutBuffer(
        multi_cfg, ConcatDataset([_ItemDataset("fast"), _ItemDataset("slow")])
    )
    multi_worker._pending_fetch = None
    assert multi_worker.buffer.task_samplers["fast"]._subtasks == ["t_alpha", "t_beta"]
    multi_batch = asyncio.run(multi_worker._next_task_batch("fast"))
    assert multi_batch["prompt"].shape == (1, 3)
    assert len(multi_batch["idx"]) == 1


def test_actor_use_group_split_consensus_across_dp_ranks():
    """Verify DP consensus guard exists so uneven group counts cannot deadlock NCCL."""
    import inspect

    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    src = inspect.getsource(MAMegatronActor.run_training)
    assert "torch.distributed.ReduceOp.MIN" in src
    assert "use_group_split = bool(agree.item())" in src
