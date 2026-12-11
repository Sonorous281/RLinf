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

"""Unit tests for RPent 6-Feature Pack (Features 2, 4, 5, 6) in RLinf-async."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.agents.rpent.agent_loop import compute_rpent_episode_reward
from rlinf.algorithms.advantages import (
    compute_grpo_dynamic_advantages,
    compute_grpo_turn_advantages,
)
from rlinf.algorithms.loss_scales import turn_scale
from rlinf.algorithms.losses import compute_ppo_actor_loss
from rlinf.algorithms.utils import (
    apply_importance_sampling_correction,
    compute_tis_icepop_correction,
)
from rlinf.data.schema.reasoning_results import DynamicRolloutResult
from rlinf.utils.utils import masked_mean
from rlinf.workers.rollout_buffer.difficulty_sampler import (
    DifficultySamplerConfig,
    HierarchicalDifficultySampler,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBuffer

# ---------------------------------------------------------------------------
# Feature 2: Process reward + Length/Truncation penalty + Dr.GRPO + Sampler
# ---------------------------------------------------------------------------


def test_rpent_episode_reward_exact_formula():
    common = {
        "process_reward_envs": {"robodojo", "robolab"},
        "process_reward_cap": 0.5,
        "length_penalty_soft_tokens": 3072,
        "length_penalty_max_tokens": 8192,
        "length_penalty_coef": 0.15,
        "truncation_penalty": -0.1,
    }

    # 1. Truncated turn -> always -0.1 regardless of native success / process score
    res = compute_rpent_episode_reward(
        environment="robolab",
        native_success=True,
        progress_score=0.9,
        turn_response_lengths=[2000, 8192],
        response_truncated=True,
        **common,
    )
    assert res["reward"] == pytest.approx(-0.1)
    assert res["task_reward"] == pytest.approx(1.0)
    assert res["progress_score"] == pytest.approx(0.9)

    # 2. Clean short success (all turns <= 3072 -> Phi = 0) -> 1.0
    res = compute_rpent_episode_reward(
        environment="libero",
        native_success=True,
        progress_score=None,
        turn_response_lengths=[500, 3072],
        response_truncated=False,
        **common,
    )
    assert res["reward"] == pytest.approx(1.0)
    assert res["task_reward"] == pytest.approx(1.0)
    assert res["length_penalty_phi"] == pytest.approx(0.0)

    # 3. Verbose success: turns [3072, 5632] -> p = [0.0, 0.5] -> Phi = max(p) = 0.5
    res = compute_rpent_episode_reward(
        environment="libero",
        native_success=True,
        progress_score=None,
        turn_response_lengths=[3072, 5632],
        response_truncated=False,
        **common,
    )
    assert res["length_penalty_phi"] == pytest.approx(0.5)
    assert res["reward"] == pytest.approx(1.0 - 0.15 * 0.5)
    assert res["task_reward"] == pytest.approx(1.0)

    # 4. Non-truncated failure on RoboDojo/RoboLab: max(0, 0.5 * s_i - 0.15 * Phi)
    res = compute_rpent_episode_reward(
        environment="robodojo",
        native_success=False,
        progress_score=0.8,
        turn_response_lengths=[1000, 5632],  # max p = 0.5
        response_truncated=False,
        **common,
    )
    assert res["task_reward"] == pytest.approx(0.4)
    assert res["reward"] == pytest.approx(0.4 - 0.15 * 0.5)

    # 5. Non-truncated failure on binary env ignores any progress_score -> max(0, 0 - 0.15*Phi) = 0.0
    res = compute_rpent_episode_reward(
        environment="maniskill",
        native_success=False,
        progress_score=0.9,
        turn_response_lengths=[5632],
        response_truncated=False,
        **common,
    )
    assert res["task_reward"] == pytest.approx(0.0)
    assert res["reward"] == pytest.approx(0.0)

    # 6. Exact hard jump: progress_score=1.0 without native_success still caps at 0.5
    res = compute_rpent_episode_reward(
        environment="robolab",
        native_success=False,
        progress_score=1.0,
        turn_response_lengths=[1000],
        response_truncated=False,
        **common,
    )
    assert res["task_reward"] == pytest.approx(0.5)
    assert res["reward"] == pytest.approx(0.5)


def test_dr_grpo_advantage_skips_std_division():
    # Group of 8 trajectories: 1 truncated (-0.1), 7 normal fails (0.0)
    rewards = torch.tensor([[-0.1], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]])
    idx_to_traj = list(range(8))

    adv_dr = compute_grpo_turn_advantages(
        rewards,
        group_size=8,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        normalize_std=False,
    )
    expected_mean = -0.1 / 8.0
    assert adv_dr[0].item() == pytest.approx(-0.1 - expected_mean, abs=1e-6)
    assert adv_dr[1].item() == pytest.approx(0.0 - expected_mean, abs=1e-6)
    # Contrast with vanilla GRPO which inflates truncated advantage to ~-2.47
    adv_std = compute_grpo_turn_advantages(
        rewards,
        group_size=8,
        idx_to_traj=idx_to_traj,
        advantage_mode="trajectory",
        normalize_std=True,
    )
    assert adv_std[0].item() < -2.0
    assert abs(adv_dr[0].item()) < 0.1

    # Dynamic wrapper & turn mode also respect normalize_std=False
    masks = [torch.tensor([False, True, True]) for _ in range(8)]
    dyn_adv, _ = compute_grpo_dynamic_advantages(
        rewards,
        masks,
        group_size=8,
        idx_to_traj=idx_to_traj,
        advantage_mode="turn",
        normalize_std=False,
    )
    assert torch.allclose(dyn_adv[0], torch.tensor([0.0, -0.0875, -0.0875]), atol=1e-6)


def test_turn_level_loss_scale_guards_all_zero_response_mask():
    batch = {
        "idx_to_traj": [0, 0],
        "extra:idx_to_sub_traj": torch.tensor([0, 0]),
        "response_mask": [
            torch.zeros(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
        ],
        "loss_scales": [torch.ones(4), torch.ones(4)],
    }
    ctx = {"folding_scale": ["group_level", "agent_level"]}
    out = turn_scale(ctx, batch)
    assert torch.equal(out["loss_scales"][0], torch.zeros(4))
    assert torch.equal(out["loss_scales"][1], torch.zeros(4))


def test_sampler_uses_raw_task_reward_while_filter_uses_shaped_reward():
    from torch.utils.data import Dataset

    class _DS(Dataset):
        def __len__(self):
            return 16

        def __getitem__(self, idx):
            return {
                "idx": idx,
                "prompt": [1, 2],
                "answer": '{"environment": "libero", "task_name": "t0"}',
            }

    cfg = OmegaConf.create(
        {
            "algorithm": {
                "group_size": 4,
                "down_sampling": {
                    "do_down_sampling": True,
                    "down_sampling_config": {"reject_equal_reward": True},
                },
            },
            "data": {
                "rollout_batch_size": 2,
                "shuffle": False,
                "seed": 1,
                "num_workers": 0,
            },
            "rollout_buffer": {
                "max_inflight_groups": 4,
                "max_buffered_groups": 6,
                "difficulty_sampler": {"enabled": True},
            },
        }
    )
    buf = RolloutBuffer(cfg, _DS())
    buf.issue_group(0, None)
    # Build a DynamicRolloutResult with shaped rewards [-0.1, 0, 0, 0] and task_rewards [0, 0, 0, 0]
    res = DynamicRolloutResult(
        num_sequence=4,
        group_size=4,
        prompt_lengths=[2, 2, 2, 2],
        input_ids=[torch.tensor([1, 2, 3, 4]) for _ in range(4)],
        response_lengths=[2, 2, 2, 2],
        is_end=[True] * 4,
        rewards=[-0.1, 0.0, 0.0, 0.0],
        idx_to_traj=[0, 1, 2, 3],
        group_id=0,
        extra_fields_traj={"task_reward": [0.0, 0.0, 0.0, 0.0]},
    )
    meta = res.group_metadata()
    assert meta.rewards == [-0.1, 0.0, 0.0, 0.0]
    assert meta.task_rewards == [0.0, 0.0, 0.0, 0.0]

    # record_result must NOT drop [-0.1, 0, 0, 0] (distinct shaped rewards) AND must pass [0, 0, 0, 0] to sampler
    recorded = []
    orig_record = buf.single_sampler.record_outcome
    buf.single_sampler.record_outcome = lambda sidx, rws, step=0: (
        recorded.append((sidx, list(rws))),
        orig_record(sidx, rws, step),
    )
    buf._task(None)["group_sample_indices"][0] = 0
    buf.record_result(res, meta)
    assert len(recorded) == 1
    assert recorded[0] == (0, [0.0, 0.0, 0.0, 0.0])

    # Sampler float tolerance: all-zero with tiny noise still counts as zero_rate
    sampler = HierarchicalDifficultySampler(
        [{"idx": 0, "answer": '{"environment": "libero", "task_name": "t0"}'}],
        DifficultySamplerConfig(enabled=True),
    )
    sampler.record_outcome(0, [1e-8, 0.0, 0.0, 0.0], 0)
    metrics = sampler.metrics(0)
    assert metrics["visited_subtasks"] == 1.0
    assert sampler._task_zero_streak[sampler._idx_to_subtask[0]] == 1
    assert sampler._sample_equal_streak[0] == 1


# ---------------------------------------------------------------------------
# Feature 5: TIS + IcePop Bilateral Mask + In-Place Recompute + Config Guards
# ---------------------------------------------------------------------------


def test_tis_icepop_mask_clamp_and_all_five_metrics():
    recomp = torch.tensor([[0.0, 1.0986123, 3.0, -3.0, 100.0]])
    rollout = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    adv = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0]])
    raw_mask = torch.tensor([[True, True, True, True, True]])

    corr_adv, eff_mask, weights, raw_log_ratio, in_band = compute_tis_icepop_correction(
        adv, recomp, rollout, raw_mask, clip=2.0, mask_low=0.2, mask_high=5.0
    )
    assert torch.isfinite(weights).all()
    assert torch.isfinite(corr_adv).all()
    assert eff_mask.tolist() == [[True, True, False, False, False]]
    assert in_band.tolist() == [[True, True, False, False, False]]
    assert corr_adv[0, 0].item() == pytest.approx(1.0, rel=1e-4)
    assert corr_adv[0, 1].item() == pytest.approx(2.0, rel=1e-4)
    c3, w3, _ = apply_importance_sampling_correction(adv, recomp, rollout, clip=2.0)
    assert torch.isfinite(w3).all() and torch.isfinite(c3).all()

    curr_lp = recomp.clone().requires_grad_(True)
    loss, metrics = compute_ppo_actor_loss(
        logprobs=curr_lp,
        old_logprobs=recomp,
        advantages=corr_adv,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        clip_ratio_c=3.0,
        loss_mask=eff_mask,
        loss_agg_func=masked_mean,
        fast_path_zero_loss_mask=True,
    )
    assert torch.isfinite(loss)
    assert metrics["actor/ratio"].item() == pytest.approx(1.0)
    assert masked_mean((~in_band).float(), raw_mask).item() == pytest.approx(0.6)
    assert masked_mean((weights > 2.0).float(), raw_mask).item() == pytest.approx(0.6)
    assert masked_mean(weights, eff_mask).item() == pytest.approx(2.0, rel=1e-3)

    all_masked_loss, _ = compute_ppo_actor_loss(
        logprobs=curr_lp,
        old_logprobs=recomp,
        advantages=corr_adv,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
        clip_ratio_c=3.0,
        loss_mask=torch.zeros_like(raw_mask),
        loss_agg_func=masked_mean,
        fast_path_zero_loss_mask=True,
    )
    assert all_masked_loss.item() == 0.0
    assert all_masked_loss.requires_grad


def test_config_and_runner_allow_collocated_async_recompute_without_session_server(
    monkeypatch,
):
    from hydra import compose, initialize_config_dir

    import rlinf.config as cfg_mod

    cfg_dir = Path(__file__).resolve().parents[2] / "examples/agent/rpent/config"
    with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        cfg = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage1_4env_88gpu"
        )

    fake_placement = SimpleNamespace(
        is_collocated=True,
        is_disaggregated=False,
        placement_mode=SimpleNamespace(name="COLLOCATED"),
        rollout_num_model_instances=32,
        actor_dp_size=8,
    )
    monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **k: None)
    monkeypatch.setattr(cfg_mod, "version", lambda _name: "0.5.12.post1")
    monkeypatch.setattr(
        cfg_mod, "ModelParallelComponentPlacement", lambda *a, **k: fake_placement
    )

    # Valid collocated async TIS config passes
    cfg_mod.validate_rpent_async_cfg(cfg)

    # Collocated session_server + recompute_logprobs is now supported via in-place
    # actor recomputation; disaggregated session_server + recompute_logprobs stays rejected.
    collocated_ss = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    collocated_ss.session_server = {"enable": True}
    cfg_mod.validate_rpent_async_cfg(collocated_ss)

    disagg_placement = SimpleNamespace(
        is_collocated=False,
        is_disaggregated=True,
        placement_mode=SimpleNamespace(name="DISAGGREGATED"),
        rollout_num_model_instances=32,
        actor_dp_size=8,
    )
    monkeypatch.setattr(
        cfg_mod, "ModelParallelComponentPlacement", lambda *a, **k: disagg_placement
    )
    with pytest.raises(ValueError, match="session_server"):
        cfg_mod.validate_rpent_async_cfg(collocated_ss)
    monkeypatch.setattr(
        cfg_mod, "ModelParallelComponentPlacement", lambda *a, **k: fake_placement
    )

    # Invalid max_turns_per_env rejected
    bad_turns = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    bad_turns.agentloop.max_turns_per_env = {"robodojo": 0}
    with pytest.raises(ValueError, match="max_turns_per_env"):
        cfg_mod.validate_rpent_async_cfg(bad_turns)

    # Invalid IcePop bounds rejected
    bad_ice = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    bad_ice.algorithm.importance_sampling_mask_low = 5.0
    bad_ice.algorithm.importance_sampling_mask_high = 0.2
    with pytest.raises(AssertionError, match="importance_sampling_mask_low"):
        cfg_mod.validate_reasoning_cfg(bad_ice)


def test_inplace_recompute_uses_weights_only_and_clean_infer_batch(monkeypatch):
    """Verify MAMegatronActor.run_training recomputes logprobs in-place without grad onload or extra:* keys."""
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    events = []

    class _StopAfterAdv(Exception):
        pass

    actor = object.__new__(MAMegatronActor)
    actor.cfg = OmegaConf.create(
        {
            "algorithm": {"recompute_logprobs": True, "group_size": 2},
            "critic": {"use_critic_model": False},
        }
    )
    actor.is_running = True
    monkeypatch.setattr(
        MAMegatronActor, "device_lock", property(lambda _self: nullcontext())
    )
    actor.worker_timer = lambda: nullcontext()
    actor.onload_model_weights_and_grad = lambda load_grad=True: events.append(
        ("onload", load_grad)
    )

    sample_batch = {
        "input_ids": [torch.tensor([1, 2, 3])],
        "attention_mask": [torch.tensor([True, True, True])],
        "position_ids": [torch.tensor([0, 1, 2])],
        "response_mask": [torch.tensor([False, True, True])],
        "prompt_lengths": torch.tensor([1]),
        "response_lengths": torch.tensor([2]),
        "rollout_logprobs": [torch.tensor([0.0, -0.5, -0.4])],
        "rewards": torch.tensor([[1.0]]),
        "idx_to_traj": [0],
        "extra:env_name": ["libero"],
        "extra:task_reward": [1.0],
    }
    actor.get_step_batch = lambda _ch: (sample_batch, [])

    def _fake_infer(infer_batch):
        events.append(("infer_keys", sorted(infer_batch.keys())))
        assert all(not k.startswith("extra:") for k in infer_batch)
        assert "idx_to_traj" not in infer_batch
        return [torch.tensor([0.0, -0.45, -0.35])]

    actor.inference_step = _fake_infer

    def _check_adv(batch):
        events.append(("has_recomputed", "recomputed_logprobs" in batch))
        raise _StopAfterAdv()

    actor.compute_advantages_and_returns = _check_adv
    monkeypatch.setattr(
        "rlinf.workers.actor.ma_megatron_actor_worker.clear_memory", lambda: None
    )

    with pytest.raises(_StopAfterAdv):
        MAMegatronActor.run_training(actor, input_channel=None)

    assert events[0] == ("onload", False)
    assert events[1][0] == "infer_keys"
    assert events[2] == ("has_recomputed", True)


# ---------------------------------------------------------------------------
# Feature 6: All 12 Stage x Scale x Algo Hydra Compositions + 168-GPU Buffer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_name,num_nodes,replicas,dp_size,expected_envs,expected_inflight,expected_buf",
    [
        ("train_qwen3.8_27b_rpent_async_grpo_stage1_4env_88gpu", 8, 32, 8, 4, 160, 288),
        ("train_qwen3.8_27b_rpent_async_grpo_stage2_6env_88gpu", 8, 32, 8, 6, 160, 288),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_88gpu",
            8,
            32,
            8,
            6,
            160,
            288,
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_4env_168gpu",
            16,
            64,
            16,
            4,
            256,
            384,
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage2_6env_168gpu",
            16,
            64,
            16,
            6,
            256,
            384,
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_sim2real_168gpu",
            16,
            64,
            16,
            6,
            256,
            384,
        ),
    ],
)
@pytest.mark.parametrize("algo_mode", ["tis", "bypass"])
def test_all_12_stage_scale_algo_hydra_configs(
    monkeypatch,
    config_name,
    num_nodes,
    replicas,
    dp_size,
    expected_envs,
    expected_inflight,
    expected_buf,
    algo_mode,
):
    from hydra import compose, initialize_config_dir

    import rlinf.config as cfg_mod
    from rlinf.agents.rpent.simulators import mixed_simulators

    cfg_dir = Path(__file__).resolve().parents[2] / "examples/agent/rpent/config"
    monkeypatch.setenv("ROBOLAB_POOL_URL", "http://10.0.0.9:28564")
    with initialize_config_dir(version_base="1.1", config_dir=str(cfg_dir)):
        cfg = compose(config_name=config_name, overrides=[f"rpent_algo={algo_mode}"])

    assert int(cfg.cluster.num_nodes) == num_nodes
    assert int(cfg.data.rollout_batch_size) == 128
    assert int(cfg.rollout_buffer.max_inflight_groups) == expected_inflight
    assert int(cfg.rollout_buffer.max_buffered_groups) == expected_buf
    assert int(cfg.rollout.max_running_requests) == 64
    assert int(cfg.rollout.cuda_graph_max_bs) == 64
    assert int(cfg.rollout.sglang.torch_compile_max_bs) == 64
    assert float(cfg.rollout.gpu_memory_utilization) == pytest.approx(0.85)
    assert int(cfg.algorithm.sampling_params.max_new_tokens) == 8192
    assert cfg.algorithm.grpo_normalize_std is False
    assert cfg.agentloop.mask_truncated_turn is False
    assert int(cfg.agentloop.max_turns) == 40
    assert int(cfg.agentloop.max_turns_per_env.robodojo) == 60
    assert int(cfg.tools.rpent.max_actions_per_call) == 4
    assert cfg.env.rpent.robolab.endpoint == "http://10.0.0.9:28564"

    if algo_mode == "tis":
        assert cfg.algorithm.recompute_logprobs is True
        assert cfg.algorithm.importance_sampling_fix is True
        assert float(cfg.algorithm.importance_sampling_clip) == pytest.approx(2.0)
        assert float(cfg.algorithm.importance_sampling_mask_low) == pytest.approx(0.2)
        assert float(cfg.algorithm.importance_sampling_mask_high) == pytest.approx(5.0)
        assert int(cfg.algorithm.n_minibatches) == 2
    else:
        assert cfg.algorithm.recompute_logprobs is False
        assert cfg.algorithm.importance_sampling_fix is False
        assert cfg.algorithm.importance_sampling_mask_low is None
        assert cfg.algorithm.importance_sampling_mask_high is None
        assert int(cfg.algorithm.n_minibatches) == 1

    sims = mixed_simulators(cfg)
    assert len(sims) == expected_envs
    assert sum(cfg.rollout_buffer.max_inflight_per_task.values()) == expected_inflight
    for task_name, inf_cap in cfg.rollout_buffer.max_inflight_per_task.items():
        assert cfg.rollout_buffer.max_buffered_per_task[task_name] >= inf_cap

    fake_placement = SimpleNamespace(
        is_collocated=True,
        is_disaggregated=False,
        placement_mode=SimpleNamespace(name="COLLOCATED"),
        rollout_num_model_instances=replicas,
        actor_dp_size=dp_size,
    )
    monkeypatch.setattr(cfg_mod, "Cluster", lambda *a, **k: None)
    monkeypatch.setattr(cfg_mod, "version", lambda _name: "0.5.12.post1")
    monkeypatch.setattr(
        cfg_mod, "ModelParallelComponentPlacement", lambda *a, **k: fake_placement
    )
    cfg_mod.validate_reasoning_cfg(cfg)
    cfg_mod.validate_rpent_async_cfg(cfg)


def test_rpent_episode_timeout_excludes_collocated_pause_across_version_bump(
    monkeypatch,
):
    """Collocated training pauses bump weight version (v -> v+1) even when the
    turn resumes cleanly with version_start == version_end == v+1. Ensure the
    pause duration is capped instead of triggering spurious episode_timeout,
    while genuine active timeouts with no version bump still fire."""
    import asyncio

    from rlinf.agents.rpent import agent_loop as al_mod

    AgentLoopOutput = al_mod.AgentLoopOutput

    clock = [1000.0]
    monkeypatch.setattr(al_mod.time, "monotonic", lambda: clock[0])

    class FakeSimClient:
        def __init__(self, _client):
            pass

        async def execute(self, endpoint, sid, name, args):
            clock[0] += 5.0
            return (
                {"text": "ok", "success": False, "truncated": False, "done": False},
                [],
            )

    monkeypatch.setattr(al_mod, "SimPoolClient", FakeSimClient)

    def make_worker():
        worker = object.__new__(al_mod.RPentAgentLoopWorker)
        worker.cfg = OmegaConf.create(
            {
                "agentloop": {
                    "episode_timeout_s": 500.0,
                    "max_turns": 5,
                    "merge_prefix_turns": False,
                },
                "runner": {"synchronous": False, "seq_length": 65536},
                "tools": {"rpent": {}},
            }
        )
        worker._episode_sem = None
        worker._compaction = None
        worker._latest_rollout_version = None
        worker._mask_truncated_turn = False
        worker._process_reward_envs = frozenset()
        worker._process_reward_cap = 0.5
        worker._length_penalty_soft_tokens = 3072
        worker._length_penalty_max_tokens = 8192
        worker._length_penalty_coef = 0.0
        worker._truncation_penalty = None
        worker.agentic_tokenizer = SimpleNamespace(
            encode=lambda *a, **k: [1, 2],
            tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _t: -1),
        )
        worker._endpoint_for = lambda task: "http://fake:28564"
        worker._client = lambda: None
        worker._max_turns_for = lambda env_name: 5

        async def fake_open(_client, _endpoint, _task):
            return (
                {
                    "session_id": "sid-1",
                    "environment": "robolab",
                    "system_prompt": "sys",
                    "user_message": "task",
                    "initial_observation": "obs",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "move_to",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "done": False,
                    "success": False,
                    "truncated": False,
                    "init_state_id": 0,
                },
                [],
            )

        async def fake_close(_client, _endpoint, _sid):
            return None

        worker._open_session = fake_open
        worker._close_session = fake_close
        return worker

    # Case 1: Turn 0 runs under v=0; Turn 1 sleeps 2000s across Megatron pause
    # and resumes cleanly at v_start=1, v_end=1; Turn 2 finishes episode.
    # Should NOT timeout despite 2000s > 500s.
    worker = make_worker()
    turn_plan = [
        (10.0, 0, 0, [{"id": "c0", "name": "move_to", "arguments": {}}]),
        (2000.0, 1, 1, [{"id": "c1", "name": "move_to", "arguments": {}}]),
        (10.0, 1, 1, []),
    ]
    idx = [0]

    async def fake_sample_turn(
        episode_id, turn_idx, conv, history, weight_version=None, store_dir=None
    ):
        dt, v_s, v_e, calls = turn_plan[idx[0]]
        idx[0] += 1
        clock[0] += dt
        out = AgentLoopOutput(
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            response_mask=[1, 1],
            response_text="ok",
            version_start=v_s,
            version_end=v_e,
            is_end=(not calls),
        )
        msg = {
            "content": "ok",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": "{}"},
                }
                for c in calls
            ],
        }
        return out, calls, msg, "stop", weight_version

    worker._sample_turn = fake_sample_turn
    res = asyncio.run(worker._run_episode({"environment": "robolab"}))
    assert len(res.single_turn_outputs) == 3
    assert worker._latest_rollout_version == 1

    # Case 2: New episode starts when _latest_rollout_version == 1, Turn 0 sleeps
    # 2000s across pause and resumes at v_start=2, v_end=2 -> capped, no timeout.
    turn_plan[:] = [
        (2000.0, 2, 2, [{"id": "c0", "name": "move_to", "arguments": {}}]),
        (10.0, 2, 2, []),
    ]
    idx[0] = 0
    res2 = asyncio.run(worker._run_episode({"environment": "robolab"}))
    assert len(res2.single_turn_outputs) == 2
    assert worker._latest_rollout_version == 2

    # Case 3: Genuine stall (600s > 500s) with NO version bump (stays at v=2)
    # MUST still raise episode_timeout.
    turn_plan[:] = [
        (600.0, 2, 2, [{"id": "c0", "name": "move_to", "arguments": {}}]),
        (10.0, 2, 2, []),
    ]
    idx[0] = 0
    with pytest.raises(al_mod.RPentEpisodeError) as exc_info:
        asyncio.run(worker._run_episode({"environment": "robolab"}))
    assert exc_info.value.kind == "episode_timeout"
