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

"""Offline CPU verification of Stage 1/2/3 Hydra validate_cfg + real Megatron Cosine LR scheduler."""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

import rlinf.config as config_mod
from rlinf.config import validate_cfg
from rlinf.utils.initialize import set_megatron_args

REPO_ROOT = Path(__file__).resolve().parents[2]
RPENT_CFG_DIR = REPO_ROOT / "examples" / "agent" / "rpent" / "config"

# Exact opt_param_scheduler state_dict recorded in Stage 1 global_step_70 checkpoint:
#   /mnt/public/xzxuan/runs/rpent-qwen3.8-27b-async-grpo-stage1-5env-176gpu/
#     checkpoints/global_step_70/actor/iter_0000070/mp_rank_00/model_optim_rng.pt
STEP70_OPT_PARAM_SCHEDULER_SD = {
    "max_lr": 1e-6,
    "lr_warmup_steps": 0.0,
    "num_steps": 71680,  # 70 RL steps * 2 minibatches * 512 samples/iter = 140 * 512
    "lr_decay_style": "constant",
    "lr_decay_steps": 143360,  # Stage 1 lr_decay_iters=280 * 512
    "min_lr": 0.0,
    "start_wd": 0.0,
    "end_wd": 0.0,
    "wd_incr_style": "constant",
    "wd_incr_steps": 51200000,
}


def _patch_validate_cfg_for_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub Cluster, placement, and HF AutoConfig so real rlinf.config.validate_cfg runs on CPU."""

    class _FakeCluster:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.num_accelerators = 128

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
            actor_world_size=128,
            rollout_num_model_instances=128 // r_tp,
            get_world_size=lambda role: 128,
        )

    fake_text_cfg = SimpleNamespace(
        model_type="qwen3_5_text",
        vocab_size=248320,
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        rope_theta=10000000.0,
        rope_parameters={"rope_theta": 10000000.0, "rope_type": "default"},
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        mtp_num_hidden_layers=1,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
    )
    fake_hf_cfg = SimpleNamespace(
        model_type="qwen3_5",
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=fake_text_cfg,
        vocab_size=248320,
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        max_position_embeddings=262144,
        rms_norm_eps=1e-6,
        rope_theta=10000000.0,
        rope_parameters={"rope_theta": 10000000.0, "rope_type": "default"},
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_bias=False,
        tie_word_embeddings=False,
        mtp_num_hidden_layers=1,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
    )

    monkeypatch.setattr(config_mod, "Cluster", _FakeCluster)
    monkeypatch.setattr(config_mod, "ModelParallelComponentPlacement", _fake_placement)
    monkeypatch.setattr(config_mod, "version", lambda _pkg: "0.5.22")
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *a, **kw: fake_hf_cfg,
    )


def _compose_and_validate(cfg_name: str, monkeypatch: pytest.MonkeyPatch):
    _patch_validate_cfg_for_cpu(monkeypatch)
    with initialize_config_dir(version_base="1.1", config_dir=str(RPENT_CFG_DIR)):
        cfg = compose(config_name=cfg_name)
    return validate_cfg(cfg)


def test_validate_cfg_stage1_stage2_stage3_compaction_gaf_and_lr_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real rlinf.config.validate_cfg must pass with zero errors across Stage 1/2/3."""
    s1 = _compose_and_validate(
        "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_176gpu", monkeypatch
    )
    s2 = _compose_and_validate(
        "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_176gpu", monkeypatch
    )
    s3 = _compose_and_validate(
        "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_176gpu", monkeypatch
    )

    # Base default aligned to 10/4/4
    with initialize_config_dir(version_base="1.1", config_dir=str(RPENT_CFG_DIR)):
        base = compose(config_name="train_qwen3.8_27b_rpent_async_base")
    assert (
        base.agentloop.history_compaction.keep_messages,
        base.agentloop.history_compaction.keep_recent_images,
        base.agentloop.history_compaction.keep_recent_thinking,
    ) == (10, 4, 4)

    # Stage 1: explicit 6/2/2 & 3072/0.15, constant LR, GAF=true
    assert s1.runner.max_steps == 80
    assert s1.actor.model.gradient_accumulation_fusion is True
    assert s1.actor.lr_sched.lr_decay_style == "constant"
    assert s1.agentloop.length_penalty_soft_tokens == 3072
    assert s1.agentloop.length_penalty_coef == pytest.approx(0.15)
    assert (
        s1.agentloop.history_compaction.keep_messages,
        s1.agentloop.history_compaction.keep_recent_images,
        s1.agentloop.history_compaction.keep_recent_thinking,
    ) == (6, 2, 2)

    # Stage 2 & Stage 3: explicit 10/4/4 & 2048/0.20, cosine LR override, GAF=true, dual-arm quotas
    for cfg, exp_steps, exp_robolab_max, exp_mastered_w in (
        (s2, 130, 20, 0.15),
        (s3, 150, 22, 0.30),
    ):
        assert cfg.runner.max_steps == exp_steps
        assert cfg.actor.model.gradient_accumulation_fusion is True
        assert cfg.actor.optim.lr == pytest.approx(1.0e-6)
        assert cfg.actor.lr_sched.lr == pytest.approx(1.0e-6)
        assert cfg.actor.lr_sched.max_lr == pytest.approx(1.0e-6)
        assert cfg.actor.lr_sched.min_lr == pytest.approx(1.5e-7)
        assert cfg.actor.lr_sched.lr_decay_style == "cosine"
        assert cfg.actor.lr_sched.lr_decay_iters == 320
        assert cfg.actor.lr_sched.start_weight_decay == pytest.approx(0.0)
        assert cfg.actor.lr_sched.end_weight_decay == pytest.approx(0.0)
        assert cfg.actor.lr_sched.use_checkpoint_opt_param_scheduler is False
        assert cfg.actor.lr_sched.override_opt_param_scheduler is True
        assert cfg.algorithm.kl_beta == pytest.approx(0.0)
        assert cfg.agentloop.length_penalty_soft_tokens == 2048
        assert cfg.agentloop.length_penalty_coef == pytest.approx(0.20)
        assert (
            cfg.agentloop.history_compaction.keep_messages,
            cfg.agentloop.history_compaction.keep_recent_images,
            cfg.agentloop.history_compaction.keep_recent_thinking,
        ) == (10, 4, 4)
        assert cfg.rollout_buffer.min_groups_per_task.robouniverse == 10
        assert cfg.rollout_buffer.max_groups_per_task.robouniverse == 36
        assert cfg.rollout_buffer.min_groups_per_task.robotwin == 12
        assert cfg.rollout_buffer.max_groups_per_task.robotwin == 36
        assert cfg.rollout_buffer.min_groups_per_task.robolab == 8
        assert cfg.rollout_buffer.max_groups_per_task.robolab == exp_robolab_max
        assert sum(dict(cfg.rollout_buffer.min_groups_per_task).values()) == 60
        assert sum(dict(cfg.rollout_buffer.max_groups_per_task).values()) >= 128
        assert cfg.rollout_buffer.difficulty_sampler.mastered_weight == pytest.approx(
            exp_mastered_w
        )


def _expected_cosine_lr(
    rl_step: int,
    *,
    max_lr: float = 1.0e-6,
    min_lr: float = 1.5e-7,
    lr_decay_iters: int = 320,
    minibatches_per_step: int = 2,
) -> float:
    ratio = (rl_step * minibatches_per_step) / lr_decay_iters
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


def test_real_megatron_cosine_scheduler_resume_from_step70_through_stage2_and_stage3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instantiate real Megatron OptimizerParamScheduler via RLinf's set_megatron_args +
    get_optimizer_param_scheduler, load Stage 1 global_step_70 state_dict, verify exact
    continuous cosine decay from Step 70 -> Step 130 (Stage 2) -> Step 150 (Stage 3).
    """
    from megatron.training import global_vars
    from megatron.training.training import get_optimizer_param_scheduler

    # Optional: if RPENT_VERIFY_REAL_STEP70_CKPT=1 and the real checkpoint exists, cross-check it!
    step70_sd = dict(STEP70_OPT_PARAM_SCHEDULER_SD)
    real_ckpt_path = Path(
        "/mnt/public/xzxuan/runs/rpent-qwen3.8-27b-async-grpo-stage1-5env-176gpu"
        "/checkpoints/global_step_70/actor/iter_0000070/mp_rank_00/model_optim_rng.pt"
    )
    if os.environ.get("RPENT_VERIFY_REAL_STEP70_CKPT") == "1" and real_ckpt_path.is_file():
        loaded_ckpt = torch.load(real_ckpt_path, map_location="cpu", weights_only=False)
        assert loaded_ckpt["iteration"] == 70
        assert loaded_ckpt["opt_param_scheduler"] == STEP70_OPT_PARAM_SCHEDULER_SD
        step70_sd = loaded_ckpt["opt_param_scheduler"]

    s2 = _compose_and_validate(
        "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_176gpu", monkeypatch
    )
    s3 = _compose_and_validate(
        "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_176gpu", monkeypatch
    )

    # Megatron global_batch_size for 128 groups * 8 trajs / 2 minibatches = 512 samples/iter
    # (1 RL step = 2 Megatron optimizer_step increments of 512 = 1024 samples).
    gbs_per_iter = 512
    n_minibatches = int(s2.algorithm.n_minibatches)
    assert n_minibatches == 2

    def _build_scheduler_for_cfg(actor_cfg):
        global_vars._GLOBAL_ARGS = None
        args = set_megatron_args(actor_cfg)
        args.global_batch_size = gbs_per_iter
        param = torch.nn.Parameter(torch.zeros(4))
        optimizer = torch.optim.AdamW([param], lr=float(actor_cfg.optim.lr), weight_decay=0.0)
        return optimizer, get_optimizer_param_scheduler(optimizer)

    saved_global_args = global_vars._GLOBAL_ARGS
    try:
        # 1) Stage 2 resumes from Stage 1 global_step_70 (constant 1e-6, num_steps=71680)
        opt_s2, sched_s2 = _build_scheduler_for_cfg(s2.actor)
        sched_s2.load_state_dict(step70_sd)

        lr_step70 = opt_s2.param_groups[0]["lr"]
        assert sched_s2.num_steps == 71680
        assert sched_s2.lr_decay_style == "cosine"
        assert sched_s2.lr_decay_steps == 320 * gbs_per_iter
        assert lr_step70 == pytest.approx(_expected_cosine_lr(70), rel=1e-6)
        assert lr_step70 == pytest.approx(6.579134e-7, rel=1e-4)
        assert lr_step70 < 9.0e-7 and lr_step70 > 2.0e-7  # Neither stuck at 1e-6 nor dropped to min_lr

        # 2) Simulate 60 RL steps (Step 71..130): strictly monotonically decreasing
        lrs_by_step: dict[int, float] = {70: lr_step70}
        prev_lr = lr_step70
        for rl_step in range(71, 131):
            for _mb in range(n_minibatches):
                sched_s2.step(increment=gbs_per_iter)
            cur_lr = opt_s2.param_groups[0]["lr"]
            assert cur_lr < prev_lr, f"LR failed to decrease at step {rl_step}: {cur_lr} >= {prev_lr}"
            assert cur_lr == pytest.approx(_expected_cosine_lr(rl_step), rel=1e-6)
            lrs_by_step[rl_step] = cur_lr
            prev_lr = cur_lr

        # Verify key checkpoints along Stage 2 trajectory
        assert lrs_by_step[100] == pytest.approx(4.123595e-7, rel=1e-4)
        assert lrs_by_step[130] == pytest.approx(2.216254e-7, rel=1e-4)
        assert sched_s2.num_steps == 130 * n_minibatches * gbs_per_iter

        # 3) Save Step 130 state_dict and resume with Stage 3 config -> ZERO jump, decay to Step 150
        step130_sd = sched_s2.state_dict()
        opt_s3, sched_s3 = _build_scheduler_for_cfg(s3.actor)
        sched_s3.load_state_dict(step130_sd)

        lr_s3_start = opt_s3.param_groups[0]["lr"]
        assert sched_s3.num_steps == sched_s2.num_steps
        assert lr_s3_start == pytest.approx(lrs_by_step[130], rel=1e-9)

        prev_lr = lr_s3_start
        for rl_step in range(131, 151):
            for _mb in range(n_minibatches):
                sched_s3.step(increment=gbs_per_iter)
            cur_lr = opt_s3.param_groups[0]["lr"]
            assert cur_lr < prev_lr
            assert cur_lr == pytest.approx(_expected_cosine_lr(rl_step), rel=1e-6)
            lrs_by_step[rl_step] = cur_lr
            prev_lr = cur_lr

        assert lrs_by_step[150] == pytest.approx(1.581663e-7, rel=1e-4)
        assert lrs_by_step[150] > 1.5e-7
    finally:
        global_vars._GLOBAL_ARGS = saved_global_args
