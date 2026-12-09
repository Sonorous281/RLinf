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

"""Regression tests for RoboPaint 3-stage integration, timeout safety, and sampler metrics."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from rlinf.agents.rpent.agent_loop import RPentAgentLoopWorker
from rlinf.agents.rpent.simulators import mixed_simulators
from rlinf.workers.agent.agent_loop import AgentLoopOutput
from rlinf.workers.rollout_buffer.difficulty_sampler import (
    DifficultySamplerConfig,
    HierarchicalDifficultySampler,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBuffer

_CONFIG_DIR = str(
    (
        Path(__file__).resolve().parents[2] / "examples" / "agent" / "rpent" / "config"
    ).resolve()
)


@pytest.mark.parametrize(
    ("config_name", "expected_envs", "expected_paint_substrings"),
    [
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_88gpu",
            {"robolab", "robopaint", "maniskill", "libero", "metaworld"},
            ["robopaint/stage1/train.jsonl"],
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_88gpu",
            {
                "robolab",
                "robotwin",
                "robouniverse",
                "robopaint",
                "maniskill",
                "libero",
                "metaworld",
            },
            ["robopaint/stage1/train.jsonl", "robopaint/stage2/train.jsonl"],
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_88gpu",
            {
                "robolab",
                "robotwin",
                "robouniverse",
                "robopaint",
                "maniskill",
                "libero",
                "metaworld",
            },
            ["robopaint/stage2/train.jsonl", "robopaint/stage3/train.jsonl"],
        ),
    ],
)
def test_robopaint_3stage_88gpu_configs_compose_and_avoid_port_collisions(
    config_name: str,
    expected_envs: set[str],
    expected_paint_substrings: list[str],
) -> None:
    with initialize_config_dir(config_dir=_CONFIG_DIR, version_base=None):
        cfg = compose(config_name=config_name)
    specs = mixed_simulators(cfg)
    assert set(specs) == expected_envs
    assert specs["robopaint"].endpoint.endswith(":28566")
    assert specs["maniskill"].endpoint.endswith(":28567")
    assert specs["robopaint"].max_actions_per_call == 16
    assert specs["robopaint"].max_episode_steps == 32
    assert specs["robopaint"].image_size == 512
    assert cfg.agentloop.max_turns_per_env.robopaint == 80
    assert cfg.agentloop.interrupt_turn_on_timeout is False

    paths = specs["robopaint"].train_data_paths
    if isinstance(paths, str):
        paths = [paths]
    assert len(paths) == len(expected_paint_substrings)
    for actual, want in zip(paths, expected_paint_substrings, strict=True):
        assert actual.endswith(want)


def test_rollout_buffer_sampler_metrics_use_sampler_prefix() -> None:
    buf = object.__new__(RolloutBuffer)
    buf._ongoing_wait_start = None
    buf._ongoing_wait_reason = None
    buf._metrics_window_start = 0.0
    buf._step_issued_groups = 0
    buf._step_received_groups = 0
    buf._step_dropped_groups = 0
    buf._step_dropped_by_reason = {}
    buf._step_batch_task_counts = {}
    buf._step_admission_wait = {"buffer_full": 0.0, "inflight_limit": 0.0}
    buf._step_batch_issue_versions = 0
    buf._step_batch_oldest_issue_version_ratio = 0.0
    buf.task_names_order = ["robolab"]
    buf.tasks = {
        "robolab": {
            "repeatedly_dropped_samples": set(),
            "buffer": [],
            "inflight": {},
        }
    }
    buf.release_step = 3
    buf._task_buffered = lambda _name: 0
    buf._task_inflight = lambda _name: 0
    buf.inflight_groups = lambda: 0
    buf._inflight_group_limit = lambda: 8
    buf.total_buffered = lambda: 0
    sampler = HierarchicalDifficultySampler(
        [{"query_id": f"q{i}"} for i in range(4)],
        DifficultySamplerConfig(enabled=True),
    )
    buf.task_samplers = {"robolab": sampler}
    buf.single_sampler = None

    metrics = buf.get_step_metrics()
    assert any(k.startswith("sampler/robolab/") for k in metrics)
    assert not any(k.startswith("rollout/buffer/sampler/") for k in metrics)


def test_agent_loop_pause_safe_timeout_does_not_cancel_inflight_weight_bump() -> None:
    worker = object.__new__(RPentAgentLoopWorker)
    worker.cfg = OmegaConf.create(
        {
            "runner": {"synchronous": False, "async_mode": True, "seq_length": 4096},
            "algorithm": {"group_size": 2},
            "data": {"rollout_batch_size": 1},
            "env": {
                "rpent": {
                    "robopaint": {
                        "endpoint": "http://paint.invalid",
                        "train_data_paths": "/tmp/train.jsonl",
                        "max_actions_per_call": 16,
                        "max_episode_steps": 32,
                        "image_size": 512,
                    }
                }
            },
            "tools": {
                "rpent": {
                    "tool_timeout_s": 5.0,
                    "queue_timeout_s": 5.0,
                    "open_timeout_s": 5.0,
                }
            },
            "agentloop": {
                "max_turns": 4,
                "episode_timeout_s": 0.05,
                "interrupt_turn_on_timeout": False,
                "merge_prefix_turns": False,
            },
        }
    )
    worker._simulators = mixed_simulators(worker.cfg)
    worker._episode_sem = None
    worker._compaction = None
    worker._thinking_enabled = True
    worker._latest_rollout_version = 0
    worker._interrupt_turn_on_timeout = False
    worker._episode_timeout_s_per_env = {"robopaint": 0.05}
    worker._tool_timeout_s_per_env = {"robopaint": 5.0}
    worker.agentic_tokenizer = SimpleNamespace(
        tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda _: 0)
    )
    worker.log_warning = lambda _: None

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sessions/open":
            return httpx.Response(
                200,
                json={
                    "session_id": "p1",
                    "system_prompt": "Paint",
                    "user_message": "Go",
                    "initial_observation": "Blank",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "submit_painting",
                                "parameters": {
                                    "type": "object",
                                    "properties": {},
                                    "additionalProperties": False,
                                },
                            },
                        }
                    ],
                    "environment": "robopaint",
                    "done": False,
                    "success": False,
                },
            )
        if request.url.path.endswith("/execute"):
            return httpx.Response(
                200,
                json={
                    "text": "Submitted",
                    "done": True,
                    "success": True,
                    "reward": 0.61,
                    "termination_reason": "submit_painting",
                    "canvas_sha256": "a" * 64,
                },
            )
        return httpx.Response(200, json={"closed": True})

    async def slow_paused_turn(**_):
        # Exceeds episode_timeout_s=0.05, simulating a collocated Megatron pause
        # where weight version bumps from 0 -> 1.
        await asyncio.sleep(0.12)
        turn = AgentLoopOutput(
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            response_mask=[1, 1],
            version_start=0,
            version_end=1,
        )
        call = {"id": "c1", "name": "submit_painting", "arguments": {}}
        msg = {
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "submit_painting", "arguments": "{}"}}
            ],
        }
        return turn, [call], msg, "stop", 1

    worker._sample_turn = slow_paused_turn

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            worker._http = http
            out = await worker.run_one_query(
                [],
                [
                    json.dumps(
                        {
                            "environment": "robopaint",
                            "task_name": "t1",
                            "dataset_version": "v2",
                            "reference_image": "stage1/t1/reference.png",
                            "reference_sha256": "0" * 64,
                            "seed": 107,
                        }
                    )
                ],
            )
        assert out.extra_fields["termination_reason"] == "submit_painting"
        assert out.extra_fields["reward"] == 0.61
        assert worker._latest_rollout_version == 1

    asyncio.run(scenario())


def test_rpent_episode_error_pickle_and_scorer_5xx_retry_and_sample_dump(
    monkeypatch, tmp_path
) -> None:
    """RPentEpisodeError survives Ray pickle round-trip, retries scorer 5xx, and dumps samples safely."""
    import pickle

    from rlinf.agents.rpent.agent_loop import RPentEpisodeError

    err = RPentEpisodeError("gateway timeout", kind="scorer_http", retryable=False)
    restored = pickle.loads(pickle.dumps(err))
    assert isinstance(restored, RPentEpisodeError)
    assert restored.kind == "scorer_http"
    assert restored.retryable is False
    assert str(restored) == "rpent_scorer_http: gateway timeout"

    default_err = pickle.loads(pickle.dumps(RPentEpisodeError("generic")))
    assert default_err.kind == "episode_error"
    assert default_err.retryable is True

    # SimpleNamespace cfg without .get() is a safe no-op; configured dir writes at most 2 samples.
    worker = object.__new__(RPentAgentLoopWorker)
    worker.cfg = SimpleNamespace(tools=SimpleNamespace(rpent=SimpleNamespace()))
    worker._maybe_dump_sample_images(
        environment="robolab",
        phase="init",
        images=[b"png0"],
        cameras=["over_shoulder_left_camera"],
    )

    dump_dir = tmp_path / "samples"
    worker.cfg = OmegaConf.create(
        {
            "runner": {"synchronous": False, "async_mode": True},
            "agentloop": {"max_infra_retries": 1, "infra_retry_backoff_s": 0.0},
            "rollout": {"replica_affinity": False},
            "tools": {"rpent": {"sample_image_dump_dir": str(dump_dir)}},
        }
    )
    for idx in range(3):
        worker._maybe_dump_sample_images(
            environment="robolab",
            phase="init",
            images=[f"png{idx}".encode()],
            cameras=["over_shoulder_right_camera"],
        )
    assert (dump_dir / "robolab_init_over_shoulder_right_camera_sample0.png").read_bytes() == b"png0"
    assert (dump_dir / "robolab_init_over_shoulder_right_camera_sample1.png").read_bytes() == b"png1"
    shoulders = list(dump_dir.glob("robolab_shoulders_*.jsonl"))
    assert len(shoulders) == 1
    assert len(shoulders[0].read_text().strip().splitlines()) == 3

    # scorer_http with HTTP 5xx is treated as retryable in run_one_query.
    worker._rollout_num_instances = 1
    worker.session_server_client = None
    worker.log_warning = lambda _: None
    calls = 0

    async def flaky_scorer(_task):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RPentEpisodeError("HTTP 503 busy", kind="scorer_http", retryable=False)
        return SimpleNamespace(extra_fields={})

    worker._run_episode = flaky_scorer
    out = asyncio.run(worker.run_one_query([1], [json.dumps({"environment": "robopaint"})]))
    assert calls == 2
    assert out.extra_fields["infra_retries"] == 1


@pytest.mark.parametrize(
    ("config_name", "num_nodes", "replicas", "dp_size", "phys_workers"),
    [
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_64gpu",
            6,
            24,
            6,
            {"robolab": 88, "robopaint": 168, "maniskill": 200, "libero": 240, "metaworld": 136},
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_80gpu",
            8,
            32,
            8,
            {"robolab": 88, "robopaint": 168, "maniskill": 200, "libero": 240, "metaworld": 136},
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu",
            8,
            32,
            8,
            {
                "robolab": 64,
                "robouniverse": 64,
                "robotwin": 120,
                "robopaint": 120,
                "maniskill": 104,
                "libero": 192,
                "metaworld": 88,
            },
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_80gpu",
            8,
            32,
            8,
            {
                "robolab": 72,
                "robouniverse": 72,
                "robotwin": 120,
                "robopaint": 120,
                "maniskill": 104,
                "libero": 176,
                "metaworld": 72,
            },
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_72gpu",
            8,
            32,
            8,
            {"robolab": 44, "robopaint": 84, "maniskill": 100, "libero": 120, "metaworld": 68},
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_72gpu",
            8,
            32,
            8,
            {
                "robolab": 32,
                "robouniverse": 32,
                "robotwin": 60,
                "robopaint": 60,
                "maniskill": 52,
                "libero": 96,
                "metaworld": 44,
            },
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_72gpu",
            8,
            32,
            8,
            {
                "robolab": 36,
                "robouniverse": 36,
                "robotwin": 60,
                "robopaint": 60,
                "maniskill": 52,
                "libero": 88,
                "metaworld": 36,
            },
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage1_5env_88gpu",
            8,
            32,
            8,
            {"robolab": 132, "robopaint": 252, "maniskill": 300, "libero": 360, "metaworld": 204},
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage2_7env_88gpu",
            8,
            32,
            8,
            {
                "robolab": 96,
                "robouniverse": 96,
                "robotwin": 180,
                "robopaint": 180,
                "maniskill": 156,
                "libero": 288,
                "metaworld": 132,
            },
        ),
        (
            "train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_88gpu",
            8,
            32,
            8,
            {
                "robolab": 108,
                "robouniverse": 108,
                "robotwin": 180,
                "robopaint": 180,
                "maniskill": 156,
                "libero": 264,
                "metaworld": 108,
            },
        ),
    ],
)
@pytest.mark.parametrize("algo_mode", ["tis", "bypass"])
def test_pear_72gpu_and_88gpu_3stage_configs_validate_and_fit_physical_pools(
    monkeypatch,
    config_name: str,
    num_nodes: int,
    replicas: int,
    dp_size: int,
    phys_workers: dict[str, int],
    algo_mode: str,
) -> None:
    import rlinf.config as cfg_mod
    from rlinf.runners.rpent_runner import validate_sim_pool_capacity

    with initialize_config_dir(config_dir=_CONFIG_DIR, version_base="1.1"):
        cfg = compose(config_name=config_name, overrides=[f"rpent_algo={algo_mode}"])

    assert int(cfg.cluster.num_nodes) == num_nodes
    assert int(cfg.data.sampling_batch_size) == int(cfg.rollout_buffer.max_inflight_groups)
    assert sum(cfg.rollout_buffer.max_inflight_per_task.values()) == int(
        cfg.rollout_buffer.max_inflight_groups
    )
    assert sum(cfg.rollout_buffer.min_groups_per_task.values()) <= 128
    non_isaac_max = sum(
        v
        for k, v in cfg.rollout_buffer.max_groups_per_task.items()
        if k not in {"robolab", "robouniverse", "robodojo"}
    )
    assert non_isaac_max >= 128 - sum(
        cfg.rollout_buffer.min_groups_per_task.get(k, 0)
        for k in ("robolab", "robouniverse", "robodojo")
    )

    sims = mixed_simulators(cfg)
    assert set(sims) == set(phys_workers)
    port_to_env = {s.endpoint.rsplit(":", 1)[-1]: name for name, s in sims.items()}
    assert len(port_to_env) == len(sims)

    validate_sim_pool_capacity(
        simulators=sims,
        default_endpoint=None,
        sampling_groups=int(cfg.data.sampling_batch_size),
        group_size=int(cfg.algorithm.group_size),
        num_agent_workers=num_nodes * 8,
        episodes_per_worker=None,
        fetch_health=lambda ep: {
            "ok": True,
            "workers_total": phys_workers[port_to_env[ep.rsplit(":", 1)[-1]]],
            "workers_idle": phys_workers[port_to_env[ep.rsplit(":", 1)[-1]]],
        },
    )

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
    assert cfg_mod.release_image_replay_enabled(cfg.rollout) is True
    assert float(cfg.rollout.sglang.mamba_full_memory_ratio) == pytest.approx(0.65)
    assert int(cfg.agentloop.max_scored_tokens) == 32768
    cfg_mod.validate_reasoning_cfg(cfg)
    cfg_mod.validate_rpent_async_cfg(cfg)


def test_least_inflight_trajectory_affinity_avoids_congested_replica_and_preserves_turn_pinning() -> (
    None
):
    """Least-Inflight replica affinity keeps per-trajectory turn pinning while routing new groups around slow instances."""
    import contextvars

    from rlinf.workers.agent.agent_loop import (
        AgentLoopOutput,
        MultiAgentLoopOutput,
        MultiAgentLoopWorker,
    )

    slow_gate = asyncio.Event()
    traj_turn_keys: list[list[int]] = []

    class _FakeWorker(MultiAgentLoopWorker):
        def __init__(self, rank: int = 0, num_instances: int = 8):
            self._rank = rank
            self.cfg = OmegaConf.create(
                {
                    "rollout": {"replica_affinity": True},
                    "algorithm": {"group_size": 4},
                }
            )
            self._rollout_num_instances = num_instances
            self.rollout_request_key = 0
            self.session_server_client = None
            self._traj_rollout_key = contextvars.ContextVar(
                f"traj_key_{rank}", default=None
            )
            self.print_outputs = False
            self.return_logprobs = False
            self.extra_keys_turn = None
            self.extra_keys_traj = None

        async def run_one_query(self, prompt_ids, answer=None):
            turns: list[int] = []
            for _ in range(3):
                k = self._traj_rollout_key.get()
                assert k is not None
                turns.append(k)
                if k == 2 and not slow_gate.is_set():
                    await slow_gate.wait()
                else:
                    await asyncio.sleep(0)
            traj_turn_keys.append(turns)
            return MultiAgentLoopOutput(
                single_turn_outputs=[
                    AgentLoopOutput(prompt_ids=[1], response_ids=[2], reward_score=1.0)
                ]
            )

    class _DummyChan:
        def put(self, item, async_op=True):
            return SimpleNamespace(async_wait=lambda: asyncio.sleep(0))

    async def _run() -> None:
        # Staggered initial cursor check across worker ranks
        w0 = _FakeWorker(rank=0, num_instances=8)
        w1 = _FakeWorker(rank=1, num_instances=8)
        assert w0._ensure_replica_load_tracker()[1] == 0
        assert w1._ensure_replica_load_tracker()[1] == 4

        out = _DummyChan()
        # Group 0 (size 4) takes instances {0, 1, 2, 3}; instance 2 stalls on slow_gate,
        # while {0, 1, 3} finish their 3 turns and release inflight back to 0.
        g0_task = asyncio.create_task(
            w0.run_agentloop_rollout_group(
                [1], "ans", group_size=4, output_channel=out, group_id=0
            )
        )
        for _ in range(10):
            await asyncio.sleep(0)
        assert w0._replica_inflight == [0, 0, 1, 0, 0, 0, 0, 0]

        # Next 4 sequential groups (16 trajectories) MUST all route around congested instance 2!
        for gid in range(1, 5):
            await w0.run_agentloop_rollout_group(
                [1], "ans", group_size=4, output_channel=out, group_id=gid
            )
            assert w0._replica_inflight[2] == 1

        # Verify none of those 16 completed trajectories touched congested instance 2,
        # and every trajectory stayed pinned to a single instance across all 3 turns.
        completed_so_far = list(traj_turn_keys)
        assert len(completed_so_far) == 3 + 16
        for turns in completed_so_far:
            assert len(set(turns)) == 1
        for turns in completed_so_far[3:]:
            assert turns[0] != 2

        slow_gate.set()
        await g0_task
        assert w0._replica_inflight == [0] * 8
        assert len(traj_turn_keys) == 20

    asyncio.run(_run())


def test_80gpu_stage2_and_stage3_schedule_and_actor_only_handoff(tmp_path) -> None:
    """80-GPU Stage 2 (145) & Stage 3 (225) save final checkpoints and actor-only handoff isolates data.pt."""
    from rlinf.utils.checkpoint import parse_global_step_from_checkpoint_path
    from rlinf.utils.runner_utils import check_progress
    from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker

    with initialize_config_dir(config_dir=_CONFIG_DIR, version_base="1.1"):
        cfg_s2 = compose(config_name="train_qwen3.8_27b_rpent_async_grpo_stage2_7env_80gpu")
        cfg_s3 = compose(
            config_name="train_qwen3.8_27b_rpent_async_grpo_stage3_7env_sim2real_80gpu"
        )

    assert int(cfg_s2.runner.max_steps) == 180
    assert int(cfg_s2.runner.save_interval) == 10
    assert bool(cfg_s2.rollout_buffer.difficulty_sampler.enabled) is True
    assert bool(cfg_s2.tools.rpent.store_images_on_disk) is True
    rp_s2 = [str(p) for p in cfg_s2.env.rpent.robopaint.train_data_paths]
    assert any("robopaint/stage1/train.jsonl" in p for p in rp_s2)
    assert any("robopaint/stage2/train.jsonl" in p for p in rp_s2)
    lib_s2 = cfg_s2.env.rpent.libero.train_data_paths
    lib_s2_list = [str(lib_s2)] if isinstance(lib_s2, str) else [str(p) for p in lib_s2]
    assert any("libero/stage23_train.jsonl" in p for p in lib_s2_list)
    _, save_180, end_180 = check_progress(180, 180, 0, int(cfg_s2.runner.save_interval), 0)
    assert save_180 is True and end_180 is True

    assert int(cfg_s3.runner.max_steps) == 260
    assert int(cfg_s3.runner.save_interval) == 10
    assert bool(cfg_s3.rollout_buffer.difficulty_sampler.enabled) is True
    assert bool(cfg_s3.tools.rpent.store_images_on_disk) is True
    rp_s3 = [str(p) for p in cfg_s3.env.rpent.robopaint.train_data_paths]
    assert any("robopaint/stage2/train.jsonl" in p for p in rp_s3)
    assert any("robopaint/stage3/train.jsonl" in p for p in rp_s3)
    assert not any("robopaint/stage1/train.jsonl" in p for p in rp_s3)
    _, save_260, end_260 = check_progress(260, 260, 0, int(cfg_s3.runner.save_interval), 0)
    assert save_260 is True and end_260 is True

    # Actor-only handoff dir (symlink actor/, omit data/data.pt) preserves global_step & isolates buffer state.
    src_ckpt = tmp_path / "stage1" / "checkpoints" / "global_step_65"
    (src_ckpt / "actor").mkdir(parents=True)
    (src_ckpt / "data").mkdir(parents=True)
    (src_ckpt / "data" / "data.pt").write_bytes(b"stale-5env-dataloader")

    handoff = tmp_path / "handoff_s1_to_s2" / "global_step_65"
    handoff.mkdir(parents=True)
    (handoff / "actor").symlink_to(src_ckpt / "actor")
    assert not (handoff / "data" / "data.pt").exists()
    assert parse_global_step_from_checkpoint_path(handoff) == 65

    warnings: list[str] = []
    buf_worker = object.__new__(RolloutBufferWorker)
    buf_worker.log_warning = warnings.append
    sentinel_dl = object()
    buf_worker.buffer = SimpleNamespace(
        task_dataloaders={"libero": sentinel_dl, "robopaint": sentinel_dl},
        task_samplers={},
        release_step=0,
    )
    asyncio.run(buf_worker.load_checkpoint(str(handoff / "data"), start_step=65))
    assert len(warnings) == 1 and "starts from the beginning" in warnings[0]
    assert buf_worker.buffer.release_step == 0


def test_in_memory_bf16_finish_capture_matches_disk_replay_bit_exact(tmp_path: Path) -> None:
    """finish_capture(..., store_dir=None) stores compact BF16 pixels bit-identical to disk replay without mmap leaks."""
    import gc

    import torch
    from safetensors.torch import save_file

    from rlinf.hybrid_engines.sglang.multimodal.replay import finish_capture
    from rlinf.utils.image_replay import replay_pixels
    from rlinf.utils.multimodal import materialize_multimodal_inputs

    for src_dtype in (torch.float32, torch.bfloat16):
        cap_path = tmp_path / f"capture_{src_dtype}.safetensors"
        torch.manual_seed(42)
        raw_pixels = torch.randn(20, 64, dtype=src_dtype)
        save_file(
            {
                "pixel_values": raw_pixels,
                "image_grid_thw": torch.tensor([[1, 2, 4], [1, 3, 4]], dtype=torch.long),
                "image_spans": torch.tensor([[2, 4], [6, 9]], dtype=torch.long),
                "prompt_token_ids": torch.tensor([10, 11, 99, 99, 12, 13, 99, 99, 99, 14], dtype=torch.long),
                "mrope_positions": torch.arange(30, dtype=torch.long).reshape(3, 10),
                "mrope_position_delta": torch.tensor([0], dtype=torch.long),
            },
            str(cap_path),
        )
        output_ids = [21, 22, 23]
        disk_dir = tmp_path / f"disk_store_{src_dtype}"

        entry_mem, hist_mem = finish_capture(cap_path, output_ids, previous=None, store_dir=None)
        entry_disk, hist_disk = finish_capture(cap_path, output_ids, previous=None, store_dir=str(disk_dir))

        assert hist_mem == hist_disk
        assert not (tmp_path / "nonexistent").exists()
        assert "pixel_refs" not in entry_mem
        assert entry_mem["pixel_values"].dtype == torch.bfloat16
        assert entry_mem["pixel_values"].is_contiguous()
        assert entry_mem["pixel_values_bytes"] == entry_disk["pixel_values_bytes"] == 20 * 64 * 2
        assert torch.equal(replay_pixels(entry_mem), replay_pixels(entry_disk))

        cap_path.unlink()
        gc.collect()
        maps_file = Path("/proc/self/maps")
        if maps_file.exists():
            assert cap_path.name not in maps_file.read_text()

        full_ids = torch.tensor([entry_mem["prompt_token_ids"] + output_ids], dtype=torch.long)
        attn = torch.ones_like(full_ids)
        mat_mem = materialize_multimodal_inputs([entry_mem], "cpu", input_ids=full_ids, attention_mask=attn)
        mat_disk = materialize_multimodal_inputs([entry_disk], "cpu", input_ids=full_ids, attention_mask=attn)
        assert set(mat_mem.keys()) == set(mat_disk.keys())
        for k in mat_mem:
            assert torch.equal(mat_mem[k], mat_disk[k])


def test_streaming_fold_prefix_turn_equivalence_and_eager_image_release() -> None:
    """Streaming fold_prefix_turn matches batch merge_prefix_turns and eagerly frees superseded response_images."""
    import gc
    import weakref

    import torch

    from rlinf.agents.rpent.history import fold_prefix_turn, merge_prefix_turns
    from rlinf.workers.agent.agent_loop import AgentLoopOutput

    class TrackedPixels(dict):
        """Dict subclass supporting weakref so we can prove immediate refcount release."""

    img_refs: list[weakref.ReferenceType] = []

    def _make_turn(
        turn_id: int,
        prompt_ids: list[int],
        response_ids: list[int],
        *,
        chain_id: int,
        invalid: bool = False,
    ) -> tuple[AgentLoopOutput, AgentLoopOutput]:
        px_stream = TrackedPixels({"pixel_values": torch.ones((4, 8), dtype=torch.bfloat16) * (turn_id + 1)})
        px_batch = {"pixel_values": px_stream["pixel_values"].clone()}
        img_refs.append(weakref.ref(px_stream))

        def _one(px):
            return AgentLoopOutput(
                prompt_ids=list(prompt_ids),
                response_ids=list(response_ids),
                response_mask=[1] * len(response_ids),
                response_logprobs=[-0.1 * (turn_id + 1)] * len(response_ids),
                response_weight_versions=[10 + turn_id] * len(response_ids),
                response_images=px,
                version_start=10 + turn_id,
                version_end=10 + turn_id,
                response_text=f"turn-{turn_id}",
                is_end=(turn_id == 4),
                extra_fields={
                    "turn_id": turn_id,
                    "chain_id": chain_id,
                    "generate_calls": 1,
                    "invalid_tool_call": invalid,
                    "invalid_response_mask": [1 if invalid else 0] * len(response_ids),
                    "invalid_tool_turns": 1 if invalid else 0,
                },
            )

        return _one(px_stream), _one(px_batch)

    max_scored = 7  # allows 3 turns of 2 tokens (=6 <= 7), splits when 4th turn of 2 tokens arrives (=8 > 7)
    stream_merged: list[AgentLoopOutput] = []
    batch_inputs: list[AgentLoopOutput] = []

    # Turn 0 (chain 1): 2 response tokens
    s0, b0 = _make_turn(0, [1, 2], [10, 11], chain_id=1)
    fold_prefix_turn(stream_merged, s0, max_scored)
    batch_inputs.append(b0)
    del s0
    assert img_refs[0]() is not None

    # Turn 1 (chain 1, invalid retry): folds into row 0 -> Turn 0's response_images MUST be freed immediately!
    s1, b1 = _make_turn(1, [1, 2, 10, 11, 90], [12, 13], chain_id=1, invalid=True)
    fold_prefix_turn(stream_merged, s1, max_scored)
    batch_inputs.append(b1)
    del s1
    gc.collect()
    assert img_refs[0]() is None, "Turn 0 response_images must be freed as soon as Turn 1 folds in"
    assert img_refs[1]() is not None

    # Turn 2 (chain 1): folds into row 0 (6 scored tokens <= 7) -> Turn 1's response_images freed immediately!
    s2, b2 = _make_turn(2, [1, 2, 10, 11, 90, 12, 13, 91], [14, 15], chain_id=1)
    fold_prefix_turn(stream_merged, s2, max_scored)
    batch_inputs.append(b2)
    del s2
    gc.collect()
    assert img_refs[1]() is None, "Turn 1 response_images must be freed as soon as Turn 2 folds in"
    assert img_refs[2]() is not None

    # Turn 3 (chain 1, exceeds max_scored=7 -> starts row 1; Turn 2's response_images MUST remain alive on row 0!)
    s3, b3 = _make_turn(3, [1, 2, 10, 11, 90, 12, 13, 91, 14, 15, 92], [16, 17], chain_id=1)
    fold_prefix_turn(stream_merged, s3, max_scored)
    batch_inputs.append(b3)
    del s3
    gc.collect()
    assert img_refs[2]() is not None, "Row 0 final response_images must stay alive across max_scored split"
    assert img_refs[3]() is not None

    # Turn 4 (chain 2 after compaction -> starts row 2; Turn 3's response_images MUST remain alive on row 1!)
    s4, b4 = _make_turn(4, [1, 2, 88, 89], [18, 19], chain_id=2)
    fold_prefix_turn(stream_merged, s4, max_scored)
    batch_inputs.append(b4)
    del s4
    gc.collect()
    assert img_refs[2]() is not None
    assert img_refs[3]() is not None
    assert img_refs[4]() is not None

    batch_merged = merge_prefix_turns(batch_inputs, max_scored)
    assert len(stream_merged) == len(batch_merged) == 3
    for s_row, b_row in zip(stream_merged, batch_merged, strict=True):
        assert s_row.prompt_ids == b_row.prompt_ids
        assert s_row.response_ids == b_row.response_ids
        assert s_row.response_mask == b_row.response_mask
        assert s_row.response_logprobs == b_row.response_logprobs
        assert s_row.response_weight_versions == b_row.response_weight_versions
        assert s_row.version_start == b_row.version_start
        assert s_row.version_end == b_row.version_end
        assert s_row.is_end == b_row.is_end
        assert s_row.extra_fields == b_row.extra_fields
        assert torch.equal(s_row.response_images["pixel_values"], b_row.response_images["pixel_values"])



