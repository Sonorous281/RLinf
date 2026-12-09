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

"""Spec v2.0 [P0-4 & P2-Def]: Zero-leak disk image replay cleanup across all drop/shutdown paths & barrier hoist."""

from __future__ import annotations

import ast
import asyncio
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace

from rlinf.data.schema.reasoning_results import (
    DynamicRolloutResult,
    GroupMetadata,
    PayloadRef,
)
from rlinf.scheduler.channel.channel_worker import LocalChannel
from rlinf.workers.rollout.session_server.payload import (
    PayloadCollector,
    PayloadDiscard,
    PayloadPart,
)
from rlinf.workers.rollout_buffer.rollout_buffer_worker import RolloutBufferWorker


def _make_replay_dir(root: Path, episode_name: str) -> Path:
    d = root / episode_name / "training_images"
    d.mkdir(parents=True, exist_ok=True)
    (d / "turn_0.safetensors").write_bytes(b"fake-pixels")
    return d


def _make_part(group_id: int, replay_dir: Path) -> PayloadPart:
    return PayloadPart(
        group_id=group_id,
        traj_index=0,
        turn_index=0,
        input_ids=[1, 2],
        output_ids=[3],
        logprobs=None,
        version_start=0,
        weight_version=0,
        finish_reason={"type": "stop"},
        replay_dirs=(str(replay_dir),),
    )


def test_release_payload_deletes_replay_dirs_on_equal_reward_and_stale_drop(
    tmp_path: Path,
) -> None:
    """RolloutBufferWorker._release_payload deletes GroupMetadata.replay_dirs even when result is None."""
    dir_eq = _make_replay_dir(tmp_path, "eq_drop_group_1")
    dir_stale = _make_replay_dir(tmp_path, "stale_drop_group_2")

    # Verify DynamicRolloutResult.group_metadata() populates replay_dirs automatically
    res = DynamicRolloutResult(
        num_sequence=2,
        group_size=2,
        group_id=1,
        idx_to_traj=[0, 1],
        input_ids=[[1, 2, 3], [1, 2, 4]],
        is_end=[True, True],
        rewards=[0.0, -0.1],
        prompt_lengths=[2, 2],
        response_lengths=[1, 1],
        multi_modal_inputs=[
            {"pixel_refs": [{"path": str(dir_eq / "turn_0.safetensors")}]},
            None,
        ],
        extra_fields_traj={"task_reward": [0.0, 0.0]},
    )
    meta_eq = res.group_metadata()
    assert str(dir_eq) in meta_eq.replay_dirs
    meta_eq.payload_ref = PayloadRef(locator="channel://payload_0", key=1)

    meta_stale = GroupMetadata(
        group_id=2,
        rewards=[1.0, 0.0],
        earliest_version=0,
        completion_version=0,
        num_gen_tokens=2,
        num_generate_calls=2,
        payload_ref=PayloadRef(locator="channel://payload_0", key=2),
        replay_dirs=(str(dir_stale),),
    )

    removed_channel_keys: list[int] = []

    class FakePayloadChannel:
        name = "payload_0"

        def remove_key(self, key: int, async_op: bool = True):
            removed_channel_keys.append(key)
            return SimpleNamespace(async_wait=lambda: asyncio.sleep(0))

    worker = object.__new__(RolloutBufferWorker)
    worker._payload_channels = [FakePayloadChannel()]

    asyncio.run(worker._release_payload(meta_eq, None))
    asyncio.run(worker._release_payload(meta_stale, None))

    assert removed_channel_keys == [1, 2]
    assert not dir_eq.exists()
    assert not dir_stale.exists()


def test_rollout_buffer_stop_and_payload_collector_clear_cleanup_all_replay_dirs(
    tmp_path: Path,
) -> None:
    """PayloadCollector.remove_key/clear/PayloadDiscard, LocalChannel.remove_key, and RolloutBufferWorker.stop clean disk."""
    dir_p1 = _make_replay_dir(tmp_path, "collector_g10")
    dir_p2 = _make_replay_dir(tmp_path, "collector_g11")
    dir_p3 = _make_replay_dir(tmp_path, "collector_g12")

    collector = PayloadCollector()
    list(collector.collect(_make_part(10, dir_p1), key=10))
    collector.remove_key(10)
    assert not dir_p1.exists()

    list(collector.collect(_make_part(11, dir_p2), key=11))
    list(collector.collect(PayloadDiscard(group_id=11), key=11))
    assert not dir_p2.exists()

    list(collector.collect(_make_part(12, dir_p3), key=12))
    collector.clear()
    assert not dir_p3.exists()

    # 2. LocalChannel.remove_key cleans unfetched PayloadPart / DynamicRolloutResult on disk
    dir_ch = _make_replay_dir(tmp_path, "channel_unfetched_g20")
    ch = LocalChannel()
    ch.put(_make_part(20, dir_ch), weight=1, key=20)
    assert dir_ch.exists()
    ch.remove_key(20)
    assert not dir_ch.exists()

    # 3. RolloutBufferWorker.stop cleans all buffered replay directories
    dir_stop1 = _make_replay_dir(tmp_path, "stop_g30")
    dir_stop2 = _make_replay_dir(tmp_path, "stop_g31")
    meta_30 = GroupMetadata(
        group_id=30,
        rewards=[1.0],
        earliest_version=0,
        completion_version=0,
        num_gen_tokens=1,
        num_generate_calls=1,
        replay_dirs=(str(dir_stop1),),
    )
    res_31 = {
        "multi_modal_inputs": [
            {"pixel_refs": [{"path": str(dir_stop2 / "turn_0.safetensors")}]}
        ]
    }
    meta_31 = GroupMetadata(
        group_id=31,
        rewards=[0.0],
        earliest_version=0,
        completion_version=0,
        num_gen_tokens=1,
        num_generate_calls=1,
    )
    worker = object.__new__(RolloutBufferWorker)
    worker._resident_task = None
    worker.buffer = SimpleNamespace(
        tasks={
            "robolab": {
                "buffer": {
                    30: (meta_30, None),
                    31: (meta_31, res_31),
                }
            }
        }
    )

    asyncio.run(worker.stop())
    assert not dir_stop1.exists()
    assert not dir_stop2.exists()


def test_actor_offload_optimizer_barrier_never_skips_across_ranks() -> None:
    """Verify torch.distributed.barrier() is outside `if step_replay_dirs:` so empty-dir ranks never deadlock."""
    from rlinf.workers.actor.ma_megatron_actor_worker import MAMegatronActor

    src = textwrap.dedent(inspect.getsource(MAMegatronActor.run_training))
    tree = ast.parse(src)

    found_cleanup_if = False
    found_unconditional_barrier = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            if "cleanup_after_step" in test_src:
                for child in node.body:
                    if isinstance(child, ast.If) and "step_replay_dirs" in ast.unparse(
                        child.test
                    ):
                        found_cleanup_if = True
                        inner_src = ast.unparse(child)
                        assert "barrier()" not in inner_src
                    if isinstance(child, ast.If) and "is_initialized()" in ast.unparse(
                        child.test
                    ):
                        if "barrier()" in ast.unparse(child):
                            found_unconditional_barrier = True

    assert found_cleanup_if, "Expected `if step_replay_dirs:` inside cleanup_after_step block"
    assert found_unconditional_barrier, "Expected `torch.distributed.barrier()` hoisted outside `if step_replay_dirs:`"
