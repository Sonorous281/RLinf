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
"""CPU-only regression tests for RLinf PR #31 + hardening fixes:

1. ``_ShmBroadcastEnvelope`` is intentionally NOT a dataclass (preventing
   ``CollectiveGroup._get_object_info`` from splitting small tensors into
   ``DATACLASS_WITH_TENSORS``), round-trips through ``pickle`` + ``/dev/shm``
   with deduplicated & mixed-size/non-contiguous tensors, cleans up ``/dev/shm``,
   and never masks exceptions with ``BufferError``.
2. ``balance_dynamic_actor_batch(..., equal_size=True)`` enforces exact
   ``base/base+1`` row caps while preserving low migration ratio and tight
   FLOP balance.
3. ``_ChunkedVocabParallelLogProbs`` forward/backward matches ``F.cross_entropy``
   for both ``tp_size=1`` and ``tp_size=4`` (``temperature=1.0`` and ``!=1.0``).
4. ``assemble_deliveries`` falls back to serial ``assemble_delivery`` when any
   payload channel is local (avoiding ``async_op=True`` assertions) and
   prefetches all remote channels upfront before waiting.
"""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass, is_dataclass
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from rlinf.scheduler.collective.collective_group import CollectiveGroup
from rlinf.utils.distributed import (
    _ChunkedVocabParallelLogProbs,
    _ShmBroadcastEnvelope,
    balance_dynamic_actor_batch,
    close_and_unlink_shm,
    pack_cpu_tensors_to_shm,
    unpack_cpu_tensors_from_shm,
)
from rlinf.workers.rollout.session_server import assembly as assembly_mod


@dataclass
class _DummyPayloadItem:
    tag: str
    big_a: torch.Tensor
    big_a_alias: torch.Tensor
    big_noncontig: torch.Tensor
    small_noncontig: torch.Tensor
    token_ids: list[int]


def test_shm_broadcast_envelope_non_dataclass_and_roundtrip_cleanup():
    """_ShmBroadcastEnvelope must NOT be a dataclass, must classify as OBJECT
    in CollectiveGroup._get_object_info even when holding non-contiguous small
    tensors, must round-trip via pickle + /dev/shm with deduplicated refs, and
    must unlink cleanly on close_and_unlink_shm.
    """
    big_a = torch.arange(32 * 1024, dtype=torch.float32).reshape(256, 128)  # 128 KB
    # Non-contiguous large tensor (> 64 KB)
    big_noncontig = torch.arange(20 * 1024, dtype=torch.float32).reshape(128, 160).t()
    assert not big_noncontig.is_contiguous()
    # Non-contiguous small tensor (< 64 KB) that stays inside skeleton!
    small_noncontig = torch.arange(12, dtype=torch.int64).reshape(3, 4).t()
    assert not small_noncontig.is_contiguous()

    payload = [
        _DummyPayloadItem(
            tag="g0",
            big_a=big_a,
            big_a_alias=big_a,  # duplicate reference!
            big_noncontig=big_noncontig,
            small_noncontig=small_noncontig,
            token_ids=[1, 2, 3, 4],
        ),
        {"nested_ref": big_a, "tiny": small_noncontig},
    ]

    shm, wire = pack_cpu_tensors_to_shm(payload)
    assert shm is not None
    shm_name = shm.name
    try:
        assert isinstance(wire, _ShmBroadcastEnvelope)
        # Critical: must NOT trigger DATACLASS_WITH_TENSORS in CollectiveGroup!
        assert not is_dataclass(wire)
        dummy_cg = CollectiveGroup.__new__(CollectiveGroup)
        obj_type, tensor_data = CollectiveGroup._get_object_info(dummy_cg, wire)
        assert obj_type == CollectiveGroup.OBJECT
        assert tensor_data.cpu_tensors == []
        assert tensor_data.accel_tensors == []
        assert tensor_data.tensors_list is None
        assert tensor_data.skeleton is None

        # Deduplicated tensor refs: only 2 distinct large tensors packed (not 4!)
        assert len(wire.specs) == 2

        # Pickle roundtrip (both default protocol and HIGHEST_PROTOCOL)
        for proto in (pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL):
            wire_rt = pickle.loads(pickle.dumps(wire, protocol=proto))
            assert isinstance(wire_rt, _ShmBroadcastEnvelope)
            assert not is_dataclass(wire_rt)
            unpacked = unpack_cpu_tensors_from_shm(wire_rt)
            item = unpacked[0]
            assert item.tag == "g0"
            assert item.token_ids == [1, 2, 3, 4]
            assert torch.equal(item.big_a, big_a)
            assert torch.equal(item.big_a_alias, big_a)
            assert item.big_a is item.big_a_alias
            assert unpacked[1]["nested_ref"] is item.big_a
            assert torch.equal(item.big_noncontig, big_noncontig)
            assert torch.equal(item.small_noncontig, small_noncontig)
            assert torch.equal(unpacked[1]["tiny"], small_noncontig)

        # Keep one unpacked copy to verify it owns its memory after unlink
        owned_copy = unpack_cpu_tensors_from_shm(pickle.loads(pickle.dumps(wire)))
    finally:
        close_and_unlink_shm(shm)

    # /dev/shm segment is completely unlinked
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=shm_name, create=False)

    # Owned clones remain valid and intact after shm unlink
    assert torch.equal(owned_copy[0].big_a, big_a)
    assert torch.equal(owned_copy[0].big_noncontig, big_noncontig)


def test_shm_pack_and_unpack_exception_no_buffer_error_masking():
    """Exceptions during pack or unpack must propagate directly instead of being
    masked by BufferError when closing SharedMemory while shm_u8 is alive.
    """
    big = torch.ones(32 * 1024, dtype=torch.float32)  # 128 KB
    shm, wire = pack_cpu_tensors_to_shm({"x": big})
    assert shm is not None
    try:
        # Corrupt spec shape so reshape raises RuntimeError inside try block
        bad_env = _ShmBroadcastEnvelope(
            shm_name=wire.shm_name,
            sender_pid=wire.sender_pid,
            specs=[(0, big.numel() * big.element_size(), (999999,), torch.float32)],
            skeleton=wire.skeleton,
        )
        with pytest.raises(RuntimeError):
            unpack_cpu_tensors_from_shm(bad_env)
    finally:
        close_and_unlink_shm(shm)

    # Simulate exception inside pack_cpu_tensors_to_shm copy loop and ensure
    # original error propagates AND the newly created shm is unlinked.
    created_names: list[str] = []
    real_shm = SharedMemory

    def _tracking_shm(*args, **kwargs):
        seg = real_shm(*args, **kwargs)
        if kwargs.get("create"):
            created_names.append(seg.name)
        return seg

    # Simulate exception AFTER shm_u8 = torch.frombuffer(shm.buf, ...) is bound
    # so BufferError would fire if shm_u8 were not cleared before close/unlink.
    real_frombuffer = torch.frombuffer

    class _ExplodingBuf:
        def __init__(self, real_u8: torch.Tensor):
            self._real_u8 = real_u8

        def __getitem__(self, item):
            raise ValueError("injected copy failure while shm_u8 alive")

    with (
        patch("rlinf.utils.distributed.SharedMemory", side_effect=_tracking_shm),
        patch(
            "rlinf.utils.distributed.torch.frombuffer",
            side_effect=lambda buf, dtype=torch.uint8: _ExplodingBuf(
                real_frombuffer(buf, dtype=dtype)
            ),
        ),
    ):
        with pytest.raises(ValueError, match="injected copy failure while shm_u8 alive"):
            pack_cpu_tensors_to_shm({"x": big})

    assert len(created_names) == 1
    with pytest.raises(FileNotFoundError):
        real_shm(name=created_names[0], create=False)


@pytest.mark.parametrize("total_rows", [128, 133])
def test_balance_dynamic_actor_batch_equal_size_locality_and_exact_caps(total_rows: int):
    """balance_dynamic_actor_batch(..., equal_size=True) must produce exact
    base/base+1 row counts across DP ranks, low migration ratio vs global LPT,
    and tight FLOP balance.
    """
    world_size = 16
    rng = random.Random(2026)

    # Build realistic slightly uneven row counts & skewed sequence lengths per DP rank
    base, rem = divmod(total_rows, world_size)
    rank_counts = [base + (1 if r < rem else 0) for r in range(world_size)]
    # Perturb counts slightly (+/- 1) while preserving sum == total_rows
    rank_counts[0] += 1
    rank_counts[1] -= 1

    per_rank_seqlens: list[list[int]] = []
    for r in range(world_size):
        # Give earlier ranks slightly heavier mix so rebalancing is non-trivial
        lens = []
        for _ in range(rank_counts[r]):
            if r < 4:
                lens.append(rng.choice([4096, 8192, 16384, 24576]))
            else:
                lens.append(rng.choice([2048, 4096, 8192, 12288]))
        per_rank_seqlens.append(lens)

    # Capture planned partitions from rank 0 (deterministic across all ranks)
    def _make_batch(seqlens: list[int], rank_id: int) -> dict:
        n = len(seqlens)
        return {
            "input_ids": [[rank_id * 1000 + i] * L for i, L in enumerate(seqlens)],
            "response_mask": [[1] * L for L in seqlens],
            "is_dummy": [False] * n,
        }

    batches = [_make_batch(per_rank_seqlens[r], r) for r in range(world_size)]

    # Compute local_costs identical to balance_dynamic_actor_batch
    from rlinf.utils.data_iter_utils import (
        DEFAULT_FLOP_HIDDEN_COEFF,
        estimate_sequence_flop_cost,
    )

    gathered_payload = [
        (
            [
                estimate_sequence_flop_cost(L, hidden_coeff=DEFAULT_FLOP_HIDDEN_COEFF)
                for L in per_rank_seqlens[r]
            ],
            list(per_rank_seqlens[r]),
            True,
        )
        for r in range(world_size)
    ]

    def _fake_all_gather_object(out_list, obj, group=None):
        del group
        if isinstance(obj, tuple) and len(obj) == 2:
            for r in range(world_size):
                out_list[r] = obj
        else:
            for r in range(world_size):
                out_list[r] = gathered_payload[r]

    # Build flat global row table so mocked _all_to_all_pickled returns exact migrated rows
    global_rows: dict[int, dict] = {}
    g = 0
    for r in range(world_size):
        b = batches[r]
        for i in range(len(b["input_ids"])):
            global_rows[g] = {k: b[k][i] for k in b}
            g += 1

    # Capture partitions & metrics on rank 0 (deterministic across all ranks)
    def _fake_all_to_all_pickled(outgoing, dp_group):
        del dp_group
        sent_bytes = sum(len(x) for x in outgoing)
        incoming = {idx: row for idx, row in global_rows.items() if idx >= len(batches[0]["input_ids"])}
        return incoming, sent_bytes

    with (
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather_object),
        patch("rlinf.utils.distributed._all_to_all_pickled", side_effect=_fake_all_to_all_pickled),
    ):
        balanced_r0, plan = balance_dynamic_actor_batch(
            batches[0],
            dp_group=object(),
            equal_size=True,
            pad_rows=False,
            return_plan=True,
        )

    expected_caps = [base + (1 if r < rem else 0) for r in range(world_size)]
    assert [len(part) for part in plan.partitions] == expected_caps
    assert len(balanced_r0["input_ids"]) == expected_caps[0]

    flat_indices = sorted(idx for part in plan.partitions for idx in part)
    assert flat_indices == list(range(total_rows))

    # Locality-preserving swaps dramatically beat global LPT (~94% migration)
    # even under extreme 2x adversarial skew, while achieving tight FLOP balance.
    assert plan.metrics["migrated_row_ratio"] < 0.40, plan.metrics
    assert plan.metrics["flop_max_over_mean_after"] <= 1.03, plan.metrics
    if total_rows % world_size == 0:
        from rlinf.utils.data_iter_utils import get_seqlen_balanced_partitions
        from rlinf.utils.distributed import compute_dp_balance_metrics

        all_costs = [c for costs_r, _, _ in gathered_payload for c in costs_r]
        lpt_parts = get_seqlen_balanced_partitions(
            all_costs, k_partitions=world_size, equal_size=True
        )
        lpt_metrics = compute_dp_balance_metrics(
            [x[0] for x in gathered_payload],
            [x[1] for x in gathered_payload],
            lpt_parts,
        )
        assert plan.metrics["migrated_row_ratio"] < lpt_metrics["migrated_row_ratio"] * 0.5, (
            plan.metrics,
            lpt_metrics,
        )


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_chunked_vocab_parallel_logprobs_tp1_parity(temperature: float):
    """_ChunkedVocabParallelLogProbs forward & backward match exact
    log_softmax / cross_entropy for tp_size=1 with chunking and arbitrary T.
    """
    torch.manual_seed(42)
    B, S, V = 2, 23, 64
    logits_ref = torch.randn(B, S, V, dtype=torch.float32, requires_grad=True)
    logits_test = logits_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, V, (B, S), dtype=torch.long)
    grad_out = torch.randn(B, S, dtype=torch.float32)

    ref_lp = -F.cross_entropy(
        (logits_ref / temperature).reshape(-1, V),
        labels.reshape(-1),
        reduction="none",
    ).reshape(B, S)
    ref_lp.backward(grad_out)

    with (
        patch("rlinf.utils.distributed.parallel_state.get_tensor_model_parallel_world_size", return_value=1),
    ):
        test_lp = _ChunkedVocabParallelLogProbs.apply(
            logits_test, labels, 7, temperature
        )
        test_lp.backward(grad_out)

    assert torch.allclose(test_lp, ref_lp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(logits_test.grad, logits_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("temperature", [1.0, 0.8])
def test_chunked_vocab_parallel_logprobs_tp4_sharded_parity(temperature: float):
    """Simulate TP=4 sharded vocabulary and verify _ChunkedVocabParallelLogProbs
    matches full-vocab cross_entropy in both forward and backward passes.
    """
    torch.manual_seed(123)
    tp_size = 4
    S, V = 19, 64
    width = V // tp_size

    full_logits = torch.randn(S, V, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, V, (S,), dtype=torch.long)
    grad_out = torch.randn(S, dtype=torch.float32)

    ref_lp = -F.cross_entropy(
        full_logits / temperature, labels, reduction="none"
    )
    ref_lp.backward(grad_out)

    # Pre-compute the exact global all_reduce values across all 4 shards so each
    # shard's forward/backward runs independently with exact TP collective results.
    shards = [
        full_logits.detach()[:, r * width : (r + 1) * width].clone().requires_grad_(True)
        for r in range(tp_size)
    ]
    global_max = (full_logits.detach() / temperature).amax(dim=-1)
    shifted = full_logits.detach() / temperature - global_max.unsqueeze(-1)
    global_target = shifted.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    global_denom = shifted.exp().sum(dim=-1)
    global_stats = torch.stack([global_target, global_denom], dim=0)

    shard_lps = []
    for r in range(tp_size):
        call_idx = {"n": 0}

        def _fake_all_reduce(tensor, op=None, group=None):
            del op, group
            if call_idx["n"] == 0:
                tensor.copy_(global_max)
            else:
                tensor.copy_(global_stats)
            call_idx["n"] += 1

        with (
            patch(
                "rlinf.utils.distributed.parallel_state.get_tensor_model_parallel_world_size",
                return_value=tp_size,
            ),
            patch(
                "rlinf.utils.distributed.parallel_state.get_tensor_model_parallel_rank",
                return_value=r,
            ),
            patch(
                "rlinf.utils.distributed.parallel_state.get_tensor_model_parallel_group",
                return_value=object(),
            ),
            patch("torch.distributed.all_reduce", side_effect=_fake_all_reduce),
        ):
            lp = _ChunkedVocabParallelLogProbs.apply(shards[r], labels, 5, temperature)
            lp.backward(grad_out)
            shard_lps.append(lp)

    for lp in shard_lps:
        assert torch.allclose(lp, ref_lp, atol=1e-5, rtol=1e-5)

    combined_grad = torch.cat([s.grad for s in shards], dim=-1)
    assert torch.allclose(combined_grad, full_logits.grad, atol=1e-5, rtol=1e-5)


def test_assemble_deliveries_local_fallback_and_remote_prefetch():
    """assemble_deliveries must fall back to serial assemble_delivery on local
    channels (never passing async_op=True) and prefetch all remote channels
    upfront before waiting.
    """
    events: list[tuple[str, str, bool]] = []

    class _FakeWork:
        def __init__(self, key: str):
            self._key = key

        def wait(self):
            events.append(("wait", self._key, False))
            return f"payload:{self._key}"

    class _FakeChannel:
        def __init__(self, *, is_local: bool):
            self.is_local = is_local

        def get(self, key: str, async_op: bool = False):
            if self.is_local:
                assert async_op is False, "Local channel does not support async get."
                events.append(("get", key, async_op))
                return f"payload:{key}"
            events.append(("get", key, async_op))
            return _FakeWork(key) if async_op else f"payload:{key}"

        def remove_key(self, key: str, async_op: bool = False):
            if self.is_local:
                assert async_op is False, "Local channel does not support async remove_key."
            events.append(("remove_key", key, async_op))
            return 0

    def _make_delivery(key: str):
        return SimpleNamespace(
            group_id=int(key[1:]),
            task_name="robouniverse",
            payload_ref=SimpleNamespace(locator=0, key=key),
        )

    deliveries = [_make_delivery("g1"), _make_delivery("g2"), _make_delivery("g3")]
    cfg = OmegaConf.create({})

    # 1) Local channel: strictly serial, never async_op=True
    local_ch = _FakeChannel(is_local=True)
    with (
        patch.object(assembly_mod, "payload_channel_for", return_value=local_ch),
        patch.object(
            assembly_mod,
            "_finalize_fetched_delivery",
            side_effect=lambda d, p, c: (d.group_id, p),
        ),
    ):
        res_local = assembly_mod.assemble_deliveries(deliveries, [local_ch], cfg)
    assert res_local == [(1, "payload:g1"), (2, "payload:g2"), (3, "payload:g3")]
    assert all(async_flag is False for _, _, async_flag in events)
    assert [op for op, _, _ in events] == [
        "get", "remove_key", "get", "remove_key", "get", "remove_key"
    ]

    # 2) Remote channel: all async gets issued upfront BEFORE any wait!
    events.clear()
    remote_ch = _FakeChannel(is_local=False)
    with (
        patch.object(assembly_mod, "payload_channel_for", return_value=remote_ch),
        patch.object(
            assembly_mod,
            "_finalize_fetched_delivery",
            side_effect=lambda d, p, c: (d.group_id, p),
        ),
    ):
        res_remote = assembly_mod.assemble_deliveries(deliveries, [remote_ch], cfg)
    assert res_remote == [(1, "payload:g1"), (2, "payload:g2"), (3, "payload:g3")]
    assert events[:3] == [
        ("get", "g1", True),
        ("get", "g2", True),
        ("get", "g3", True),
    ]
    assert [op for op, _, _ in events[3:]] == [
        "wait", "remove_key", "wait", "remove_key", "wait", "remove_key"
    ]
