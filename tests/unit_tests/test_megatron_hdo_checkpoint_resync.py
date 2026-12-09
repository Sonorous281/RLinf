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

"""Spec v2.0 [P0-1]: HDO checkpoint load resync and DP parameter buffer gather tests."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from omegaconf import OmegaConf


def test_load_checkpoint_resyncs_hdo_and_gathers_dp_shards(monkeypatch) -> None:
    """Verify _sync_hdo_state_to_sub_optimizers -> _copy_main_params_to_model_params -> start_param_sync(force_sync=True)."""
    import rlinf.hybrid_engines.megatron.megatron_model_manager as mmm
    from rlinf.hybrid_engines.megatron.megatron_model_manager import (
        MegatronModelManager,
    )

    events: list[str] = []

    model_param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    fp32_main_param = torch.tensor([1.5, -2.25, 3.0, 0.75], dtype=torch.float32)

    class FakeBucketGroup:
        def __init__(self, with_handle: bool) -> None:
            self.param_gather_handle = object() if with_handle else None

        def start_param_sync(self, force_sync: bool = False) -> None:
            assert force_sync is True
            events.append("start_param_sync")

        def finish_param_sync(self) -> None:
            events.append("finish_param_sync")

    class FakeHDO:
        def __init__(self) -> None:
            self.param_to_fp32_param = {model_param: fp32_main_param}
            self.state = {fp32_main_param: {"exp_avg": torch.ones_like(fp32_main_param)}}

        def _sync_hdo_state_to_sub_optimizers(self) -> None:
            events.append("sync_hdo_state_to_sub_optimizers")

    class FakeChainedOptimizer:
        def __init__(self, inner: FakeHDO) -> None:
            self.chained_optimizers = [
                SimpleNamespace(
                    optimizer=inner,
                    _copy_main_params_to_model_params=self._copy_main,
                    reload_model_params=self._forbidden_reload,
                )
            ]

        def _copy_main(self) -> None:
            events.append("copy_main_params_to_model_params")
            model_param.data.copy_(fp32_main_param.to(model_param.dtype))

        def _forbidden_reload(self) -> None:
            raise AssertionError("reload_model_params() MUST NEVER be called after load!")

    monkeypatch.setattr(mmm, "load_checkpoint", lambda *_a, **_kw: (80, 80 * 1024))
    monkeypatch.setattr(
        mmm, "get_args", lambda: SimpleNamespace(load=None, no_load_optim=False)
    )

    mgr = object.__new__(MegatronModelManager)
    mgr.is_weight_offloaded = False
    mgr.is_optimizer_offloaded = False
    mgr.mbridge = False
    mgr.model = [
        SimpleNamespace(
            bucket_groups=[
                FakeBucketGroup(with_handle=True),
                FakeBucketGroup(with_handle=False),
            ]
        )
    ]
    mgr.optimizer = FakeChainedOptimizer(FakeHDO())
    mgr.lr_scheduler = None
    mgr.checkpoint_context = {}
    mgr._cfg = OmegaConf.create(
        {"offload_weight": False, "offload_grad": False, "offload_optimizer": False}
    )

    MegatronModelManager.load_checkpoint(mgr, "/tmp/fake_ckpt")

    assert events == [
        "sync_hdo_state_to_sub_optimizers",
        "copy_main_params_to_model_params",
        "start_param_sync",
        "finish_param_sync",
        "start_param_sync",
    ]
    torch.testing.assert_close(
        model_param.detach().float(),
        fp32_main_param.to(torch.bfloat16).float(),
    )

    # Verify `no_load_optim=True` safely skips HDO resync without overwriting base model weights.
    events.clear()
    model_param.data.fill_(9.0)
    monkeypatch.setattr(
        mmm, "get_args", lambda: SimpleNamespace(load=None, no_load_optim=True)
    )
    MegatronModelManager.load_checkpoint(mgr, "/tmp/fake_base_ckpt")
    assert events == []
    assert torch.all(model_param.detach() == 9.0)
