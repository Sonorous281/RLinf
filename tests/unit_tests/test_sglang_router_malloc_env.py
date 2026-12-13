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

"""Unit tests for sglang_router subprocess glibc malloc tuning."""

from __future__ import annotations

from rlinf.workers.rollout.sglang.router_worker import (
    _ROUTER_DEFAULT_MALLOC_ENV,
    _build_router_subprocess_env,
)


def test_router_subprocess_env_sets_glibc_defaults_and_preserves_overrides():
    base = {"PATH": "/usr/bin"}
    env = _build_router_subprocess_env(base)
    for key, value in _ROUTER_DEFAULT_MALLOC_ENV.items():
        assert env[key] == value
    assert "MALLOC_ARENA_MAX" not in base  # must not mutate caller dict

    # Explicit operator override must win.
    custom = _build_router_subprocess_env({"MALLOC_ARENA_MAX": "8"})
    assert custom["MALLOC_ARENA_MAX"] == "8"
    assert custom["MALLOC_MMAP_THRESHOLD_"] == "131072"
    assert custom["MALLOC_TRIM_THRESHOLD_"] == "131072"
