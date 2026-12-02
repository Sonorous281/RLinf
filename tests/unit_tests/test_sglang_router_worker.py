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

"""Unit tests for the SGLang router worker's HTTP client bookkeeping."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import requests


def _load_router_worker_module():
    """Load the router worker without requiring the optional sglang package."""
    path = (
        Path(__file__).parents[2]
        / "rlinf"
        / "workers"
        / "rollout"
        / "sglang"
        / "router_worker.py"
    )
    spec = importlib.util.spec_from_file_location(
        "test_sglang_router_worker_module", path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


router_worker = _load_router_worker_module()


def _response(status_code: int, url: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response.url = url
    response._content = b"{}"
    return response


def _worker(server_url: str):
    worker = object.__new__(router_worker.SGLangRouterWorker)
    worker._router_url = "http://router.invalid"
    worker._registered = {server_url: "worker-1"}
    worker.log_info = lambda message: None
    return worker


def test_unregister_server_retains_worker_id_for_retry():
    server_url = "http://server.invalid"
    worker = _worker(server_url)
    responses = [
        _response(503, server_url),
        _response(200, server_url),
    ]

    with patch.object(
        router_worker.requests, "delete", side_effect=responses
    ) as delete:
        with pytest.raises(requests.HTTPError) as exc_info:
            worker.unregister_server(server_url)

        assert exc_info.value.response.status_code == 503
        assert worker._registered[server_url] == "worker-1"

        assert worker.unregister_server(server_url) == {}
        assert server_url not in worker._registered
        assert delete.call_count == 2


def test_unregister_server_removes_missing_worker():
    server_url = "http://server.invalid"
    worker = _worker(server_url)

    with patch.object(
        router_worker.requests,
        "delete",
        return_value=_response(404, server_url),
    ):
        assert worker.unregister_server(server_url) == {}

    assert server_url not in worker._registered


def _run_init_router(router_cfg_dict, ports, monkeypatch):
    from omegaconf import OmegaConf

    worker = object.__new__(router_worker.SGLangRouterWorker)
    worker._cfg = OmegaConf.create({})
    worker._router_cfg = OmegaConf.create(router_cfg_dict)
    worker._proc = None
    worker._router_url = None
    worker._advertise_host = "127.0.0.1"
    worker._port = None
    allocated_ports = iter(ports)
    worker.acquire_free_port = lambda port=None: next(allocated_ports)
    worker.log_info = lambda msg: None
    worker.log_error = lambda msg: None
    worker._wait_for_router_health = lambda port, timeout=300.0: None

    launched_cmds = []

    class _FakeProc:
        def poll(self):
            return None

    monkeypatch.setattr(
        router_worker, "_valid_router_fields", lambda: {"policy", "prometheus_port"}
    )
    monkeypatch.setattr(
        router_worker.ray.util, "get_node_ip_address", lambda: "127.0.0.1"
    )
    monkeypatch.setattr(
        router_worker.subprocess,
        "Popen",
        lambda cmd, **kw: launched_cmds.append(cmd) or _FakeProc(),
    )

    worker.init_router()
    return worker, launched_cmds[0]


def test_init_router_allocates_prometheus_port_when_unset(monkeypatch):
    worker, cmd = _run_init_router(
        {"type": "sglang", "policy": "manual"}, [31001, 31002], monkeypatch
    )
    assert worker._port == 31001
    idx = cmd.index("--prometheus-port")
    assert cmd[idx + 1] == "31002"


def test_init_router_preserves_explicit_prometheus_port(monkeypatch):
    worker, cmd = _run_init_router(
        {"type": "sglang", "policy": "manual", "prometheus_port": 39999},
        [31001],
        monkeypatch,
    )
    assert worker._port == 31001
    idx = cmd.index("--prometheus-port")
    assert cmd[idx + 1] == "39999"
