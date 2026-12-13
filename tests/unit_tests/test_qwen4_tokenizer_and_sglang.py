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

"""Unit tests for Qwen4 tokenizer, multimodal alignment, config, and SGLang qwen4 compat."""

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.agents.tokenization.agentic_tokenizer import (
    AgenticTokenizerType,
    Qwen4AgenticTokenizer,
    agentic_tokenizer_tool_call_parser,
    get_agentic_tokenizer,
)
from rlinf.config import (
    SupportedModel,
    _resolve_megatron_model_type,
    _validate_megatron_mtp_cfg,
    validate_megatron_cfg,
    validate_model_cfg_by_hf_config,
)
from rlinf.hybrid_engines.sglang.multimodal.aligned import qwen_image_processor_policy
from rlinf.workers.rollout.session_server.chat_completions import (
    ChatCompletions,
    ChatConversation,
)
from rlinf.workers.rollout.session_server.multimodal import MultimodalSessionContext


def test_qwen_image_processor_policy_handles_sizedict_with_none_fields():
    class _SizeDict(dict):
        pass

    ip_normal = SimpleNamespace(
        patch_size=16,
        merge_size=2,
        size=_SizeDict(shortest_edge=65536, longest_edge=16777216, height=None),
        min_pixels=None,
        max_pixels=None,
    )
    assert qwen_image_processor_policy(ip_normal) == (32, 65536, 16777216)

    ip_none_edges = SimpleNamespace(
        patch_size=16,
        merge_size=2,
        size=_SizeDict(shortest_edge=None, longest_edge=None),
        min_pixels=4096,
        max_pixels=1048576,
    )
    assert qwen_image_processor_policy(ip_none_edges) == (32, 4096, 1048576)


class _StubQwen4Tokenizer:
    """Anti-injection stub tokenizer mimicking Qwen4Tokenizer token-ID behavior."""

    IM_START = 248045
    IM_END = 248046
    VISION_START = 248053
    VISION_END = 248054
    IMAGE_PAD = 248056
    TOOL_CALL = 248058
    TOOL_CALL_END = 248059
    THINK = 248068
    THINK_END = 248069
    NL = 198

    SPECIAL = {
        "<|im_start|>": IM_START,
        "<|im_end|>": IM_END,
        "<|vision_start|>": VISION_START,
        "<|vision_end|>": VISION_END,
        "<|image_pad|>": IMAGE_PAD,
        "<tool_call>": TOOL_CALL,
        "</tool_call>": TOOL_CALL_END,
        "<think>": THINK,
        "</think>": THINK_END,
    }
    INV_SPECIAL = {v: k for k, v in SPECIAL.items()}

    def __init__(self):
        self.unk_token_id = None
        self.pad_token_id = 248044
        self.eos_token_id = self.IM_END

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.SPECIAL.get(tokens)
        return [self.SPECIAL.get(t) for t in tokens]

    def _encode_plain_text(self, text: str) -> list[int]:
        # Encode arbitrary characters as ordinary (non-special) token IDs >= 1000
        # so literal "<think>" or "<|image_pad|>" never collide with SPECIAL IDs.
        return [1000 + ord(ch) for ch in text]

    def apply_chat_template(
        self,
        messages,
        *,
        tools=None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        preserve_thinking=True,
        reasoning_effort="high",
    ):
        assert tokenize is True, "Qwen4 path must stay in token-ID space"
        assert return_dict is False
        last_user = max(
            (i for i, m in enumerate(messages) if m.get("role") == "user"),
            default=-1,
        )
        ids: list[int] = []
        if tools:
            ids.extend([self.IM_START, *self._encode_plain_text("tools"), self.IM_END, self.NL])
        for idx, msg in enumerate(messages):
            role = msg["role"]
            ids.extend([self.IM_START, *self._encode_plain_text(role), self.NL])
            if role == "assistant" and msg.get("reasoning_content"):
                if preserve_thinking or idx > last_user:
                    ids.append(self.THINK)
                    ids.extend(self._encode_plain_text(msg["reasoning_content"]))
                    ids.append(self.THINK_END)
            content = msg.get("content")
            if isinstance(content, str):
                ids.extend(self._encode_plain_text(content))
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "text":
                        ids.extend(self._encode_plain_text(part.get("text", "")))
                    elif part.get("type") in ("image", "image_url"):
                        ids.extend([self.VISION_START, self.IMAGE_PAD, self.VISION_END])
            ids.extend([self.IM_END, self.NL])
        if add_generation_prompt:
            ids.extend([self.IM_START, *self._encode_plain_text("assistant"), self.NL])
            if reasoning_effort == "off":
                ids.extend([self.THINK, self.THINK_END])
            else:
                ids.append(self.THINK)
        return ids

    def decode(
        self,
        ids,
        *,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
    ):
        del spaces_between_special_tokens
        out: list[str] = []
        for tid in ids:
            if tid in self.INV_SPECIAL:
                if not skip_special_tokens:
                    out.append(self.INV_SPECIAL[tid])
            elif tid == self.NL:
                out.append("\n")
            elif tid >= 1000:
                out.append(chr(tid - 1000))
        return "".join(out)


def _make_stub_qwen4_agentic_tokenizer(monkeypatch, **chat_template_kwargs):
    monkeypatch.setattr(
        Qwen4AgenticTokenizer,
        "_resolve_reasoning_tokens",
        lambda self: (_StubQwen4Tokenizer.THINK, _StubQwen4Tokenizer.THINK_END),
    )
    return get_agentic_tokenizer(
        _StubQwen4Tokenizer(),
        tokenizer_type="qwen4",
        chat_template_kwargs=chat_template_kwargs,
    )


def test_qwen4_agentic_tokenizer_registry_and_incremental(monkeypatch):
    assert AgenticTokenizerType("qwen4") is AgenticTokenizerType.QWEN4
    assert agentic_tokenizer_tool_call_parser("qwen4") == "qwen4"

    tok = _make_stub_qwen4_agentic_tokenizer(monkeypatch)
    assert isinstance(tok, Qwen4AgenticTokenizer)
    assert tok.reasoning_parser == "qwen4"
    assert tok.tool_call_parser == "qwen4"
    assert tok.skip_special_tokens_on_decode is False
    assert tok.clears_thinking_on_user_turn is False

    # Incremental tool turn preserves literal "<think>" as plain tokens, not THINK ID.
    inc = tok.render_incremental([{"role": "tool", "content": "raw <think> text"}])
    assert inc.count(_StubQwen4Tokenizer.THINK) == 1  # only generation prompt opener
    assert inc[-1] == _StubQwen4Tokenizer.THINK

    # Boundary overlap when prefix already ends with <|im_end|> vs truncated.
    with_eos = tok.join_increment([1001, _StubQwen4Tokenizer.IM_END], inc)
    assert with_eos[:3] == [1001, _StubQwen4Tokenizer.IM_END, _StubQwen4Tokenizer.NL]
    without_eos = tok.join_increment([1001], inc)
    assert without_eos[:3] == [1001, _StubQwen4Tokenizer.IM_END, _StubQwen4Tokenizer.NL]

    # content_start_offset honors Qwen4 thinking-on vs thinking-off contract.
    prompt_on = [1001, _StubQwen4Tokenizer.THINK]
    prompt_off = [1001, _StubQwen4Tokenizer.THINK, _StubQwen4Tokenizer.THINK_END]
    resp = [1010, _StubQwen4Tokenizer.THINK_END, 1020]
    assert tok.content_start_offset(resp, prompt_on) == 2
    assert tok.content_start_offset(resp, prompt_off) == 0

    # preserve_thinking=False detects user-turn thinking clearing.
    tok_clear = _make_stub_qwen4_agentic_tokenizer(
        monkeypatch, preserve_thinking=False
    )
    assert tok_clear.clears_thinking_on_user_turn is True
    assert tok_clear.clears_thinking_for([{"role": "user", "content": "hi"}]) is True
    assert tok_clear.clears_thinking_for([{"role": "tool", "content": "ok"}]) is False


def test_qwen4_chat_completions_decode_preserves_special_delimiters(monkeypatch):
    tok = _make_stub_qwen4_agentic_tokenizer(monkeypatch)
    chat = ChatCompletions(tok, "qwen4-test")
    output_ids = [
        *[1000 + ord(c) for c in "plan"],
        _StubQwen4Tokenizer.THINK_END,
        _StubQwen4Tokenizer.TOOL_CALL,
        *[1000 + ord(c) for c in "call"],
        _StubQwen4Tokenizer.TOOL_CALL_END,
        _StubQwen4Tokenizer.IM_END,
    ]
    decoded = chat.decode_output(output_ids, matched_stop=_StubQwen4Tokenizer.IM_END)
    assert decoded == "plan</think><tool_call>call</tool_call>"


def test_qwen4_multimodal_session_context_token_id_expansion(monkeypatch):
    from PIL import Image

    tok = _make_stub_qwen4_agentic_tokenizer(monkeypatch)
    chat = ChatCompletions(tok, "qwen4-test")

    ctx = object.__new__(MultimodalSessionContext)
    ctx.tokenizer = tok.tokenizer
    ctx.vision_start_id = _StubQwen4Tokenizer.VISION_START
    ctx.image_pad_id = _StubQwen4Tokenizer.IMAGE_PAD
    ctx.vision_end_id = _StubQwen4Tokenizer.VISION_END
    ctx.image_cache = {}
    ctx.pixel_dtype = torch.bfloat16
    ctx._process_image_bytes = lambda raw: (
        torch.zeros((16, 1536), dtype=torch.bfloat16),
        torch.tensor([[1, 4, 4]], dtype=torch.long),
        4,
    )

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    messages_turn1 = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Literal <|vision_start|><|image_pad|><|vision_end|> and <think>:",
                },
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": "describe"},
            ],
        }
    ]
    rendered1, info1 = ctx.render_chat(chat, None, [], messages_turn1, None, None)
    assert len(info1["spans"]) == 1
    s0, e0 = info1["spans"][0]
    assert e0 - s0 == 4
    assert rendered1.input_ids[s0 - 1] == _StubQwen4Tokenizer.VISION_START
    assert rendered1.input_ids[s0:e0] == [_StubQwen4Tokenizer.IMAGE_PAD] * 4
    assert rendered1.input_ids[e0] == _StubQwen4Tokenizer.VISION_END
    # Only the single real image produced special vision tokens; literal text did not.
    assert rendered1.input_ids.count(_StubQwen4Tokenizer.IMAGE_PAD) == 4
    assert rendered1.input_ids.count(_StubQwen4Tokenizer.THINK) == 1

    # Turn 2 incremental multimodal append (e.g., tool returning a screenshot)
    asst_msg = {"role": "assistant", "content": "ok"}
    asst_out_ids = [1000 + ord("o"), 1000 + ord("k"), _StubQwen4Tokenizer.IM_END]
    conv = ChatConversation(
        messages=[*messages_turn1, asst_msg], tools=None, checkpoint=None
    )
    messages_turn2 = [
        *conv.messages,
        {
            "role": "tool",
            "content": [
                {"type": "text", "text": "obs <think>:"},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    last_tokens = rendered1.input_ids + asst_out_ids
    rendered2, info2 = ctx.render_chat(
        chat, conv, last_tokens, messages_turn2, None, info1
    )
    assert rendered2.input_ids[: len(last_tokens)] == last_tokens
    assert len(info2["spans"]) == 2
    assert info2["spans"][0] == [s0, e0]
    s1, e1 = info2["spans"][1]
    assert e1 - s1 == 4
    assert rendered2.input_ids[s1:e1] == [_StubQwen4Tokenizer.IMAGE_PAD] * 4
    assert rendered2.input_ids.count(_StubQwen4Tokenizer.IMAGE_PAD) == 8


def test_qwen4_rpent_append_only_history_turn0_stays_in_token_id_space(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    pytest.importorskip("robots.rl.protocol.conversation")
    try:
        from rlinf.agents.rpent.history import AppendOnlyHistory
    except ImportError:
        history_path = (
            Path(__file__).resolve().parents[2] / "rlinf/agents/rpent/history.py"
        )
        spec = importlib.util.spec_from_file_location(
            "_test_rpent_history", history_path
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        monkeypatch.setitem(sys.modules, "_test_rpent_history", mod)
        spec.loader.exec_module(mod)
        AppendOnlyHistory = mod.AppendOnlyHistory

    tok = _make_stub_qwen4_agentic_tokenizer(monkeypatch)
    history = AppendOnlyHistory(tok)
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Literal <think> and <|image_pad|> check:"},
                {"type": "image"},
            ],
        }
    ]
    rendered = history.render_turn(msgs, tools=None, images=[b"fake-png"])
    assert rendered.input_ids.count(_StubQwen4Tokenizer.IMAGE_PAD) == 1
    assert rendered.input_ids.count(_StubQwen4Tokenizer.THINK) == 1
    assert len(rendered.image_spans) == 1
    s0, e0 = rendered.image_spans[0]
    assert rendered.input_ids[s0:e0] == [_StubQwen4Tokenizer.IMAGE_PAD]


def test_qwen4_moe_config_resolution_and_validation():
    assert SupportedModel("qwen4_moe") is SupportedModel.QWEN4_MOE

    hf_text = SimpleNamespace(
        vocab_size=248320,
        max_position_embeddings=1048576,
        tie_word_embeddings=False,
        num_hidden_layers=40,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=2,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        num_experts=256,
        num_experts_per_tok=8,
        attention_dropout=0.0,
        attention_bias=False,
        rms_norm_eps=1e-6,
        head_dim=256,
        output_gate_type="sigmoid",
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        rope_parameters={"rope_theta": 10000000, "rope_type": "default"},
    )
    hf_cfg = SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config=hf_text,
    )

    cfg = OmegaConf.create({"model": {"model_type": None}})
    validate_model_cfg_by_hf_config(cfg, "/unused", hf_config=hf_cfg)
    assert cfg.model.model_type == "qwen4_moe"
    assert cfg.model.qk_layernorm is True
    assert cfg.model.ffn_hidden_size == 512
    assert cfg.model.moe_ffn_hidden_size == 512
    assert cfg.model.moe_shared_expert_intermediate_size == 512
    assert cfg.model.num_moe_experts == 256
    assert cfg.model.moe_router_topk == 8
    assert cfg.model.attention_output_gate is True
    assert cfg.model.linear_num_value_heads == 32

    # Mismatch rejection
    bad_cfg = OmegaConf.create({"model": {"model_type": "qwen4_moe"}})
    with pytest.raises(ValueError, match="Qwen4MoeForConditionalGeneration"):
        _resolve_megatron_model_type(
            bad_cfg.model, SimpleNamespace(architectures=["Qwen3ForCausalLM"])
        )

    # MTP training rejected for qwen4_moe until upstream Megatron-Bridge adds MTP
    mtp_bad = OmegaConf.create(
        {"model": {"model_type": "qwen4_moe", "load_mtp": True}}
    )
    with pytest.raises(ValueError, match="does not yet support MTP"):
        _validate_megatron_mtp_cfg(mtp_bad)

    # Megatron cfg defaults freeze_ple_embedding=True and ple_embedding_sharding="ep"
    meg_cfg = OmegaConf.create(
        {
            "model": {
                "model_type": "qwen4_moe",
                "precision": "bf16",
                "activation": "swiglu",
                "normalization": "rmsnorm",
            },
            "megatron": {"mbridge": True, "use_hf_ckpt": True},
            "optim": {},
            "lr_sched": {},
        }
    )
    validate_megatron_cfg(meg_cfg)
    assert meg_cfg.model.freeze_ple_embedding is True
    assert meg_cfg.model.ple_embedding_sharding == "ep"
    assert meg_cfg.model.load_mtp is False


def test_build_server_args_drops_removed_sglang_qwen4_keys():
    from rlinf.workers.rollout.sglang_server_args import build_server_args

    logs: list[str] = []
    valid_fields = {
        "model_path",
        "cuda_graph_max_bs",
        "attention_backend",
        "admin_api_key",
    }
    merged = build_server_args(
        base_args={"model_path": "/m"},
        cuda_graph_max_bs=8,
        version_dependent_defaults={
            "admin_api_key": "tok-123",
            "enable_dp_attention": False,  # absent in SGLang >=0.5.23 -> dropped cleanly
        },
        sglang_cfg={
            "attention_backend": "triton",
            "disable_fast_image_processor": True,  # removed in SGLang >=0.5.23 -> ignored
        },
        valid_fields=valid_fields,
        sync_mtp=False,
        is_rl_weight_sync=True,
        log_info=logs.append,
    )
    assert merged["attention_backend"] == "triton"
    assert merged["admin_api_key"] == "tok-123"
    assert "disable_fast_image_processor" not in merged
    assert "enable_dp_attention" not in merged
    assert any("disable_fast_image_processor" in msg for msg in logs)

    with pytest.raises(ValueError, match="Unknown SGLang ServerArgs"):
        build_server_args(
            base_args={"model_path": "/m"},
            cuda_graph_max_bs=8,
            version_dependent_defaults={},
            sglang_cfg={"nonexistent_flag": 1},
            valid_fields=valid_fields,
            sync_mtp=False,
            is_rl_weight_sync=True,
            log_info=logs.append,
        )


def test_mm_shm_wrap_and_unwrap_compat_with_qwen4_sglang(monkeypatch):
    import sys
    import types

    from rlinf.hybrid_engines.sglang.common import mm_shm

    seen_calls: list[tuple] = []

    def _wrap_with_pending(val, *, precomputed_hash=None, pending_handles=None):
        seen_calls.append(("wrap_new", precomputed_hash, pending_handles))
        return ("wrapped", val)

    def _unwrap(val):
        assert isinstance(val, tuple) and val[0] == "wrapped"
        return val[1]

    fake_mm_utils = types.ModuleType("sglang.srt.managers.mm_utils")
    fake_mm_utils._get_is_default_transport = lambda: False
    fake_mm_utils._wrap_tensor_or_list = _wrap_with_pending
    fake_mm_utils._unwrap_tensor_or_list = _unwrap

    fake_io_struct = types.ModuleType("sglang.srt.managers.io_struct")
    fake_io_struct.BaseBatchReq = type("BaseBatchReq", (), {})

    fake_managers = types.ModuleType("sglang.srt.managers")
    fake_managers.mm_utils = fake_mm_utils
    fake_managers.io_struct = fake_io_struct

    monkeypatch.delenv("RLINF_DISABLE_MM_SHM_PATCH", raising=False)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers", fake_managers)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.mm_utils", fake_mm_utils)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.io_struct", fake_io_struct)

    tensor = torch.ones(2, 2)
    item = SimpleNamespace(hash="h1", feature=tensor, precomputed_embeddings=None)
    # Duck-typed mm_inputs (not tied to schedule_batch.MultimodalInputs, which moved in qwen4)
    req = SimpleNamespace(mm_inputs=SimpleNamespace(mm_items=[item]))
    pending: list = []

    mm_shm.wrap_shm_features(req, pending_handles=pending)
    assert item.feature == ("wrapped", tensor)
    assert seen_calls == [("wrap_new", "h1", pending)]

    mm_shm.unwrap_shm_features(req)
    assert item.feature is tensor

    # Also verify backward-compat when older SGLang lacks pending_handles kwarg.
    def _wrap_legacy(val, *, precomputed_hash=None):
        seen_calls.append(("wrap_legacy", precomputed_hash))
        return ("wrapped", val)

    fake_mm_utils._wrap_tensor_or_list = _wrap_legacy
    mm_shm.wrap_shm_features(req, pending_handles=pending)
    assert seen_calls[-1] == ("wrap_legacy", "h1")
    mm_shm.unwrap_shm_features(req)
    assert item.feature is tensor


def test_http_client_default_headers_for_admin_api_key(monkeypatch):
    from rlinf.utils.http_client import InferenceHTTPClient

    src_headers = {"Authorization": "Bearer admin-secret"}
    client = InferenceHTTPClient("http://127.0.0.1:12345", default_headers=src_headers)
    src_headers["Authorization"] = "mutated"
    assert client.default_headers == {"Authorization": "Bearer admin-secret"}

    captured: dict = {}

    class _FakeResp:
        ok = True
        status_code = 200
        text = "{}"
        content = b'{"ok": true}'

        def raise_for_status(self):
            return None

        def json(self):
            return {"ok": True}

    def _fake_post(url, **kwargs):
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        return _FakeResp()

    monkeypatch.setattr("requests.post", _fake_post)
    out = client.post("/update_weight_version", {"new_version": "1"})
    assert out == {"ok": True}
    assert captured["headers"] == {"Authorization": "Bearer admin-secret"}


def test_scheduler_flush_cache_skips_pool_clear_while_kv_offloaded(monkeypatch):
    from rlinf.hybrid_engines.sglang.common.sgl_scheduler import Scheduler

    base_scheduler_cls = Scheduler.__mro__[1]
    events: list[str] = []

    class _FakePlatform:
        def empty_cache(self):
            events.append("empty_cache")

        def synchronize(self):
            events.append("sync")

    monkeypatch.setattr(
        base_scheduler_cls,
        "flush_cache",
        lambda self, empty_cache=True: (
            events.append(f"super_flush:{empty_cache}") or True
        ),
    )

    sched = object.__new__(Scheduler)
    sched.offloaded_tags = {"kv_cache": False, "weights": False}
    sched._rlinf_worker = SimpleNamespace(torch_platform=_FakePlatform())
    sched._suppress_post_kv_pause_flush = False

    # Normal mapped state -> delegates to BaseScheduler.flush_cache
    assert sched.flush_cache(empty_cache=False) is True
    assert events == ["super_flush:False"]

    # While kv_cache is offloaded (e.g. weights-only collocated sync), skip BaseScheduler.flush_cache
    events.clear()
    sched.offloaded_tags["kv_cache"] = True
    assert sched.flush_cache() is True
    assert events == ["empty_cache"]

    # During release_memory_occupation after pause(KV_CACHE), skip BaseScheduler.flush_cache
    events.clear()
    sched.offloaded_tags["kv_cache"] = False
    sched._suppress_post_kv_pause_flush = True
    assert sched.flush_cache(empty_cache=True) is True
    assert events == ["empty_cache"]


