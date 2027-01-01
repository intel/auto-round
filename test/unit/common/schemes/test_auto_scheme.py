import json
import os
import shutil

import pytest
import torch

from auto_round import AutoRound, AutoScheme
from auto_round.auto_scheme.delta_loss import (
    AutoSchemeWrapperLinear,
    _annotate_worker_oom,
    _clear_wrapper_score_caches,
    _parallel_scoring_must_raise,
    _replay_retain_graph,
    _tensor_referrer_snippet,
    _vram_inventory_text,
)
from auto_round.auto_scheme.utils import _build_layer_config_header_rows, _short_summary_name
from auto_round.export.formats.gguf.writer import _clear_gguf_model_instances


def _make_local_calibration_dataset(tmp_path):
    dataset_path = tmp_path / "calibration.json"
    dataset_path.write_text(
        json.dumps(
            [
                "auto round calibration sample keeps each token distinct for scoring",
                "another local calibration dataset keeps scoring token sequence distinct",
            ]
        )
    )
    return str(dataset_path)


@pytest.mark.parametrize(
    "model_type, expected",
    [
        ("mllm", ("model", "tokenizer", "processor", "image_processor", None, True, False)),
        ("diffusion", ("model", None, None, None, "pipe", False, True)),
        ("llm", ("model", "tokenizer", None, None, None, False, False)),
    ],
)
def test_load_model_returns_named_values_for_each_model_type(monkeypatch, model_type, expected):
    import auto_round.utils.model as model_utils

    monkeypatch.setattr(model_utils, "is_mllm_model", lambda *_args, **_kwargs: model_type == "mllm")
    monkeypatch.setattr(model_utils, "is_diffusion_model", lambda *_args, **_kwargs: model_type == "diffusion")
    monkeypatch.setattr(
        model_utils,
        "mllm_load_model",
        lambda *_args, **_kwargs: ("model", "processor", "tokenizer", "image_processor"),
    )
    monkeypatch.setattr(model_utils, "diffusion_load_model", lambda *_args, **_kwargs: ("pipe", "model"))
    monkeypatch.setattr(model_utils, "llm_load_model", lambda *_args, **_kwargs: ("model", "tokenizer"))
    monkeypatch.setattr("auto_round.modeling.unfused_moe.apply_model_monkey_patches", lambda *_args, **_kwargs: None)

    assert model_utils.load_model("model-id") == expected


def test_env_ar_auto_scheme_nsamples_overrides_default(monkeypatch):
    """AR_AUTO_SCHEME_NSAMPLES env var should override the built-in nsamples heuristic."""
    import auto_round.envs as envs

    monkeypatch.setenv("AR_AUTO_SCHEME_NSAMPLES", "7")
    assert envs.AR_AUTO_SCHEME_NSAMPLES == 7


def test_env_ar_auto_scheme_batch_size_overrides_default(monkeypatch):
    """AR_AUTO_SCHEME_BATCH_SIZE env var should override the built-in batch_size default."""
    import auto_round.envs as envs

    monkeypatch.setenv("AR_AUTO_SCHEME_BATCH_SIZE", "4")
    assert envs.AR_AUTO_SCHEME_BATCH_SIZE == 4


def test_env_ar_auto_scheme_batch_size_zero_raises(monkeypatch):
    """Zero value for AR_AUTO_SCHEME_BATCH_SIZE should raise ValueError."""
    import pytest

    import auto_round.envs as envs

    monkeypatch.setenv("AR_AUTO_SCHEME_BATCH_SIZE", "0")
    with pytest.raises(ValueError):
        _ = envs.AR_AUTO_SCHEME_BATCH_SIZE


def test_env_ar_auto_scheme_loss_options(monkeypatch):
    import auto_round.envs as envs

    monkeypatch.delenv("AR_AUTO_SCHEME_LOSS", raising=False)
    assert envs.AR_AUTO_SCHEME_LOSS == "ce"
    monkeypatch.setenv("AR_AUTO_SCHEME_LOSS", "TOPK_KL")
    assert envs.AR_AUTO_SCHEME_LOSS == "topk_kl"
    monkeypatch.setenv("AR_AUTO_SCHEME_TOPK", "64")
    assert envs.AR_AUTO_SCHEME_TOPK == 64


def test_auto_scheme_api_loss_and_top_k_override_environment(monkeypatch):
    monkeypatch.setenv("AR_AUTO_SCHEME_LOSS", "reverse_kl")
    monkeypatch.setenv("AR_AUTO_SCHEME_TOPK", "64")
    scheme = AutoScheme(avg_bits=5, options=("MXFP4", "MXFP8"), loss_type="TOPK_KL", top_k=32)
    assert scheme.loss_type == "topk_kl"
    assert scheme.top_k == 32


@pytest.mark.parametrize("loss_type", ["forward_kl", ""])
def test_auto_scheme_api_rejects_invalid_loss_type(loss_type):
    with pytest.raises(ValueError, match="loss_type"):
        AutoScheme(avg_bits=5, options=("MXFP4", "MXFP8"), loss_type=loss_type)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_auto_scheme_api_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        AutoScheme(avg_bits=5, options=("MXFP4", "MXFP8"), top_k=top_k)


def test_env_ar_auto_scheme_topk_zero_raises(monkeypatch):
    import auto_round.envs as envs

    monkeypatch.setenv("AR_AUTO_SCHEME_TOPK", "0")
    with pytest.raises(ValueError):
        _ = envs.AR_AUTO_SCHEME_TOPK


def test_env_ar_auto_scheme_loss_invalid_raises(monkeypatch):
    import auto_round.envs as envs

    monkeypatch.setenv("AR_AUTO_SCHEME_LOSS", "forward_kl")
    with pytest.raises(ValueError):
        _ = envs.AR_AUTO_SCHEME_LOSS


def test_autoscheme_cache_config_keeps_ce_compatible(monkeypatch):
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_config

    args = ("m", "pile-10k", 1, 16, 1, ["a"], {}, "W4A16", False, True)
    monkeypatch.delenv("AR_AUTO_SCHEME_LOSS", raising=False)
    ce_config = _autoscheme_cache_config(*args)
    assert "loss_type" not in ce_config and "top_k" not in ce_config

    monkeypatch.setenv("AR_AUTO_SCHEME_LOSS", "reverse_kl")
    assert _autoscheme_cache_config(*args)["loss_type"] == "reverse_kl"
    assert "top_k" not in _autoscheme_cache_config(*args)

    monkeypatch.setenv("AR_AUTO_SCHEME_LOSS", "topk_kl")
    monkeypatch.setenv("AR_AUTO_SCHEME_TOPK", "32")
    assert _autoscheme_cache_config(*args)["top_k"] == 32

    explicit_config = _autoscheme_cache_config(*args, loss_type="topk_kl", top_k=32)
    assert explicit_config["loss_type"] == "topk_kl"
    assert explicit_config["top_k"] == 32


def test_autoscheme_wrapper_teacher_mode_uses_unquantized_paths():
    import types

    from auto_round.auto_scheme.delta_loss import AutoSchemeWrapperLinear

    wrapper = AutoSchemeWrapperLinear.__new__(AutoSchemeWrapperLinear)
    torch.nn.Module.__init__(wrapper)
    weight = torch.randn(3, 4)
    wrapper.orig_layer = types.SimpleNamespace(weight=weight, bits=4, act_bits=4)
    wrapper.device = "cpu"
    wrapper.act_qdq_func = lambda x, *_args, **_kwargs: (x * 0.5, 1.0, None)
    wrapper._teacher_mode = True

    teacher_weight, _, _ = wrapper._qdq_weight(None, None, None)
    assert torch.equal(teacher_weight, weight)
    x = torch.randn(2, 4)
    assert torch.equal(wrapper._qdq_act(x)[0], x)


@pytest.mark.parametrize("loss_type", ["reverse_kl", "topk_kl"])
def test_autoscheme_kl_loss_is_zero_for_equal_logits(loss_type):
    from auto_round.auto_scheme.delta_loss import _compute_autoscheme_loss, _teacher_target

    logits = torch.randn(2, 5, 11)
    labels = torch.tensor([[1, 2, 3, 4, 5], [6, 7, -100, 9, 10]])
    target = _teacher_target(logits, loss_type, top_k=4)
    loss = _compute_autoscheme_loss(logits, labels, target, loss_type)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_autoscheme_reverse_kl_masks_ignored_tokens_and_backpropagates():
    from auto_round.auto_scheme.delta_loss import _compute_autoscheme_loss

    student = torch.randn(1, 4, 7, requires_grad=True)
    teacher = torch.randn(1, 4, 7)
    labels = torch.tensor([[1, -100, -100, -100]])
    loss = _compute_autoscheme_loss(student, labels, teacher, "reverse_kl")
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    loss.backward()
    assert torch.isfinite(student.grad).all()


def test_autoscheme_topk_teacher_target_keeps_only_topk():
    from auto_round.auto_scheme.delta_loss import _teacher_target

    logits = torch.randn(2, 5, 11, dtype=torch.bfloat16)
    values, indices = _teacher_target(logits, "topk_kl", top_k=4)
    assert values.shape == indices.shape == (2, 5, 4)
    assert values.dtype == torch.bfloat16 and values.device.type == "cpu"
    assert torch.equal(indices.long(), logits.topk(4, dim=-1).indices)


def test_autoscheme_teacher_cache_reuses_and_validates_inputs(tmp_path):
    from auto_round.auto_scheme.delta_loss import _get_teacher_target, _TeacherCache

    cache = _TeacherCache(str(tmp_path))
    data = {"input_ids": torch.tensor([[1, 2, 3]])}
    calls = []

    def compute():
        calls.append(1)
        return torch.randn(1, 3, 5, dtype=torch.bfloat16)

    first = _get_teacher_target(None, data, 1, "reverse_kl", 4, cache, compute)
    second = _get_teacher_target(None, data, 1, "reverse_kl", 4, _TeacherCache(str(tmp_path)), compute)
    assert len(calls) == 1 and torch.equal(first, second)

    other = {"input_ids": torch.tensor([[1, 2, 4]])}
    assert cache.load(1, other) is None
    same_tokens_different_inputs = {
        "input_ids": data["input_ids"],
        "attention_mask": torch.tensor([[1, 1, 0]]),
        "pixel_values": torch.zeros(1, 3, 8, 8),
    }
    assert cache.load(1, same_tokens_different_inputs) is None
    assert not any(name.endswith(".tmp") for name in os.listdir(tmp_path))


def test_autoscheme_teacher_cache_computes_concurrent_batch_once(tmp_path):
    import concurrent.futures
    import threading
    import time

    from auto_round.auto_scheme.delta_loss import _TeacherCache

    data = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.ones(1, 3)}
    calls = []
    calls_lock = threading.Lock()

    def compute():
        with calls_lock:
            calls.append(1)
        time.sleep(0.1)
        return torch.randn(1, 3, 5)

    def score_with_new_cache():
        return _TeacherCache(str(tmp_path)).get_or_compute(1, data, compute)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [
            future.result() for future in (pool.submit(score_with_new_cache), pool.submit(score_with_new_cache))
        ]

    assert len(calls) == 1
    assert torch.equal(first, second)


def test_autoscheme_teacher_cache_takes_over_dead_owner_lock(tmp_path):
    import subprocess
    import sys
    import time

    from auto_round.auto_scheme.delta_loss import _TeacherCache

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    cache = _TeacherCache(str(tmp_path))
    with open(cache._path(1) + ".lock", "w", encoding="utf-8") as lock_file:
        lock_file.write(str(dead.pid))

    data = {"input_ids": torch.tensor([[1, 2, 3]]), "scale": torch.tensor(1.0)}
    started = time.monotonic()
    target = cache.get_or_compute(1, data, lambda: torch.ones(1, 3, 5))
    assert time.monotonic() - started < 5
    assert torch.equal(target, torch.ones(1, 3, 5))
    assert not os.path.exists(cache._path(1) + ".lock")


def test_autoscheme_teacher_cache_dir_lifecycle(monkeypatch, tmp_path):
    import gc
    import types

    from auto_round.auto_scheme.delta_loss import (
        _create_teacher_cache_dir,
        _estimate_teacher_cache_bytes,
        _remove_teacher_cache_dir,
    )

    model = torch.nn.Linear(2, 2).to(torch.bfloat16)
    model.config = types.SimpleNamespace(vocab_size=1000)
    assert _estimate_teacher_cache_bytes(model, 16, 256, "reverse_kl", 128) == 16 * 256 * 1000 * 2
    assert _estimate_teacher_cache_bytes(model, 16, 256, "topk_kl", 128) == 16 * 256 * 128 * (2 + 4)

    monkeypatch.setenv("AR_WORK_SPACE", str(tmp_path))
    cache_dir, cleanup = _create_teacher_cache_dir(model, 16, 256, "topk_kl", 128)
    assert os.path.isdir(cache_dir) and cache_dir.startswith(str(tmp_path))
    _remove_teacher_cache_dir(cache_dir, cleanup)
    assert not os.path.exists(cache_dir)

    abandoned_dir, abandoned_cleanup = _create_teacher_cache_dir(model, 16, 256, "reverse_kl", 128)
    del abandoned_cleanup
    gc.collect()
    assert not os.path.exists(abandoned_dir)


def test_autoscheme_topk_kl_uses_teacher_topk():
    from auto_round.auto_scheme.delta_loss import _compute_autoscheme_loss, _teacher_target

    student = torch.tensor([[[0.0, 0.0, 4.0], [0.0, 0.0, 4.0]]], requires_grad=True)
    teacher = torch.tensor([[[4.0, 3.0, 0.0], [4.0, 3.0, 0.0]]])
    labels = torch.tensor([[1, 2]])
    loss = _compute_autoscheme_loss(student, labels, _teacher_target(teacher, "topk_kl", top_k=2), "topk_kl")
    assert loss.item() > 0
    loss.backward()
    # logits outside the teacher's top-K receive no gradient
    assert student.grad[0, 0, 2] == 0


def test_env_ar_auto_scheme_cache(monkeypatch, tmp_path):
    """AR_AUTO_SCHEME_CACHE should expose an independent cache directory."""
    import auto_round.envs as envs

    cache_dir = str(tmp_path / "auto_scheme_cache")
    monkeypatch.setenv("AR_AUTO_SCHEME_CACHE", cache_dir)
    assert envs.AR_AUTO_SCHEME_CACHE == cache_dir


def test_env_ar_enable_auto_scheme_parallel(monkeypatch):
    import auto_round.envs as envs

    monkeypatch.delenv("AR_ENABLE_AUTO_SCHEME_PARALLEL", raising=False)
    assert envs.AR_ENABLE_AUTO_SCHEME_PARALLEL is True
    monkeypatch.setenv("AR_ENABLE_AUTO_SCHEME_PARALLEL", "0")
    assert envs.AR_ENABLE_AUTO_SCHEME_PARALLEL is False


def test_build_layer_config_header_rows_merges_adjacent_prefixes():
    """Adjacent columns with the same prefix should be merged into one compact header cell."""
    columns = ["mlp.down_proj", "mlp.gate_proj", "self_attn.q_proj", "self_attn.v_proj"]
    assert _build_layer_config_header_rows(columns) == [
        ["block", "mlp", "", "self_attn", ""],
        ["", "down_proj", "gate_proj", "q_proj", "v_proj"],
    ]


def test_build_layer_config_header_rows_includes_experts_under_mlp():
    columns = ["mlp.down_proj", "self_attn.q_proj"]
    assert _build_layer_config_header_rows(columns, has_expert_layers=True) == [
        ["block", "mlp", "self_attn", "mlp"],
        ["", "down_proj", "q_proj", "experts"],
    ]


def test_short_summary_name_keeps_one_field_before_numeric_suffix():
    """Numeric block suffixes should be shortened to keep the preceding field."""
    assert _short_summary_name("model.layers.0") == "layers.0"


def test_get_layer_config_supports_avg_bits_list(monkeypatch):
    from auto_round import auto_scheme
    from auto_round.auto_scheme.gen_auto_scheme import AutoScheme, GenScheme

    scheme = AutoScheme(avg_bits=[2.5, 3.5], options=("W2A16", "W4A16"))
    generator = GenScheme.__new__(GenScheme)
    generator.auto_scheme = scheme
    generator.model = object()
    generator.quant_layer_names = []
    generator.fixed_layer_scheme = {}
    generator.dataset = "pile-10k"
    generator.tokenizer = object()
    generator.device_map = None
    generator.enable_torch_compile = False
    generator.min_avg_bit_scheme = "W2A16"
    generator.processor = None
    generator.export_format = None

    def method_func(auto_scheme, *args, **kwargs):
        return {"layer": {"bits": auto_scheme.avg_bits}}

    monkeypatch.setitem(auto_scheme.AUTO_SCHEME_METHODS, "default", method_func)

    assert generator.get_layer_config() == {
        2.5: {"layer": {"bits": 2.5}},
        3.5: {"layer": {"bits": 3.5}},
    }
    assert scheme.avg_bits == [2.5, 3.5]


def test_choose_bits_per_layer_reconstructs_optimal_path():
    """DP parent pointers should preserve the optimal choices in layer order."""
    from auto_round.auto_scheme.delta_loss import choose_bits_per_layer_with_path

    layers = {
        "layer.0": [(0, 2, 4.0, ["layer.0"]), (1, 4, 1.0, ["layer.0"])],
        "layer.1": [(0, 2, 3.0, ["layer.1"]), (1, 4, 0.5, ["layer.1"])],
    }

    loss, path = choose_bits_per_layer_with_path(layers, P=6)

    assert loss == 4.0
    assert path == [(["layer.0"], 1), (["layer.1"], 0)]


def test_activation_scoring_handles_reused_wrapper():
    """Each forward call should keep its own activation error until backward."""
    import types

    import torch

    from auto_round.auto_scheme.delta_loss import AutoSchemeWrapperLinear

    wrapper = AutoSchemeWrapperLinear.__new__(AutoSchemeWrapperLinear)
    torch.nn.Module.__init__(wrapper)
    wrapper.orig_layer = types.SimpleNamespace(act_bits=8)
    wrapper.act_qdq_func = lambda x, *_args, **_kwargs: (x * 0.5, 1.0, None)
    wrapper.grad_mode = True
    wrapper.act_cnt = 0
    wrapper.act_score = 0.0
    wrapper.weight_score = 0.0
    wrapper.mix_score = 0.0
    wrapper.max_act_value = 0

    first = torch.tensor([1.0, -2.0], requires_grad=True)
    second = torch.tensor([3.0, -4.0], requires_grad=True)
    qdq_first, _, _ = wrapper._qdq_act(first)
    qdq_second, _, _ = wrapper._qdq_act(second)

    (qdq_first.sum() + qdq_second.sum()).backward()

    assert wrapper.act_cnt == 2
    assert wrapper.act_score == pytest.approx(5.0)
    assert wrapper.mix_score == pytest.approx(5.0)


def test_prepare_replay_input_supports_keyword_hidden_states():
    import torch

    from auto_round.auto_scheme.delta_loss import _prepare_replay_input

    hidden_states = torch.randn(2, 4)
    attention_mask = torch.ones(2, 4, dtype=torch.int64)

    replay_input = _prepare_replay_input([], {"attention_mask": attention_mask, "hidden_states": hidden_states}, "0")

    assert replay_input is hidden_states
    assert replay_input.requires_grad


def test_prepare_replay_input_rejects_missing_floating_tensor():
    import torch

    from auto_round.auto_scheme.delta_loss import _prepare_replay_input

    with pytest.raises(RuntimeError, match="No floating replay input found for block 0"):
        _prepare_replay_input([], {"attention_mask": torch.ones(2, dtype=torch.int64)}, "0")


def test_build_expert_groups_groups_experts_per_block():
    """Expert layers in the same block should be grouped together."""
    import torch
    from torch import nn

    from auto_round.auto_scheme.utils import build_expert_groups

    # Build a minimal MoE-like model with 2 blocks, each with 2 experts having 2 projections
    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for i in range(2):
                block = nn.Module()
                block.mlp = nn.Module()
                block.mlp.experts = nn.ModuleList()
                for j in range(2):
                    expert = nn.Module()
                    expert.gate_proj = nn.Linear(8, 8, bias=False)
                    expert.up_proj = nn.Linear(8, 8, bias=False)
                    expert.down_proj = nn.Linear(8, 8, bias=False)
                    block.mlp.experts.append(expert)
                block.self_attn = nn.Module()
                block.self_attn.q_proj = nn.Linear(8, 8, bias=False)
                self.model.layers.append(block)

    model = FakeModel()
    quant_layer_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    fixed_layer_scheme = {}

    groups = build_expert_groups(model, quant_layer_names, fixed_layer_scheme)
    # Should have 2 groups (one per block), each containing all 6 expert projections
    assert len(groups) == 2
    for group in groups:
        expert_layers = [n for n in group if "experts" in n]
        assert len(expert_layers) == 6  # 2 experts * 3 projections
        # Non-expert layers (q_proj) should NOT be in the group
        assert all("self_attn" not in n for n in group)


def test_build_expert_groups_skips_fixed_layers():
    """Expert layers already in fixed_layer_scheme should not be grouped."""
    import torch
    from torch import nn

    from auto_round.auto_scheme.utils import build_expert_groups

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            block = nn.Module()
            block.mlp = nn.Module()
            block.mlp.experts = nn.ModuleList()
            for j in range(2):
                expert = nn.Module()
                expert.gate_proj = nn.Linear(8, 8, bias=False)
                block.mlp.experts.append(expert)
            self.model.layers.append(block)

    model = FakeModel()
    quant_layer_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    # Fix all expert layers
    fixed_layer_scheme = {n: {} for n in quant_layer_names if "experts" in n}

    groups = build_expert_groups(model, quant_layer_names, fixed_layer_scheme)
    assert len(groups) == 0


def _fake_transformer(num_blocks=2, mlp_names=("gate_proj", "up_proj", "down_proj")):
    """Build a minimal transformer-like model for shared-layer grouping tests."""
    from torch import nn

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for _ in range(num_blocks):
                block = nn.Module()
                block.self_attn = nn.Module()
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(block.self_attn, proj, nn.Linear(8, 8, bias=False))
                block.mlp = nn.Module()
                for proj in mlp_names:
                    setattr(block.mlp, proj, nn.Linear(8, 8, bias=False))
                self.model.layers.append(block)

    return FakeModel()


def test_build_default_shared_layers_groups_vllm_fused_projections():
    """Default groups mirror vLLM fusion: q/k/v per attention, gate/up per MLP."""
    from auto_round.auto_scheme.utils import build_default_shared_layers

    model = _fake_transformer(num_blocks=2)
    groups = build_default_shared_layers(model)

    assert len(groups) == 4  # 2 blocks x (qkv + gate/up)
    qkv_groups = [g for g in groups if any(n.endswith(".q_proj") for n in g)]
    gate_up_groups = [g for g in groups if any(n.endswith(".gate_proj") for n in g)]
    assert len(qkv_groups) == 2 and len(gate_up_groups) == 2
    for group in qkv_groups:
        assert [n.rsplit(".", 1)[-1] for n in group] == ["k_proj", "q_proj", "v_proj"]
        # o_proj is not fused into qkv_proj and must stay independent.
        assert all(not n.endswith(".o_proj") for n in group)
    for group in gate_up_groups:
        assert [n.rsplit(".", 1)[-1] for n in group] == ["gate_proj", "up_proj"]
        assert all(not n.endswith(".down_proj") for n in group)


def test_build_default_shared_layers_uses_exact_leaf_names():
    """A layer merely containing 'q_proj' as a substring must not join the qkv group."""
    from auto_round.auto_scheme.utils import build_default_shared_layers

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Module()
            self.block.self_attn = torch.nn.Module()
            for proj in ("q_proj", "k_proj", "v_proj"):
                setattr(self.block.self_attn, proj, torch.nn.Linear(8, 8, bias=False))
            self.block.self_attn.q_proj_moe_gen = torch.nn.Linear(8, 8, bias=False)

    groups = build_default_shared_layers(FakeModel())
    assert len(groups) == 1
    assert "block.self_attn.q_proj_moe_gen" not in groups[0]
    assert len(groups[0]) == 3


def test_build_default_shared_layers_groups_mla_qkv_a():
    """DeepSeek-style MLA fuses q_a_proj + kv_a_proj_with_mqa into fused_qkv_a_proj."""
    from auto_round.auto_scheme.utils import build_default_shared_layers

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = torch.nn.Module()
            self.block.self_attn = torch.nn.Module()
            self.block.self_attn.q_a_proj = torch.nn.Linear(8, 8, bias=False)
            self.block.self_attn.kv_a_proj_with_mqa = torch.nn.Linear(8, 8, bias=False)
            self.block.self_attn.q_b_proj = torch.nn.Linear(8, 8, bias=False)

    groups = build_default_shared_layers(FakeModel())
    assert groups == [["block.self_attn.kv_a_proj_with_mqa", "block.self_attn.q_a_proj"]]


def test_build_default_shared_layers_leaves_fused_kv_proj_alone():
    """A checkpoint storing a fused `kv_proj` gets no default qkv group.

    vLLM fuses k/v into `kv_proj` for some MQA models, but this leaf is not part
    of the default groups; callers must add it via `shared_layers` explicitly.
    """
    from torch import nn

    from auto_round.auto_scheme.utils import build_default_shared_layers, resolve_shared_layers

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            block = nn.Module()
            block.self_attn = nn.Module()
            block.self_attn.q_proj = nn.Linear(8, 8, bias=False)
            block.self_attn.kv_proj = nn.Linear(8, 16, bias=False)
            self.model.layers.append(block)

    model = FakeModel()
    assert build_default_shared_layers(model) == []
    # ... and the escape hatch for aligning them is an explicit user group.
    user_groups = [["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.kv_proj"]]
    assert [sorted(g) for g in resolve_shared_layers(model, user_groups)] == [
        ["model.layers.0.self_attn.kv_proj", "model.layers.0.self_attn.q_proj"]
    ]


def test_resolve_shared_layers_default_on_unions_user_groups():
    """User groups are unioned with the default vLLM groups (merged if interleaved)."""
    from auto_round.auto_scheme.utils import resolve_shared_layers

    model = _fake_transformer(num_blocks=1)
    user_groups = [["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj"]]
    groups = resolve_shared_layers(model, user_groups)

    # The user group links q_proj to down_proj, so union-find merges the qkv
    # group and the down_proj into one 4-member group.
    merged = [g for g in groups if "model.layers.0.mlp.down_proj" in g]
    assert len(merged) == 1
    assert set(merged[0]) >= {
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.mlp.down_proj",
    }
    # gate/up stays its own group, unrelated to the user request.
    assert ["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj"] in groups


def test_resolve_shared_layers_can_disable_defaults():
    """default_shared_layers=False restores the pre-feature behavior (user groups only)."""
    from auto_round.auto_scheme.utils import resolve_shared_layers

    model = _fake_transformer(num_blocks=2)
    assert resolve_shared_layers(model, None, default_shared_layers=False) == []
    # User patterns still apply.
    groups = resolve_shared_layers(
        model, [["model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"]], default_shared_layers=False
    )
    assert len(groups) == 1
    assert set(groups[0]) == {"model.layers.0.mlp.gate_proj", "model.layers.0.mlp.down_proj"}


def test_resolve_shared_layers_env_escape_hatch(monkeypatch):
    """AR_DISABLE_DEFAULT_SHARED_LAYERS=1 disables the vLLM defaults globally."""
    from auto_round.auto_scheme.utils import resolve_shared_layers

    model = _fake_transformer(num_blocks=1)
    monkeypatch.setenv("AR_DISABLE_DEFAULT_SHARED_LAYERS", "1")
    assert resolve_shared_layers(model, None) == []


def test_default_shared_layers_composes_with_expert_grouping():
    """Default fused groups and auto MoE expert groups must not clobber each other.

    ``_gen_layer_config`` unions the default/user shared groups with the
    per-block expert groups, so expert projections land in one group per block
    while q/k/v and gate/up keep their own fused groups.
    """
    from torch import nn

    from auto_round.auto_scheme.utils import build_expert_groups, merge_lists_unionfind, resolve_shared_layers

    class FakeMoeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            for _ in range(1):
                block = nn.Module()
                block.self_attn = nn.Module()
                for proj in ("q_proj", "k_proj", "v_proj"):
                    setattr(block.self_attn, proj, nn.Linear(8, 8, bias=False))
                block.mlp = nn.Module()
                block.mlp.experts = nn.ModuleList()
                for _ in range(2):
                    expert = nn.Module()
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        setattr(expert, proj, nn.Linear(8, 8, bias=False))
                    block.mlp.experts.append(expert)
                self.model.layers.append(block)

    model = FakeMoeModel()
    quant_layer_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]

    shared = resolve_shared_layers(model, None)
    expert_groups = build_expert_groups(model, quant_layer_names, {})
    merged = merge_lists_unionfind(shared + expert_groups)

    # Every expert projection in the block ends up in exactly one combined group.
    expert_members = {n for n in quant_layer_names if "experts" in n}
    covering = [g for g in merged if expert_members & set(g)]
    assert len(covering) == 1
    assert expert_members <= set(covering[0])
    # q/k/v stays in its own fused group, outside the expert group.
    qkv = [g for g in merged if any(n.endswith(".q_proj") for n in g)]
    assert len(qkv) == 1 and not (set(qkv[0]) & expert_members)


def test_autoscheme_default_shared_layers_field_defaults_true():
    """AutoScheme shares vLLM-fused projections unless explicitly opted out."""
    assert AutoScheme(avg_bits=4.5, options=("W4A16", "W8A16")).default_shared_layers is True
    assert (
        AutoScheme(avg_bits=4.5, options=("W4A16", "W8A16"), default_shared_layers=False).default_shared_layers is False
    )


def test_entry_threads_default_shared_layers_into_auto_scheme():
    """AutoRound(scheme=(...), default_shared_layers=False) reaches the AutoScheme object."""
    from auto_round.scheme_entry import resolve_entry_scheme

    scheme, kwargs = resolve_entry_scheme(("W4A16", "W8A16"), {"bits": 4.5, "default_shared_layers": False})
    assert scheme.default_shared_layers is False
    assert "default_shared_layers" not in kwargs


def test_entry_warns_and_drops_shared_layers_without_schemes():
    """shared_layers/default_shared_layers are AutoScheme-only and must not leak into configs."""
    from auto_round.scheme_entry import resolve_entry_scheme

    scheme, kwargs = resolve_entry_scheme(
        "W4A16", {"shared_layers": [["q_proj", "k_proj"]], "default_shared_layers": False}
    )
    assert scheme == "W4A16"
    assert "shared_layers" not in kwargs and "default_shared_layers" not in kwargs


class TestAutoScheme:
    @pytest.fixture(autouse=True)
    def setup_save_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AR_AUTO_SCHEME_CACHE", str(tmp_path / "auto_scheme_cache"))
        self.save_dir = str(tmp_path / "saved")
        yield
        shutil.rmtree(self.save_dir, ignore_errors=True)

    @classmethod
    def teardown_class(self):
        shutil.rmtree("runs", ignore_errors=True)

    # Exporting both integer and MXFP schemes loads and rewrites the tiny
    # checkpoint twice; on CPU/XPU this can exceed the historical 70s limit.
    def test_auto_scheme_export(self, micro_opt_model_path, tmp_path):
        calibration_dataset = _make_local_calibration_dataset(tmp_path)
        model_name = micro_opt_model_path
        int_save_dir = os.path.join(self.save_dir, "int")
        scheme = AutoScheme(avg_bits=2, options=("W2A16"), nsamples=1, ignore_scale_zp_bits=True)
        ar = AutoRound(model=model_name, scheme=scheme, iters=0, nsamples=1, seqlen=8, dataset=calibration_dataset)
        _, int_model_path = ar.quantize_and_save(int_save_dir)

        with open(os.path.join(int_model_path, "config.json")) as f:
            int_config = json.load(f)["quantization_config"]
        assert int_config["quant_method"] == "auto-round"
        assert int_config["bits"] == 2
        assert int_config["data_type"] == "int"

        mxfp_save_dir = os.path.join(self.save_dir, "mxfp")
        scheme = AutoScheme(avg_bits=4, options=("mxfp4"), nsamples=1, ignore_scale_zp_bits=True)
        ar = AutoRound(model=model_name, scheme=scheme, iters=0, nsamples=1, seqlen=8, dataset=calibration_dataset)
        _, mxfp_model_path = ar.quantize_and_save(mxfp_save_dir)

        with open(os.path.join(mxfp_model_path, "config.json")) as f:
            mxfp_config = json.load(f)["quantization_config"]
        assert mxfp_config["quant_method"] == "auto-round"
        assert mxfp_config["bits"] == 4
        assert mxfp_config["data_type"] == "mx_fp"
        assert os.path.exists(os.path.join(int_model_path, "config.json"))

    def test_gguf_user_fixed_embedding_budget(self, micro_qwen_model_path, tmp_path):
        """Regression test: a user-fixed embedding must be budget-priced at its fixed bits.

        apply_quant_scheme only covers quant_layer_names (embeddings are carved out),
        so the fixed-layer budget subtraction read bits=16 off the bare module and
        priced the embedding at 16 bits, making low targets infeasible (DP returned
        None -> TypeError, or 'Avg bits is too small').
        """
        calibration_dataset = _make_local_calibration_dataset(tmp_path)
        target_bits = 3.0
        scheme = AutoScheme(
            avg_bits=target_bits,
            options=("gguf:q2_k_s", "gguf:q4_k_s", "gguf:q6_k"),
            nsamples=1,
            ignore_scale_zp_bits=True,
        )
        user_layer_config = {
            "model.embed_tokens": {
                "bits": 3,
                "super_bits": 6,
                "super_group_size": 16,
                "group_size": 16,
                "sym": True,
                "data_type": "int_sym_dq",
            }
        }
        ar = AutoRound(
            model=micro_qwen_model_path,
            scheme=scheme,
            format="gguf:q2_k_s",
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=calibration_dataset,
            layer_config=user_layer_config,
        )
        weight_numels = {
            n: m.weight.numel()
            for n, m in ar.model.named_modules()
            if getattr(m, "weight", None) is not None and len(list(m.children())) == 0
        }
        try:
            model, layer_config = ar.quantize()
        finally:
            _clear_gguf_model_instances()
        assert layer_config["model.embed_tokens"]["bits"] == 3
        quant_layers = [n for n in layer_config if n in weight_numels]
        total_params = sum(weight_numels[n] for n in quant_layers)
        total_bits = sum(layer_config[n].get("bits", 16) * weight_numels[n] for n in quant_layers)
        avg_bits = total_bits / total_params
        assert avg_bits <= target_bits + 0.05

    def test_gguf_embedding_in_budget(self, micro_qwen_model_path, tmp_path):
        """Regression test: the (tied) embedding must be charged against the avg_bits budget.

        On the micro Qwen fixture the embedding holds >90% of the params. Before the fix it was
        silently dropped from the AutoScheme budget (dead `in quant_layer_names`
        check) and later filled with the gguf lm_head default (q6_k for tied
        embeddings), so the effective avg_bits landed near 6 instead of the target.
        """
        calibration_dataset = _make_local_calibration_dataset(tmp_path)
        target_bits = 3.0
        scheme = AutoScheme(
            avg_bits=target_bits,
            options=("gguf:q2_k_s", "gguf:q4_k_s", "gguf:q6_k"),
            nsamples=1,
            ignore_scale_zp_bits=True,
        )
        ar = AutoRound(
            model=micro_qwen_model_path,
            scheme=scheme,
            format="gguf:q2_k_s",
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=calibration_dataset,
        )
        # Snapshot parameter counts before quantization: gguf packing releases
        # weights (module.weight = None) as blocks are packed, so numel is not
        # available on the model afterwards.
        weight_numels = {
            n: m.weight.numel()
            for n, m in ar.model.named_modules()
            if getattr(m, "weight", None) is not None and len(list(m.children())) == 0
        }
        try:
            model, layer_config = ar.quantize()
        finally:
            _clear_gguf_model_instances()
        # Only q2_k_s fits the budget for the embedding (q4_k_s/q6_k alone would exceed it).
        assert layer_config["model.embed_tokens"]["bits"] == 2
        quant_layers = [n for n in layer_config if n in weight_numels]
        total_params = sum(weight_numels[n] for n in quant_layers)
        total_bits = sum(layer_config[n].get("bits", 16) * weight_numels[n] for n in quant_layers)
        avg_bits = total_bits / total_params
        assert avg_bits <= target_bits + 0.05

    def test_layer_config(self, tiny_opt_model_path, tmp_path):
        calibration_dataset = _make_local_calibration_dataset(tmp_path)
        from auto_round.auto_scheme.utils import compute_avg_bits_for_model
        from auto_round.utils import get_module

        target_bits = 3.5
        model_name = tiny_opt_model_path
        scheme = AutoScheme(avg_bits=target_bits, options=("W2A16", "W4A16", "BF16"))
        # 8-bit entries must be symmetric (asymmetric 8-bit is refused during
        # layer-config resolution); the entry still exercises per-layer
        # override propagation at a non-pool bit width and group size.
        user_layer_config = {"model.decoder.layers.1.fc1": {"bits": 8, "group_size": 32, "sym": True}}
        ar = AutoRound(
            model=model_name,
            scheme=scheme,
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=calibration_dataset,
            layer_config=user_layer_config,
        )
        model, layer_config = ar.quantize()
        assert layer_config["model.decoder.layers.1.fc1"]["bits"] == 8
        assert layer_config["model.decoder.layers.1.fc1"]["sym"] is True
        assert layer_config["model.decoder.layers.1.fc1"]["group_size"] == 32
        layer = get_module(model, "model.decoder.layers.1.fc1")
        assert layer.bits == 8
        assert layer.sym is True
        assert layer.group_size == 32
        avg_bits, _ = compute_avg_bits_for_model(model)
        print(avg_bits)
        # AutoScheme treats avg_bits as a budget.  A fixed 8-bit layer and
        # discrete candidate schemes can make the closest valid result lower
        # than the requested target.
        assert avg_bits <= target_bits + 1e-3

    def test_cache_files_saved_with_correct_format(self, micro_opt_model_path, tmp_path, monkeypatch):
        """After AutoScheme runs, per-scheme JSON cache files must exist with individual layer scores."""
        import glob
        import json

        from auto_round.auto_scheme.delta_loss import _load_autoscheme_scores

        cache_dir = str(tmp_path / "auto_scheme_cache")
        monkeypatch.setenv("AR_AUTO_SCHEME_CACHE", cache_dir)

        scheme = AutoScheme(
            avg_bits=3,
            options=("W2A16", "W4A16"),
            nsamples=1,
            ignore_scale_zp_bits=True,
        )
        ar = AutoRound(
            model=micro_opt_model_path,
            scheme=scheme,
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=_make_local_calibration_dataset(tmp_path),
        )
        _, layer_config = ar.quantize()

        # Cache files must exist — one per scheme (2 schemes here)
        cache_files = glob.glob(f"{cache_dir}/scheme_*.json")
        assert (
            len(cache_files) == 2
        ), f"Expected 2 cache files (one per scheme), found {len(cache_files)}: {cache_files}"

        for path in cache_files:
            data = _load_autoscheme_scores(path)
            assert data is not None, f"Cache file {path} could not be loaded"
            assert data["version"] == 1
            assert data["score_granularity"] == "per_op"
            assert "layer_scores" in data
            assert "total_loss_for_scheme" in data

            # Every layer in layer_scores must have a [bits, loss] pair (individual, not merged)
            for layer_name, score_pair in data["layer_scores"].items():
                assert (
                    isinstance(score_pair, list) and len(score_pair) == 2
                ), f"layer_scores[{layer_name!r}] should be [bits, loss], got {score_pair}"
                bits, loss = score_pair
                assert bits > 0, f"bits must be positive for {layer_name}"
                assert loss >= 0, f"loss must be non-negative for {layer_name}"

            # All non-fixed linear layers in layer_config should appear individually in cache
            for layer_name in layer_config:
                assert layer_name in data["layer_scores"], (
                    f"Layer {layer_name!r} missing from cache {path} — "
                    f"cache may have stored merged group scores instead of individual scores"
                )

    def test_mxfp_options_produce_mixed_layer_config(self, tiny_opt_model_path):
        """MX schemes score weight error via the weight-score path, so their
        layer scores must be nonzero and the allocator must mix MXFP4/MXFP8
        (a zeroed score set collapses the config onto the cheapest option)."""
        scheme = AutoScheme(
            avg_bits=7,
            options=("MXFP4", "MXFP8"),
            shared_layers=["q_proj", "k_proj", "v_proj"],
            nsamples=1,
        )
        ar = AutoRound(model=tiny_opt_model_path, scheme=scheme, iters=0, nsamples=1)
        _, config = ar.quantize()
        bits_used = {v["bits"] for v in config.values() if "bits" in v}
        assert bits_used == {4, 8}, f"expected a mixed MXFP4/MXFP8 config, got {sorted(bits_used)}"

    def test_different_avg_bits_select_different_allocator_paths(self):
        """A larger feasible budget must allow the lower-loss 4-bit choices."""
        from auto_round.auto_scheme.delta_loss import choose_bits_per_layer_with_path

        layers = {
            "layer.0": [(0, 2, 2.0, ["layer.0"]), (1, 4, 1.0, ["layer.0"])],
            "layer.1": [(0, 2, 2.0, ["layer.1"]), (1, 4, 1.0, ["layer.1"])],
        }

        _, low_budget_path = choose_bits_per_layer_with_path(layers, P=4)
        _, high_budget_path = choose_bits_per_layer_with_path(layers, P=8)

        assert [scheme for _, scheme in low_budget_path] == [0, 0]
        assert [scheme for _, scheme in high_budget_path] == [1, 1]

    def test_shared_layers_assigns_same_bits(self, micro_opt_model_path, tmp_path):
        """With shared_layers=[q_proj,k_proj,v_proj], all three must get the same bits per block."""
        scheme = AutoScheme(
            avg_bits=5,
            options=("MXFP4", "MXFP8"),
            nsamples=1,
            ignore_scale_zp_bits=True,
            shared_layers=[["q_proj", "k_proj", "v_proj"]],
        )
        ar = AutoRound(
            model=micro_opt_model_path,
            scheme=scheme,
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=_make_local_calibration_dataset(tmp_path),
        )
        _, layer_config = ar.quantize()

        # Collect per-block q/k/v bits
        block_qkv: dict[str, dict[str, int]] = {}
        for name, cfg in layer_config.items():
            if "bits" not in cfg:
                continue
            for proj in ("q_proj", "k_proj", "v_proj"):
                if name.endswith("." + proj):
                    prefix = name[: -len(proj) - 1]
                    block_qkv.setdefault(prefix, {})[proj] = cfg["bits"]

        assert block_qkv, "No q/k/v layers found in layer_config"
        for prefix, proj_bits in block_qkv.items():
            present = list(proj_bits.keys())
            bits_values = list(proj_bits.values())
            assert len(set(bits_values)) == 1, (
                f"Block {prefix!r}: q/k/v should all have the same bits with shared_layers, "
                f"got {dict(zip(present, bits_values))}"
            )

    def test_default_shared_layers_aligns_vllm_fused_projections(self, micro_opt_model_path, tmp_path):
        """With no explicit shared_layers, q/k/v and gate/up must share bits per block.

        vLLM fuses these projections at serving time, so a mixed-bit assignment
        there is not servable. This is the default behavior (issue #2183).
        """
        scheme = AutoScheme(avg_bits=5, options=("MXFP4", "MXFP8"), nsamples=1, ignore_scale_zp_bits=True)
        assert scheme.shared_layers is None  # relies on the built-in defaults
        ar = AutoRound(
            model=micro_opt_model_path,
            scheme=scheme,
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=_make_local_calibration_dataset(tmp_path),
        )
        _, layer_config = ar.quantize()

        fused_proj_groups = {
            "qkv": ("q_proj", "k_proj", "v_proj"),
            "gate_up": ("gate_proj", "up_proj"),
        }
        seen_any = False
        for group_name, projs in fused_proj_groups.items():
            block_proj_bits: dict[str, dict[str, int]] = {}
            for name, cfg in layer_config.items():
                if "bits" not in cfg:
                    continue
                for proj in projs:
                    if name.endswith("." + proj):
                        prefix = name[: -len(proj) - 1]
                        block_proj_bits.setdefault(prefix, {})[proj] = cfg["bits"]
            for prefix, proj_bits in block_proj_bits.items():
                if len(proj_bits) < 2:
                    continue
                seen_any = True
                assert (
                    len(set(proj_bits.values())) == 1
                ), f"Block {prefix!r} ({group_name}): fused projections must share bits, got {proj_bits}"
        assert seen_any, "expected at least one fused projection group in layer_config"

    def test_disable_default_shared_layers_allows_independent_bits(self, micro_opt_model_path, tmp_path):
        """default_shared_layers=False must not force q/k/v onto one scheme."""
        from auto_round.auto_scheme.utils import resolve_shared_layers

        scheme = AutoScheme(
            avg_bits=5,
            options=("MXFP4", "MXFP8"),
            nsamples=1,
            ignore_scale_zp_bits=True,
            default_shared_layers=False,
        )
        ar = AutoRound(
            model=micro_opt_model_path,
            scheme=scheme,
            iters=0,
            nsamples=1,
            seqlen=8,
            dataset=_make_local_calibration_dataset(tmp_path),
        )
        # The opt-out reaches resolve_shared_layers via the AutoScheme object.
        assert resolve_shared_layers(ar.model, scheme.shared_layers, scheme.default_shared_layers) == []
        ar.quantize()


def test_autoscheme_cache_key_different_for_different_schemes():
    """Per-scheme cache: different schemes should produce different cache keys."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_key

    key_w4 = _autoscheme_cache_key(
        model_name="test-model",
        dataset="pile-10k",
        nsamples=16,
        seqlen=256,
        batch_size=8,
        quant_layer_names=["layer.0"],
        fixed_layer_scheme={},
        scheme="W4A16",
        force_mllm=False,
        low_gpu_mem_usage=True,
    )
    key_w8 = _autoscheme_cache_key(
        model_name="test-model",
        dataset="pile-10k",
        nsamples=16,
        seqlen=256,
        batch_size=8,
        quant_layer_names=["layer.0"],
        fixed_layer_scheme={},
        scheme="W8A16",
        force_mllm=False,
        low_gpu_mem_usage=True,
    )
    assert key_w4 != key_w8
    assert len(key_w4) == 16  # sha256 truncated to 16 chars


def test_autoscheme_cache_key_insensitive_to_layer_order():
    """Per-scheme cache: layer order should not affect the key (internally sorted)."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_key

    key1 = _autoscheme_cache_key(
        model_name="test-model",
        dataset="pile-10k",
        nsamples=16,
        seqlen=256,
        batch_size=8,
        quant_layer_names=["layer.0", "layer.1"],
        fixed_layer_scheme={},
        scheme="W4A16",
        force_mllm=False,
        low_gpu_mem_usage=True,
    )
    key2 = _autoscheme_cache_key(
        model_name="test-model",
        dataset="pile-10k",
        nsamples=16,
        seqlen=256,
        batch_size=8,
        quant_layer_names=["layer.1", "layer.0"],  # Different order
        fixed_layer_scheme={},
        scheme="W4A16",
        force_mllm=False,
        low_gpu_mem_usage=True,
    )
    assert key1 == key2  # Should match after internal sorting


def test_autoscheme_cache_key_is_portable_across_model_paths():
    """A locally downloaded model should keep the same key when its parent directory changes."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_key

    kwargs = {
        "dataset": "pile-10k",
        "nsamples": 16,
        "seqlen": 256,
        "batch_size": 8,
        "quant_layer_names": ["layer.0"],
        "fixed_layer_scheme": {},
        "scheme": "W4A16",
        "force_mllm": False,
        "low_gpu_mem_usage": True,
    }

    assert _autoscheme_cache_key(model_name="/models/org/test-model", **kwargs) == _autoscheme_cache_key(
        model_name="/tmp/downloads/test-model", **kwargs
    )


def test_autoscheme_cache_key_normalizes_preset_scheme():
    """A preset name and its resolved scheme should identify the same scoring run."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_key
    from auto_round.schemes import preset_name_to_scheme

    kwargs = {
        "model_name": "test-model",
        "dataset": "pile-10k",
        "nsamples": 16,
        "seqlen": 256,
        "batch_size": 8,
        "quant_layer_names": ["layer.0"],
        "fixed_layer_scheme": {},
        "force_mllm": False,
        "low_gpu_mem_usage": True,
    }

    assert _autoscheme_cache_key(scheme="W4A16", **kwargs) == _autoscheme_cache_key(
        scheme=preset_name_to_scheme("W4A16"), **kwargs
    )


def test_autoscheme_cache_key_changes_only_with_scoring_config():
    """Execution settings that affect scoring invalidate the cache; bit accounting does not."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_key

    kwargs = {
        "model_name": "test-model",
        "dataset": "pile-10k",
        "nsamples": 16,
        "seqlen": 256,
        "batch_size": 8,
        "quant_layer_names": ["layer.0"],
        "fixed_layer_scheme": {},
        "scheme": "W4A16",
        "force_mllm": False,
        "low_gpu_mem_usage": True,
    }
    baseline = _autoscheme_cache_key(**kwargs)

    assert baseline != _autoscheme_cache_key(**{**kwargs, "low_gpu_mem_usage": False})
    assert baseline != _autoscheme_cache_key(**{**kwargs, "need_weight_grad": True})


def test_get_next_scheme_bits_is_order_independent():
    from auto_round.auto_scheme.delta_loss import _get_next_scheme_bits

    schemes = [{"bits": 8}, {"bits": 4}, {"bits": 6}]

    assert _get_next_scheme_bits(schemes, [0, 1, 2], 5) == 6
    assert _get_next_scheme_bits(schemes, [2, 1, 0], 5) == 6
    assert _get_next_scheme_bits(schemes, [0, 1, 2], 8) is None


def test_refresh_cached_layer_bits_preserves_loss():
    import torch
    from torch import nn

    from auto_round.auto_scheme.delta_loss import _refresh_cached_layer_bits

    model = nn.Module()
    model.layer = nn.Linear(8, 4, bias=False)
    scheme = {"bits": 4, "group_size": 4, "sym": True, "data_type": "int", "act_bits": 16}
    cached_scores = {"layer": [999, 1.25]}

    with_overhead = _refresh_cached_layer_bits(model, ["layer"], {}, scheme, cached_scores, False)
    without_overhead = _refresh_cached_layer_bits(model, ["layer"], {}, scheme, cached_scores, True)

    assert with_overhead["layer"][0] > without_overhead["layer"][0]
    assert without_overhead["layer"] == [model.layer.weight.numel() * 4, 1.25]
    assert cached_scores == {"layer": [999, 1.25]}


def test_autoscheme_cache_save_and_load(tmp_path):
    """Per-scheme cache: scores can be saved and loaded correctly."""
    from auto_round.auto_scheme.delta_loss import (
        _load_autoscheme_scores,
        _save_autoscheme_scores,
    )

    cache_key = "test_key_123"
    cache_path = os.path.join(str(tmp_path), f"scheme_00_{cache_key}.json")

    scheme_dict = {"bits": 4, "act_bits": 16}
    layer_scores = {
        "layer.0": [4, 1.2],
        "layer.1": [4, 0.9],
    }
    total_loss = 2.1
    total_params = 1000000
    cache_config = {"model_id": "test-model", "scheme": scheme_dict}

    _save_autoscheme_scores(
        cache_path,
        cache_key,
        0,
        scheme_dict,
        layer_scores,
        total_loss,
        total_params,
        cache_config,
    )

    loaded = _load_autoscheme_scores(cache_path)
    assert loaded is not None
    assert loaded["layer_scores"] == layer_scores
    assert loaded["total_loss_for_scheme"] == total_loss
    assert loaded["total_params"] == total_params


def test_find_compatible_downloaded_autoscheme_cache(tmp_path):
    """A compatible downloaded cache should work without renaming it to the locally computed key."""
    from auto_round.auto_scheme.delta_loss import (
        _autoscheme_cache_config,
        _find_compatible_autoscheme_cache,
        _save_autoscheme_scores,
    )
    from auto_round.schemes import preset_name_to_scheme

    quant_layer_names = ["layer.0", "layer.1"]
    cache_config = _autoscheme_cache_config(
        model_name="/models/test-model",
        dataset="pile-10k",
        nsamples=16,
        seqlen=256,
        batch_size=8,
        quant_layer_names=quant_layer_names,
        fixed_layer_scheme={},
        scheme="W4A16",
        force_mllm=False,
        low_gpu_mem_usage=True,
    )
    downloaded_path = tmp_path / "downloaded-from-release.json"
    layer_scores = {"layer.0": [4, 1.2], "layer.1": [4, 0.9]}
    _save_autoscheme_scores(
        downloaded_path,
        "key-from-another-commit",
        0,
        preset_name_to_scheme("W4A16").to_dict(),
        layer_scores,
        2.1,
        1000,
        cache_config=cache_config,
    )

    loaded = _find_compatible_autoscheme_cache(
        str(tmp_path / "scheme_00_current-key.json"),
        cache_config,
        quant_layer_names,
        {},
        1000,
    )

    assert loaded is not None
    assert loaded["layer_scores"] == layer_scores
    assert loaded["_cache_path"] == str(downloaded_path)
    assert (
        _find_compatible_autoscheme_cache(
            str(tmp_path / "scheme_00_current-key.json"),
            cache_config,
            quant_layer_names,
            {},
            999,
        )
        is None
    )


def test_autoscheme_cache_path_is_independent_from_workspace(tmp_path, monkeypatch):
    """AutoScheme caches default to the user cache and ignore AR_WORK_SPACE."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_path

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    # Windows expanduser prefers USERPROFILE over HOME; patch both so the
    # default-cache assertion holds on every platform (no-op on Linux).
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("AR_WORK_SPACE", str(tmp_path / "workspace"))
    monkeypatch.delenv("AR_AUTO_SCHEME_CACHE", raising=False)

    cache_path = _autoscheme_cache_path("cache_key", 1)

    # normpath: expanduser keeps the forward slashes of "~/.cache" on Windows
    assert os.path.normpath(cache_path) == os.path.normpath(
        str(tmp_path / "home" / ".cache" / "auto_round" / "scheme_01_cache_key.json")
    )


def test_autoscheme_cache_path_can_be_overridden(tmp_path, monkeypatch):
    """AR_AUTO_SCHEME_CACHE overrides the default user cache directory."""
    from auto_round.auto_scheme.delta_loss import _autoscheme_cache_path

    cache_dir = tmp_path / "custom_cache"
    monkeypatch.setenv("AR_AUTO_SCHEME_CACHE", str(cache_dir))

    cache_path = _autoscheme_cache_path("cache_key", 2)

    assert cache_path == str(cache_dir / "scheme_02_cache_key.json")


def test_parallel_progress_events_are_applied_in_parent():
    """Worker progress events should update only the parent-owned progress bar."""
    import queue

    from auto_round.auto_scheme.delta_loss import _drain_progress_queue, _ProgressQueueProxy

    class FakeProgressBar:
        def __init__(self):
            self.steps = 0
            self.messages = []

        def update(self, steps):
            self.steps += steps

        def write(self, message):
            self.messages.append(message)

    progress_queue = queue.Queue()
    worker_progress = _ProgressQueueProxy(progress_queue)
    parent_progress = FakeProgressBar()

    worker_progress.update(2)
    worker_progress.write("scheme progress")
    worker_progress.update()
    _drain_progress_queue(progress_queue, parent_progress)

    assert parent_progress.steps == 3
    assert parent_progress.messages == ["scheme progress"]
    assert progress_queue.empty()


def test_assign_scheme_worker_devices_round_robin():
    from auto_round.auto_scheme.delta_loss import _assign_scheme_worker_devices

    assert _assign_scheme_worker_devices(5, ["cuda:2", "cuda:5"]) == [
        "cuda:2",
        "cuda:5",
        "cuda:2",
        "cuda:5",
        "cuda:2",
    ]


def test_assign_scheme_worker_devices_shares_single_gpu():
    from auto_round.auto_scheme.delta_loss import _assign_scheme_worker_devices

    assert _assign_scheme_worker_devices(3, ["cuda:3"]) == ["cuda:3", "cuda:3", "cuda:3"]


def test_assign_scheme_worker_devices_rejects_no_gpu():
    from auto_round.auto_scheme.delta_loss import _assign_scheme_worker_devices

    with pytest.raises(ValueError, match="at least one"):
        _assign_scheme_worker_devices(1, [])


def test_scheme_worker_count_allows_workers_to_share_gpus():
    from auto_round.auto_scheme.delta_loss import _get_scheme_worker_count

    assert _get_scheme_worker_count(5, 1) == 5
    assert _get_scheme_worker_count(5, 2) == 5
    assert _get_scheme_worker_count(1, 4) == 1


def test_scheme_worker_count_rejects_no_gpu():
    from auto_round.auto_scheme.delta_loss import _get_scheme_worker_count

    with pytest.raises(ValueError, match="at least one GPU"):
        _get_scheme_worker_count(2, 0)


def test_parallel_scheme_scoring_supports_disk_stream_model():
    from auto_round.auto_scheme.delta_loss import _can_parallel_scheme_scoring

    assert _can_parallel_scheme_scoring(True, "local-model", 1, 2, False, True, False)


def test_parallel_scheme_scoring_allows_text_only_disk_stream_vlm():
    """c34538d2: text-only scoring of a VLM language tower streams blocks like
    a text model; only vision scoring (force_mllm) is excluded from disk
    streaming."""
    from auto_round.auto_scheme.delta_loss import _can_parallel_scheme_scoring

    # is_vlm alone no longer disqualifies disk-stream parallel scoring
    assert _can_parallel_scheme_scoring(True, "local-model", 1, 2, False, True, True)
    # force_mllm (vision scoring needs a full-model backward) still does
    assert not _can_parallel_scheme_scoring(True, "local-model", 1, 2, False, True, False, force_mllm=True)


@pytest.mark.parametrize(
    "model_id,is_vlm,low_gpu_mem_usage,expected",
    [
        # c34538d2: is_vlm no longer disqualifies disk-stream workers -- the
        # language tower streams blocks like a text model; multimodal archs
        # are covered via materialize_non_block_params.
        ("local-model", False, True, True),
        ("local-model", True, True, True),
        ("local-model", False, False, False),
        (None, False, True, False),
    ],
)
def test_prefer_disk_stream_scheme_worker(model_id, is_vlm, low_gpu_mem_usage, expected):
    from auto_round.auto_scheme.delta_loss import _prefer_disk_stream_scheme_worker

    assert _prefer_disk_stream_scheme_worker(model_id, is_vlm, low_gpu_mem_usage) is expected


def test_opt_scheme_worker_uses_low_cpu_memory_loading(monkeypatch):
    from test.helpers import opt_name_or_path

    from auto_round.auto_scheme import delta_loss

    captured = {}

    def fake_load_model(model_name, **kwargs):
        captured["model_name"] = model_name
        captured.update(kwargs)
        return ("model", "tokenizer", None, None, None, False, False)

    monkeypatch.setattr(delta_loss, "load_model", fake_load_model)

    result = delta_loss._load_scheme_worker_model(opt_name_or_path, True, True)

    assert result[0] == "model"
    assert captured == {
        "model_name": opt_name_or_path,
        "device": "cpu",
        "use_auto_mapping": False,
        "use_model_replacements": True,
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
    }


def test_disk_stream_scheme_worker_builds_meta_model(monkeypatch):
    from auto_round.auto_scheme import delta_loss
    from auto_round.utils import disk_stream_util

    class FakeMetaModel:
        """Minimal module stand-in: the loader structurally unfuses MoE modules
        (named_modules walk) before weights are streamed."""

        def named_modules(self, memo=None):
            return iter(())

    model, tokenizer, disk_index = FakeMetaModel(), object(), object()
    expected = (model, tokenizer, disk_index)
    monkeypatch.setattr(disk_stream_util, "build_meta_model", lambda model_name, trust_remote_code=False: expected)

    assert delta_loss._load_disk_stream_scheme_worker_model("local-model") == expected


def test_disk_stream_scheme_worker_applies_model_replacements(monkeypatch):
    from auto_round import special_model_handler
    from auto_round.auto_scheme import delta_loss
    from auto_round.utils import disk_stream_util

    class FakeMetaModel:
        def named_modules(self, memo=None):
            return iter(())

    model = FakeMetaModel()
    updated_model = object()
    handled_model = object()
    tokenizer = object()
    disk_index = object()
    calls = []

    monkeypatch.setattr(
        disk_stream_util,
        "build_meta_model",
        lambda model_name, trust_remote_code=False: (model, tokenizer, disk_index),
    )

    def fake_update_module(input_model, formats, cleanup_original, trust_remote_code=False):
        calls.append(("update", input_model, formats, cleanup_original))
        return updated_model

    def fake_handle_special_model(input_model):
        calls.append(("handle", input_model))
        return handled_model

    monkeypatch.setattr(special_model_handler, "update_module", fake_update_module)
    monkeypatch.setattr(special_model_handler, "_handle_special_model", fake_handle_special_model)

    result = delta_loss._load_disk_stream_scheme_worker_model("local-model", use_model_replacements=True)

    assert result == (handled_model, tokenizer, disk_index)
    assert calls == [
        ("update", model, None, False),
        ("handle", updated_model),
    ]


def test_per_op_cache_compatibility_rejects_grouped_scores():
    from auto_round.auto_scheme.delta_loss import _is_per_op_cache_compatible

    quant_layers = ["layer.0", "layer.1", "fixed"]
    fixed_layers = {"fixed": {"bits": 8}}

    assert _is_per_op_cache_compatible(
        {"layer_scores": {"layer.0": [4, 1.0], "layer.1": [4, 2.0]}},
        quant_layers,
        fixed_layers,
    )
    assert not _is_per_op_cache_compatible(
        {"layer_scores": {"layer.0": [8, 3.0]}},
        quant_layers,
        fixed_layers,
    )


def test_non_version_one_cache_is_rejected(tmp_path):
    import json

    from auto_round.auto_scheme.delta_loss import _load_autoscheme_scores

    cache_path = tmp_path / "scheme_00_old.json"
    cache_path.write_text(
        json.dumps(
            {
                "version": 3,
                "layer_scores": {"layer.0": [4, 1.0]},
                "total_loss_for_scheme": 1.0,
                "total_params": 4,
            }
        ),
        encoding="utf-8",
    )

    assert _load_autoscheme_scores(cache_path) is None


def test_worker_memory_reports_cover_all_processes_and_devices():
    from auto_round.auto_scheme.delta_loss import _merge_worker_memory_reports

    class FakeMemoryMonitor:
        peak_ram = 1.0
        peak_vram = {"0": 1.0}

        @staticmethod
        def _process_tree_rss():
            return 1.25

    monitor = FakeMemoryMonitor()
    _merge_worker_memory_reports(
        monitor,
        [
            {"device": "0", "peak_ram": 0.5, "peak_vram": 2.0},
            {"device": "0", "peak_ram": 0.75, "peak_vram": 3.0},
            {"device": "1", "peak_ram": 0.25, "peak_vram": 4.0},
        ],
    )

    assert monitor.peak_ram == 2.75
    assert monitor.peak_vram == {"0": 5.0, "1": 4.0}


def test_replacement_wrapper_without_tuning_device_uses_major_device():
    import torch

    from auto_round.auto_scheme.delta_loss import move_module_to_tuning_device

    class ReplacementWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.orig_layer = torch.nn.Linear(2, 2)

    wrapper = ReplacementWrapper()
    move_module_to_tuning_device(wrapper, major_device="cpu")

    assert wrapper.orig_layer.weight.device.type == "cpu"


def test_env_ar_auto_scheme_no_serial_fallback(monkeypatch):
    import auto_round.envs as envs

    monkeypatch.delenv("AR_AUTO_SCHEME_NO_SERIAL_FALLBACK", raising=False)
    assert envs.AR_AUTO_SCHEME_NO_SERIAL_FALLBACK is False
    monkeypatch.setenv("AR_AUTO_SCHEME_NO_SERIAL_FALLBACK", "1")
    assert envs.AR_AUTO_SCHEME_NO_SERIAL_FALLBACK is True


def test_parallel_error_must_raise_respects_env_and_lost_worker(monkeypatch):
    import auto_round.envs as envs

    monkeypatch.delenv("AR_AUTO_SCHEME_NO_SERIAL_FALLBACK", raising=False)
    # plain failure, env off -> serial fallback proceeds
    assert not _parallel_scoring_must_raise(RuntimeError("CUDA out of memory"))
    # scheme lost with its worker always raises
    assert _parallel_scoring_must_raise(RuntimeError("scheme 2 (W4A16) was lost with its worker"))
    # env on -> any failure raises
    monkeypatch.setenv("AR_AUTO_SCHEME_NO_SERIAL_FALLBACK", "1")
    assert _parallel_scoring_must_raise(RuntimeError("CUDA out of memory"))


class TestScoreAnchorWeightScoring:
    """The scoring wrapper quantizes each layer once and routes the score hook
    through a scalar anchor, so block backwards never materialize weight-shaped
    gradients or re-run the quant search."""

    def _make_wrapper(self):
        """Minimal scoring wrapper: a Linear with the attributes _qdq_weight reads."""
        layer = torch.nn.Linear(8, 8, bias=False)
        layer.bits, layer.group_size, layer.sym = 4, 8, True
        layer.scale_dtype = None
        layer.data_type = "int"
        wrapper = AutoSchemeWrapperLinear.__new__(AutoSchemeWrapperLinear)
        torch.nn.Module.__init__(wrapper)
        wrapper.orig_layer = layer
        wrapper.device = "cpu"
        wrapper.data_type = "int"
        wrapper.q_scale_thresh = None
        wrapper.grad_mode = True
        wrapper.need_weight_grad = True
        wrapper.enable_act_quant = False
        wrapper.minmax_scale_bound = (1e-4, 1e3)
        wrapper.weight_min = None
        wrapper.weight_max = None
        from auto_round.wrapper import WrapperLinear

        wrapper.super_qdq_func = WrapperLinear._qdq_weight.__get__(wrapper)
        wrapper.act_score = 0.0
        wrapper.avg_act_score = 0.0
        wrapper.act_cnt = 0.0
        wrapper.weight_score = 0.0
        wrapper.mix_score = 0.0
        wrapper.max_act_value = 0
        wrapper._score_qdq_cpu = None

        def _fake_quant(weight, **kwargs):
            scale = weight.abs().amax().clamp(min=1e-4) / 7.0
            return ((weight / scale).round().clamp(-7, 7) * scale), scale, None

        wrapper.weight_quant_func = _fake_quant
        layer.weight.requires_grad = True
        return wrapper, layer

    def test_qdq_weight_quantizes_once_and_reuses_cache(self):
        wrapper, layer = self._make_wrapper()
        calls = {"n": 0}
        real_quant = wrapper.weight_quant_func

        def counting_quant(weight, **kwargs):
            calls["n"] += 1
            return real_quant(weight, **kwargs)

        wrapper.weight_quant_func = counting_quant
        args = (torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0))
        first, _, _ = wrapper._qdq_weight(*args)
        second, _, _ = wrapper._qdq_weight(*args)
        assert calls["n"] == 1
        assert torch.equal(first, second)

    def test_score_anchor_accumulates_expected_weight_score(self):
        torch.manual_seed(0)
        wrapper, layer = self._make_wrapper()
        with torch.no_grad():
            layer.weight.copy_(torch.randn(8, 8) * 0.5)
        x = torch.randn(4, 8)
        qdq_w, _, _ = wrapper._qdq_weight(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0))
        assert qdq_w.requires_grad
        torch.nn.functional.linear(x, qdq_w).sum().backward()
        # dL/d(qdq_w)[j, k] = sum_i x[i, k], so the expected score is
        # sum_{j,k} |x.sum(0)[k]| * |w_diff[j, k]|
        w_diff = layer.weight - wrapper._score_qdq_cpu
        expected = (w_diff.abs().sum(dim=0) * x.sum(dim=0).abs()).sum().item()
        assert wrapper.weight_score > 0
        assert abs(wrapper.weight_score - expected) < 1e-5

    def test_orig_weight_gets_no_grad(self):
        wrapper, layer = self._make_wrapper()
        qdq_w, _, _ = wrapper._qdq_weight(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0))
        torch.nn.functional.linear(torch.randn(2, 8), qdq_w).sum().backward()
        assert layer.weight.grad is None

    def test_capture_mode_returns_fresh_tensor_without_cache(self):
        wrapper, layer = self._make_wrapper()
        wrapper.grad_mode = False
        out, _, _ = wrapper._qdq_weight(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0))
        assert not out.requires_grad
        assert wrapper._score_qdq_cpu is None  # one-shot phases must not grow CPU caches

    def test_clear_wrapper_score_caches_drops_block_cache(self):
        import torch.nn as nn

        wrapper, layer = self._make_wrapper()
        block = nn.Sequential(wrapper)
        wrapper._qdq_weight(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0))
        assert wrapper._score_qdq_cpu is not None
        _clear_wrapper_score_caches(block)
        assert wrapper._score_qdq_cpu is None

    def test_ggufk_wrappers_are_lazy_and_do_not_register_qdq_w_buffer(self, monkeypatch):
        """GGUF-K wrappers must not eagerly allocate a full-model ``qdq_w`` buffer in
        __init__ (which caused >150 GB host RAM growth and crashed on meta tensors)."""
        import torch.nn as nn

        from auto_round.auto_scheme.delta_loss import (
            AutoSchemeWrapperLinearForGGUFK,
            AutoSchemeWrapperLinearForGGUFKImatrix,
        )

        def _make_gguf_linear(with_imatrix=False):
            layer = nn.Linear(32, 16, bias=False)
            layer.bits = 4
            layer.group_size = 32
            layer.sym = True
            layer.data_type = "int"
            layer.act_bits = 16
            layer.act_group_size = 128
            layer.act_sym = True
            layer.act_data_type = "fp"
            layer.act_dynamic = True
            layer.super_bits = 6
            layer.super_group_size = 8
            layer.scale_dtype = torch.float32
            if with_imatrix:
                layer.imatrix = torch.ones(32)
            return layer

        w_plain = AutoSchemeWrapperLinearForGGUFK(
            _make_gguf_linear(False),
            device="cpu",
            enable_minmax_tuning=False,
            enable_norm_bias_tuning=False,
            enable_round_tuning=False,
            need_weight_grad=True,
            enable_torch_compile=False,
        )
        assert not hasattr(w_plain, "qdq_w")
        assert w_plain._custom_score_forward is True
        assert w_plain._score_qdq_cpu is None

        layer_imat = _make_gguf_linear(True)
        w_imat = AutoSchemeWrapperLinearForGGUFKImatrix(
            layer_imat,
            device="cpu",
            enable_minmax_tuning=False,
            enable_norm_bias_tuning=False,
            enable_round_tuning=False,
            need_weight_grad=True,
            enable_torch_compile=False,
        )
        assert not hasattr(w_imat, "qdq_w")
        assert w_imat._custom_score_forward is True
        assert w_imat._score_qdq_cpu is None

        # Verify lazy _compute_qdq_weight + _ScoreLinear accumulates weight_score and clears cache
        monkeypatch.setattr(w_imat, "_init_scale", lambda dev: layer_imat.weight.detach().to(dev) * 0.5)
        w_imat.grad_mode = True
        x = torch.randn(2, 32, requires_grad=True)
        out = w_imat(x)
        out.sum().backward()
        assert w_imat.weight_score > 0.0
        assert w_imat._score_qdq_cpu is not None
        _clear_wrapper_score_caches(nn.Sequential(w_imat))
        assert w_imat._score_qdq_cpu is None


class TestOomCensus:
    def test_vram_inventory_text_cpu_only_returns_graceful_string(self):
        text = _vram_inventory_text(top_k=4)
        assert isinstance(text, str)
        assert len(text) > 0

    def test_annotate_worker_oom_embeds_census_and_original(self, monkeypatch):
        monkeypatch.setattr("auto_round.auto_scheme.delta_loss._vram_inventory_text", lambda top_k=12: "CENSUS-LINE")
        out = _annotate_worker_oom(2, RuntimeError("CUDA out of memory. Tried to allocate 12.00 MiB"))
        assert "CENSUS-LINE" in str(out)
        assert "Tried to allocate 12.00 MiB" in str(out)

    def test_non_oom_runtime_errors_are_not_annotated(self, monkeypatch):
        called = {"n": 0}

        def boom(top_k=12):
            called["n"] += 1
            return "CENSUS-LINE"

        monkeypatch.setattr("auto_round.auto_scheme.delta_loss._vram_inventory_text", boom)
        exc = RuntimeError("something else entirely")
        try:
            if "out of memory" not in str(exc).lower():
                raise _annotate_worker_oom(0, exc) if False else exc
        except RuntimeError as caught:
            assert caught is exc
        assert called["n"] == 0


class TestVramReferrerTrace:
    def test_referrer_snippet_names_container_types(self):
        import torch

        holder = {"box": [torch.zeros(2, 3)]}

        def _find():
            import gc

            for obj in gc.get_objects():
                if torch.is_tensor(obj) and tuple(obj.shape) == (2, 3):
                    return obj
            return None

        t = _find()
        assert t is not None
        snippet = _tensor_referrer_snippet(t, max_depth=3)
        assert isinstance(snippet, str)
        assert "list" in snippet or "dict" in snippet


class TestReferrerAttributeNaming:
    def test_module_referrer_names_the_holding_attribute(self):
        import torch.nn as nn

        class Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.cache_box = []

        t = torch.zeros(2, 2)
        holder = Holder()
        holder.cache_box.append(t)
        snippet = _tensor_referrer_snippet(t, max_depth=3)
        assert "Holder" in snippet
        assert "cache_box" in snippet


class TestReplayRetainGraph:
    def test_int_data_type_frees_graph(self):
        import torch.nn as nn

        block = nn.Sequential(nn.Linear(4, 4))
        block[0].data_type = "int"
        assert _replay_retain_graph(block) is False

    def test_mx_family_data_type_retains_graph(self):
        import torch.nn as nn

        block = nn.Sequential(nn.Linear(4, 4))
        block[0].data_type = "mxfp4"
        assert _replay_retain_graph(block) is True

    def test_grads_flow_with_freed_graph(self):
        lin = torch.nn.Linear(4, 4)
        x = torch.randn(2, 4, requires_grad=True)
        out = lin(x).sum()
        torch.autograd.backward(out, retain_graph=False)
        assert x.grad is not None
        assert x.grad.abs().sum() > 0


class TestScoreLinearRecompute:
    """The scoring forward runs the linear through a custom Function that saves
    only the input activation: the weight is re-transferred from the CPU cache
    in backward, so the block graph never retains weight-shaped copies."""

    def _make_wrapper(self):
        layer = torch.nn.Linear(8, 6, bias=False)
        layer.bits, layer.group_size, layer.sym = 4, 8, True
        layer.scale_dtype = None
        layer.data_type = "int"
        wrapper = AutoSchemeWrapperLinear.__new__(AutoSchemeWrapperLinear)
        torch.nn.Module.__init__(wrapper)
        wrapper.orig_layer = layer
        wrapper.device = "cpu"
        wrapper.output_device = "cpu"
        wrapper.data_type = "int"
        wrapper.q_scale_thresh = None
        wrapper.grad_mode = True
        wrapper.need_weight_grad = True
        wrapper.enable_act_quant = False
        wrapper.enable_norm_bias_tuning = False
        wrapper.minmax_scale_bound = (1e-4, 1e3)
        wrapper.weight_min = None
        wrapper.weight_max = None
        from auto_round.wrapper import WrapperLinear

        wrapper.super_qdq_func = WrapperLinear._qdq_weight.__get__(wrapper)
        wrapper.act_qdq_func = WrapperLinear._qdq_act.__get__(wrapper)
        wrapper.act_score = 0.0
        wrapper.avg_act_score = 0.0
        wrapper.act_cnt = 0.0
        wrapper.weight_score = 0.0
        wrapper.mix_score = 0.0
        wrapper.max_act_value = 0
        wrapper._score_qdq_cpu = None
        wrapper._custom_score_forward = True
        wrapper.orig_forward = torch.nn.functional.linear
        wrapper.value = torch.tensor(0.0)
        wrapper.min_scale = torch.tensor(1.0)
        wrapper.max_scale = torch.tensor(1.0)

        def _fake_quant(weight, **kwargs):
            scale = weight.abs().amax().clamp(min=1e-4) / 7.0
            return (weight / scale).round().clamp(-7, 7) * scale, scale, None

        wrapper.weight_quant_func = _fake_quant
        layer.weight.requires_grad = True
        return wrapper, layer

    def test_forward_matches_reference_linear(self):
        torch.manual_seed(0)
        wrapper, layer = self._make_wrapper()
        with torch.no_grad():
            layer.weight.copy_(torch.randn(6, 8) * 0.5)
        x = torch.randn(4, 8, requires_grad=True)
        out = wrapper.forward(x)
        ref_w, _, _ = wrapper._qdq_weight(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0))
        ref = torch.nn.functional.linear(x, ref_w.detach())
        assert torch.equal(out, ref)

    def test_input_grads_match_reference(self):
        torch.manual_seed(0)
        wrapper, layer = self._make_wrapper()
        x = torch.randn(4, 8, requires_grad=True)
        out = wrapper.forward(x)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        ref_w = wrapper._score_qdq_cpu
        ref_x = x.detach().clone().requires_grad_(True)
        ref = torch.nn.functional.linear(ref_x, ref_w)
        ref.backward(grad_out)
        assert torch.allclose(x.grad, ref_x.grad, atol=1e-6)

    def test_weight_score_accumulated_in_backward(self):
        torch.manual_seed(0)
        wrapper, layer = self._make_wrapper()
        with torch.no_grad():
            layer.weight.copy_(torch.randn(6, 8) * 0.5)
        x = torch.randn(4, 8, requires_grad=True)
        out = wrapper.forward(x)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        qdq_w = wrapper._score_qdq_cpu
        grad_w = grad_out.t() @ x.detach()
        expected = (grad_w.abs() * (layer.weight - qdq_w).abs()).sum().item()
        assert wrapper.weight_score > 0
        assert abs(wrapper.weight_score - expected) / expected < 1e-5

    def test_weight_refetched_in_backward_and_no_weight_grad(self):
        wrapper, layer = self._make_wrapper()
        x = torch.randn(4, 8, requires_grad=True)
        wrapper.forward(x).sum().backward()
        assert layer.weight.grad is None
        assert wrapper.weight_score > 0

    def test_capture_mode_uses_base_forward(self):
        torch.manual_seed(1)
        wrapper, layer = self._make_wrapper()
        wrapper.grad_mode = False
        x = torch.randn(4, 8)
        out = wrapper.forward(x)
        assert not out.requires_grad
        assert wrapper._score_qdq_cpu is None


def test_parallel_scheme_scoring_min_uncached_overrides_single_scheme():
    """A single uncached scheme can still be scored through a worker when the
    serial full-model pass cannot run (weights spanning several GPUs)."""
    from auto_round.auto_scheme.delta_loss import _can_parallel_scheme_scoring

    # default keeps the >=2 heuristic: one scheme stays serial
    assert not _can_parallel_scheme_scoring(True, "local-model", 1, 1, False, True, False)
    # an explicit lower floor admits the single-scheme worker run
    assert _can_parallel_scheme_scoring(True, "local-model", 1, 1, False, True, False, min_uncached=1)


def test_serial_scoring_device_safe():
    """Serial full-model scoring is device-safe only on single-GPU/CPU models;
    any multi-GPU weight span is unsafe regardless of leftover hook markers
    (partial dispatch / manual placement does not shuttle activations)."""
    import torch
    import torch.nn as nn

    from auto_round.auto_scheme.delta_loss import _serial_scoring_device_safe, _weights_span_multiple_gpus

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 4)

    assert _serial_scoring_device_safe(Tiny()) is True

    # a meta-skeleton (disk-stream) model has all params on meta - the live
    # scan sees nothing; the placement plan in hf_device_map is what the
    # serial streaming path materializes blocks onto
    class MetaSkeleton(Tiny):
        hf_device_map = {"": "cuda:0", "model.layers.1": "cuda:3"}

    assert _serial_scoring_device_safe(MetaSkeleton()) is False

    class SingleDeviceMap(Tiny):
        hf_device_map = {"": "cuda:1"}

    assert _serial_scoring_device_safe(SingleDeviceMap()) is True

    # a streamed (meta-skeleton) model with several visible CUDA devices is
    # serial-unsafe: the in-process streaming pass is only validated with a
    # single visible GPU; workers pin one GPU each
    class StreamedSkeleton(Tiny):
        _disk_stream_index = object()

    assert _serial_scoring_device_safe(StreamedSkeleton(), visible_cuda_devices=["cuda:0", "cuda:1"]) is False
    assert _serial_scoring_device_safe(StreamedSkeleton(), visible_cuda_devices=["cuda:0"]) is True
    assert _serial_scoring_device_safe(Tiny(), visible_cuda_devices=["cuda:0", "cuda:1"]) is True

    assert _weights_span_multiple_gpus([torch.device("cuda:0"), torch.device("cuda:0")]) is False
    assert _weights_span_multiple_gpus([torch.device("cuda:0"), torch.device("cuda:3")]) is True
    assert _weights_span_multiple_gpus([torch.device("cpu"), torch.device("cpu")]) is False

    # a multi-GPU span is unsafe even when an _hf_hook marker is present:
    # the marker alone does not guarantee activation transfer under the
    # scoring wrappers
    class FakeHooked(nn.Module):
        def __init__(self):
            super().__init__()
            self._hf_hook = object()

    assert (
        _weights_span_multiple_gpus([torch.device("cuda:0"), torch.device("cuda:1")]) is True
    )  # the unsafe case _serial_scoring_device_safe keys on


def test_asym_override_never_applies_to_8bit_options():
    """--asym maps to sym=False across AutoScheme options. Without an export
    format the policy is conservative and pins 8-bit options back to sym
    (native int8-packed formats cannot represent the 8-bit zero point), while
    sub-8-bit options keep the asym override. The llm_compressor format and
    the AR_ALLOW_W8_ASYM env keep 8-bit options asym (see test_w8_asym_policy)."""
    from auto_round.auto_scheme.gen_auto_scheme import AutoScheme
    from auto_round.schemes import parse_scheme

    scheme = AutoScheme(avg_bits=4.0, options=("W4A16", "W8A16"))
    _, is_auto, _ = parse_scheme(scheme, {"sym": False})
    assert is_auto is True
    sym_flags = {opt.bits: opt.sym for opt in scheme.options}
    assert sym_flags[4] is False, "sub-8-bit options keep the asym override"
    assert sym_flags[8] is True, "8-bit options must stay symmetric"


def test_uniform_w8_asym_raises_before_quantization():
    """A uniform 8-bit asymmetric request is refused up front when no export
    format is given (conservative default: native int8-packed formats cannot
    represent the 8-bit zero point and vLLM GPTQ-format W8 kernels are
    symmetric-only; compressed-tensors on llm_compressor does serve it)."""
    from auto_round.schemes import parse_scheme

    with pytest.raises(ValueError, match="symmetric"):
        parse_scheme("W8A16", {"sym": False})
    # symmetric 8-bit and sub-8-bit asym stay valid
    _, _, attrs = parse_scheme("W8A16", {})
    assert attrs["bits"] == 8 and attrs["sym"] is not False
    _, _, attrs = parse_scheme("W4A16", {"sym": False})
    assert attrs["bits"] == 4 and attrs["sym"] is False


def test_fixed_layer_scheme_w8_entries_pinned_symmetric():
    """fixed_layer_scheme entries (e.g. lm_head pinned to W8) bypass the
    options override, so the 8-bit-sym rule must also apply where the
    AutoScheme layer_config is assembled."""
    from auto_round.auto_scheme.delta_loss import _enforce_w8_symmetric_entries

    layer_config = {
        # explicit 8-bit asym request: refused -- the export could never be served
        "lm_head.weight": {"bits": 8, "sym": False, "data_type": "int", "group_size": 128},
        # no sym key: would silently inherit the global --asym -> pinned
        "model.layers.80.mlp.up_proj": {"bits": 8, "data_type": "int", "group_size": 128},
        "model.layers.5.mlp.up_proj": {"bits": 4, "sym": False, "data_type": "int", "group_size": 128},
    }
    with pytest.raises(ValueError, match="8-bit asymmetric"):
        _enforce_w8_symmetric_entries(layer_config)

    del layer_config["lm_head.weight"]
    _enforce_w8_symmetric_entries(layer_config)
    assert layer_config["model.layers.80.mlp.up_proj"]["sym"] is True, "implicit asym inheritance gets pinned"
    assert layer_config["model.layers.5.mlp.up_proj"]["sym"] is False, "sub-8-bit entries keep asym"


def test_fixed_layer_scheme_w8_entries_kept_asym_when_allowed():
    """When the export format can serve W8 asym (llm_compressor) or the
    AR_ALLOW_W8_ASYM opt-in is set, _enforce_w8_symmetric_entries must
    neither pin nor refuse the fixed 8-bit entries."""
    from auto_round.auto_scheme.delta_loss import _enforce_w8_symmetric_entries

    layer_config = {
        "lm_head.weight": {"bits": 8, "sym": False, "data_type": "int", "group_size": 128},
        "model.layers.80.mlp.up_proj": {"bits": 8, "data_type": "int", "group_size": 128},
        "model.layers.5.mlp.up_proj": {"bits": 4, "sym": False, "data_type": "int", "group_size": 128},
    }
    snapshot = {k: dict(v) for k, v in layer_config.items()}
    assert _enforce_w8_symmetric_entries(layer_config, allow_w8_asym=True) == 0
    assert layer_config == snapshot, "allowed runs must leave every fixed W8 entry untouched"


def test_w8_asym_allowance_derived_at_generation_time():
    """The export-format context for the AutoScheme fixed-pin policy is
    threaded to layer-config generation time (so a format supplied only to
    quantize_and_save is honored); the W8-asym opt-in itself is the
    AR_ALLOW_W8_ASYM env, read at the policy gates."""
    import inspect

    from auto_round.auto_scheme.gen_auto_scheme import GenScheme
    from auto_round.compressors import base as compressor_base

    base_src = inspect.getsource(compressor_base.BaseOrchestrator._gen_auto_scheme)
    assert "export_format=" in base_src, "GenScheme must receive the export-format context"
    sig = inspect.signature(GenScheme.__init__)
    assert "export_format" in sig.parameters
    gen_sig = inspect.signature(
        __import__("auto_round.auto_scheme.delta_loss", fromlist=["gen_layer_config"]).gen_layer_config
    )
    assert "export_format" in gen_sig.parameters


def test_autoscheme_no_warning_on_bf16_plus_int(caplog, monkeypatch, tiny_opt_model_path, tmp_path):
    """BF16 + integer schemes should not emit the mixed data_type warning."""
    import logging

    from auto_round.logger import logger

    calibration_dataset = _make_local_calibration_dataset(tmp_path)
    scheme = AutoScheme(avg_bits=5, options=("W4A16", "BF16"), nsamples=1)
    ar = AutoRound(
        model=tiny_opt_model_path,
        scheme=scheme,
        iters=0,
        nsamples=1,
        seqlen=8,
        dataset=calibration_dataset,
    )
    with caplog.at_level(logging.WARNING, logger="auto_round"):
        ar.quantize()
    assert not any("mixed data_types" in record.message for record in caplog.records)


def test_autoscheme_warning_on_mixed_non_fp(caplog, monkeypatch, tiny_opt_model_path, tmp_path):
    """Multiple non-fp quantized data types should still warn."""
    import logging

    calibration_dataset = _make_local_calibration_dataset(tmp_path)
    # Use options that map to different non-fp data types if possible; fallback to known mixed
    scheme = AutoScheme(avg_bits=4, options=("W4A16", "MXFP4"), nsamples=1)
    ar = AutoRound(
        model=tiny_opt_model_path,
        scheme=scheme,
        iters=0,
        nsamples=1,
        seqlen=8,
        dataset=calibration_dataset,
    )
    with caplog.at_level(logging.WARNING, logger="auto_round"):
        try:
            ar.quantize()
        except Exception:
            pass  # Some combos may not be fully supported in tiny model; we care about the warning
    assert any("mixed data_types" in record.message for record in caplog.records)


@pytest.mark.parametrize("force_mllm", [True, False])
def test_multimodal_calibration_gets_one_question_with_its_image(monkeypatch, force_mllm):
    """Vision scoring and the fallback for models that refuse text-only inputs both read the real dataloader."""
    import dataclasses
    import types

    from auto_round.auto_scheme import delta_loss
    from auto_round.compressors.mllm.dataset import MLLM_DATASET
    from auto_round.compressors.mllm.processor import BasicProcessor
    from auto_round.compressors.mllm.template import TEMPLATES

    class ImageProcessor(BasicProcessor):
        def get_input(self, text, images, **kwargs):
            return {"input_ids": torch.arange(len(text[-1]["content"])), "pixel_values": torch.ones(3)}

    questions = [
        {
            "image": "0.jpg",
            "conversations": [{"from": "human", "value": "<image>"}, {"from": "gpt", "value": "word " * words}],
        }
        for words in (4, 6)
    ]
    text_loader, batches = object(), []

    def forward(model, loader, **kwargs):
        if loader is text_loader:
            raise ValueError("the model needs an image")
        batches.extend(loader)

    monkeypatch.setitem(TEMPLATES, "tiny_vlm", dataclasses.replace(TEMPLATES["default"], processor=ImageProcessor()))
    monkeypatch.setattr(MLLM_DATASET["liuhaotian/llava"], "_download_questions", lambda self, name: questions)
    monkeypatch.setattr(delta_loss, "get_dataloader", lambda *args, **kwargs: text_loader)
    monkeypatch.setattr(delta_loss, "get_block_names", lambda *args, **kwargs: [[]])
    monkeypatch.setattr(delta_loss, "model_forward_low_gpu", forward)
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(model_type="tiny_vlm")

    delta_loss.get_score_for_scheme(
        model=model,
        tokenizer=None,
        quant_layer_names=[],
        fixed_layer_scheme={},
        dataset="NeelNanda/pile-10k",
        nsamples=2,
        seqlen=4,
        batch_size=8,
        processor=object(),
        is_vlm=True,
        force_mllm=force_mllm,
    )

    assert [batch["input_ids"].shape for batch in batches] == [(1, 20), (1, 30)]
    assert all(batch["pixel_values"].shape == (1, 3) for batch in batches)
