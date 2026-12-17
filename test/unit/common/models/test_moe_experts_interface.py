# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Test script for moe_experts_interface.py - linear_loop experts implementation.

This verifies that:
1. linear_loop is registered with transformers 'ALL_EXPERTS_FUNCTIONS'
2. Fused expert weights are correctly unfused to nn.Linear layers
3. The forward pass produces correct results
"""

import pytest
import torch
import torch.utils.checkpoint
from torch import nn

from auto_round.modeling.fused_moe.replace_modules import (
    ReplacementModuleBase,
    _apply_custom_replacements,
)
from auto_round.modeling.fused_moe.utils import (
    get_num_experts,
    is_linearized_layout,
)


def _skip_if_no_linear_loop():
    from auto_round.modeling.fused_moe.moe_experts_interface import is_linear_loop_available

    if not is_linear_loop_available():
        pytest.skip("transformers MOE integration not available")


def test_linear_loop_registration():
    """Test that linear_loop is registered with transformers."""
    from auto_round.modeling.fused_moe.moe_experts_interface import (
        register_linear_loop_experts,
    )

    _skip_if_no_linear_loop()
    success = register_linear_loop_experts()
    assert success, "Failed to register linear_loop"

    from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS

    assert "linear_loop" in ALL_EXPERTS_FUNCTIONS._global_mapping


def test_unfuse_experts_weights():
    """Test unfusing fused expert weights to nn.Linear layers."""
    from auto_round.modeling.fused_moe.fusion_spec import get_moe_fusion_spec
    from auto_round.modeling.fused_moe.moe_experts_interface import _unfuse_experts_weights_inplace

    # Create a mock fused experts module (Mixtral style - not transposed)
    num_experts = 4
    hidden_dim = 64
    intermediate_dim = 128

    class MockFusedExperts(nn.Module):
        def __init__(self):
            super().__init__()
            # Not transposed: (num_experts, 2*intermediate, hidden)
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_dim, hidden_dim))
            # (num_experts, hidden, intermediate)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, intermediate_dim))
            self.act_fn = nn.SiLU()
            self.num_experts = num_experts
            self.has_bias = False
            self.is_transposed = False

    module = MockFusedExperts()

    # Store original weights for comparison
    original_gate_up = module.gate_up_proj.data.clone()
    original_down = module.down_proj.data.clone()

    # Unfuse (check_decorator=False since mock module doesn't have the decorator)
    success = _unfuse_experts_weights_inplace(module, check_decorator=False)
    assert success, "Failed to unfuse weights"

    spec = get_moe_fusion_spec(module)
    assert spec is not None
    assert spec.num_experts == num_experts
    assert [item.checkpoint_projection for item in spec.projections] == ["gate_up_proj", "down_proj"]
    assert spec.projections[0].source_projections == ("gate_proj", "up_proj")
    assert spec.projections[0].checkpoint_transposed is False

    # Verify structure - per-expert containers with individual Linear layers
    for i in range(num_experts):
        expert = getattr(module, str(i))
        assert isinstance(expert.gate_proj, nn.Linear), f"Expert {i} gate_proj is not nn.Linear"
        assert isinstance(expert.up_proj, nn.Linear), f"Expert {i} up_proj is not nn.Linear"
        assert isinstance(expert.down_proj, nn.Linear), f"Expert {i} down_proj is not nn.Linear"

    # Verify weights are preserved
    # gate_up_proj was (num_experts, 2*intermediate, hidden), not transposed
    # Split along dim 1: gate -> [:intermediate_dim], up -> [intermediate_dim:]
    for i in range(num_experts):
        expert = getattr(module, str(i))
        assert torch.allclose(
            expert.gate_proj.weight.data, original_gate_up[i, :intermediate_dim, :], atol=1e-6
        ), f"gate weight mismatch for expert {i}"
        assert torch.allclose(
            expert.up_proj.weight.data, original_gate_up[i, intermediate_dim:, :], atol=1e-6
        ), f"up weight mismatch for expert {i}"
        assert torch.allclose(
            expert.down_proj.weight.data, original_down[i], atol=1e-6
        ), f"down weight mismatch for expert {i}"


def test_unfuse_experts_weights_transposed():
    """Test unfusing transposed expert weights (Llama4/GptOss style)."""
    from auto_round.modeling.fused_moe.fusion_spec import get_moe_fusion_spec
    from auto_round.modeling.fused_moe.moe_experts_interface import _unfuse_experts_weights_inplace

    num_experts = 4
    hidden_dim = 64
    intermediate_dim = 128

    class MockFusedExpertsTransposed(nn.Module):
        def __init__(self):
            super().__init__()
            # Transposed: (num_experts, hidden, 2*intermediate)
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, 2 * intermediate_dim))
            # Transposed: (num_experts, intermediate, hidden)
            self.down_proj = nn.Parameter(torch.randn(num_experts, intermediate_dim, hidden_dim))
            self.act_fn = nn.SiLU()
            self.num_experts = num_experts
            self.is_transposed = True
            self.has_bias = False

    module = MockFusedExpertsTransposed()

    # Store original weights for comparison
    original_gate_up = module.gate_up_proj.data.clone()
    original_down = module.down_proj.data.clone()

    # Unfuse (check_decorator=False since mock module doesn't have the decorator)
    success = _unfuse_experts_weights_inplace(module, check_decorator=False)
    assert success, "Failed to unfuse transposed weights"

    spec = get_moe_fusion_spec(module)
    assert spec is not None
    assert spec.num_experts == num_experts
    assert [item.checkpoint_projection for item in spec.projections] == ["gate_up_proj", "down_proj"]
    assert spec.projections[0].source_projections == ("gate_proj", "up_proj")
    assert spec.projections[0].checkpoint_transposed is True

    # Verify structure - per-expert containers with individual Linear layers
    for i in range(num_experts):
        expert = getattr(module, str(i))
        assert isinstance(expert.gate_proj, nn.Linear), f"Expert {i} gate_proj is not nn.Linear"
        assert isinstance(expert.up_proj, nn.Linear), f"Expert {i} up_proj is not nn.Linear"
        assert isinstance(expert.down_proj, nn.Linear), f"Expert {i} down_proj is not nn.Linear"

    # Verify weights are correctly transposed
    # gate_up_proj was (num_experts, hidden, 2*intermediate), transposed
    # Split along dim 2: gate -> [:, :intermediate_dim], up -> [:, intermediate_dim:]
    # Then transposed: (hidden, intermediate) -> (intermediate, hidden)
    for i in range(num_experts):
        expert = getattr(module, str(i))
        assert torch.allclose(
            expert.gate_proj.weight.data, original_gate_up[i, :, :intermediate_dim].t(), atol=1e-6
        ), f"gate weight mismatch for expert {i}"
        assert torch.allclose(
            expert.up_proj.weight.data, original_gate_up[i, :, intermediate_dim:].t(), atol=1e-6
        ), f"up weight mismatch for expert {i}"
        assert torch.allclose(
            expert.down_proj.weight.data, original_down[i].t(), atol=1e-6
        ), f"down weight mismatch for expert {i}"


def test_linear_loop_forward():
    """Test that linear_loop forward produces correct results."""
    from auto_round.modeling.fused_moe.moe_experts_interface import (
        _unfuse_experts_weights_inplace,
        linear_loop_experts_forward,
    )

    num_experts = 4
    hidden_dim = 64
    intermediate_dim = 128
    num_tokens = 10
    top_k = 2

    # Create module with unfused weights
    class MockExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_dim, hidden_dim))
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, intermediate_dim))
            self.act_fn = nn.SiLU()
            self.num_experts = num_experts
            self.has_bias = False
            self.is_transposed = False

    module = MockExperts()

    # Unfuse weights (check_decorator=False since mock module doesn't have the decorator)
    _unfuse_experts_weights_inplace(module, check_decorator=False)

    # Create inputs
    hidden_states = torch.randn(num_tokens, hidden_dim)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    # Run forward; routing must not issue a per-expert nonzero/sync.
    original_nonzero = torch.nonzero

    def fail_nonzero(*args, **kwargs):
        raise AssertionError("sorted MoE routing must not call torch.nonzero")

    torch.nonzero = fail_nonzero
    try:
        output = linear_loop_experts_forward(module, hidden_states, top_k_index, top_k_weights)
    finally:
        torch.nonzero = original_nonzero

    # Verify output shape
    assert output.shape == hidden_states.shape, f"Output shape mismatch: {output.shape} vs {hidden_states.shape}"

    # Verify output is not all zeros (sanity check)
    assert not torch.allclose(output, torch.zeros_like(output)), "Output is all zeros"

    ref = torch.zeros_like(hidden_states)
    for t in range(num_tokens):
        for k in range(top_k):
            expert = getattr(module, str(int(top_k_index[t, k])))
            x = hidden_states[t : t + 1]
            y = expert.down_proj(module.act_fn(expert.gate_proj(x)) * expert.up_proj(x))
            ref[t] += top_k_weights[t, k] * y[0]
    assert torch.allclose(output, ref, atol=1e-3, rtol=1e-4)


def test_linear_loop_force_routing_preserves_original_output(monkeypatch):
    """Forced expert coverage should not change the returned MoE output."""
    from auto_round.modeling.fused_moe.moe_experts_interface import (
        _unfuse_experts_weights_inplace,
        linear_loop_experts_forward,
    )

    num_experts = 4
    hidden_dim = 16
    intermediate_dim = 32
    num_tokens = 9
    top_k = 2

    class MockExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_dim, hidden_dim))
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, intermediate_dim))
            self.act_fn = nn.SiLU()
            self.num_experts = num_experts
            self.has_bias = False
            self.is_transposed = False

    torch.manual_seed(7)
    module = MockExperts()
    _unfuse_experts_weights_inplace(module, check_decorator=False)

    hidden_states = torch.randn(num_tokens, hidden_dim)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    monkeypatch.setenv("AR_FORCE_MOE_ROUTING_ALL_EXPERTS", "0")
    output_normal = linear_loop_experts_forward(module, hidden_states, top_k_index, top_k_weights)

    monkeypatch.setenv("AR_FORCE_MOE_ROUTING_ALL_EXPERTS", "1")
    output_forced = linear_loop_experts_forward(module, hidden_states, top_k_index, top_k_weights)

    assert torch.allclose(output_normal, output_forced, atol=1e-6, rtol=1e-5)
    assert hasattr(module, "_auto_round_forced_route_offset")


def test_prepare_model_for_moe_quantization():
    """Test the full prepare_model_for_moe_quantization flow."""
    from auto_round.modeling.fused_moe.moe_experts_interface import (
        prepare_model_for_moe_quantization,
        resolve_experts_implementation,
    )

    _skip_if_no_linear_loop()

    num_experts = 4
    hidden_dim = 64
    intermediate_dim = 128

    # Create a mock model with fused experts
    class MockConfig:
        def __init__(self):
            self._experts_implementation = "eager"

    class MockExpertsModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate_dim, hidden_dim))
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_dim, intermediate_dim))
            self.act_fn = nn.SiLU()
            self.num_experts = num_experts
            self.has_bias = False
            self.is_transposed = False

        def forward(self, x):
            pass

    # Add __wrapped__ to simulate @use_experts_implementation decorator
    MockExpertsModule.forward.__wrapped__ = True

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = MockConfig()
            self.layer = nn.ModuleDict({"experts": MockExpertsModule()})

    model = MockModel()

    # Prepare for quantization
    unfused = prepare_model_for_moe_quantization(model)

    # Verify
    assert model.config._experts_implementation == resolve_experts_implementation()
    assert len(unfused) == 1
    experts = model.layer["experts"]
    expert_0 = getattr(experts, "0")
    assert isinstance(expert_0.gate_proj, nn.Linear)


class _TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 8, bias=False)
        self.up_proj = nn.Linear(4, 8, bias=False)
        self.down_proj = nn.Linear(8, 4, bias=False)


def _build_linearized_experts(num_experts: int, with_act_fn: bool = True) -> nn.ModuleList:
    experts = nn.ModuleList([_TinyExpert() for _ in range(num_experts)])
    if with_act_fn:
        experts.act_fn = nn.SiLU()
    return experts


def test_utils_get_num_experts_ignores_non_numeric_modules_in_linearized_layout():
    experts = _build_linearized_experts(num_experts=3, with_act_fn=True)

    assert is_linearized_layout(experts)
    assert len(experts) == 4  # 3 experts + act_fn module
    assert get_num_experts(experts) == 3


def test_apply_custom_replacements_skips_linearized_moe_and_logs_reason(monkeypatch):
    messages = []

    # Capture info logs to assert the skip reason is explicit.
    from auto_round.modeling.fused_moe import replace_modules as rm

    monkeypatch.setattr(rm.logger, "info", lambda msg: messages.append(str(msg)))

    class DummyMoEForLinearizeSkipUT(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _build_linearized_experts(num_experts=2, with_act_fn=True)

    class DummyReplacementForLinearizeSkipUT(ReplacementModuleBase):
        @classmethod
        def original_module_class(cls) -> str:
            return "DummyMoEForLinearizeSkipUT"

        @classmethod
        def from_original(cls, original: nn.Module, config):
            return cls(original)

        def __init__(self, original: nn.Module):
            super().__init__(original)

    model = nn.Module()
    model.config = type("Cfg", (), {"model_type": "unit_test"})()
    model.block = DummyMoEForLinearizeSkipUT()

    replaced = _apply_custom_replacements(model)

    assert replaced == []
    assert isinstance(model.block, DummyMoEForLinearizeSkipUT)
    assert any("skipped because linearize_moe" in msg for msg in messages)



def _set_low_gpu_mem_usage(monkeypatch, value: bool) -> None:
    """Stand in for the running compressor's CompressContext with the given low_gpu_mem_usage."""
    from types import SimpleNamespace

    from auto_round.context.compress import CompressContext

    monkeypatch.setitem(CompressContext._instances, CompressContext, SimpleNamespace(low_gpu_mem_usage=value))


@pytest.mark.parametrize("wrap", ["plain", "weight", "weight_act_dynamic", "weight_act_static", "compiled"])
@pytest.mark.parametrize("has_gate", [True, False])
def test_linear_loop_expert_recompute_matches_saved_activations(monkeypatch, has_gate, wrap):
    """Recomputing each expert in backward gives the same output and gradients bit for bit.

    "plain" uses nn.Linear; the other cases wrap every projection in WrapperLinear as tuning does (weight
    quantisation with min/max tuning, plus dynamic or static activation quantisation), so a wrapper that
    starts updating state inside forward fails here: the recompute would see different state and the
    gradients would part. "compiled" is grouped dynamic activation quantisation with enable_torch_compile:
    the checkpointed experts run the uncompiled QDQ (a replay through the shared compiled cache can pick
    another graph than its forward and raise CheckpointError; TestAutoRoundFP.test_mxfp4_moe_ar hits that
    on a real MoE), and the wrappers get their compiled QDQ back afterwards.
    """
    from auto_round.modeling.fused_moe.moe_experts_interface import linear_loop_experts_forward
    from auto_round.wrapper import WrapperLinear

    _set_low_gpu_mem_usage(monkeypatch, True)
    num_experts, hidden_dim, intermediate_dim, num_tokens, top_k = 6, 16, 24, 40, 2

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            if has_gate:
                self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
            self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
            self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = num_experts
            self.act_fn = nn.SiLU()
            for i in range(num_experts):
                setattr(self, str(i), Expert())

    torch.manual_seed(0)
    module = Experts()
    if wrap != "plain":
        for i in range(num_experts):
            container = getattr(module, str(i))
            for name in ("gate_proj", "up_proj", "down_proj"):
                if not hasattr(container, name):
                    continue
                layer = getattr(container, name)
                layer.bits, layer.group_size, layer.sym, layer.data_type = 4, 8, True, "int"
                layer.scale_dtype = torch.float32
                layer.act_bits = 16 if wrap == "weight" else 8
                layer.act_group_size = 8 if wrap == "compiled" else -1
                layer.act_sym, layer.act_data_type = True, "int"
                layer.act_dynamic = wrap != "weight_act_static"
                if wrap == "weight_act_static":
                    layer.act_max = torch.tensor([4.0])
                wrapped = WrapperLinear(
                    layer,
                    enable_minmax_tuning=True,
                    enable_norm_bias_tuning=False,
                    enable_torch_compile=wrap == "compiled",
                    device="cpu",
                )
                if wrap == "compiled" and not hasattr(wrapped.act_quant_func, "_torchdynamo_orig_callable"):
                    pytest.skip("torch.compile is not available here")
                setattr(container, name, wrapped)
    hidden_states = torch.randn(num_tokens, hidden_dim, requires_grad=True)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    results = {}
    recompute = torch.utils.checkpoint.checkpoint
    recomputed_calls = []

    def counted(fn, *args, **kwargs):
        recomputed_calls.append(fn)
        return recompute(fn, *args, **kwargs)

    for mode in ("saved", "recomputed"):
        if mode == "saved":
            # Reference: the same forward with activations kept for backward.
            monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda fn, *args, **kwargs: fn(*args))
        else:
            monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counted)
        module.zero_grad(set_to_none=True)
        hidden_states.grad = None
        output = linear_loop_experts_forward(module, hidden_states, top_k_index, top_k_weights)
        output.pow(2).sum().backward()
        results[mode] = (
            output.detach().clone(),
            [p.grad.clone() for p in module.parameters() if p.grad is not None],
            hidden_states.grad.clone(),
        )

    out_saved, grads_saved, input_grad_saved = results["saved"]
    out_recomputed, grads_recomputed, input_grad_recomputed = results["recomputed"]
    assert torch.equal(out_saved, out_recomputed)
    assert len(grads_saved) == len(grads_recomputed) > 0
    assert all(torch.equal(a, b) for a, b in zip(grads_saved, grads_recomputed))
    assert torch.equal(input_grad_saved, input_grad_recomputed)
    assert recomputed_calls, "every projection here is replay-safe: the experts must run under checkpoint"
    if wrap == "compiled":
        # the eager swap is undone: the wrappers keep their compiled QDQ for every other caller
        assert all(
            hasattr(getattr(module, str(i)).up_proj.act_quant_func, "_torchdynamo_orig_callable")
            for i in range(num_experts)
        )


def test_linear_loop_expert_stateful_forward_is_not_recomputed(monkeypatch):
    """A projection that refreshes state from the batch in forward (an amax refreshed each call) would make
    a recomputed backward use different state. Such an expert must keep its activations instead: no
    checkpoint, and its gradients equal the reference that keeps every activation."""
    from auto_round.modeling.fused_moe.moe_experts_interface import _expert_replay_safe, linear_loop_experts_forward

    _set_low_gpu_mem_usage(monkeypatch, True)

    num_experts, hidden_dim, intermediate_dim, num_tokens, top_k = 4, 16, 24, 40, 2

    class AmaxLinear(nn.Linear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.register_buffer("amax", torch.ones(()))

        def forward(self, x):
            self.amax = 0.5 * self.amax + 0.5 * x.detach().abs().amax()
            return super().forward(x / self.amax)

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = AmaxLinear(hidden_dim, intermediate_dim, bias=False)
            self.up_proj = AmaxLinear(hidden_dim, intermediate_dim, bias=False)
            self.down_proj = AmaxLinear(intermediate_dim, hidden_dim, bias=False)

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = num_experts
            self.act_fn = nn.SiLU()
            for i in range(num_experts):
                setattr(self, str(i), Expert())

    torch.manual_seed(0)
    hidden_states = torch.randn(num_tokens, hidden_dim, requires_grad=True)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    grads = {}
    recompute = torch.utils.checkpoint.checkpoint
    calls = []

    def counted(fn, *args, **kwargs):
        calls.append(fn)
        return recompute(fn, *args, **kwargs)

    for mode in ("saved", "default"):
        torch.manual_seed(1)
        module = Experts()  # the same weights and starting state on both sides
        assert not _expert_replay_safe(getattr(module, "0"))
        if mode == "saved":
            monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda fn, *args, **kwargs: fn(*args))
        else:
            monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", counted)
        linear_loop_experts_forward(module, hidden_states, top_k_index, top_k_weights).pow(2).sum().backward()
        grads[mode] = [p.grad.clone() for p in module.parameters() if p.grad is not None]

    assert not calls
    assert len(grads["saved"]) == len(grads["default"]) > 0
    assert all(torch.equal(a, b) for a, b in zip(grads["saved"], grads["default"]))


def test_expert_replay_safe_excludes_hooks_and_row_blocked_projections(monkeypatch):
    """A forward hook would fire again in the replay, and a projection big enough for WrapperLinear's
    row-blocked path sizes its windows from the free memory at call time, so the replay could save other
    shapes: both keep their activations. A plain expert is replay-safe."""
    import auto_round.wrapper as wrapper
    from auto_round.modeling.fused_moe.moe_experts_interface import _expert_replay_safe

    def expert():
        e = nn.Module()
        e.gate_proj = nn.Linear(16, 24, bias=False)
        e.up_proj = nn.Linear(16, 24, bias=False)
        e.down_proj = nn.Linear(24, 16, bias=False)
        return e

    assert _expert_replay_safe(expert())
    hooked = expert()
    hooked.up_proj.register_forward_hook(lambda module, args, output: None)
    assert not _expert_replay_safe(hooked)
    monkeypatch.setattr(wrapper, "_ROW_BLOCKED_WEIGHT_ELEMS", 16 * 24 - 1)
    assert not _expert_replay_safe(expert())


@pytest.mark.parametrize("low_gpu_mem_usage", [False, None])
def test_linear_loop_keeps_expert_activations_without_low_gpu_mem_usage(monkeypatch, low_gpu_mem_usage):
    """Without low_gpu_mem_usage (or with no compression running) the experts keep their intermediates for
    backward: no checkpoint, so no second forward per expert."""
    from auto_round.context.compress import CompressContext
    from auto_round.modeling.fused_moe.moe_experts_interface import linear_loop_experts_forward

    if low_gpu_mem_usage is None:
        monkeypatch.delitem(CompressContext._instances, CompressContext, raising=False)
    else:
        _set_low_gpu_mem_usage(monkeypatch, low_gpu_mem_usage)
    num_experts, hidden_dim, num_tokens, top_k = 4, 4, 12, 2
    module = _build_linearized_experts(num_experts)
    module.num_experts = num_experts
    calls = []
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", lambda fn, *a, **k: calls.append(fn) or fn(*a))
    hidden_states = torch.randn(num_tokens, hidden_dim, requires_grad=True)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)
    linear_loop_experts_forward(module, hidden_states, top_k_index, top_k_weights).sum().backward()
    assert calls == []
    assert hidden_states.grad is not None

