import pytest
import torch

from auto_round import SignRoundConfig
from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer
from auto_round.algorithms.quantization.sign_round.vsraq import (
    capture_router,
    probe_objectives,
    probe_rounding_parameter,
    register_router_capture,
    router_loss,
)


@pytest.mark.parametrize("weight", [0, -0.1, float("nan"), float("inf"), True])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="finite and positive"):
        SignRoundConfig(vsraq_lambda=weight, enable_quanted_input=False)


def test_baseline_never_requires_a_router():
    quantizer = SignRoundQuantizer(SignRoundConfig())
    assert quantizer.register_fp_input_forward_hooks(torch.nn.Identity()) == []
    with pytest.raises(ValueError, match="no quantized inputs"):
        SignRoundConfig(vsraq_lambda=0.1)


@pytest.mark.parametrize("options", [{"vsraq_alpha": 0}, {"vsraq_probe_steps": 1}])
def test_nondefault_options_require_active_router_loss(options):
    with pytest.raises(ValueError, match="require vsraq_lambda"):
        SignRoundConfig(**options)


@pytest.mark.parametrize("alpha", [-0.01, 1.01, True, float("nan"), "0.3"])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError, match="vsraq_alpha"):
        SignRoundConfig(vsraq_alpha=alpha, vsraq_lambda=0.1, enable_quanted_input=False)


@pytest.mark.parametrize("steps", [-1, True, 1.5, 3])
def test_invalid_probe_steps(steps):
    with pytest.raises(ValueError, match="vsraq_probe_steps"):
        SignRoundConfig(iters=2, vsraq_probe_steps=steps, vsraq_lambda=0.01, enable_quanted_input=False)


@pytest.mark.parametrize("alpha", [0, 0.3, 1])
def test_value_mix_preserves_teacher_order_and_boundary(alpha):
    teacher = torch.tensor([[2.0, -4.0, 4.0, 1.0]])
    student = torch.tensor([[3.0, 8.0, 1.0, 0.0]], requires_grad=True)
    target = torch.tensor([4.0, 2.0])
    selected = student[0, [2, 0]]
    probability = target.sigmoid()
    sigmoid = ((probability * (1 - probability) + 1e-3) * (selected.sigmoid() - probability).square()).mean()
    structure = 0.01 * torch.nn.functional.softplus(selected[1] - selected[0])
    structure += 0.05 * ((selected[1] - student[0, 3]) - (2.0 - 1.0)).square()
    expected = (1 - alpha) * (selected - target).square().mean() + alpha * sigmoid + structure
    result = router_loss(student, teacher, 2, alpha=alpha)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(torch.autograd.grad(result, student)[0], torch.autograd.grad(expected, student)[0])
    config = SignRoundConfig(vsraq_lambda=0.01, vsraq_alpha=alpha, enable_quanted_input=False)
    assert config.to_serialized_dict()["vsraq_alpha"] == alpha


@pytest.mark.parametrize("path", ["linear_attn.out_proj", "self_attn.o_proj"])
def test_probe_is_observational(path):
    block = torch.nn.Module()
    parent, leaf = path.split(".")
    block.add_module(parent, torch.nn.Module())
    projection = torch.nn.Module()
    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    projection.params = {"value": parameter}
    block.get_submodule(parent).add_module(leaf, projection)
    name, selected = probe_rounding_parameter(block)
    assert selected is parameter and name == f"{path}.value"
    reconstruction = parameter.square().sum()
    weighted_router = 0.1 * (parameter * 2).sum()
    assert probe_objectives(reconstruction * 4, weighted_router * 4, selected, 4) == pytest.approx(
        [25, 10, 1.4, 0.2 * 2**0.5]
    )
    assert parameter.grad is None
    (reconstruction + weighted_router).backward()
    torch.testing.assert_close(parameter.grad, torch.tensor([6.2, 8.2]))


def test_probe_requires_shared_rounding_parameter():
    with pytest.raises(ValueError, match="output projection"):
        probe_rounding_parameter(torch.nn.Identity())


def test_joint_gradient_respects_mask_and_teacher():
    teacher = torch.tensor([[3.0, 1.0, 0.0], [1.0, 3.0, 0.0]], requires_grad=True)
    student = torch.tensor([[2.0, 2.0, 2.0], [3.0, 0.0, 1.0]], requires_grad=True)
    router_loss(student, teacher, 2, torch.tensor([1, 0])).backward()
    assert teacher.grad is None
    assert student.grad[0].count_nonzero() == 3
    assert student.grad[1].count_nonzero() == 0


def test_capture_uses_raw_logits_without_updating_router():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextConfig, Qwen3_5MoeTopKRouter

    gate = Qwen3_5MoeTopKRouter(Qwen3_5MoeTextConfig(hidden_size=8, num_experts=4, num_experts_per_tok=2))
    gate.requires_grad_(False)
    gate.weight.normal_()
    original = gate.weight.clone()
    hidden = torch.randn(4, 8, requires_grad=True)
    references, captured = [], []
    handle = register_router_capture(gate, references, reference=True)
    gate(hidden.detach() * 2)
    handle.remove()
    with capture_router(gate, captured):
        logits = gate(hidden)[0]
    router_loss(captured[0], references[0], gate.top_k).backward()
    assert captured == [logits] and not references[0].requires_grad
    assert hidden.grad.abs().sum() > 0
    torch.testing.assert_close(original, gate.weight, rtol=0, atol=0)
    assert gate.weight.grad is None and not gate._forward_hooks
