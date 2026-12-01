import pytest
import torch

from auto_round import SignRoundConfig
from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer
from auto_round.algorithms.quantization.sign_round.vsraq import capture_router, register_router_capture, router_loss


@pytest.mark.parametrize("weight", [0, -0.1, float("nan"), float("inf"), True])
def test_invalid_weight(weight):
    with pytest.raises(ValueError, match="finite and positive"):
        SignRoundConfig(vsraq_lambda=weight, enable_quanted_input=False)


def test_baseline_never_requires_a_router():
    quantizer = SignRoundQuantizer(SignRoundConfig())
    assert quantizer.register_fp_input_forward_hooks(torch.nn.Identity()) == []
    with pytest.raises(ValueError, match="no quantized inputs"):
        SignRoundConfig(vsraq_lambda=0.1)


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
