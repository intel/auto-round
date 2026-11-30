# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for the opt-in SignRound router objective."""

from types import SimpleNamespace

import pytest
import torch

from auto_round.algorithms.quantization.sign_round.config import SignRoundConfig, SignRoundV2Config
from auto_round.algorithms.quantization.sign_round.quantizer import SignRoundQuantizer
from auto_round.algorithms.quantization.sign_round.vsraq import capture_router, router_loss
from auto_round.cli.algorithms import AlgorithmHandler
from auto_round.cli.parser import build_quantize_parser
from auto_round.compressors.entry import AutoRound
from auto_round.schemes import MXFP4


@pytest.mark.parametrize("weight", [0.0, -0.1, float("nan"), float("inf")])
def test_router_weight_must_be_positive_and_finite(weight):
    with pytest.raises(ValueError, match="finite and positive"):
        SignRoundConfig(enable_quanted_input=False, vsraq_lambda=weight)


@pytest.mark.parametrize("options", [{"iters": 0}, {"iters": -1}, {"nblocks": 2}, {"gradient_accumulate_steps": 2}])
def test_native_objective_rejects_unsupported_tuning_settings(options):
    with pytest.raises(ValueError, match="VSRAQ requires"):
        SignRoundConfig(enable_quanted_input=False, vsraq_lambda=0.1, **options)


def test_cli_builds_native_config_only_when_requested():
    parser = build_quantize_parser()
    common = ["--model", "unused-model", "--algorithm", "auto_round", "--iters", "1"]
    assert AlgorithmHandler.build_configs(parser.parse_args(common), {})[0].vsraq_lambda is None
    flags = parser.parse_args(common + ["--no-enable_quanted_input", "--vsraq_lambda", "0.1"])
    (config,) = AlgorithmHandler.build_configs(flags, {})
    assert config.vsraq_lambda == 0.1
    assert not config.enable_quanted_input


@pytest.mark.parametrize("algorithm", ["rtn", "awq", "hadamard,auto_round"])
def test_cli_cannot_ignore_router_weight(algorithm):
    parser = build_quantize_parser()
    args = parser.parse_args(
        ["--model", "unused-model", "--algorithm", algorithm, "--iters", "1", "--vsraq_lambda", "0.1"]
    )
    with pytest.raises(ValueError, match="requires --algorithm auto_round"):
        AlgorithmHandler.build_configs(args, {})


def test_model_free_rejects_vsraq_before_loading():
    config = SignRoundConfig(enable_quanted_input=False, vsraq_lambda=0.1)
    with pytest.raises(ValueError, match="disable model-free"):
        AutoRound("unused-model", scheme="MXFP4", alg_configs=config, model_free=True)


def test_signround_v2_rejects_vsraq():
    with pytest.raises(ValueError, match="not supported by SignRoundV2"):
        SignRoundV2Config(enable_quanted_input=False, vsraq_lambda=0.1)


@pytest.mark.parametrize(
    "case,error",
    [
        ("model", "requires Qwen3.5/3.6 MoE text decoder blocks"),
        ("router", "requires a supported Qwen3.5/3.6 MoE router"),
        ("gate", "requires an unquantized routed-expert gate"),
        ("mixed", "same MXFP4 preset for quantized layer"),
        ("batch", "batch_size=1"),
        ("compile", "enable_torch_compile=False"),
        ("preprocessors", "without preprocessors"),
    ],
)
def test_vsraq_preflight(case, error, monkeypatch):
    pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextConfig, Qwen3_5MoeTopKRouter

    import auto_round.algorithms.quantization.sign_round.quantizer as sign_round

    monkeypatch.setattr(sign_round, "device_manager", SimpleNamespace(device_list=["cpu"]))
    config = SignRoundConfig(scheme=MXFP4, enable_quanted_input=False, vsraq_lambda=0.1)
    quantizer = SignRoundQuantizer(config)
    quantizer.batch_size = 2 if case == "batch" else 1
    quantizer.compress_context = SimpleNamespace(enable_torch_compile=case == "compile")
    text = Qwen3_5MoeTextConfig(hidden_size=64, num_experts=8, num_experts_per_tok=2)
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="other") if case == "model" else text
    model.block = torch.nn.Module()
    model.block.mlp = torch.nn.Module()
    gate = torch.nn.Identity() if case == "router" else Qwen3_5MoeTopKRouter(text)
    model.block.mlp.gate = gate
    quantizer.layer_config = {}
    if case == "mixed":
        quantizer.layer_config = {"block.mlp.up_proj": {"bits": 4, "act_bits": 16, "data_type": "int"}}
    elif case == "gate":
        gate.act_bits = 4
    with pytest.raises(ValueError, match=error):
        quantizer.validate_vsraq(model, [["block"]], [object()] if case == "preprocessors" else [])


class RouterStub(torch.nn.Module):
    num_experts = 3
    top_k = 1

    def forward(self, logits):
        return logits, None, None


def test_router_hook_cleanup_with_failure():
    router = RouterStub()
    logits = torch.randn(4, 3, requires_grad=True)
    captured = []
    with pytest.raises(RuntimeError, match="interrupted"):
        with capture_router(router, captured, reference=True):
            router(logits)
            raise RuntimeError("interrupted")
    router(logits)
    assert len(captured) == 1
    assert not captured[0].requires_grad and captured[0].data_ptr() != logits.data_ptr()


def test_quantized_capture_uses_sample_index_and_mask():
    router = RouterStub()
    logits = torch.tensor([[2.0, 0.0, -1.0], [1.0, 1.0, 0.0]], requires_grad=True)
    reference = [torch.zeros_like(logits), logits.detach().clone()]
    # Only the first token should contribute; index zero would have a different reference.
    reference[1][1] = torch.tensor([3.0, 2.0, 1.0])
    quantizer = SignRoundQuantizer(SignRoundConfig(enable_quanted_input=False, vsraq_lambda=0.1))
    quantizer.attention_mask = [torch.ones(1, 2), torch.tensor([[1, 0]])]
    forwards = []

    def forward(*args, **kwargs):
        forwards.append(1)
        router(logits)
        return logits

    ctx = SimpleNamespace(block_name="test", forward_block_batch=forward)
    output, loss = quantizer._forward_with_vsraq(ctx, torch.tensor([1]), "cpu", "cpu", router, reference)
    assert output is logits and forwards == [1]
    assert loss.item() == 0.0
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], torch.zeros_like(logits))
    assert router_loss(logits, reference[0], top_k=1).item() > 0
