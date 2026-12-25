import json
from collections import Counter

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from auto_round import AutoRound
from auto_round.algorithms.transforms import RotationConfig
from auto_round.algorithms.transforms.hadamard.model_free import ShardRotation, resolve_rotation
from auto_round.algorithms.transforms.hadamard.transforms import HadamardTransform
from auto_round.data_type.nvfp import calculate_gparam_e5m3
from auto_round.schemes import preset_name_to_scheme
from auto_round.utils.model_free_utils import (
    _compute_cross_shard_fused_global_scales,
    _process_shard,
    _quantize_weight_mxfp,
)


@pytest.fixture
def llama(tmp_path):
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        vocab_size=128,
        tie_word_embeddings=True,
        mlp_bias=True,
        attention_bias=True,
    )
    model = LlamaForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm.weight" in name:
                param.uniform_(0.5, 1.5)
            if name.endswith(".bias"):
                param.uniform_(-0.1, 0.1)
    model.save_pretrained(tmp_path / "source", max_shard_size="100KB")
    return model


def test_fused_without_hooks(tmp_path, llama):
    rotation = RotationConfig(backend="inplace", allow_online_rotation=False, block_size=32)
    compressor = AutoRound(
        str(tmp_path / "source"),
        scheme="W4A16",
        model_free=True,
        device_map="cpu",
        alg_configs=["rtn", rotation],
        ignore_layers="model.layers",
    )
    compressor.quantize_and_save(str(tmp_path / "out"), format="fake")
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path / "out")
    assert loaded.config.rotation_config["fuse_online_to_weight"] is True
    assert loaded.config.rotation_config["hadamard_type"] == "hadamard"
    assert not loaded.config.tie_word_embeddings
    transform = HadamardTransform(block_size=32, precision=torch.float32)
    torch.testing.assert_close(loaded.model.embed_tokens.weight, transform(llama.model.embed_tokens.weight))
    torch.testing.assert_close(loaded.lm_head.weight, transform(llama.lm_head.weight * llama.model.norm.weight))
    torch.testing.assert_close(loaded.model.norm.weight, torch.ones_like(llama.model.norm.weight))
    tokens = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(loaded(tokens).logits, llama(tokens).logits, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("fuse", [False, True])
def test_packed_reload(tmp_path, llama, fuse):
    rotation = {"fuse_online_to_weight": fuse, "block_size": 128}
    output = tmp_path / "out"
    compressor = AutoRound(
        str(tmp_path / "source"),
        scheme="MXFP4",
        model_free=True,
        device_map="cpu",
        alg_configs="rtn",
        rotation_config=rotation,
        ignore_layers="k_proj",
    )
    compressor.quantize_and_save(str(output))
    config = json.loads((output / "config.json").read_text())["quantization_config"]
    assert config["rotation_config"] == RotationConfig(**rotation).model_dump()
    assert config == json.loads((output / "quantization_config.json").read_text())
    name = "model.layers.0.mlp.down_proj"
    weight = llama.model.layers[0].mlp.down_proj.weight.detach()
    transform = HadamardTransform(block_size=128, precision=torch.float32)
    if fuse:
        weight = transform(weight.T.contiguous()).T.contiguous()
    expected = _quantize_weight_mxfp(transform(weight), name, 4, 32, "mx_fp", disable_opt_rtn=True)
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    for key, value in expected.items():
        torch.testing.assert_close(load_file(output / index[key])[key], value)
    loaded = AutoModelForCausalLM.from_pretrained(output, device_map="cpu")
    layer = loaded.model.layers[0]
    assert not layer.self_attn.k_proj._forward_pre_hooks
    assert bool(layer.self_attn.q_proj._forward_pre_hooks) == (not fuse)
    assert len(layer.mlp.down_proj._forward_pre_hooks) == 1
    hook = next(iter(layer.mlp.down_proj._forward_pre_hooks.values()))
    inputs = torch.randn(1, 2, 256)
    torch.testing.assert_close(hook(layer.mlp.down_proj, (inputs,))[0], transform(inputs))
    assert torch.isfinite(loaded(torch.tensor([[1, 2, 3]])).logits).all()


@pytest.mark.parametrize("size", [-1, 0, 96, 256])
def test_invalid_runtime_block_size(tmp_path, size):
    with pytest.raises(ValueError, match="block_size"):
        compressor = AutoRound(
            str(tmp_path), model_free=True, scheme="MXFP4", device_map="cpu", rotation_config={"block_size": size}
        )
        compressor._parse_scheme()


@pytest.mark.parametrize(
    "scheme,backend,model_type,expected",
    [
        ("W4A16", "auto", "llama", True),
        ("W4A16", "auto", "qwen2", True),
        ("W4A16", "auto", "qwen3", True),
        ("W4A16", "auto", "unknown", False),
        ("W4A16", "auto", "opt", False),
        ("MXFP4", "auto", "llama", False),
        ("MXFP4", "transform", "llama", False),
        ("MXFP4", "inplace", "llama", True),
    ],
)
def test_default_fusion_matches_regular_dispatcher(monkeypatch, scheme, backend, model_type, expected):
    monkeypatch.delenv("AR_FUSE_ONLINE_ROTATION", raising=False)
    resolved = resolve_rotation({"backend": backend}, preset_name_to_scheme(scheme), "fake", model_type=model_type)
    assert resolved["fuse_online_to_weight"] is expected
    assert resolved["hadamard_type"] == "hadamard"


def test_transform_backend_resolves_fuse_without_model_type():
    resolved = resolve_rotation({"backend": "transform"}, preset_name_to_scheme("MXFP4"), "fake")
    assert resolved["fuse_online_to_weight"] is False


def test_fusion_precedence(monkeypatch):
    monkeypatch.setenv("AR_FUSE_ONLINE_ROTATION", "1")
    scheme = preset_name_to_scheme("W4A16")
    assert resolve_rotation({}, scheme, "fake", "unknown")["fuse_online_to_weight"] is True
    assert resolve_rotation({"fuse_online_to_weight": False}, scheme, "fake", "llama")["fuse_online_to_weight"] is False
    assert resolve_rotation({}, preset_name_to_scheme("MXFP4"), "fake", "llama")["fuse_online_to_weight"] is False


@pytest.mark.parametrize(
    "scheme,model_type,settings",
    [("W4A16", "opt", {}), ("W4A16", "llama", {"fuse_online_to_weight": False}), ("MXFP4", "llama", {})],
)
def test_no_rotation_rejected_after_architecture_resolution(tmp_path, monkeypatch, scheme, model_type, settings):
    monkeypatch.delenv("AR_FUSE_ONLINE_ROTATION", raising=False)
    compressor = AutoRound(
        str(tmp_path),
        model_free=True,
        scheme=scheme,
        device_map="cpu",
        rotation_config={"allow_online_rotation": False, **settings},
    )
    compressor._parse_scheme()
    compressor.config = {"model_type": model_type}
    with pytest.raises(ValueError, match="fuse_online_to_weight=True"):
        compressor._resolve_model_type()


@pytest.mark.parametrize("model_type", [None, "", "llama"])
def test_nvfp4_global_scale_uses_rotated_weights(tmp_path, monkeypatch, model_type):
    monkeypatch.setenv("AR_NVFP4_FUSED_LAYER_GLOBAL_SCALE", "1")
    layers = ("model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj")
    weights = {f"{layer}.weight": torch.full((16, 32), float(index)) for index, layer in enumerate(layers, 1)}
    fused = model_type == "llama"
    rotation = RotationConfig(block_size=32, fuse_online_to_weight=fused).model_dump()
    norm_name = "model.layers.0.post_attention_layernorm.weight"
    norm = torch.linspace(1.0, 2.0, 32)
    transform = HadamardTransform(block_size=32, precision=torch.float32)
    expected = min(
        calculate_gparam_e5m3(transform(weight * norm if fused else weight)).item() for weight in weights.values()
    )
    assert expected != min(calculate_gparam_e5m3(weight).item() for weight in weights.values())

    path = tmp_path / "model.safetensors"
    save_file({**weights, norm_name: norm}, path)
    output, _, _ = _process_shard(
        str(path),
        shard_name=path.name,
        default_scheme={"bits": 4, "group_size": 16, "sym": True, "data_type": "nvfp4_v2_gs"},
        disable_opt_rtn=True,
        model_type=model_type,
        rotation_config=rotation,
        rotation_plan={name: (norm_name, path.name) for name in weights} if fused else {},
    )
    for layer in layers:
        assert output[f"{layer}.weight_global_scale"].item() == expected

    weight_map = {}
    plans = {}
    for index, (name, weight) in enumerate(weights.items()):
        shard = f"part-{index}.safetensors"
        weight_map[name] = shard
        save_file({name: weight}, tmp_path / shard)
        if fused:
            plans[shard] = {name: (norm_name, path.name)}
    actual = _compute_cross_shard_fused_global_scales(
        [layers], weight_map, str(tmp_path), rotation_config=rotation, model_type=model_type, rotation_plans=plans
    )
    assert actual == dict.fromkeys(layers, expected)


def test_w4a16_rotates_once_per_layer(tmp_path, monkeypatch):
    weights = {f"model.layers.0.mlp.{name}.weight": torch.randn(128, 128) for name in ("gate_proj", "up_proj")}
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    calls = Counter()
    apply = ShardRotation.apply

    def count_rotation(self, name, tensor, quantized):
        calls[name] += 1
        return apply(self, name, tensor, quantized)

    monkeypatch.setattr(ShardRotation, "apply", count_rotation)
    _process_shard(
        str(path),
        default_scheme={"bits": 4, "group_size": 128, "sym": True, "data_type": "int", "_output_format": "fake"},
        disable_opt_rtn=True,
        rotation_config=RotationConfig(block_size=32, fuse_online_to_weight=False).model_dump(),
    )
    assert calls == Counter(weights.keys())
