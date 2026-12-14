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

import json
import os
import re

import pytest
import torch

from ...envs import require_compressed_tensors

_ORIGINAL_QWEN3_MOE_BLOCK = None
_ORIGINAL_QWEN3_MOE_CONVERSION_MAPPING = None


def test_get_moe_router_names_supports_gate_and_router_attributes():
    from auto_round.inference.convert_model import get_moe_router_names

    class MoeWithGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.gate = torch.nn.Linear(4, 1)

    class MoeWithRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
            self.router = torch.nn.Linear(4, 1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gated_moe = MoeWithGate()
            self.routed_moe = MoeWithRouter()

    assert get_moe_router_names(Model()) == ["gated_moe.gate", "routed_moe.router"]


def test_nvfp4_routed_experts_target_preserves_moe_ignore():
    from auto_round.inference.utils import _expand_regex_config

    ignored_moe = "model.layers.0.mlp.experts"
    ignored_expert = f"{ignored_moe}.0.gate_proj"
    other_expert = "model.layers.1.mlp.experts.0.gate_proj"
    fp_scheme = {"bits": 16, "act_bits": 16}
    nvfp4_scheme = {"bits": 4, "act_bits": 4}

    for ignore_pattern in (ignored_moe, ignored_expert):
        extra_config = {
            ignore_pattern: fp_scheme,
            r"\.experts\.\d+\.[^.]+$": nvfp4_scheme,
        }
        expanded = _expand_regex_config(
            regex_config=extra_config,
            base_config=extra_config,
            layer_names=[ignored_expert, other_expert],
            model=torch.nn.Module(),
        )

        assert expanded[ignored_expert] == fp_scheme
        assert expanded[other_expert] == nvfp4_scheme


def _build_nvfp4_moe_checkpoint(path, dequantize, quant_method="compressed-tensors", targets=None):
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
    from compressed_tensors.quantization import preset_name_to_scheme
    from safetensors.torch import load_file, save_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    global _ORIGINAL_QWEN3_MOE_BLOCK, _ORIGINAL_QWEN3_MOE_CONVERSION_MAPPING
    if _ORIGINAL_QWEN3_MOE_BLOCK is None:
        _ORIGINAL_QWEN3_MOE_BLOCK = modeling_qwen3_moe.Qwen3MoeSparseMoeBlock

    try:
        from transformers.conversion_mapping import (
            get_checkpoint_conversion_mapping,
            register_checkpoint_conversion_mapping,
        )
    except ImportError:
        get_checkpoint_conversion_mapping = None
        register_checkpoint_conversion_mapping = None

    if get_checkpoint_conversion_mapping is not None and _ORIGINAL_QWEN3_MOE_CONVERSION_MAPPING is None:
        _ORIGINAL_QWEN3_MOE_CONVERSION_MAPPING = list(get_checkpoint_conversion_mapping("qwen3_moe") or [])

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
    )
    current_block = modeling_qwen3_moe.Qwen3MoeSparseMoeBlock
    current_mapping = (
        list(get_checkpoint_conversion_mapping("qwen3_moe") or [])
        if get_checkpoint_conversion_mapping is not None
        else None
    )
    modeling_qwen3_moe.Qwen3MoeSparseMoeBlock = _ORIGINAL_QWEN3_MOE_BLOCK
    if register_checkpoint_conversion_mapping is not None and _ORIGINAL_QWEN3_MOE_CONVERSION_MAPPING is not None:
        register_checkpoint_conversion_mapping("qwen3_moe", _ORIGINAL_QWEN3_MOE_CONVERSION_MAPPING, overwrite=True)
    try:
        model = Qwen3MoeForCausalLM(config).to(torch.bfloat16)
        if quant_method == "auto-round":
            from auto_round.modeling.unfused_moe import apply_modeling_patch

            assert apply_modeling_patch(model)
        model.save_pretrained(path)
    finally:
        modeling_qwen3_moe.Qwen3MoeSparseMoeBlock = current_block
        if register_checkpoint_conversion_mapping is not None and current_mapping is not None:
            register_checkpoint_conversion_mapping("qwen3_moe", current_mapping, overwrite=True)
    weights_file = os.path.join(path, "model.safetensors")
    state_dict = load_file(weights_file)
    scheme = preset_name_to_scheme("NVFP4", ["Linear"])

    reference = {}
    for name in list(state_dict):
        match = re.match(r"(.*(?:experts\.(\d+)|self_attn)\.\w+_proj)\.weight$", name)
        if not match:
            continue
        if targets == ["RoutedExperts"] and match.group(2) is None:
            continue
        out_features, in_features = state_dict.pop(name).shape
        packed = torch.randint(0, 256, (out_features, in_features // 2), dtype=torch.uint8)
        scale = (torch.rand(out_features, in_features // 16) * 400 + 8).to(torch.float8_e4m3fn)
        # Distinct, large per-expert global scales so a dropped or mixed-up scale is detectable.
        global_scale = torch.tensor([1000.0 * (int(match.group(2) or 9) + 1) + len(name)])
        prefix = match.group(1)
        state_dict[f"{prefix}.weight_packed"] = packed
        state_dict[f"{prefix}.weight_scale"] = scale
        state_dict[f"{prefix}.weight_global_scale"] = global_scale
        state_dict[f"{prefix}.input_global_scale"] = torch.tensor([3.0])
        state_dict[f"{prefix}.weight_shape"] = torch.tensor([out_features, in_features])
        reference[name] = NVFP4PackedCompressor.decompress(
            {"weight_packed": packed, "weight_scale": scale, "weight_global_scale": global_scale}, scheme
        )["weight"]
    save_file(state_dict, weights_file, metadata={"format": "pt"})

    config_file = os.path.join(path, "config.json")
    with open(config_file) as f:
        model_config = json.load(f)
    group = json.loads(scheme.model_dump_json())
    group["format"] = "nvfp4-pack-quantized"
    if targets is not None:
        group["targets"] = targets
    if quant_method == "compressed-tensors":
        model_config["quantization_config"] = {
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "quantization_status": "compressed",
            "dequantize": dequantize,
            "ignore": ["lm_head"],
            "config_groups": {"group_0": group},
        }
    else:
        model_config["quantization_config"] = {
            "quant_method": "auto-round",
            "packing_format": "auto_round:llm_compressor",
            "bits": 4,
            "group_size": 16,
            "sym": True,
            "data_type": "nv_fp",
            "act_bits": 4,
            "act_group_size": 16,
            "act_sym": True,
            "act_data_type": "nv_fp4_with_static_gs",
            "act_dynamic": True,
            "ignore": ["lm_head"],
        }
    with open(config_file, "w") as f:
        json.dump(model_config, f)
    return config, reference


@require_compressed_tensors
@pytest.mark.parametrize("quant_method", ["compressed-tensors", "auto-round"])
def test_nvfp4_moe_experts_use_per_expert_global_scale(tmp_path, quant_method):
    pytest.importorskip("transformers.integrations.compressed_tensors", reason="needs fused-MoE CT loading")
    from transformers import AutoModelForCausalLM

    import auto_round  # noqa: F401  # applies the transformers patches

    config, reference = _build_nvfp4_moe_checkpoint(str(tmp_path), False, quant_method)
    model, info = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.bfloat16, output_loading_info=True)

    assert not [key for key in info["unexpected_keys"] if "global_scale" in key]
    assert not info["missing_keys"]

    experts = model.model.layers[0].mlp.experts
    for expert in range(config.num_experts):
        prefix = f"model.layers.0.mlp.experts.{expert}."
        for projection in ("gate_proj", "up_proj", "down_proj"):
            linear = getattr(experts[expert], projection)
            assert linear.__class__.__name__ == "NVFP4QuantLinear"
            assert linear.weight_packed.numel() > 0
            assert linear.weight_global_scale.item() > 0
            assert linear.input_global_scale.item() == pytest.approx(3.0)
            torch.testing.assert_close(
                linear.weight.float(), reference[prefix + projection + ".weight"].float(), rtol=5e-3, atol=1e-2
            )

    assert torch.isfinite(model(torch.tensor([[1, 2, 3]])).logits).all()


@require_compressed_tensors
def test_nvfp4_moe_routed_experts_target_loads_expert_weights(tmp_path):
    pytest.importorskip("transformers.integrations.compressed_tensors", reason="needs fused-MoE CT loading")
    from transformers import AutoModelForCausalLM

    import auto_round  # noqa: F401  # applies the transformers patches

    config, reference = _build_nvfp4_moe_checkpoint(str(tmp_path), False, targets=["RoutedExperts"])
    model, info = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.bfloat16, output_loading_info=True)

    assert not [key for key in info["unexpected_keys"] if not key.endswith("weight_shape")]
    assert not info["missing_keys"]
    assert type(model.model.layers[0].self_attn.q_proj) is torch.nn.Linear
    for expert in range(config.num_experts):
        prefix = f"model.layers.0.mlp.experts.{expert}."
        for projection in ("gate_proj", "up_proj", "down_proj"):
            linear = getattr(model.model.layers[0].mlp.experts[expert], projection)
            assert linear.__class__.__name__ == "NVFP4QuantLinear"
            torch.testing.assert_close(
                linear.weight.float(), reference[prefix + projection + ".weight"].float(), rtol=5e-3, atol=1e-2
            )

    assert torch.isfinite(model(torch.tensor([[1, 2, 3]])).logits).all()


@require_compressed_tensors
def test_nvfp4_dense_linear_routes_through_autoround(tmp_path):
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
    from compressed_tensors.quantization import preset_name_to_scheme
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, OPTConfig, OPTForCausalLM

    import auto_round  # noqa: F401  # applies the transformers patches

    config = OPTConfig(
        vocab_size=128,
        hidden_size=64,
        word_embed_proj_dim=64,
        ffn_dim=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        do_layer_norm_before=True,
    )
    OPTForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    weights_file = os.path.join(tmp_path, "model.safetensors")
    state_dict = load_file(weights_file)
    scheme = preset_name_to_scheme("NVFP4", ["Linear"])
    linear_names = {
        f"{name}.weight" for name, module in OPTForCausalLM(config).named_modules() if type(module) is torch.nn.Linear
    }
    references = {}
    for name in list(state_dict):
        if name not in linear_names or name.endswith("lm_head.weight"):
            continue
        weight = state_dict.pop(name)
        out_features, in_features = weight.shape
        packed = torch.randint(0, 256, (out_features, in_features // 2), dtype=torch.uint8)
        scale = (torch.rand(out_features, in_features // 16) * 400 + 8).to(torch.float8_e4m3fn)
        global_scale = torch.tensor([2.0])
        prefix = name.removesuffix(".weight")
        state_dict[f"{prefix}.weight_packed"] = packed
        state_dict[f"{prefix}.weight_scale"] = scale
        state_dict[f"{prefix}.weight_global_scale"] = global_scale
        state_dict[f"{prefix}.input_global_scale"] = torch.tensor([3.0])
        state_dict[f"{prefix}.weight_shape"] = torch.tensor([out_features, in_features])
        references[name] = NVFP4PackedCompressor.decompress(
            {"weight_packed": packed, "weight_scale": scale, "weight_global_scale": global_scale}, scheme
        )["weight"]
    save_file(state_dict, weights_file, metadata={"format": "pt"})

    config_file = os.path.join(tmp_path, "config.json")
    with open(config_file) as file:
        model_config = json.load(file)
    group = json.loads(scheme.model_dump_json())
    group["format"] = "nvfp4-pack-quantized"
    model_config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "dequantize": True,
        "ignore": ["lm_head"],
        "config_groups": {"group_0": group},
    }
    with open(config_file, "w") as file:
        json.dump(model_config, file)

    model, info = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16, output_loading_info=True)
    assert not [key for key in info["unexpected_keys"] if "global_scale" in key]
    assert not info["missing_keys"]
    assert type(model.lm_head) is torch.nn.Linear
    assert model.model.decoder.layers[0].self_attn.q_proj.__class__.__name__ == "NVFP4QuantLinear"
    assert torch.isfinite(model(torch.tensor([[1, 2, 3]])).logits).all()
    for name, reference in references.items():
        layer = model.get_submodule(name.removesuffix(".weight"))
        assert layer.__class__.__name__ == "NVFP4QuantLinear"
        assert layer.weight_global_scale.item() == pytest.approx(2.0)
        assert layer.input_global_scale.item() == pytest.approx(3.0)
        torch.testing.assert_close(layer.weight.float(), reference.float(), rtol=5e-3, atol=1e-2)


def _build_qwen35_nvfp4_moe_checkpoint(path):
    from compressed_tensors.compressors.nvfp4.base import NVFP4PackedCompressor
    from compressed_tensors.quantization import preset_name_to_scheme
    from safetensors.torch import load_file, save_file
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

    torch.manual_seed(11)
    config = Qwen3_5MoeTextConfig(
        architectures=["Qwen3_5MoeForCausalLM"],
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=2,
        num_experts_per_tok=2,
        layer_types=["full_attention"],
        max_position_embeddings=32,
        use_cache=False,
    )
    Qwen3_5MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    weights_file = os.path.join(path, "model.safetensors")
    state_dict = load_file(weights_file)
    scheme = preset_name_to_scheme("NVFP4", ["Linear"])
    projection_scales = {"gate_proj": 0.125, "up_proj": 0.375, "down_proj": 0.75}
    for expert_idx in range(config.num_experts):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            prefix = f"model.layers.0.mlp.experts.{expert_idx}.{projection}"
            weight = state_dict.pop(f"{prefix}.weight")
            packed = torch.randint(0, 256, (weight.shape[0], weight.shape[1] // 2), dtype=torch.uint8)
            weight_scale = (torch.rand(weight.shape[0], weight.shape[1] // 16) * 400 + 8).to(torch.float8_e4m3fn)
            state_dict[f"{prefix}.weight_packed"] = packed
            state_dict[f"{prefix}.weight_scale"] = weight_scale
            state_dict[f"{prefix}.weight_global_scale"] = torch.tensor([2.0 + expert_idx])
            state_dict[f"{prefix}.input_global_scale"] = torch.tensor(
                [projection_scales[projection] * (expert_idx + 1)]
            )
            state_dict[f"{prefix}.weight_shape"] = torch.tensor(weight.shape)

    save_file(state_dict, weights_file, metadata={"format": "pt"})
    config_file = os.path.join(path, "config.json")
    with open(config_file) as file:
        model_config = json.load(file)
    group = json.loads(scheme.model_dump_json())
    group["targets"] = ["re:.*mlp\\.experts\\..*"]
    group["format"] = "nvfp4-pack-quantized"
    model_config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "quantization_status": "compressed",
        "dequantize": True,
        "ignore": [],
        "config_groups": {"group_0": group},
    }
    with open(config_file, "w") as file:
        json.dump(model_config, file)
    return config, projection_scales


@require_compressed_tensors
def test_qwen35_nvfp4_moe_uses_per_projection_activation_global_scale(tmp_path):
    pytest.importorskip("transformers.integrations.compressed_tensors", reason="needs fused-MoE CT loading")
    from transformers import AutoModelForCausalLM

    import auto_round  # noqa: F401  # applies the transformers patches

    config, projection_scales = _build_qwen35_nvfp4_moe_checkpoint(str(tmp_path))
    model, info = AutoModelForCausalLM.from_pretrained(str(tmp_path), dtype=torch.bfloat16, output_loading_info=True)
    assert not [key for key in info["unexpected_keys"] if not key.endswith("weight_shape")]
    assert not info["missing_keys"]

    layer = model.model.layers[0]
    assert type(layer.self_attn.q_proj) is torch.nn.Linear
    assert type(layer.mlp.shared_expert.gate_proj) is torch.nn.Linear
    experts = layer.mlp.experts
    assert not hasattr(experts, "gate_up_proj")
    torch.manual_seed(23)
    hidden_states = torch.randn(4, config.hidden_size, dtype=torch.bfloat16)
    top_k_index = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]])
    top_k_weights = torch.full((4, 2), 0.5, dtype=torch.bfloat16)
    actual = layer.mlp.experts_forward(hidden_states, top_k_index, top_k_weights)

    def run(linear, value):
        assert linear.__class__.__name__ == "NVFP4QuantLinear"
        return torch.nn.functional.linear(linear.qdq_input(value), linear.weight.to(value.dtype))

    expected = torch.zeros_like(hidden_states)
    for expert_idx in range(config.num_experts):
        token_idx, top_k_pos = torch.where(top_k_index == expert_idx)
        current_state = hidden_states[token_idx]
        expert = experts[expert_idx]
        current = experts.act_fn(run(expert.gate_proj, current_state)) * run(expert.up_proj, current_state)
        current = run(expert.down_proj, current) * top_k_weights[token_idx, top_k_pos, None]
        expected.index_add_(0, token_idx, current.to(expected.dtype))

    torch.testing.assert_close(actual, expected)
    for projection, base_scale in projection_scales.items():
        for expert_idx in range(config.num_experts):
            torch.testing.assert_close(
                getattr(experts[expert_idx], projection).input_global_scale,
                torch.tensor([base_scale * (expert_idx + 1)]),
            )
    assert torch.isfinite(model(torch.tensor([[1, 2, 3]])).logits).all()
