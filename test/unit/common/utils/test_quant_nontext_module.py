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

import pytest
from torch import nn

from auto_round.compressors.config_resolution import (
    FormatResolution,
    ResolvedScheme,
    resolve_quantization_config,
)
from auto_round.compressors.layer_config_resolver import (
    apply_plan_to_model,
    extract_regex_config,
    has_quantized_layer_outside_blocks,
    resolve_layer_config,
)
from auto_round.compressors.utils import _get_quantized_layer_names_outside_blocks, set_layer_config
from auto_round.export.base import _check_divisible_by_32
from auto_round.schemes import preset_name_to_scheme
from auto_round.utils import check_to_quantized
from auto_round.utils.common import is_nontext_module_name


class _DummyBlock(nn.Module):
    def __init__(self, in_dim: int = 32, out_dim: int = 32):
        super().__init__()
        self.q_proj = nn.Linear(32, 32)
        self.mlp = nn.Linear(in_dim, out_dim)


class _DummyMLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = nn.ModuleDict({"layers": nn.ModuleList([_DummyBlock(32, 32)])})
        # Vision MLP has non-32-divisible shape (30x30) to exercise _check_divisible_by_32
        self.vision_tower = nn.ModuleDict({"encoder": nn.ModuleDict({"layers": nn.ModuleList([_DummyBlock(30, 30)])})})
        self.audio_tower = nn.ModuleDict({"layers": nn.ModuleList([_DummyBlock(30, 30)])})
        self.multi_modal_projector = nn.ModuleDict({"linear": nn.Linear(32, 32)})
        self.lm_head = nn.Linear(32, 32)


def test_is_nontext_module_name():
    assert is_nontext_module_name("model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert is_nontext_module_name("model.audio_tower.layers.0.self_attn.q_proj")
    assert is_nontext_module_name("model.multi_modal_projector.linear_1")
    assert is_nontext_module_name("mm_projector.0")
    assert is_nontext_module_name("visual.merger.mlp.0")
    assert is_nontext_module_name("talker.model.layers.0.self_attn.q_proj")
    assert is_nontext_module_name("model.connector.proj")
    # Text decoder layers (including Qwen-Omni's thinker.model.layers.*) must not match
    assert not is_nontext_module_name("model.language_model.layers.0.self_attn.q_proj")
    assert not is_nontext_module_name("thinker.model.layers.0.self_attn.q_proj")
    assert not is_nontext_module_name("lm_head")


def test_outside_block_layers_skip_nontext_when_disabled():
    model = _DummyMLLM()
    layer_config = {
        "vision_tower.encoder.layers.0.q_proj": {"bits": 4, "data_type": "int"},
        "audio_tower.layers.0.q_proj": {"bits": 4, "data_type": "int"},
        "multi_modal_projector.linear": {"bits": 4, "data_type": "int"},
        "lm_head": {"bits": 4, "data_type": "int"},
    }

    names = _get_quantized_layer_names_outside_blocks(
        model, layer_config, (nn.Linear,), [["language_model.layers.0"]], quant_nontext_module=False
    )
    assert names == ["lm_head"]

    names_all = _get_quantized_layer_names_outside_blocks(
        model, layer_config, (nn.Linear,), [["language_model.layers.0"]], quant_nontext_module=True
    )
    assert sorted(names_all) == sorted(layer_config.keys())

    # Non-multimodal models must not filter outside-block layers by non-text keywords
    names_non_mllm = _get_quantized_layer_names_outside_blocks(
        model, layer_config, (nn.Linear,), [["language_model.layers.0"]], quant_nontext_module=False, is_mllm=False
    )
    assert sorted(names_non_mllm) == sorted(layer_config.keys())


@pytest.mark.parametrize(
    "user_layer_config",
    [
        {},
        {"q_proj": {"bits": 4, "data_type": "int"}},
        {"vision_tower.encoder.layers.0.q_proj": {"bits": 4, "data_type": "int"}},
        {"multi_modal_projector.linear": {"bits": 4, "data_type": "int"}},
    ],
)
def test_resolve_layer_config_keeps_nontext_unquantized_when_disabled(user_layer_config):
    model = _DummyMLLM()
    scheme = ResolvedScheme.from_scheme(preset_name_to_scheme("W4A16"))
    quant_block_list = [["language_model.layers.0"]]

    resolved = resolve_layer_config(
        model=model,
        scheme=scheme,
        layer_config=user_layer_config,
        quant_block_list=quant_block_list,
        is_mllm=True,
        quant_nontext_module=False,
    )

    # Language tower layers are quantized
    assert check_to_quantized(dict(resolved["language_model.layers.0.q_proj"]))
    assert check_to_quantized(dict(resolved["language_model.layers.0.mlp"]))

    # No vision/audio/projector layers are in layer_config (neither quantized nor spurious 16-bit)
    for name in resolved:
        assert not is_nontext_module_name(name), f"Unexpected non-text layer in layer_config: {name}"

    assert not has_quantized_layer_outside_blocks(resolved)

    # Applying the plan to the model must NOT attach bits<16 to any non-text module
    # (preventing export/packing from attempting to pack unquantized modules without scale/zp).
    plan = resolve_quantization_config(
        FormatResolution(formats=(), scheme=scheme, quant_block_list=quant_block_list),
        resolved,
        has_qlayer_outside_block=has_quantized_layer_outside_blocks(resolved),
    )
    apply_plan_to_model(model, plan)

    assert check_to_quantized(model.language_model["layers"][0].q_proj)
    assert not check_to_quantized(model.vision_tower["encoder"]["layers"][0].q_proj)
    assert not check_to_quantized(model.vision_tower["encoder"]["layers"][0].mlp)
    assert not check_to_quantized(model.audio_tower["layers"][0].q_proj)
    assert not check_to_quantized(model.multi_modal_projector["linear"])


def test_resolve_layer_config_quantizes_vision_when_enabled():
    model = _DummyMLLM()
    scheme = ResolvedScheme.from_scheme(preset_name_to_scheme("W4A16"))
    quant_block_list = [["language_model.layers.0"], ["vision_tower.encoder.layers.0"]]

    resolved = resolve_layer_config(
        model=model,
        scheme=scheme,
        layer_config={},
        quant_block_list=quant_block_list,
        is_mllm=True,
        quant_nontext_module=True,
    )

    assert check_to_quantized(dict(resolved["vision_tower.encoder.layers.0.q_proj"]))
    # Vision MLP is 30x30 (not divisible by 32), so it is marked 16-bit when vision is enabled
    assert resolved["vision_tower.encoder.layers.0.mlp"]["bits"] == 16


def test_check_divisible_by_32_skips_nontext_when_disabled():
    model = _DummyMLLM()
    scheme = preset_name_to_scheme("W4A16")

    cfg_disabled = _check_divisible_by_32(
        scheme,
        model,
        {},
        is_mllm=True,
        quant_nontext_module=False,
        quant_block_list=[["language_model.layers.0"]],
    )
    assert cfg_disabled == {}

    cfg_enabled = _check_divisible_by_32(
        scheme,
        model,
        {},
        is_mllm=True,
        quant_nontext_module=True,
        quant_block_list=[["language_model.layers.0"], ["vision_tower.encoder.layers.0"]],
    )
    assert cfg_enabled["vision_tower.encoder.layers.0.mlp"]["bits"] == 16


def test_extract_regex_config_omits_patterns_that_skipped_nontext():
    model = _DummyMLLM()
    scheme = ResolvedScheme.from_scheme(preset_name_to_scheme("W4A16"))
    quant_block_list = [["language_model.layers.0"]]

    regex_cfg = extract_regex_config(
        model=model,
        scheme=scheme,
        layer_config={
            "q_proj": {"bits": 4, "data_type": "int"},
            "language_model.layers.0.mlp": {"bits": 8, "data_type": "int"},
        },
        quant_block_list=quant_block_list,
        is_mllm=True,
        quant_nontext_module=False,
    )
    # "q_proj" matched vision/audio layers that were skipped, so it must not be exported as a regex override
    assert "q_proj" not in regex_cfg

    # When quant_nontext_module=True, no layers are skipped and the regex is retained
    regex_cfg_enabled = extract_regex_config(
        model=model,
        scheme=scheme,
        layer_config={"q_proj": {"bits": 4, "data_type": "int"}},
        quant_block_list=quant_block_list,
        is_mllm=True,
        quant_nontext_module=True,
    )
    assert "q_proj" in regex_cfg_enabled


def test_set_layer_config_forwards_quant_nontext_module():
    model = _DummyMLLM()
    scheme = preset_name_to_scheme("W4A16")
    quant_block_list = [["language_model.layers.0"]]

    cfg_off, _, _ = set_layer_config(
        model=model,
        layer_config={"vision_tower.encoder.layers.0.q_proj": {"bits": 4, "data_type": "int"}},
        default_scheme=scheme,
        default_scale_dtype=None,
        supported_types=(nn.Linear,),
        inner_supported_types=(),
        quant_block_list=quant_block_list,
        is_mllm=True,
        quant_nontext_module=False,
    )
    assert "vision_tower.encoder.layers.0.q_proj" not in cfg_off

    cfg_on, has_outside, _ = set_layer_config(
        model=model,
        layer_config={"vision_tower.encoder.layers.0.q_proj": {"bits": 4, "data_type": "int"}},
        default_scheme=scheme,
        default_scale_dtype=None,
        supported_types=(nn.Linear,),
        inner_supported_types=(),
        quant_block_list=quant_block_list,
        is_mllm=True,
        quant_nontext_module=True,
    )
    assert check_to_quantized(cfg_on["vision_tower.encoder.layers.0.q_proj"])
    assert has_outside
