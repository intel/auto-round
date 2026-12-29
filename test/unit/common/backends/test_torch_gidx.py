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
import torch

from auto_round.export.formats.gptq.packing import pack_layer
from auto_round_extension.torch.qlinear_torch import QuantLinear
from auto_round_extension.torch.qlinear_torch_zp import QuantLinear as QuantLinearZP


@pytest.fixture(
    params=[
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ]
)
def device(request):
    return request.param


def _make_linear(bits, in_features, out_features):
    generator = torch.Generator().manual_seed(0)
    zero = 2 ** (bits - 1)
    scales = torch.arange(1, in_features // 32 + 1).float().expand(out_features, -1) / 4
    grid = torch.randint(-zero, zero, (out_features, in_features), generator=generator).float()
    layer = torch.nn.Linear(in_features, out_features, bias=False)
    layer.weight.data.copy_(grid * scales.repeat_interleave(32, dim=1))
    return layer, scales, zero


@pytest.mark.parametrize("quant_linear", [QuantLinear, QuantLinearZP])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("out_features", [32, 64, 96])
def test_gidx_preserves_all_output_features(quant_linear, bits, out_features, device):
    layer, scales, zero = _make_linear(bits, 64, out_features)
    packed = quant_linear(bits, 32, 64, out_features, bias=False, g_idx=True)
    packed.pack(layer, scales, zero, device="cpu")
    packed, layer = packed.to(device), layer.to(device)
    inputs = torch.arange(384, device=device).reshape(2, 3, 64).float() / 64

    torch.testing.assert_close(packed._dequantize().float(), layer.weight.T)
    torch.testing.assert_close(packed(inputs), layer(inputs))


@pytest.mark.parametrize("quant_linear", [QuantLinear, QuantLinearZP])
def test_concatenated_gidx_uses_each_projection_mapping(quant_linear):
    layer, scales, zero = _make_linear(4, 64, 96)
    packed = quant_linear(4, 32, 64, 96, bias=False, g_idx=True)
    packed.pack(layer, scales, zero, device="cpu")
    groups = packed.g_idx.clone()
    mappings = [groups, groups.flip(0), groups]
    packed.g_idx = torch.cat(mappings)
    grid = layer.weight / scales.repeat_interleave(32, dim=1)
    expected = torch.cat(
        [
            grid[start : start + 32].T * scales[start : start + 32].T[mapping.long()]
            for start, mapping in zip((0, 32, 64), mappings)
        ],
        dim=1,
    )
    inputs = torch.arange(128).reshape(2, 64).float() / 64

    torch.testing.assert_close(packed._dequantize().float(), expected)
    torch.testing.assert_close(packed(inputs), inputs @ expected)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_gptq_export_expansion_layer_forward(bits):
    layer, scales, zero = _make_linear(bits, 32, 96)
    layer.bits, layer.group_size, layer.sym = bits, 32, True
    layer.scale, layer.zp = scales, torch.tensor(zero)
    model = torch.nn.Sequential(layer)
    inputs = torch.arange(64).reshape(2, 32).float() / 32
    expected = model(inputs).detach()

    pack_layer("0", model, "auto_gptq", device="cpu")

    assert isinstance(model[0], QuantLinearZP)
    assert hasattr(model[0], "g_idx")
    torch.testing.assert_close(model(inputs), expected)
