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
"""Regression tests for CUDA INT export backend policy without a CUDA runtime.

The export matrix uses the generic Torch backend to cover serialization and
forward compatibility. Optimized backend functionality is covered by the
Marlin, ExLlamaV2, and Triton CUDA suites. These tests keep the reference path
and the representative ``backend=auto`` selection policy separate.
"""

from pathlib import Path

import pytest

import auto_round.inference.backend as backend_module
from auto_round.inference.backend import BackendInfos, get_layer_backend

_AUTO_SELECTION_BACKENDS = (
    "auto_round:torch",
    "auto_round:tritonv2",
    "gptqmodel:marlin",
    "gptqmodel:exllamav2",
)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("sym", [True, False])
def test_torch_backend_supports_int_export_matrix(bits, group_size, sym):
    backend = get_layer_backend(
        device="cuda",
        backend="torch",
        packing_format="auto_round",
        config={"bits": bits, "group_size": group_size, "sym": sym, "data_type": "int"},
        in_features=128,
        out_features=128,
    )

    assert backend == "auto_round:torch"


@pytest.mark.parametrize(
    "bits,group_size,sym,expected_backend",
    [
        (2, 32, True, "auto_round:tritonv2"),
        (4, 32, True, "gptqmodel:marlin"),
        (4, 32, False, "gptqmodel:exllamav2"),
    ],
)
def test_auto_backend_selection_for_int_exports(monkeypatch, bits, group_size, sym, expected_backend):
    """Check capability/priority selection independently of optional packages."""
    backend_infos = {name: BackendInfos[name] for name in _AUTO_SELECTION_BACKENDS}
    monkeypatch.setattr(backend_module, "BackendInfos", backend_infos)
    for backend_info in backend_infos.values():
        monkeypatch.setattr(backend_info, "requirements", None)

    backend = backend_module.get_layer_backend(
        device="cuda",
        backend="auto",
        packing_format="auto_round",
        config={"bits": bits, "group_size": group_size, "sym": sym, "data_type": "int"},
        in_features=128,
        out_features=128,
    )

    assert backend == expected_backend


def test_generic_int_export_uses_torch_reload_backend():
    source = (Path(__file__).parents[2] / "test_cuda/export/test_autoround_int_export.py").read_text()

    assert 'AutoRoundConfig(backend="torch")' in source


@pytest.mark.parametrize("device", ["cpu", "cuda", "xpu"])
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 7, 8])
def test_asym_gptq_checkpoint_selects_torch_zp_not_fake(monkeypatch, device, bits):
    """An asym ``auto_round:auto_gptq`` checkpoint must load with real packed weights.

    ``auto_round:fake`` also lists the packed GPTQ format as a fallback, but it
    only holds a dense ``weight``. When no optional kernel covers the bit width,
    selection has to land on the pure-torch zero-point backend instead.
    """
    backend_infos = {name: BackendInfos[name] for name in ("auto_round:torch_zp", "auto_round:fake")}
    monkeypatch.setattr(backend_module, "BackendInfos", backend_infos)
    for backend_info in backend_infos.values():
        monkeypatch.setattr(backend_info, "requirements", None)

    backend = backend_module.get_layer_backend(
        device=device,
        backend="auto",
        packing_format="auto_round:auto_gptq",
        config={"bits": bits, "group_size": 32, "sym": False, "data_type": "int"},
        in_features=128,
        out_features=128,
    )

    assert backend == "auto_round:torch_zp"


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_torch_zp_backend_dequantizes_asym_gptq_pack(bits):
    """The layer class torch_zp loads reproduces asym fake-quant weights packed by the GPTQ exporter."""
    import torch

    from auto_round.inference.backend import dynamic_import_inference_linear
    from auto_round_extension.torch.qlinear_torch_zp import QuantLinear as TorchZpQuantLinear

    torch.manual_seed(0)
    in_features, out_features, group_size = 128, 64, 32
    maxq = 2**bits - 1
    weight = torch.randn(out_features, in_features)
    grouped = weight.reshape(out_features, -1, group_size)
    wmin, wmax = grouped.amin(-1), grouped.amax(-1)
    # fp16-representable scales, as stored in the checkpoint.
    scale = ((wmax - wmin) / maxq).clamp(min=1e-3).half().float()
    # GPTQ v1 stores zp - 1, so only zp >= 1 round-trips.
    zero = torch.round(-wmin / scale).clamp(1, maxq)
    q = torch.clamp(torch.round(grouped / scale[..., None]) + zero[..., None], 0, maxq)
    qdq = ((q - zero[..., None]) * scale[..., None]).reshape(out_features, in_features)

    layer_cls = dynamic_import_inference_linear(
        "auto_round:torch_zp", {"bits": bits, "group_size": group_size, "sym": False}
    )
    assert layer_cls is TorchZpQuantLinear

    linear = torch.nn.Linear(in_features, out_features, bias=False)
    linear.weight.data.copy_(weight)
    qlayer = layer_cls(bits, group_size, in_features, out_features, False, g_idx=True)
    qlayer.pack(linear, scale, zero, None)
    qlayer.post_init()

    x = torch.randn(4, in_features)
    # fp16 scales inside the layer leave a small rounding gap.
    assert torch.allclose(qlayer(x), x @ qdq.t(), atol=2e-2, rtol=1e-3)
