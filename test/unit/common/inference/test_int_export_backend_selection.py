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
import torch

import auto_round.inference.backend as backend_module
from auto_round.inference.backend import BackendInfos, get_layer_backend
from auto_round.inference.convert_model import _replace_by_quant_layers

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


@pytest.mark.parametrize(
    "device, packing_format, expected_backend, package",
    [
        ("cuda", "auto_round:auto_awq", "gptqmodel:awq", "gptqmodel"),
        ("cuda", "auto_round:auto_gptq", "gptqmodel:", "gptqmodel"),
        ("cpu", "auto_round:auto_awq", "auto_round_kernel_awq", "auto-round-lib"),
        ("cpu", "auto_round:auto_gptq", "auto_round_kernel_zp", "auto-round-lib"),
    ],
)
def test_asym_checkpoint_names_the_missing_package(monkeypatch, device, packing_format, expected_backend, package):
    """An asym W4 checkpoint is loadable once a kernel package is installed, so the error must say which one."""

    def nothing_installed(requirement, *args, **kwargs):
        raise ImportError(requirement)

    warnings = []
    monkeypatch.setattr(backend_module, "require_version", nothing_installed)
    # auto-round-lib is not offered on macOS.
    monkeypatch.setattr(backend_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(backend_module.logger, "warning", lambda message, *args: warnings.append(message))
    config = {"bits": 4, "group_size": 128, "sym": False, "data_type": "int"}
    # ``auto_round:fake`` only requires auto-round itself, which is always installed.
    monkeypatch.setattr(BackendInfos["auto_round:fake"], "requirements", None)

    with pytest.raises(ValueError, match=f"'{expected_backend}.*requirements are not met"):
        _replace_by_quant_layers(
            torch.nn.Sequential(torch.nn.Linear(256, 128)), {"0": config}, "auto", device, packing_format
        )

    assert any("pip install" in message and package in message for message in warnings)


@pytest.mark.parametrize("device, group_size", [("xpu", 128), ("cuda", 16)])
def test_checkpoint_without_a_usable_kernel_is_reported_as_unsupported(monkeypatch, device, group_size):
    """Nothing runs asym W4 GPTQ on XPU, and only AutoGPTQ takes group size 16 on CUDA, so suggest no package."""

    def nothing_installed(requirement, *args, **kwargs):
        raise ImportError(requirement)

    # An installed AutoGPTQ would be selected for the CUDA case and nothing would raise.
    monkeypatch.setattr(backend_module, "require_version", nothing_installed)
    monkeypatch.setattr(BackendInfos["auto_round:fake"], "requirements", None)
    config = {"bits": 4, "group_size": group_size, "sym": False, "data_type": "int"}

    with pytest.raises(ValueError, match="not supported for loading"):
        _replace_by_quant_layers(
            torch.nn.Sequential(torch.nn.Linear(256, 128)), {"0": config}, "auto", device, "auto_round:auto_gptq"
        )
