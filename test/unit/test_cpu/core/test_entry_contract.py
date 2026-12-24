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

from auto_round import autoround
from auto_round.algorithms import config_resolver
from auto_round.algorithms.config_resolver import _split_entry_kwargs
from auto_round.compressors.builder import _resolve_rtn_config


@pytest.mark.parametrize("group_size", [(128, 128), (64, 128)])
def test_fp8_block_export_format_policy(monkeypatch, caplog, group_size):
    from types import SimpleNamespace

    from auto_round.compressors.base import BaseOrchestrator
    from auto_round.schemes import preset_name_to_scheme

    compressor = BaseOrchestrator.__new__(BaseOrchestrator)
    compressor.scheme_context = preset_name_to_scheme("FP8_BLOCK")
    compressor.scheme_context.group_size = group_size
    compressor.formats = [SimpleNamespace(output_format="fp8"), SimpleNamespace(output_format="llm_compressor")]
    monkeypatch.setattr("auto_round.envs.AR_ALLOW_W8_ASYM", True)
    monkeypatch.setattr("auto_round.compressors.base.logger.propagate", True)

    compressor._assert_export_format_supported()

    compressor.formats = [SimpleNamespace(output_format="auto_round")]
    with pytest.raises(ValueError, match="FP8_BLOCK only supports 'fp8' and 'llm_compressor'"):
        compressor._assert_export_format_supported()

    assert "Export aborted" in caplog.text


def test_fp8_block_two_step_save_rejects_unsupported_format(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from auto_round.compressors.base import BaseOrchestrator
    from auto_round.schemes import preset_name_to_scheme

    compressor = BaseOrchestrator.__new__(BaseOrchestrator)
    compressor.model_context = SimpleNamespace(model=SimpleNamespace(parameters=list), quantized=True)
    compressor.compress_context = SimpleNamespace(output_dir=None, formats=None)
    compressor.scheme_context = preset_name_to_scheme("FP8_BLOCK")
    monkeypatch.setattr(
        compressor,
        "_resolve_format_string",
        lambda format_string: [SimpleNamespace(output_format=format_string)],
    )

    with pytest.raises(ValueError, match="Please switch to 'fp8' or 'llm_compressor'"):
        compressor.save_quantized(output_dir=str(tmp_path), format="auto_round")


def test_alg_configs_annotation_covers_supported_inputs():
    from typing import get_type_hints

    from auto_round.algorithms.quantization.config import QuantizationConfig
    from auto_round.algorithms.transforms.base import BaseRotationConfig
    from auto_round.auto_scheme.gen_auto_scheme import AutoScheme
    from auto_round.compressors.base import BaseCompressor

    hints = get_type_hints(
        autoround.AutoRound.__new__,
        localns={
            "QuantizationConfig": QuantizationConfig,
            "BaseRotationConfig": BaseRotationConfig,
            "AutoScheme": AutoScheme,
            "BaseCompressor": BaseCompressor,
        },
    )
    expected = (
        str
        | QuantizationConfig
        | BaseRotationConfig
        | list[str | QuantizationConfig | BaseRotationConfig]
        | tuple[str | QuantizationConfig | BaseRotationConfig, ...]
        | None
    )
    assert hints["alg_configs"] == expected


@pytest.mark.parametrize("scheme", ["MXFP4", "MXFP6", "MXFP8", "MXFP4_RCEIL", "MXFP8_RCEIL", "MXINT4", "NVFP4"])
@pytest.mark.parametrize("disable_opt_rtn", [None, False, True])
def test_mx_nv_opt_rtn_imatrix_routing(scheme, disable_opt_rtn):
    from auto_round.algorithms.quantization.rtn.config import OptimizedRTNConfig, RTNConfig

    config = RTNConfig(disable_opt_rtn=disable_opt_rtn)
    _resolve_rtn_config(config, scheme, None, {})

    enabled = disable_opt_rtn is not True
    assert config.enable_imatrix is enabled
    # NVFP4 still needs activation global-scale calibration when opt-RTN is disabled.
    needs_calibration = enabled or scheme == "NVFP4"
    assert isinstance(config, OptimizedRTNConfig) is needs_calibration
    assert config.need_calib is needs_calibration


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_custom_mx_int_opt_rtn_collects_imatrix(bits):
    from auto_round.algorithms.quantization.rtn.config import OptimizedRTNConfig, RTNConfig
    from auto_round.schemes import QuantizationScheme

    scheme = QuantizationScheme(
        bits=bits,
        group_size=32,
        data_type="mx_int",
        act_bits=bits,
        act_data_type="mx_int",
        act_group_size=32,
        act_sym=True,
        act_dynamic=True,
    )
    config = RTNConfig()
    _resolve_rtn_config(config, scheme, None, {})

    assert config.enable_imatrix is True
    assert isinstance(config, OptimizedRTNConfig)


@pytest.mark.parametrize("scheme", ["FP8_BLOCK", "FPW8A16", "NVFP4_E5M3", "W8A16", "INT8_W8A8"])
def test_other_rtn_datatypes_do_not_enable_imatrix_by_default(scheme):
    from auto_round.algorithms.quantization.rtn.config import RTNConfig

    config = RTNConfig()
    _resolve_rtn_config(config, scheme, None, {})

    assert config.enable_imatrix is False


def test_split_entry_kwargs_partitions_owned_fields():
    processor = object()

    grouped = _split_entry_kwargs(
        {"dataset": ["sample"], "scale_dtype": "fp32", "processor": processor, "model_free": False}
    )

    assert grouped["base"]["dataset"] == ["sample"]
    assert grouped["compressor"]["scale_dtype"] == "fp32"
    assert grouped["mllm"]["processor"] is processor
    assert grouped["route"]["model_free"] is False


def test_split_entry_kwargs_ignores_unknown_fields(monkeypatch):
    warnings = []
    monkeypatch.setattr(config_resolver.logger, "warning_once", lambda message, *args: warnings.append(message % args))

    grouped = _split_entry_kwargs({"unknown_option": 1}, context="test entry")

    assert all(not values for values in grouped.values())
    assert "unknown_option" in warnings[0]


def test_cli_explicit_auto_round_with_zero_iters_selects_rtn():
    from argparse import Namespace

    from auto_round.cli.algorithms import AlgorithmHandler

    args = Namespace(algorithm="auto_round", iters=0)
    configs = AlgorithmHandler.build_configs(args, {})

    assert type(configs[0]).__name__ == "RTNConfig"


def test_cli_awq_rtn_opt_policy():
    from argparse import Namespace

    from auto_round.cli.algorithms import AlgorithmHandler

    cases = [
        (Namespace(algorithm="awq", iters=200, disable_opt_rtn=True), ["AWQConfig", "RTNConfig"], [True, True]),
        (
            Namespace(algorithm="awq", iters=200, disable_opt_rtn=None),
            ["AWQConfig", "RTNConfig"],
            [False, False],
        ),
        (
            Namespace(algorithm="awq", iters=200, disable_opt_rtn=False),
            ["AWQConfig", "RTNConfig"],
            [False, False],
        ),
        (Namespace(algorithm="awq,rtn", iters=200, disable_opt_rtn=False), ["AWQConfig", "RTNConfig"], [False, True]),
    ]

    for args, expected_types, expected_disable_opt_rtn in cases:
        configs = AlgorithmHandler.build_configs(args, {})

        assert [type(config).__name__ for config in configs] == expected_types
        assert [config.disable_opt_rtn for config in configs] == expected_disable_opt_rtn


def test_cli_named_rtn_selects_plain_path_without_mutating_args(monkeypatch):
    from argparse import Namespace

    from auto_round.algorithms.registry import get_algorithm_entry
    from auto_round.algorithms.transforms.awq.config import AWQConfig
    from auto_round.cli.algorithms import AlgorithmHandler

    monkeypatch.setattr(get_algorithm_entry("awq"), "config_factory", lambda: AWQConfig(disable_opt_rtn=False))

    args = Namespace(algorithm="rtn,awq", iters=200, disable_opt_rtn=None)
    configs = AlgorithmHandler.build_configs(args, {})

    assert [type(config).__name__ for config in configs] == ["RTNConfig", "AWQConfig"]
    assert configs[0].disable_opt_rtn is True
    assert configs[1].disable_opt_rtn is False
    assert args.disable_opt_rtn is None
