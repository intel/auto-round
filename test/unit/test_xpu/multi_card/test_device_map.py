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
"""Multi-XPU device_map quantization across MX/NV FP4/FP8 and W4A16.

Covers the tuning, opt-RTN and plain RTN paths, plus FP8 KV cache
and FP8 SDPA (static attention) quantization, exported to both the
auto_round and llm_compressor formats.
"""

import json
import os

import pytest
from transformers import AutoConfig, AutoTokenizer
from transformers.models.opt.modeling_opt import OPTForCausalLM

from auto_round import AutoRound

from ...envs import multi_xpu
from .utils import assert_both_xpus_used, track_wrapper_xpu_devices, track_xpu_devices

# W4A16 rather than INT4: INT4 is W4A4, which the auto_round format cannot pack (falls back to fake).
SCHEMES = ["MXFP4", "MXFP8", "NVFP4", "NVFP4_E5M3", "W4A16"]
ATTN_CASES = [
    pytest.param(None, None, id="weight_only"),
    pytest.param("fp8", None, id="fp8_kv_cache"),
    pytest.param(None, "fp8", id="fp8_sdpa"),
]
STR_DEVICE_MAP = "0,1"
DICT_DEVICE_MAP = {".*q_proj": "xpu:0", ".*k_proj": "xpu:1", ".*v_proj": 1, ".*fc1": "1"}
DEVICE_MAPS = [
    pytest.param(STR_DEVICE_MAP, id="str"),
    # TODO: remove this xfail once dict device_map tuning is fixed. Known library bugs:
    # block_forward moves block inputs to the first parameter's card (compressors/utils.py),
    # and WrapperLinear leaves the bias on the original card instead of tuning_device (wrapper.py).
    # strict=True turns an unexpected pass into a failure, as a reminder to drop the mark.
    pytest.param(
        DICT_DEVICE_MAP,
        id="dict",
        marks=pytest.mark.xfail(
            reason="dict device_map tuning mixes cards: block inputs and bias land on the wrong XPU", strict=True
        ),
    ),
]
# Plain RTN (iters=0 + disable_opt_rtn) would otherwise auto-route to model-free, hence disable_model_free.
CALIB_DATA = [
    "Multi XPU calibration sample with enough tokens for quantization",
    "Another calibration sample with a different length padding the batch",
]
FORMATS = ["auto_round", "llm_compressor"]
# Static attention (FP8 KV cache / SDPA) and llm_compressor export only run the MX schemes.
MX_SCHEMES = {"MXFP4", "MXFP8"}
CASES = [
    pytest.param(scheme, kv, attn, fmt, id=f"{scheme}-{case.id}-{fmt}")
    for scheme in SCHEMES
    for case in ATTN_CASES
    for kv, attn in [case.values]
    for fmt in FORMATS
    if scheme in MX_SCHEMES or (kv is None and attn is None and fmt == "auto_round")
]
ALGORITHMS = {
    "tune": {"iters": 1},
    "opt_rtn": {"iters": 0, "disable_opt_rtn": False},
    "rtn": {"iters": 0, "disable_opt_rtn": True},
}


def _one_layer_opt(model_path):
    config = AutoConfig.from_pretrained(model_path)
    config.num_hidden_layers = 1
    return OPTForCausalLM(config), AutoTokenizer.from_pretrained(model_path)


def _check_packed(compressed_model, output_dir, fmt, scheme, static_kv_dtype, static_attention_dtype):
    attn = compressed_model.model.decoder.layers[0].self_attn
    # Packed attribute names differ: FP exports use weight_scale, auto_round INT uses scales,
    # and llm_compressor INT uses weight_packed.
    assert any(
        hasattr(attn.q_proj, name) for name in ("weight_scale", "scales", "weight_packed")
    ), f"q_proj not packed for {scheme} ({fmt})"
    if fmt == "llm_compressor":
        with open(os.path.join(output_dir, "config.json")) as f:
            qcfg = json.load(f)["quantization_config"]
        assert qcfg["quant_method"] == "compressed-tensors"
        if static_kv_dtype or static_attention_dtype:
            assert qcfg["kv_cache_scheme"] is not None
        if static_attention_dtype == "fp8":
            assert qcfg["attention_input_activations"] is not None
    else:
        qcfg = compressed_model.config.quantization_config
        if static_kv_dtype == "fp8":
            assert qcfg["static_kv_dtype"] == "fp8"
        if static_attention_dtype == "fp8":
            assert qcfg["static_attention_dtype"] == "fp8"
    if static_attention_dtype == "fp8":
        assert getattr(attn, "q_scale", None) is not None, f"Missing q_scale for FP8 SDPA with {scheme} ({fmt})"
    if static_kv_dtype or static_attention_dtype:
        assert attn.k_scale is not None and attn.v_scale is not None


def _quantize(algorithm, scheme, static_kv_dtype, static_attention_dtype, device_map, fmt, model_path, tmp_path):
    model, tokenizer = _one_layer_opt(model_path)
    autoround = AutoRound(
        model,
        tokenizer,
        scheme=scheme,
        **ALGORITHMS[algorithm],
        disable_model_free=True,
        dataset=list(CALIB_DATA),
        nsamples=2,
        seqlen=8,
        device_map=device_map,
        static_kv_dtype=static_kv_dtype,
        static_attention_dtype=static_attention_dtype,
    )
    # Tuning places layers through F.linear forwards; RTN quantizes weights without them.
    tracker = track_xpu_devices if algorithm == "tune" else track_wrapper_xpu_devices
    with tracker() as seen:
        compressed_model, output_dir = autoround.quantize_and_save(output_dir=str(tmp_path), format=fmt)
    _check_packed(compressed_model, output_dir, fmt, scheme, static_kv_dtype, static_attention_dtype)
    assert_both_xpus_used(seen, f"{algorithm} with device_map={device_map!r}")


@multi_xpu
@pytest.mark.parametrize("device_map", DEVICE_MAPS)
@pytest.mark.parametrize("scheme, static_kv_dtype, static_attention_dtype, fmt", CASES)
def test_device_map_tune(
    scheme, static_kv_dtype, static_attention_dtype, device_map, fmt, tiny_opt_model_path, tmp_path
):
    _quantize("tune", scheme, static_kv_dtype, static_attention_dtype, device_map, fmt, tiny_opt_model_path, tmp_path)


@multi_xpu
@pytest.mark.parametrize("algorithm", ["opt_rtn", "rtn"])
@pytest.mark.parametrize("scheme, static_kv_dtype, static_attention_dtype, fmt", CASES)
def test_device_map_rtn(algorithm, scheme, static_kv_dtype, static_attention_dtype, fmt, tiny_opt_model_path, tmp_path):
    _quantize(
        algorithm, scheme, static_kv_dtype, static_attention_dtype, DICT_DEVICE_MAP, fmt, tiny_opt_model_path, tmp_path
    )
