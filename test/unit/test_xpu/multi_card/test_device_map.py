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
"""Multi-XPU device_map quantization across MX/NV FP4/FP8 and INT4.

Covers the tuning, opt-RTN and plain RTN paths, plus FP8 KV cache
and FP8 SDPA (static attention) quantization.
"""

import pytest
from transformers import AutoConfig, AutoTokenizer
from transformers.models.opt.modeling_opt import OPTForCausalLM

from auto_round import AutoRound

from ...envs import multi_xpu
from .utils import assert_both_xpus_used, track_xpu_devices

SCHEMES = ["MXFP4", "MXFP8", "NVFP4", "NVFP4_E5M3", "INT4"]
ATTN_CASES = [
    pytest.param(None, None, id="weight_only"),
    pytest.param("fp8", None, id="fp8_kv_cache"),
    pytest.param(None, "fp8", id="fp8_sdpa"),
]
STR_DEVICE_MAP = "0,1"
DICT_DEVICE_MAP = {".*q_proj": "xpu:0", ".*k_proj": "xpu:1", ".*v_proj": 1, ".*fc1": "1"}
DEVICE_MAPS = [pytest.param(STR_DEVICE_MAP, id="str"), pytest.param(DICT_DEVICE_MAP, id="dict")]
# Plain RTN (iters=0 + disable_opt_rtn) would otherwise auto-route to model-free, hence disable_model_free.
CALIB_DATA = [
    "Multi XPU calibration sample with enough tokens for quantization",
    "Another calibration sample with a different length padding the batch",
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


def _check_packed(compressed_model, scheme, static_kv_dtype, static_attention_dtype):
    attn = compressed_model.model.decoder.layers[0].self_attn
    # Packed scale attribute names differ between FP (weight_scale) and INT (scales) exports.
    assert hasattr(attn.q_proj, "weight_scale") or hasattr(attn.q_proj, "scales"), f"q_proj not packed for {scheme}"
    qcfg = compressed_model.config.quantization_config
    if static_kv_dtype == "fp8":
        assert qcfg["static_kv_dtype"] == "fp8"
    if static_attention_dtype == "fp8":
        assert qcfg["static_attention_dtype"] == "fp8"
        assert getattr(attn, "q_scale", None) is not None, f"Missing q_scale for FP8 SDPA with {scheme}"
    if static_kv_dtype or static_attention_dtype:
        assert attn.k_scale is not None and attn.v_scale is not None


def _quantize(algorithm, scheme, static_kv_dtype, static_attention_dtype, device_map, model_path, tmp_path):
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
    with track_xpu_devices() as seen:
        compressed_model, _ = autoround.quantize_and_save(output_dir=str(tmp_path), format="auto_round")
    _check_packed(compressed_model, scheme, static_kv_dtype, static_attention_dtype)
    # Plain weight-only RTN quantizes without a forward pass, so there is no placement to observe.
    if algorithm != "rtn" or static_kv_dtype or static_attention_dtype:
        assert_both_xpus_used(seen, f"{algorithm} with device_map={device_map!r}")


@multi_xpu
@pytest.mark.parametrize("device_map", DEVICE_MAPS)
@pytest.mark.parametrize("static_kv_dtype, static_attention_dtype", ATTN_CASES)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_device_map_tune(scheme, static_kv_dtype, static_attention_dtype, device_map, tiny_opt_model_path, tmp_path):
    _quantize("tune", scheme, static_kv_dtype, static_attention_dtype, device_map, tiny_opt_model_path, tmp_path)


@multi_xpu
@pytest.mark.parametrize("algorithm", ["opt_rtn", "rtn"])
@pytest.mark.parametrize("static_kv_dtype, static_attention_dtype", ATTN_CASES)
@pytest.mark.parametrize("scheme", SCHEMES)
def test_device_map_rtn(algorithm, scheme, static_kv_dtype, static_attention_dtype, tiny_opt_model_path, tmp_path):
    _quantize(
        algorithm, scheme, static_kv_dtype, static_attention_dtype, DICT_DEVICE_MAP, tiny_opt_model_path, tmp_path
    )
