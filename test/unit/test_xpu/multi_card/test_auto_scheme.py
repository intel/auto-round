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
"""AutoScheme search on multiple XPU cards for MX/NV FP4/FP8 and INT4 options."""

import pytest

from auto_round import AutoRound, AutoScheme
from auto_round.auto_scheme.utils import compute_avg_bits_for_model

from ...envs import multi_xpu
from .utils import assert_both_xpus_used, track_xpu_devices

# (option, target avg bits) – targets sit just above the option's native bit width.
SCHEMES = [("MXFP4", 4.5), ("MXFP8", 8.5), ("NVFP4", 4.75), ("NVFP4_E5M3", 4.75), ("INT4", 4.5)]


# device_map keys are matched with re.match against full module names.
@multi_xpu
@pytest.mark.parametrize("device_map", ["auto", "0,1", {".*up_proj": 0, ".*down_proj": 1}], ids=["auto", "str", "dict"])
@pytest.mark.parametrize("option, target_bits", SCHEMES)
def test_auto_scheme_multi_xpu(option, target_bits, device_map, tiny_qwen_model_path, tmp_path, monkeypatch):
    # A per-scheme score cache hit would skip scoring entirely, so isolate it per test.
    monkeypatch.setenv("AR_AUTO_SCHEME_CACHE", str(tmp_path / "auto_scheme_cache"))
    # low_gpu_mem_usage=True (default) consolidates scoring onto the major device; disable it to
    # dispatch the model across the cards in device_map.
    scheme = AutoScheme(avg_bits=target_bits, options=(option, "BF16"), low_gpu_mem_usage=False)
    ar = AutoRound(
        model=tiny_qwen_model_path,
        scheme=scheme,
        iters=0,
        disable_opt_rtn=True,
        # iters=0 + disable_opt_rtn on a model path would otherwise auto-route to single-device model-free.
        disable_model_free=True,
        nsamples=1,
        device_map=device_map,
    )
    with track_xpu_devices() as seen:
        model, _ = ar.quantize()
    # "auto" may legitimately fit the tiny model on one card; explicit maps must use both.
    if device_map != "auto":
        assert_both_xpus_used(seen, f"AutoScheme {option} with device_map={device_map!r}")
    avg_bits, _ = compute_avg_bits_for_model(model)
    assert avg_bits <= target_bits + 1e-3
