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
"""Diffusion (FLUX) tuning spread over two XPU cards."""

import re

import pytest

from auto_round import AutoRound

from ...envs import multi_xpu
from .utils import assert_both_xpus_used, track_xpu_devices

SCHEMES = ["MXFP4", "MXFP8", "NVFP4", "NVFP4_E5M3", "INT4"]


@multi_xpu
@pytest.mark.parametrize("scheme", SCHEMES)
def test_diffusion_tune_on_multi_xpu(scheme, tiny_flux_model_path, tmp_path):
    from diffusers import AutoPipelineForText2Image

    pipe = AutoPipelineForText2Image.from_pretrained(tiny_flux_model_path)
    model = pipe.transformer
    model.transformer_blocks = model.transformer_blocks[:2]
    model.single_transformer_blocks = model.single_transformer_blocks[:2]

    # Only tune the first block of each stack to keep the PR job short.
    layer_config = {}
    for name, module in model.named_modules():
        if module.__class__.__name__ != "Linear":
            continue
        match = re.search(r"blocks\.(\d+)", name)
        if match and int(match.group(1)) > 0:
            layer_config[name] = {"bits": 16, "act_bits": 16}

    autoround = AutoRound(
        pipe,
        tokenizer=None,
        scheme=scheme,
        iters=1,
        nsamples=1,
        calib_num_inference_steps=2,
        layer_config=layer_config,
        dataset="coco2014",
        device_map="0,1",
    )
    with track_xpu_devices() as seen:
        autoround.quantize_and_save(str(tmp_path))
    assert_both_xpus_used(seen, f"diffusion {scheme} with device_map='0,1'")
