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
"""Diffusion cases: transformer (FLUX) and UNet (SDXL) layouts, image compared with the BF16 pipeline."""

from ..framework.cases import Case

CPU, XPU = ("cpu",), ("xpu",)
TINY = (("steps", "2"), ("size", "64"), ("guidance", "3.5"))
SCHNELL = (("steps", "4"), ("size", "512"), ("guidance", "0.0"))
SDXL = (("steps", "20"), ("size", "512"), ("guidance", "5.0"))


def _diff(cid, group, model, ratio, *args, devices, probe, tier="coverage", check="diffusion", compile_=None):
    return Case(
        cid,
        group,
        model,
        args,
        devices=devices,
        tier=tier,
        check=check,
        min_ratio=ratio,
        probe=probe,
        compile=compile_,
        calib=False,
    )


# min_ratio = cosine similarity floor between quantized and BF16 images (same seed/prompt); calibrate after first run.
CASES = [
    _diff(
        "tinyflux-mxfp8-rtn",
        "multimodal_light",
        "tiny_flux",
        0.80,
        "--scheme",
        "MXFP8",
        "--iters",
        "0",
        "--nsamples",
        "8",
        devices=CPU,
        probe=TINY,
        tier="smoke",
    ),
    _diff("flux-mxfp8-rtn", "diffusion", "flux", 0.90, "--scheme", "MXFP8", "--iters", "0", devices=XPU, probe=SCHNELL),
    _diff(
        "flux-w4a16-ar",
        "diffusion",
        "flux",
        0.85,
        "--scheme",
        "W4A16",
        "--iters",
        "200",
        "--nsamples",
        "32",
        "--batch_size",
        "1",
        "--calib_num_inference_steps",
        "4",
        devices=XPU,
        probe=SCHNELL,
    ),
    _diff("sdxl-mxfp8-rtn", "diffusion", "sdxl", 0.90, "--scheme", "MXFP8", "--iters", "0", devices=XPU, probe=SDXL),
    # SVDQuant export targets nunchaku/omni kernels that are not on XPU: artifact checks only.
    _diff(
        "flux-svdquant-omni",
        "diffusion",
        "flux",
        None,
        "--alg",
        "svdquant,rtn",
        "--scheme",
        "MXFP4",
        "--format",
        "svdquant_omni",
        devices=XPU,
        probe=SCHNELL,
        check="none",
    ),
]

ORDER_CHECKS = []
