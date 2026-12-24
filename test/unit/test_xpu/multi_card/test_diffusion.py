"""Diffusion (FLUX) tuning spread over two XPU cards."""

import re

import pytest

from auto_round import AutoRound

from ...envs import multi_xpu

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
    autoround.quantize_and_save(str(tmp_path))
