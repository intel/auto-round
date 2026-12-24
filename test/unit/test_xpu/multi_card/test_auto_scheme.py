"""AutoScheme search on multiple XPU cards for MX/NV FP4/FP8 and INT4 options."""

import pytest

from auto_round import AutoRound, AutoScheme
from auto_round.auto_scheme.utils import compute_avg_bits_for_model

from ...envs import multi_xpu

# (option, target avg bits) – targets sit just above the option's native bit width.
SCHEMES = [("MXFP4", 4.5), ("MXFP8", 8.5), ("NVFP4", 4.75), ("NVFP4_E5M3", 4.75), ("INT4", 4.5)]


@multi_xpu
@pytest.mark.parametrize("device_map", ["auto", "0,1", {"up_proj": 0, "down_proj": 1}], ids=["auto", "str", "dict"])
@pytest.mark.parametrize("option, target_bits", SCHEMES)
def test_auto_scheme_multi_xpu(option, target_bits, device_map, tiny_qwen_model_path):
    scheme = AutoScheme(avg_bits=target_bits, options=(option, "BF16"))
    ar = AutoRound(
        model=tiny_qwen_model_path,
        scheme=scheme,
        iters=0,
        disable_opt_rtn=True,
        nsamples=1,
        device_map=device_map,
    )
    model, _ = ar.quantize()
    avg_bits, _ = compute_avg_bits_for_model(model)
    assert avg_bits <= target_bits + 1e-3
