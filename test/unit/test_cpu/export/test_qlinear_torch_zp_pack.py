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
"""Unit tests for vectorized QuantLinear packing in qlinear_torch_zp."""

import math
import warnings

import pytest
import torch
import torch.nn as nn
import transformers

from auto_round_extension.torch.qlinear_torch_zp import QuantLinear


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize(
    ("in_f", "out_f", "group_size"),
    [
        (128, 64, 64),
        (128, 64, -1),
        (160, 64, 128),  # in_features not divisible by group_size
    ],
)
@pytest.mark.parametrize("use_tensor_zp", [False, True])
def test_pack_roundtrip_shapes_and_no_input_mutation(bits, in_f, out_f, group_size, use_tensor_zp):
    torch.manual_seed(0)
    maxq = (1 << bits) - 1
    eff_gs = in_f if group_size == -1 else group_size
    n_groups = math.ceil(in_f / eff_gs)

    linear = nn.Linear(in_f, out_f, bias=True)
    # Include saturated extremes (0 and maxq in every packed slot, including bit 31).
    levels = torch.randint(0, maxq + 1, (out_f, in_f), dtype=torch.int32)
    levels[0, :] = maxq
    levels[1, :] = 0
    scales = (torch.rand(out_f, n_groups) * 0.02 + 0.01).half()
    if use_tensor_zp:
        zeros = torch.randint(1, maxq + 1, (out_f, n_groups), dtype=torch.int32)
        z_cols = zeros.repeat_interleave(eff_gs, 1)[:, :in_f].half()
    else:
        zeros = 1 << (bits - 1)
        z_cols = float(zeros)

    s_cols = scales.repeat_interleave(eff_gs, 1)[:, :in_f]
    linear.weight.data = ((levels.half() - z_cols) * s_cols).half()

    w_snap = linear.weight.data.clone()
    s_snap = scales.clone()
    z_snap = zeros.clone() if use_tensor_zp else zeros

    qlayer = QuantLinear(bits, group_size, in_f, out_f, bias=True, g_idx=(in_f % eff_gs != 0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qlayer.pack(linear, scales, zeros, None, device="cpu")

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert not user_warnings, f"Unexpected UserWarning during pack: {user_warnings}"

    assert torch.equal(linear.weight.data, w_snap)
    assert torch.equal(scales, s_snap)
    if use_tensor_zp:
        assert torch.equal(zeros, z_snap)

    dequant = qlayer._dequantize()
    expected = (s_cols * (levels.half() - z_cols)).t()
    assert torch.equal(dequant, expected)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_pack_mixed_dtype_promotion_and_module_types(bits):
    torch.manual_seed(1)
    maxq = (1 << bits) - 1
    in_f, out_f, gs = 64, 32, 32

    # Mixed fp16 weight/scale + fp32 tensor zeros must promote before rounding.
    linear = nn.Linear(in_f, out_f, bias=False)
    linear.weight.data = (torch.randn(out_f, in_f) * 0.05).half()
    scales = (torch.rand(out_f, in_f // gs) * 0.02 + 0.01).half()
    zeros_fp32 = torch.randint(1, maxq + 1, (out_f, in_f // gs)).float()

    qlayer = QuantLinear(bits, gs, in_f, out_f, bias=False)
    qlayer.pack(linear, scales, zeros_fp32, None, device="cpu")
    expected_levels = torch.round(
        linear.weight.data / scales.repeat_interleave(gs, 1) + zeros_fp32.repeat_interleave(gs, 1)
    ).clamp_(0, maxq)
    expected_w = (
        scales.repeat_interleave(gs, 1) * (expected_levels.half() - zeros_fp32.repeat_interleave(gs, 1).half())
    ).t()
    assert torch.equal(qlayer._dequantize(), expected_w)

    # Conv2d, Conv1D and a non-contiguous Linear holding the same weight must pack to the same bytes.
    weight = linear.weight.data
    conv2d = nn.Conv2d(16, out_f, kernel_size=2, bias=False)
    conv2d.weight.data = weight.reshape(out_f, 16, 2, 2)
    conv1d = transformers.pytorch_utils.Conv1D(nf=out_f, nx=in_f)
    conv1d.weight.data = weight.t().contiguous()
    linear_nc = nn.Linear(in_f, out_f, bias=False)
    linear_nc.weight.data = weight.t().contiguous().t()
    assert not linear_nc.weight.data.is_contiguous()
    for mod in (conv2d, conv1d, linear_nc):
        q = QuantLinear(bits, gs, in_f, out_f, bias=False)
        q.pack(mod, scales, zeros_fp32, None, device="cpu")
        for name in ("qweight", "qzeros", "scales"):
            assert torch.equal(getattr(q, name), getattr(qlayer, name)), f"{type(mod).__name__} {name}"


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("in_f", [48, 100])
def test_pack_rejects_in_features_not_multiple_of_32(bits, in_f):
    # Packing whole blocks of 32 would silently drop the trailing in_f % 32 columns.
    qlayer = QuantLinear(bits, -1, in_f, 32, bias=False)
    with pytest.raises(ValueError, match="multiple of 32"):
        qlayer.pack(nn.Linear(in_f, 32, bias=False), torch.ones(32, 1), 1 << (bits - 1), None, device="cpu")
