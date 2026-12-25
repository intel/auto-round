# Copyright (c) 2023 Intel Corporation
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

import math
from logging import getLogger

import numpy as np
import torch
import torch.nn as nn
import transformers

from auto_round.utils import get_packing_device
from auto_round.utils.bit_packing import (
    pack_bitstream,
    pack_scalar_zero,
    requires_generic_bit_packing,
    unpack_bitstream,
)

logger = getLogger(__name__)

# Bit-widths this QuantLinear can pack/unpack. 2/4/8 are word-aligned, 3 uses the
# legacy hand-rolled routine, and 5/6/7 go through the generic bit-stream helpers.
SUPPORTED_BITS = (2, 3, 4, 5, 6, 7, 8)

_DEVICE_WF_3BITS_TENSORS = {}
# Constants for FP4 values (E2M1 format)
_wf_3bits = [
    [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 0],
    [0, 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31],
    [0, 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 0],
]


def get_wf_3bits_tensor(device):
    """Get device-specific wf_3bits tensor, creating it if needed."""
    device_str = str(device)
    if device_str not in _DEVICE_WF_3BITS_TENSORS:
        _DEVICE_WF_3BITS_TENSORS[device_str] = torch.tensor(_wf_3bits, dtype=torch.int32, device=device).reshape(
            1, 3, 12
        )
    return _DEVICE_WF_3BITS_TENSORS[device_str]


class GenericBitPackingMixin:
    """Shared 5/6/7-bit packing for the GPTQ-style QuantLinear variants.

    Both ``qlinear_torch`` (raw zero point) and ``qlinear_torch_zp`` (GPTQ's
    ``zp - 1`` convention) produce the same bit layout, differing only by a
    constant offset applied to the zero points.
    """

    def _to_intweight(self, linear, scales, zeros, device):
        """Quantize ``linear.weight`` onto the clamped ``[0, maxq]`` int32 grid."""
        W = linear.weight.data.to(device)
        if type(linear) == nn.Conv2d:
            W = W.flatten(1)
        if type(linear) == transformers.pytorch_utils.Conv1D:
            W = W.t()

        # Clamp into [0, maxq]: the searched (scale, zp) grid may leave
        # round(W/s + zp) outside the level range (the search evaluates
        # the clamped loss). An unclamped value shifts bits into the
        # neighboring packed slot, or wraps in the generic 5/6/7-bit stream,
        # which keeps only the low ``bits`` bits of a level.
        if W.shape[1] % self.group_size == 0:
            n_groups = W.shape[1] // self.group_size
            W_grouped = W.reshape(W.shape[0], n_groups, self.group_size)
            scales_g = scales.to(device)[:, :n_groups].unsqueeze(-1)
            intweight = W_grouped / scales_g
            if isinstance(zeros, torch.Tensor):
                zeros_g = zeros.to(device)[:, :n_groups].unsqueeze(-1)
                if torch.result_type(intweight, zeros_g) == intweight.dtype:
                    intweight.add_(zeros_g)
                else:
                    intweight = intweight + zeros_g
            else:
                if torch.result_type(intweight, zeros) == intweight.dtype:
                    intweight.add_(zeros)
                else:
                    intweight = intweight + zeros
            return intweight.round_().clamp_(0, self.maxq).to(torch.int32).reshape(W.shape)

        repeat_scales = scales.to(device).repeat_interleave(self.group_size, 1)[:, : W.shape[1]]
        intweight = W / repeat_scales
        del repeat_scales
        if isinstance(zeros, torch.Tensor):
            repeat_zeros = zeros.to(device).repeat_interleave(self.group_size, 1)[:, : W.shape[1]]
            if torch.result_type(intweight, repeat_zeros) == intweight.dtype:
                intweight.add_(repeat_zeros)
            else:
                intweight = intweight + repeat_zeros
            del repeat_zeros
        else:
            if torch.result_type(intweight, zeros) == intweight.dtype:
                intweight.add_(zeros)
            else:
                intweight = intweight + zeros
        return intweight.round_().clamp_(0, self.maxq).to(torch.int32)

    def pack_generic_bits(self, linear, scales, zeros, g_idx=None, device=None, zp_offset=0):
        """Pack 5/6/7-bit weights using the generic little-endian bit-stream layout.

        The resulting ``qweight``/``qzeros`` follow exactly the same convention as
        the 2/3/4/8-bit paths (values laid out contiguously over blocks of 32
        along the packed dimension), so downstream kernels -- including humming --
        can consume every bit-width with one code path.

        ``zp_offset`` is ``-1`` for the GPTQ-style "zero point minus one" variant.
        """
        device = get_packing_device(device)
        scales_t = scales.t().contiguous()
        if linear.bias is not None:
            self.bias = linear.bias.clone().half()
        self.scales = scales_t.clone().half()

        intweight = self._to_intweight(linear, scales, zeros, device)
        # (out, in) -> pack along ``in`` -> transpose to the (in*bits/32, out) layout
        self.qweight = pack_bitstream(intweight, self.bits, dim=1).t().contiguous().to("cpu")
        del intweight

        num_zero_words = scales_t.shape[1] * self.bits // 32
        if isinstance(zeros, torch.Tensor):
            # Clamp the stored zero point into [0, maxq] for the same reason
            # the levels are clamped: the (zp - 1) variant maps a valid zp=0
            # to -1, which masks to maxq and dequantizes with maxq + 1.
            zeros = (zeros.t().contiguous().to(device).to(torch.int32) + zp_offset).clamp_(0, self.maxq)
            self.qzeros = pack_bitstream(zeros, self.bits, dim=1).to("cpu")
        else:
            zp = min(max(int(zeros) + zp_offset, 0), self.maxq)
            self.qzeros = pack_scalar_zero(zp, self.bits, num_zero_words, (scales_t.shape[0], num_zero_words)).to("cpu")


class QuantLinear(GenericBitPackingMixin, nn.Module):
    """
    Torch quantized linear layer.
    """

    QUANT_TYPE = "torch"

    def __init__(
        self,
        bits,
        group_size,
        infeatures,
        outfeatures,
        bias,
        trainable=False,
        g_idx=False,
        scale_dtype=torch.float16,
        **kwargs,
    ):
        super().__init__()
        if bits not in SUPPORTED_BITS:
            raise NotImplementedError(f"Only {','.join(map(str, SUPPORTED_BITS))} bits are supported.")
        self.infeatures = infeatures
        self.outfeatures = outfeatures
        self.bits = bits
        self.group_size = group_size if group_size != -1 else infeatures
        self.maxq = 2**self.bits - 1
        self.scale_dtype = scale_dtype

        self.register_buffer(
            "qweight",
            torch.zeros((infeatures // 32 * self.bits, outfeatures), dtype=torch.int32),
        )
        self.register_buffer(
            "qzeros",
            torch.zeros(
                (
                    math.ceil(infeatures / self.group_size),
                    outfeatures // 32 * self.bits,
                ),
                dtype=torch.int32,
            ),
        )
        self.register_buffer(
            "scales",
            torch.zeros(
                (math.ceil(infeatures / self.group_size), outfeatures),
                dtype=self.scale_dtype,
            ),
        )
        if bias:
            self.register_buffer("bias", torch.zeros((outfeatures), dtype=torch.float16))
        else:
            self.bias = None

        if g_idx:
            self.register_buffer(
                "g_idx", torch.tensor([i // self.group_size for i in range(infeatures)], dtype=torch.int32)
            )

        self.trainable = trainable

        # is performed by unpacking the weights and using torch.matmul
        self.use_generic_bit_packing = requires_generic_bit_packing(self.bits)
        if self.use_generic_bit_packing:
            # 5/6/7-bit values straddle int32 word boundaries, so a single shift
            # table cannot describe them; unpacking goes through the generic helper.
            self.wf = None
        elif self.bits in [2, 4, 8]:
            self.wf = torch.tensor(
                list(range(0, 32, self.bits)), dtype=torch.int32, device=self.qweight.device
            ).unsqueeze(0)
        elif self.bits == 3:
            self.wf = get_wf_3bits_tensor(device=self.qweight.device)
        self.dequant_dtype = torch.int16 if self.bits > 7 else torch.int8

    def post_init(self):
        pass

    # @torch.compile() ## cpu side has bug
    def pack_248_bits(self, linear, scales, zeros, g_idx=None, device=None):
        device = get_packing_device(device)
        scales_t = scales.t().contiguous()
        if linear.bias is not None:
            self.bias = linear.bias.clone().half()
        self.scales = scales_t.clone().to(self.scales.dtype)

        W = linear.weight.data.to(device).clone()
        if type(linear) == nn.Conv2d:
            W = W.flatten(1)
        if type(linear) == transformers.pytorch_utils.Conv1D:
            W = W.t()

        repeat_scales = scales.to(device).repeat_interleave(self.group_size, 1)
        if isinstance(zeros, torch.Tensor):
            repeat_zeros = zeros.to(device).repeat_interleave(self.group_size, 1)
            # clamp into [0, maxq]: the searched (scale, zp) grid may leave
            # round(W/s + zp) outside the level range (the search evaluates
            # the clamped loss); an unclamped value shifts bits into the
            # neighboring packed nibble and silently corrupts it.
            intweight = torch.round(W.to(device) / repeat_scales[:, : W.shape[1]] + repeat_zeros[:, : W.shape[1]])
            intweight = intweight.clamp_(0, self.maxq).to(torch.int32)
        else:
            repeat_zeros = zeros
            intweight = torch.round(W.to(device) / repeat_scales[:, : W.shape[1]] + repeat_zeros)
            intweight = intweight.clamp_(0, self.maxq).to(torch.int32)

        del repeat_scales

        intweight = intweight.reshape(-1, intweight.shape[1] // 32 * self.bits, 32 // self.bits)
        order_map = torch.arange(0, 32 // self.bits, device=device) * self.bits
        intweight = intweight.to(torch.int32)
        intweight = intweight << order_map
        intweight = torch.sum(intweight, dim=-1)

        intweight = intweight.t().contiguous().to(torch.int32)
        self.qweight = intweight.to("cpu")

        if isinstance(zeros, torch.Tensor):
            zeros = zeros.t().contiguous().to(device)
            # zeros = zeros.numpy().astype(np.uint32)
            qzeros = torch.zeros((zeros.shape[0], zeros.shape[1] // 32 * self.bits), device=device, dtype=torch.int32)
            i = 0
            col = 0
            shifts = torch.arange(0, (32 // self.bits), device=zeros.device) * self.bits
            while col < qzeros.shape[1]:
                packed_zeros = zeros[:, i : i + (32 // self.bits)].clone().to(dtype=torch.int32)

                shifted = packed_zeros << shifts
                qzeros[:, col] |= shifted.sum(dim=-1)
                i += 32 // self.bits
                col += 1
            self.qzeros = qzeros.cpu()
        else:
            shape = scales_t.shape
            value = 0
            for j in range(32 // self.bits):
                value |= zeros << (self.bits * j)
            qzeros = torch.ones((shape[0], shape[1] // 32 * self.bits), dtype=torch.int32) * value
            self.qzeros = qzeros.cpu()

    # @torch.compile()
    def pack_3bits(self, linear, scales, zeros, g_idx=None, device=None):
        device = get_packing_device(device)
        scales_t = scales.t().contiguous()
        if linear.bias is not None:
            self.bias = linear.bias.clone().half()
        self.scales = scales_t.clone().to(self.scales.dtype)

        W = linear.weight.data.to(device).clone()
        if type(linear) == nn.Conv2d:
            W = W.flatten(1)
        if type(linear) == transformers.pytorch_utils.Conv1D:
            W = W.t()

        repeat_scales = scales.to(device).repeat_interleave(self.group_size, 1)
        if isinstance(zeros, torch.Tensor):
            repeat_zeros = zeros.to(device).repeat_interleave(self.group_size, 1)
            # clamp into [0, maxq] -- see pack_248_bits for why unclamped
            # levels corrupt the neighboring packed nibble
            intweight = torch.round(W.to(device) / repeat_scales[:, : W.shape[1]] + repeat_zeros[:, : W.shape[1]])
            intweight = intweight.clamp_(0, self.maxq).to(torch.int32)
        else:
            repeat_zeros = zeros
            intweight = torch.round(W.to(device) / repeat_scales[:, : W.shape[1]] + repeat_zeros)
            intweight = intweight.clamp_(0, self.maxq).to(torch.int32)

        del repeat_scales

        intweight = intweight.t().contiguous().to(torch.int32)
        i = 0
        row = 0
        qweight = torch.zeros(
            (intweight.shape[0] // 32 * self.bits, intweight.shape[1]), dtype=torch.int32, device=device
        )
        while row < qweight.shape[0]:
            packed_weight = (intweight[i : i + 10]).to(dtype=torch.int32).t()
            shifts = torch.arange(0, 10).to(device) * self.bits
            shifted = packed_weight << shifts
            qweight[row] |= shifted.sum(dim=-1)
            i += 10
            qweight[row] |= intweight[i] << 30
            row += 1
            qweight[row] |= (intweight[i] >> 2) & 1
            i += 1
            packed_weight = (intweight[i : i + 10]).to(dtype=torch.int32).t()
            shifts = torch.arange(0, 10).to(device) * self.bits + 1
            shifted = packed_weight << shifts
            qweight[row] |= shifted.sum(dim=-1)
            i += 10
            qweight[row] |= intweight[i] << 31
            row += 1
            qweight[row] |= (intweight[i] >> 1) & 0x3
            i += 1
            packed_weight = (intweight[i : i + 10]).to(dtype=torch.int32).t()
            shifts = torch.arange(0, 10).to(device) * self.bits + 2
            shifted = packed_weight << shifts
            qweight[row] |= shifted.sum(dim=-1)

            i += 10
            row += 1

        self.qweight = qweight.cpu()

        if isinstance(zeros, torch.Tensor):
            zeros = zeros.t().contiguous().to(device).to(torch.int32)
            # zeros = zeros.numpy().astype(np.uint32)
            qzeros = torch.zeros((zeros.shape[0], zeros.shape[1] // 32 * self.bits), device=device, dtype=torch.int32)
            i = 0
            col = 0
            while col < qzeros.shape[1]:
                packed_zeros = (zeros[:, i : i + 10]).to(dtype=torch.int32)
                shifts = torch.arange(0, 10).to(device) * self.bits
                shifted = packed_zeros << shifts
                qzeros[:, col] = shifted.sum(dim=-1)
                i += 10
                qzeros[:, col] |= zeros[:, i] << 30
                col += 1
                qzeros[:, col] |= (zeros[:, i] >> 2) & 1
                i += 1
                packed_zeros = (zeros[:, i : i + 10]).to(dtype=torch.int32)
                shifts = torch.arange(0, 10).to(device) * self.bits + 1
                shifted = packed_zeros << shifts
                qzeros[:, col] |= shifted.sum(dim=-1)
                i += 10
                qzeros[:, col] |= zeros[:, i] << 31
                col += 1
                qzeros[:, col] |= (zeros[:, i] >> 1) & 0x3
                i += 1
                packed_zeros = (zeros[:, i : i + 10]).to(dtype=torch.int32)
                shifts = torch.arange(0, 10).to(device) * self.bits + 2
                shifted = packed_zeros << shifts
                qzeros[:, col] |= shifted.sum(dim=-1)
                i += 10
                col += 1
            self.qzeros = qzeros.cpu()
        else:
            shape = scales_t.shape[0], scales_t.shape[1] // 32 * self.bits
            qzeros = torch.zeros(shape, dtype=torch.int32)
            zero_val = zeros
            total_cols = shape[1]
            # Precompute shifts for 3-bit packing
            shifts0 = torch.arange(0, 10, dtype=torch.int32) * self.bits
            shifts1 = shifts0 + 1
            shifts2 = shifts0 + 2
            # Compute packed pattern parts
            part0 = (zero_val << shifts0).sum().to(torch.int32) | (zero_val << 30)
            part1 = (zero_val << shifts1).sum().to(torch.int32) | (zero_val << 31) | ((zero_val >> 2) & 1)
            part2 = (zero_val << shifts2).sum().to(torch.int32) | ((zero_val >> 1) & 0x3)
            pattern = torch.tensor([part0, part1, part2], dtype=torch.int32)
            # Tile pattern across all columns
            repeats = (total_cols + 2) // 3
            full_row = pattern.repeat(repeats)[:total_cols]
            # Broadcast across rows
            qzeros[:] = full_row.unsqueeze(0)
            self.qzeros = qzeros.cpu()

    def pack(self, linear, scales, zeros, g_idx=None, device=None):
        if self.bits in [2, 4, 8]:
            return self.pack_248_bits(linear, scales, zeros, g_idx, device)
        elif self.bits in [3]:
            return self.pack_3bits(linear, scales, zeros, g_idx, device)
        elif self.use_generic_bit_packing:
            return self.pack_generic_bits(linear, scales, zeros, g_idx, device)
        else:
            raise ValueError(f"Only {','.join(map(str, SUPPORTED_BITS))} bits are supported.")

    def _dequantize(self) -> torch.Tensor:
        """Dequantize the packed weights into a full ``(in, out)`` weight matrix.

        Shared by :meth:`forward` and by multi-plane layers (e.g. RRQ) that need
        the plain dequantized weights. The result is returned in float and the
        caller casts it to the desired dtype before the matmul.
        """
        if self.use_generic_bit_packing:
            # Generic bit-stream layout: unpack straight into 2-D tensors.
            zeros = unpack_bitstream(self.qzeros, self.bits, dim=1).reshape(self.scales.shape)
            weight = unpack_bitstream(self.qweight, self.bits, dim=0)
        elif self.bits in [2, 4, 8]:
            if self.wf.device != self.qzeros.device:
                self.wf = torch.tensor(
                    list(range(0, 32, self.bits)), dtype=torch.int32, device=self.qzeros.device
                ).unsqueeze(0)
            zeros = torch.bitwise_right_shift(
                torch.unsqueeze(self.qzeros, 2).expand(-1, -1, 32 // self.bits),
                self.wf.unsqueeze(0),
            ).to(self.dequant_dtype)
            zeros = torch.bitwise_and(zeros, self.maxq).reshape(self.scales.shape)

            weight = torch.bitwise_and(
                torch.bitwise_right_shift(
                    torch.unsqueeze(self.qweight, 1).expand(-1, 32 // self.bits, -1),
                    self.wf.unsqueeze(-1),
                ).to(self.dequant_dtype),
                self.maxq,
            )
        elif self.bits == 3:
            if self.wf.device != self.qzeros.device:
                self.wf = get_wf_3bits_tensor(self.qzeros.device)
            zeros = self.qzeros.reshape(self.qzeros.shape[0], self.qzeros.shape[1] // 3, 3, 1).expand(-1, -1, -1, 12)
            zeros = zeros >> self.wf.unsqueeze(0)
            zeros[:, :, 0, 10] = (zeros[:, :, 0, 10] & 0x3) | ((zeros[:, :, 1, 0] << 2) & 0x4)
            zeros[:, :, 1, 11] = (zeros[:, :, 1, 11] & 0x1) | ((zeros[:, :, 2, 0] << 1) & 0x6)
            zeros = zeros & 0x7
            zeros = torch.cat(
                [zeros[:, :, 0, :11], zeros[:, :, 1, 1:12], zeros[:, :, 2, 1:11]],
                dim=2,
            )

            zeros = zeros.reshape(self.scales.shape)

            weight = self.qweight.reshape(self.qweight.shape[0] // 3, 3, 1, self.qweight.shape[1]).expand(
                -1, -1, 12, -1
            )
            weight = (weight >> self.wf.unsqueeze(-1)) & 0x7
            weight[:, 0, 10] = (weight[:, 0, 10] & 0x3) | ((weight[:, 1, 0] << 2) & 0x4)
            weight[:, 1, 11] = (weight[:, 1, 11] & 0x1) | ((weight[:, 2, 0] << 1) & 0x6)
            weight = weight & 0x7
            weight = torch.cat([weight[:, 0, :11], weight[:, 1, 1:12], weight[:, 2, 1:11]], dim=1)

        if weight.dim() == 3:
            weight = weight.reshape(weight.shape[0] * weight.shape[1], weight.shape[2])
        if hasattr(self, "g_idx"):
            num_itr = self.g_idx.shape[0] // self.infeatures
            num_dim = self.outfeatures // num_itr
            weights = []
            for i in range(num_itr):
                scale_i = self.scales[:, i * num_dim : (i + 1) * num_dim]
                weight_i = weight[:, i * num_dim : (i + 1) * num_dim]
                zeros_i = zeros[:, i * num_dim : (i + 1) * num_dim]
                g_idx_i = self.g_idx[i * self.infeatures : (i + 1) * self.infeatures]
                weights.append(scale_i[g_idx_i.long()] * (weight_i - zeros_i[g_idx_i.long()]))
            weights = torch.cat(weights, dim=1)
        else:
            repeat_scales = self.scales.repeat_interleave(self.group_size, dim=0)
            repeat_zeros = zeros.repeat_interleave(self.group_size, dim=0)
            weights = repeat_scales * (weight - repeat_zeros)
        return weights

    def forward(self, x):
        out_shape = x.shape[:-1] + (self.outfeatures,)
        x = x.reshape(-1, x.shape[-1])
        x_dtype = x.dtype

        weights = self._dequantize().to(x_dtype)
        out = torch.matmul(x, weights)
        out = out.to(x_dtype)
        out = out.reshape(out_shape)
        out = (out + self.bias).to(x_dtype) if self.bias is not None else out
        return out


__all__ = ["QuantLinear"]
