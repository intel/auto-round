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

from math import ceil

import torch

from auto_round.data_type.utils import calculate_fp8_e4m3_scale
from auto_round.experimental.qmodules.base import QModuleBase
from auto_round.utils import logger

__all__ = ["WeightFP8BlockActFP8DynamicQuantLinear"]


def _qdq_fp8_dynamic_per_group(x: torch.Tensor, group_size: int) -> torch.Tensor:
    """Dynamically quantize-dequantize activations to FP8 E4M3 per token group along the last dim."""
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    orig_shape, orig_dtype = x.shape, x.dtype
    x = x.reshape(-1, orig_shape[-1]).to(torch.float32)
    in_features = x.shape[-1]
    if group_size <= 0 or group_size >= in_features:
        group_size = in_features
    pad_len = ceil(in_features / group_size) * group_size - in_features
    if pad_len:
        x = torch.nn.functional.pad(x, (0, pad_len))
    x = x.view(x.shape[0], -1, group_size)
    scale = calculate_fp8_e4m3_scale(x.abs().amax(dim=-1, keepdim=True))
    x = torch.clamp(x / scale, -fp8_max, fp8_max).to(torch.float8_e4m3fn).to(torch.float32) * scale
    x = x.view(x.shape[0], -1)[:, :in_features]
    return x.reshape(orig_shape).to(orig_dtype)


class WeightFP8BlockActFP8DynamicQuantLinear(QModuleBase):
    """Linear layer for FP8 block-wise weights (e.g. 128x128) with dynamic per-group FP8 activations."""

    fp8_dtype = torch.float8_e4m3fn

    def __init__(
        self,
        in_features: int,
        out_features: int,
        block_size: tuple[int, int] = (128, 128),
        act_group_size: int = 128,
        bias: torch.Tensor | bool | None = None,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = tuple(block_size)
        self.act_group_size = act_group_size
        self.dtype = dtype
        self.weight = torch.nn.Parameter(
            torch.zeros((out_features, in_features), dtype=self.fp8_dtype), requires_grad=False
        )
        if bias is not None and bias is not False:
            if isinstance(bias, bool):
                bias = torch.zeros((out_features,), dtype=dtype)
            self.bias = torch.nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)
        scale_shape = (ceil(out_features / self.block_size[0]), ceil(in_features / self.block_size[1]))
        self.register_buffer("weight_scale_inv", torch.ones(scale_shape, dtype=dtype))

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    def process_weights_after_loading(self, layer: torch.nn.Module):
        pass

    @classmethod
    def from_original(cls, config, original_layer):
        logger.warning_once("FP8 block quantization is still in experimental stage, the inference speed might be slow.")
        act_group_size = config["act_group_size"] if config["act_group_size"] is not None else 0
        with torch.device(original_layer.weight.device):
            return cls(
                in_features=original_layer.in_features,
                out_features=original_layer.out_features,
                block_size=config["group_size"],
                act_group_size=act_group_size,
                bias=original_layer.bias is not None,
                dtype=original_layer.weight.dtype,
            )

    def dequant_weight_online(self) -> torch.Tensor:
        block_m, block_n = self.block_size
        scale = self.weight_scale_inv.to(torch.float32)
        scale = scale.repeat_interleave(block_m, dim=0).repeat_interleave(block_n, dim=1)
        scale = scale[: self.out_features, : self.in_features]
        return (self.weight.to(torch.float32) * scale).to(self.dtype)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qdq_input = _qdq_fp8_dynamic_per_group(x, self.act_group_size)
        weight = self.dequant_weight_online().to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(qdq_input, weight, bias)
