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
"""Helpers shared by the multi-XPU tests."""

import contextlib

import torch


@contextlib.contextmanager
def track_xpu_devices():
    """Yield a set filled with the XPU indices seen by ``F.linear`` inputs and weights.

    Quantized weights are offloaded once quantization finishes, so placement must be
    observed while the work actually runs rather than inspected afterwards.
    """
    seen = set()
    original_linear = torch.nn.functional.linear

    def recording_linear(input, weight, bias=None):
        for tensor in (input, weight):
            if isinstance(tensor, torch.Tensor) and tensor.device.type == "xpu":
                seen.add(tensor.device.index)
        return original_linear(input, weight, bias)

    torch.nn.functional.linear = recording_linear
    try:
        yield seen
    finally:
        torch.nn.functional.linear = original_linear


def assert_both_xpus_used(seen, context):
    assert seen == {0, 1}, f"linear ops ran on xpu {sorted(seen)}, expected both cards for {context}"
