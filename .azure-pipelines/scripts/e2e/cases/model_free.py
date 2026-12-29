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
"""Model-free and low-precision-input cases."""

from ..framework.cases import Case

BOTH = ("cpu", "xpu")

CASES = [
    # Plain RTN with an explicit --format stays on the model-free compressor (compiled RTN kernel).
    Case(
        "qwen2l-rtn-modelfree-implicit",
        "smoke_dense",
        "qwen2l",
        ("--iters", "0", "--disable_opt_rtn", "--format", "auto_round"),
        devices=("xpu",),
        compile="on",
    ),
    Case(
        "qwen2l-rtn-modelfree-implicit",
        "smoke_dense",
        "qwen2l",
        ("--iters", "0", "--disable_opt_rtn", "--format", "auto_round"),
        devices=("cpu",),
    ),
    Case("qwen-modelfree", "smoke_dense", "qwen", ("--model_free", "--scheme", "W4A16"), devices=BOTH, calib=False),
    # FP8-BLOCK input checkpoint re-quantized to W4A16.
    Case("qwenfp8-w4a16-rtn", "smoke_dense", "qwen_fp8", ("--iters", "0", "--disable_opt_rtn"), devices=BOTH),
    Case("qwenfp8-w4a16-ar", "smoke_dense", "qwen_fp8", ("--iters", "50"), devices=BOTH),
]

ORDER_CHECKS = []
