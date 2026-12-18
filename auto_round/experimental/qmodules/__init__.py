# Copyright (c) 2025 Intel Corporation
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


from auto_round.experimental.qmodules.mx import (
    MXFP4QuantLinear,
    MXFP8QuantLinear,
    MXINT4QuantLinear,
)

from auto_round.experimental.qmodules.fake import FakeActQuantLinear
from auto_round.experimental.qmodules.nvfp4 import NVFP4QuantLinear
from auto_round.experimental.qmodules.nvfp4_e5m3 import (
    CuteNVFP4E5M3GSQuantLinear,
    CuteNVFP4E5M3QuantLinear,
    NVFP4E5M3GSQuantLinear,
    NVFP4E5M3QuantLinear,
)
from auto_round.experimental.qmodules.fp8_static import WeightFP8ActFP8StaticQuantLinear
from auto_round.experimental.qmodules.fp8_block import WeightFP8BlockActFP8DynamicQuantLinear
