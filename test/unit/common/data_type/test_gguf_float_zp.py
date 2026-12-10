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
"""The GGUF q4_1/q5_1 fake quantizer must produce exactly what the GGUF export stores."""

import pytest
import torch

from auto_round.data_type.gguf import quant_tensor_asym_float_zp, quant_tensor_asym_float_zp_rtn
from auto_round.export.formats.gguf.packing import ggml_quant

gguf_quants = pytest.importorskip("gguf.quants")
from gguf import GGMLQuantizationType  # noqa: E402


@pytest.mark.parametrize("quant_fn", [quant_tensor_asym_float_zp, quant_tensor_asym_float_zp_rtn])
@pytest.mark.parametrize("qtype, bits", [("q4_1", 4), ("q5_1", 5)])
def test_float_zp_qdq_matches_gguf_export(quant_fn, qtype, bits):
    torch.manual_seed(0)
    weight = torch.randn(16, 256) * 0.02 + 0.005
    qdq, scale, zp = quant_fn(weight.clone(), bits=bits, group_size=32, scale_dtype=torch.float16)
    blocks = qdq.reshape(-1, 32)
    scale = scale.reshape(-1, 1).float()
    packed = ggml_quant(blocks.clone(), qtype, scale=scale, zp=zp.reshape(-1, 1).float(), device="cpu")
    exported = torch.from_numpy(gguf_quants.dequantize(packed, GGMLQuantizationType[qtype.upper()]))
    exported = exported.reshape(blocks.shape)

    # Only the fp16 storage of the block minimum may differ; a different integer level
    # would be off by a whole multiple of the scale.
    assert ((exported - blocks).abs() / scale).max() < 0.05
