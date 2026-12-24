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
"""Serial vs two-XPU data-parallel parity for each scheme.

Both lanes quantize the same tiny model with the same calibration samples. The
DDP lane pins per-rank draws so the mean of shard means equals the serial batch
mean, so final quantized weights must match bit-exactly.
"""

import pytest
import torch

from ...envs import multi_xpu

SCHEMES = ["MXFP4", "MXFP8", "NVFP4", "NVFP4_E5M3", "INT4"]

_DS = [
    "XPU DDP parity sample with enough tokens for quantization",
    "Another parity sample with a different length padding the batch",
    "Third sample keeps the calibration pool at four entries",
    "Fourth sample completes the pinned draw schedule",
]


class _FixedSampler:
    def __init__(self, draws):
        self._draws = list(draws)
        self._i = 0

    def next_batch(self):
        out = self._draws[self._i]
        self._i += 1
        return out


def _run(model_path, scheme, iters, monkeypatch, world):
    import auto_round.parallel.distributed as distributed
    from auto_round import AutoRound
    from auto_round.parallel.dp import spmd

    def _pinned(nsamples, batch):
        rank = spmd.current_rank()
        if rank is None:
            return _FixedSampler([[0, 1], [2, 3]])
        return _FixedSampler([[0], [2]]) if rank.rank == 0 else _FixedSampler([[1], [3]])

    monkeypatch.setattr(distributed, "make_index_sampler", _pinned)
    ar = AutoRound(
        model_path,
        scheme=scheme,
        iters=iters,
        nsamples=4,
        seqlen=8,
        batch_size=2,
        dataset=list(_DS),
        device_map="0",
        enable_torch_compile=False,
        disable_opt_rtn=iters == 0,
        disable_model_free=True,
        parallel_config={"data_parallel": world},
    )
    engaged = []
    quantize_on_ranks = spmd.quantize_block_on_ranks

    def track_engagement(*args, **kwargs):
        result = quantize_on_ranks(*args, **kwargs)
        engaged.append(result[0])
        return result

    with monkeypatch.context() as scoped:
        scoped.setattr(spmd, "quantize_block_on_ranks", track_engagement)
        model, _ = ar.quantize()
    if world > 1 and iters > 0:
        assert engaged and all(engaged), "the two-XPU run must actually engage DP tuning"

    # Compare every floating tensor of the decoder blocks; untouched params match trivially.
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
        if ".layers." in key and value.is_floating_point()
    }
    assert state, f"no decoder tensors found; keys: {list(model.state_dict())[:20]}"
    return state


@multi_xpu
@pytest.mark.parametrize("iters", [0, 2], ids=["rtn", "signround"])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_serial_vs_ddp_bitexact(scheme, iters, tiny_opt_model_path, monkeypatch):
    serial = _run(tiny_opt_model_path, scheme, iters, monkeypatch, world=1)
    ddp = _run(tiny_opt_model_path, scheme, iters, monkeypatch, world=2)
    assert set(serial) == set(ddp), "decoder tensor sets differ"
    for name in serial:
        assert torch.equal(serial[name], ddp[name]), (
            f"{scheme} {name}: serial vs DDP differ "
            f"(max abs diff {float((serial[name].float() - ddp[name].float()).abs().max())})"
        )
