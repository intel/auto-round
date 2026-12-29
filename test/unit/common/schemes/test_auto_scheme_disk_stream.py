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

"""
Unit tests for AutoScheme's disk-streaming mode (AR_DISK_STREAM_MODEL).

Verifies that streaming per-block sensitivity scoring from disk (instead of
fully materializing the checkpoint on CPU RAM up front) produces the same
mixed-bit layer_config as the non-streaming baseline, and that the underlying
materialize/free primitives round-trip correctly.
"""

import json
import os
import shutil

import pytest
import torch

from auto_round import AutoRound, AutoScheme


@pytest.fixture(autouse=True)
def _clean_disk_stream_env():
    # AR_DISK_STREAM_MODEL is read lazily by auto_round.envs; make sure a test
    # that sets it can't leak into whichever test runs next.
    previous = os.environ.get("AR_DISK_STREAM_MODEL")
    yield
    if previous is None:
        os.environ.pop("AR_DISK_STREAM_MODEL", None)
    else:
        os.environ["AR_DISK_STREAM_MODEL"] = previous


def _make_local_calibration_dataset(tmp_path):
    dataset_path = tmp_path / "calibration.json"
    dataset_path.write_text(
        json.dumps(
            [
                "auto round calibration sample keeps each token distinct for scoring",
                "another local calibration dataset keeps scoring token sequence distinct",
            ]
        )
    )
    return str(dataset_path)


class TestAutoSchemeDiskStream:
    @pytest.fixture(autouse=True)
    def setup_save_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AR_AUTO_SCHEME_CACHE", str(tmp_path / "auto_scheme_cache"))
        self.save_dir = str(tmp_path / "saved")
        yield
        shutil.rmtree(self.save_dir, ignore_errors=True)

    def _gen_layer_config(self, model_name, calibration_dataset, target_bits=3.5):
        # iters=1 (the standard tuning loop) rather than iters=0 (RTN): RTN's
        # separate block-materialization path doesn't support disk streaming yet
        # and is unrelated to this PR, which only streams AutoScheme's own
        # sensitivity-scoring pass.
        scheme = AutoScheme(avg_bits=target_bits, options=("W2A16", "W4A16", "BF16"), nsamples=1)
        ar = AutoRound(model=model_name, scheme=scheme, iters=1, nsamples=1, seqlen=8, dataset=calibration_dataset)
        _, layer_config = ar.quantize()
        return {name: cfg["bits"] for name, cfg in layer_config.items() if "bits" in cfg}

    def test_disk_stream_matches_baseline_layer_config(self, micro_opt_model_path, tmp_path):
        """AR_DISK_STREAM_MODEL=1 must select the exact same per-layer bits as the
        non-streaming baseline -- streaming changes *how* weights are loaded during
        scoring, not the scores themselves."""
        calibration_dataset = _make_local_calibration_dataset(tmp_path)
        os.environ.pop("AR_DISK_STREAM_MODEL", None)
        baseline_bits = self._gen_layer_config(micro_opt_model_path, calibration_dataset)

        os.environ["AR_DISK_STREAM_MODEL"] = "1"
        streamed_bits = self._gen_layer_config(micro_opt_model_path, calibration_dataset)

        assert streamed_bits == baseline_bits

    def test_disk_stream_default_off(self):
        """With AR_DISK_STREAM_MODEL unset, behavior must be the unstreamed default."""
        os.environ.pop("AR_DISK_STREAM_MODEL", None)
        from auto_round import envs

        assert envs.AR_DISK_STREAM_MODEL is False


class TestDiskStreamWorkerModelPrep:
    def test_disk_stream_build_unfuses_moe_modules(self, monkeypatch):
        """The disk-stream worker build must structurally unfuse fused MoE experts
        (the regular load pipeline does this via custom replacements; the
        meta-skeleton build skips them, leaving per-expert quant layers
        unresolvable)."""
        import auto_round.auto_scheme.delta_loss as dl

        seen = {}
        sentinel_model, sentinel_tokenizer, sentinel_index = object(), object(), object()

        def _fake_build_meta_model(model_name, trust_remote_code=False):
            return sentinel_model, sentinel_tokenizer, sentinel_index

        def _fake_handle_moe(model):
            seen["model"] = model
            return []

        monkeypatch.setattr("auto_round.utils.disk_stream_util.build_meta_model", _fake_build_meta_model)
        monkeypatch.setattr("auto_round.modeling.fused_moe.replace_modules._handle_moe_modules", _fake_handle_moe)

        model, _tokenizer, _index = dl._load_disk_stream_scheme_worker_model("dummy-model")

        assert model is sentinel_model
        assert seen["model"] is sentinel_model


class TestCalImatrixDiskStream:
    def test_cal_imatrix_routes_disk_index_to_streaming_even_when_low_gpu_false(self, monkeypatch):
        """When disk_index is set, cal_imatrix must route through cal_imatrix_low_gpu
        even if low_gpu_mem_usage=False so meta blocks are materialized on demand."""
        import auto_round.auto_scheme.delta_loss as dl

        called = {}

        def _fake_low_gpu(model, dataloader, major_device, disk_index=None):
            called["model"] = model
            called["major_device"] = major_device
            called["disk_index"] = disk_index

        monkeypatch.setattr(dl, "cal_imatrix_low_gpu", _fake_low_gpu)
        sentinel_model, sentinel_index = object(), object()
        dl.cal_imatrix(sentinel_model, [], "cpu", low_gpu_mem_usage=False, disk_index=sentinel_index)

        assert called["model"] is sentinel_model
        assert called["disk_index"] is sentinel_index

    def test_cal_imatrix_low_gpu_moves_runtime_buffers_to_major_device(self, monkeypatch):
        """When disk_index is used in cal_imatrix_low_gpu, runtime buffers preserved on CPU
        must be moved to major_device before block forward and parked back on CPU afterward."""
        import torch.nn as nn

        import auto_round.auto_scheme.delta_loss as dl

        class _Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(4, 4, bias=False)
                self.proj.weight = nn.Parameter(torch.empty(4, 4, device="meta"))
                self.register_buffer("runtime_scale", torch.ones(4))
                self.seen_buffer_device = None

            def forward(self, x):
                self.seen_buffer_device = self.runtime_scale.device
                return self.proj(x) * self.runtime_scale

        class _ToyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([_Block()])
                self.device = torch.device("cpu")

            def forward(self, x):
                return self.layers[0](x)

        class _FakeIndex:
            def has_tensor(self, name):
                return name == "layers.0.proj.weight"

            def read_tensors(self, names, device="cpu"):
                assert names == ["layers.0.proj.weight"]
                return {"layers.0.proj.weight": torch.ones(4, 4, device=device)}

        model = _ToyModel()
        monkeypatch.setattr(dl, "get_block_names", lambda m, quant_vision=True: [["layers.0"]])
        target_dev = "cuda:0" if torch.cuda.is_available() else "cpu"

        dl.cal_imatrix_low_gpu(model, [{"x": torch.ones(2, 4)}], major_device=target_dev, disk_index=_FakeIndex())

        assert model.layers[0].seen_buffer_device == torch.device(target_dev)
        assert model.layers[0].proj.weight.device.type == "meta"
        assert model.layers[0].runtime_scale.device.type == "cpu"
        assert hasattr(model.layers[0].proj, "imatrix")
