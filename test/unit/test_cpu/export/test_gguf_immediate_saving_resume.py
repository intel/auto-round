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

"""Tests for GGUF immediate_saving staging and AR_RESUME_DIR support (#2686)."""

import os
from unittest import mock

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from auto_round import AutoRound
from auto_round.utils.resume import ResumeState

gguf = pytest.importorskip("gguf")


@pytest.fixture(scope="module")
def tiny_gguf_qwen2_dir(tmp_path_factory):
    """Build a tiny 2-layer Qwen2 model in tmp_path_factory using real Qwen2 tokenizer."""
    from test.helpers import get_model_path

    model_dir = tmp_path_factory.mktemp("tiny_qwen2_gguf")
    ref_path = get_model_path("Qwen/Qwen2.5-0.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(ref_path)

    torch.manual_seed(0)
    cfg = Qwen2Config.from_pretrained(ref_path)
    cfg.hidden_size = 256
    cfg.intermediate_size = 512
    cfg.num_hidden_layers = 2
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:2]
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.tie_word_embeddings = False
    Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    return str(model_dir)


@pytest.fixture(autouse=True)
def _clean_resume_env():
    prev = os.environ.get("AR_RESUME_DIR")
    yield
    if prev is None:
        os.environ.pop("AR_RESUME_DIR", None)
    else:
        os.environ["AR_RESUME_DIR"] = prev


def _read_gguf_tensors(folder: str) -> dict[str, tuple[int, tuple[int, ...], bytes]]:
    gguf_files = [f for f in os.listdir(folder) if f.endswith(".gguf")]
    assert len(gguf_files) == 1, f"Expected exactly 1 .gguf file in {folder}, got {os.listdir(folder)}"
    reader = gguf.GGUFReader(os.path.join(folder, gguf_files[0]))
    return {
        t.name: (int(t.tensor_type), tuple(int(x) for x in t.shape), np.array(t.data, copy=True).tobytes())
        for t in reader.tensors
    }


@pytest.fixture(scope="module")
def fixed_calib_loader():
    torch.manual_seed(123)
    samples = [{"input_ids": torch.randint(1, 200, (1, 10))} for _ in range(6)]
    return torch.utils.data.DataLoader(samples, batch_size=None)


@pytest.fixture(scope="module")
def eager_q2k_reference_tensors(tiny_gguf_qwen2_dir, fixed_calib_loader, tmp_path_factory):
    eager_out = str(tmp_path_factory.mktemp("eager_q2k_ref"))
    ar_eager = AutoRound(
        model=tiny_gguf_qwen2_dir,
        scheme="gguf:q2_k_s",
        iters=3,
        nsamples=6,
        batch_size=2,
        seqlen=10,
        dataset=fixed_calib_loader,
        seed=42,
        low_cpu_mem_usage=False,
    )
    _, eager_folder = ar_eager.quantize_and_save(output_dir=eager_out, format="gguf:q2_k_s")
    assert ar_eager.compress_context.is_immediate_saving is False
    return _read_gguf_tensors(eager_folder)


class TestGGUFImmediateSavingAndResume:
    def test_gguf_enables_immediate_saving_by_default_and_matches_eager(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, eager_q2k_reference_tensors, tmp_path
    ):
        stream_out = str(tmp_path / "stream_out")
        ar_stream = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=3,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        _, stream_folder = ar_stream.quantize_and_save(output_dir=stream_out, format="gguf:q2_k_s")

        assert ar_stream.compress_context.is_immediate_saving is True
        assert ar_stream.compress_context.is_immediate_packing is False
        assert not os.path.exists(os.path.join(stream_folder, ".gguf_staging"))
        assert os.listdir(stream_folder) == [f for f in os.listdir(stream_folder) if f.endswith(".gguf")]

        stream_tensors = _read_gguf_tensors(stream_folder)
        assert eager_q2k_reference_tensors.keys() == stream_tensors.keys()
        for name in eager_q2k_reference_tensors:
            assert stream_tensors[name] == eager_q2k_reference_tensors[name], f"Mismatch on GGUF tensor {name}"

    def test_gguf_rtn_zero_shot_immediate_saving_matches_eager(self, tiny_gguf_qwen2_dir, tmp_path):
        eager_out = str(tmp_path / "rtn_eager")
        ar_eager = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q4_k_m",
            iters=0,
            disable_opt_rtn=True,
            low_cpu_mem_usage=False,
        )
        _, eager_folder = ar_eager.quantize_and_save(output_dir=eager_out, format="gguf:q4_k_m")

        stream_out = str(tmp_path / "rtn_stream")
        ar_stream = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q4_k_m",
            iters=0,
            disable_opt_rtn=True,
        )
        _, stream_folder = ar_stream.quantize_and_save(output_dir=stream_out, format="gguf:q4_k_m")

        assert ar_stream.compress_context.is_immediate_saving is True
        assert not os.path.exists(os.path.join(stream_folder, ".gguf_staging"))

        eager_tensors = _read_gguf_tensors(eager_folder)
        stream_tensors = _read_gguf_tensors(stream_folder)
        assert eager_tensors == stream_tensors

    def test_gguf_resume_mid_tuning_skips_completed_blocks(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, eager_q2k_reference_tensors, tmp_path
    ):
        resume_dir = str(tmp_path / "resume_mid")
        out_dir = str(tmp_path / "out_mid")
        os.environ["AR_RESUME_DIR"] = resume_dir

        original_mark_block_done = ResumeState.mark_block_done
        crashed_after = []

        def crash_after_block_0(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            crashed_after.append(block_name)
            if len(crashed_after) == 1:
                raise RuntimeError("simulated mid-tuning crash")

        with (
            mock.patch.object(ResumeState, "mark_block_done", crash_after_block_0),
            pytest.raises(RuntimeError, match="simulated mid-tuning crash"),
        ):
            ar1 = AutoRound(
                model=tiny_gguf_qwen2_dir,
                scheme="gguf:q2_k_s",
                iters=3,
                nsamples=6,
                batch_size=2,
                seqlen=10,
                dataset=fixed_calib_loader,
                seed=42,
            )
            ar1.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert crashed_after == ["model.layers.0"]

        retuned_blocks = []

        def track_block(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            retuned_blocks.append(block_name)

        with mock.patch.object(ResumeState, "mark_block_done", track_block):
            ar2 = AutoRound(
                model=tiny_gguf_qwen2_dir,
                scheme="gguf:q2_k_s",
                iters=3,
                nsamples=6,
                batch_size=2,
                seqlen=10,
                dataset=fixed_calib_loader,
                seed=42,
            )
            _, folder = ar2.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert retuned_blocks == ["model.layers.1"]
        assert not os.path.exists(os.path.join(folder, ".gguf_staging"))
        assert not os.path.exists(os.path.join(resume_dir, "group_0", "resume_manifest.json"))
        tensors = _read_gguf_tensors(folder)
        for name in eager_q2k_reference_tensors:
            assert tensors[name] == eager_q2k_reference_tensors[name], f"Mismatch after mid-tuning resume on {name}"

    def test_gguf_staging_discards_stale_blocks_when_scheme_changes(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, eager_q2k_reference_tensors, tmp_path
    ):
        resume_dir = str(tmp_path / "resume_stale")
        out_dir = str(tmp_path / "out_stale")
        os.environ["AR_RESUME_DIR"] = resume_dir

        original_mark_block_done = ResumeState.mark_block_done
        crashed_after = []

        def crash_after_block_0(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            crashed_after.append(block_name)
            if len(crashed_after) == 1:
                raise RuntimeError("crash during q4_k_m run")

        # First run stages blocks under scheme=gguf:q4_k_m into <out>/...-gguf/.gguf_staging
        with (
            mock.patch.object(ResumeState, "mark_block_done", crash_after_block_0),
            pytest.raises(RuntimeError, match="crash during q4_k_m run"),
        ):
            ar_old = AutoRound(
                model=tiny_gguf_qwen2_dir,
                scheme="gguf:q4_k_m",
                iters=2,
                nsamples=6,
                batch_size=2,
                seqlen=10,
                dataset=fixed_calib_loader,
                seed=42,
            )
            ar_old.quantize_and_save(output_dir=out_dir, format="gguf:q4_k_m")

        # Second run reuses the same resume_dir and out_dir with a DIFFERENT scheme (gguf:q2_k_s).
        # Stale q4_k_m staged files must be discarded rather than adopted or prematurely clearing blocks.
        ar_new = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=3,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        _, folder = ar_new.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")
        tensors = _read_gguf_tensors(folder)
        for name in eager_q2k_reference_tensors:
            assert tensors[name] == eager_q2k_reference_tensors[name], f"Stale staging leaked into {name}"

    def test_gguf_resume_after_all_blocks_done_crash_during_export(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, eager_q2k_reference_tensors, tmp_path
    ):
        from auto_round.export.formats.gguf import convert as gguf_convert

        resume_dir = str(tmp_path / "resume_end")
        out_dir = str(tmp_path / "out_end")
        os.environ["AR_RESUME_DIR"] = resume_dir

        with (
            mock.patch.object(gguf_convert, "ggml_quant", side_effect=RuntimeError("simulated export OOM")),
            pytest.raises(RuntimeError, match="simulated export OOM"),
        ):
            ar1 = AutoRound(
                model=tiny_gguf_qwen2_dir,
                scheme="gguf:q2_k_s",
                iters=3,
                nsamples=6,
                batch_size=2,
                seqlen=10,
                dataset=fixed_calib_loader,
                seed=42,
            )
            ar1.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        manifest = os.path.join(resume_dir, "group_0", "resume_manifest.json")
        assert os.path.isfile(manifest), "manifest must survive an export crash for GGUF"

        original_mark_block_done = ResumeState.mark_block_done
        retuned_blocks = []

        def track_block(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            retuned_blocks.append(block_name)

        with mock.patch.object(ResumeState, "mark_block_done", track_block):
            ar2 = AutoRound(
                model=tiny_gguf_qwen2_dir,
                scheme="gguf:q2_k_s",
                iters=3,
                nsamples=6,
                batch_size=2,
                seqlen=10,
                dataset=fixed_calib_loader,
                seed=42,
            )
            _, folder = ar2.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert retuned_blocks == [], "no blocks should be re-tuned after export crash"
        assert not os.path.exists(os.path.join(folder, ".gguf_staging"))
        assert not os.path.exists(manifest)
        tensors = _read_gguf_tensors(folder)
        for name in eager_q2k_reference_tensors:
            assert tensors[name] == eager_q2k_reference_tensors[name], f"Mismatch after export-crash resume on {name}"

    def test_gguf_export_failure_without_resume_cleans_staging_and_truncated_gguf(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, tmp_path
    ):
        import errno

        out_dir = str(tmp_path / "out_export_fail")

        def failing_write_tensors(self, *args, **kwargs):
            if hasattr(self, "fout") and self.fout:
                self.fout[0].write(b"\x00" * 1024)
                self.fout[0].flush()
            raise OSError(errno.ENOSPC, "No space left on device")

        ar = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=0,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        with (
            mock.patch.object(gguf.GGUFWriter, "write_tensors_to_file", failing_write_tensors),
            pytest.raises(OSError) as exc_info,
        ):
            ar.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert exc_info.value.errno == errno.ENOSPC
        assert not list(tmp_path.glob("out_export_fail/**/.gguf_staging"))
        assert not list(tmp_path.glob("out_export_fail/**/*.gguf"))

    def test_gguf_mid_tuning_failure_without_resume_cleans_staging(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, tmp_path
    ):
        from auto_round.export.formats.gguf.staging import GGUFStagingWriter

        out_dir = str(tmp_path / "out_mid_fail")
        orig_stage = GGUFStagingWriter._stage_module
        calls = {"n": 0}

        def fail_second_stage(self, mod_name):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("mid-tuning crash")
            return orig_stage(self, mod_name)

        ar = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=0,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        with (
            mock.patch.object(GGUFStagingWriter, "_stage_module", fail_second_stage),
            pytest.raises(RuntimeError, match="mid-tuning crash"),
        ):
            ar.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert not list(tmp_path.glob("out_mid_fail/**/.gguf_staging"))

    def test_gguf_mid_run_disk_depletion_still_produces_complete_gguf(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, eager_q2k_reference_tensors, tmp_path
    ):
        from auto_round.utils.offload import OffloadManager

        out_dir = str(tmp_path / "out_disk_deplete")
        calls = {"n": 0}

        def check_once_then_false(self, model, names):
            calls["n"] += 1
            return calls["n"] <= 1

        ar = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=3,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        with mock.patch.object(OffloadManager, "_check_disk_space", check_once_then_false):
            _, folder = ar.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        tensors = _read_gguf_tensors(folder)
        assert set(tensors.keys()) == set(eager_q2k_reference_tensors.keys())
        for name in eager_q2k_reference_tensors:
            assert tensors[name] == eager_q2k_reference_tensors[name], f"Corrupted tensor after disk depletion: {name}"

    def test_gguf_upfront_disk_space_budget_fails_before_tuning(
        self, tiny_gguf_qwen2_dir, fixed_calib_loader, tmp_path
    ):
        import errno
        import shutil
        from collections import namedtuple

        Usage = namedtuple("usage", ["total", "used", "free"])
        out_dir = str(tmp_path / "out_tiny_disk")
        ar = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=0,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        with (
            mock.patch.object(shutil, "disk_usage", return_value=Usage(1024, 1000, 24)),
            mock.patch.object(ar, "quantize", side_effect=AssertionError("quantize must not start when disk is full")),
            pytest.raises(OSError, match="Insufficient disk space") as exc_info,
        ):
            ar.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert exc_info.value.errno == errno.ENOSPC

    def test_gguf_staging_index_records_lifecycle_metadata(self, tiny_gguf_qwen2_dir, fixed_calib_loader, tmp_path):
        import json

        from auto_round.export.formats.gguf.staging import GGUFStagingWriter

        out_dir = str(tmp_path / "out_meta")
        seen_index = {}
        orig_persist = GGUFStagingWriter._persist_index

        def capture_index(self):
            orig_persist(self)
            seen_index.update(json.loads(self._index_path.read_text(encoding="utf-8")))

        ar = AutoRound(
            model=tiny_gguf_qwen2_dir,
            scheme="gguf:q2_k_s",
            iters=0,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=fixed_calib_loader,
            seed=42,
        )
        with mock.patch.object(GGUFStagingWriter, "_persist_index", capture_index):
            ar.quantize_and_save(output_dir=out_dir, format="gguf:q2_k_s")

        assert seen_index.get("created_at")
        assert seen_index["pid"] == os.getpid()
        assert seen_index["model_id"] == tiny_gguf_qwen2_dir
        assert seen_index["resumable"] is False
        assert "model.layers.0" in seen_index["modules"]
