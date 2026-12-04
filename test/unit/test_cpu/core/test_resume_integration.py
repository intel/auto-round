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
Integration test for AR_RESUME_DIR: simulates a crash partway through the
tuning loop and verifies a fresh AutoRound run against the same resume
directory picks up from the first not-yet-completed block instead of
restarting from block 0.
"""

import os
from unittest import mock

import pytest
import torch

from auto_round import AutoRound
from auto_round.utils.resume import ResumeState


@pytest.fixture(autouse=True)
def _clean_resume_env():
    previous_resume_dir = os.environ.get("AR_RESUME_DIR")
    previous_disk_stream = os.environ.get("AR_DISK_STREAM_MODEL")
    yield
    for key, previous in (("AR_RESUME_DIR", previous_resume_dir), ("AR_DISK_STREAM_MODEL", previous_disk_stream)):
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


class TestResumeIntegration:
    def test_resume_skips_already_completed_blocks(self, tiny_opt_model_path, tmp_path):
        resume_dir = str(tmp_path / "resume")
        # AR_DISK_STREAM_MODEL keeps low_cpu_mem_usage active for this plain
        # dense (non-MoE) model -- without it, DataDrivenCompressor.quantize()
        # silently disables low_cpu_mem_usage, and a resumed process's
        # in-memory model would have meta/empty weights for blocks completed
        # by the prior (crashed) process.
        os.environ["AR_RESUME_DIR"] = resume_dir
        os.environ["AR_DISK_STREAM_MODEL"] = "1"

        original_mark_block_done = ResumeState.mark_block_done
        crashed_after = []

        def crash_after_first_block(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            crashed_after.append(block_name)
            if len(crashed_after) == 1:
                raise RuntimeError("simulated crash")

        with (
            mock.patch.object(ResumeState, "mark_block_done", crash_after_first_block),
            pytest.raises(RuntimeError, match="simulated crash"),
        ):
            ar = AutoRound(model=tiny_opt_model_path, scheme="W4A16", iters=1, nsamples=1)
            ar.quantize()

        assert crashed_after == ["model.decoder.layers.0"]

        processed_on_resume = []

        def track_block(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            processed_on_resume.append(block_name)

        with mock.patch.object(ResumeState, "mark_block_done", track_block):
            ar = AutoRound(model=tiny_opt_model_path, scheme="W4A16", iters=1, nsamples=1)
            _, layer_config = ar.quantize()

        # Only the block that never completed before the crash should be
        # (re-)processed -- block 0's already-durable result must be reused,
        # not redone.
        assert processed_on_resume == ["model.decoder.layers.1"]

        # The final layer_config still covers every quantized layer in both
        # blocks, proving the resumed run produced a complete result.
        quantized_layers = {name for name, cfg in layer_config.items() if "bits" in cfg}
        assert any(name.startswith("model.decoder.layers.0.") for name in quantized_layers)
        assert any(name.startswith("model.decoder.layers.1.") for name in quantized_layers)

    def test_resume_after_all_blocks_completed_crashed_in_export(self, tiny_opt_model_path, dataloader, tmp_path):
        from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

        # Build a 3 MB untied 2-layer Qwen2 in tmp_path so quant_lm_head=True
        # also exercises restoring _lm_head_chain_tail when all blocks skip.
        untied_model_dir = str(tmp_path / "tiny_untied_qwen2")
        cfg = Qwen2Config(
            vocab_size=512,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=False,
        )
        Qwen2ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(untied_model_dir)
        AutoTokenizer.from_pretrained(tiny_opt_model_path).save_pretrained(untied_model_dir)

        resume_dir = str(tmp_path / "resume_export_crash")
        out_dir = str(tmp_path / "out")
        os.environ["AR_RESUME_DIR"] = resume_dir

        ar1 = AutoRound(
            model=untied_model_dir,
            scheme="W4A16",
            iters=1,
            nsamples=2,
            seqlen=10,
            dataset=dataloader,
            quant_lm_head=True,
        )
        with (
            mock.patch.object(ar1, "save_quantized", side_effect=RuntimeError("simulated export crash")),
            pytest.raises(RuntimeError, match="simulated export crash"),
        ):
            ar1.quantize_and_save(output_dir=out_dir, format="auto_round")

        manifest = tmp_path / "resume_export_crash" / "group_0" / "resume_manifest.json"
        assert manifest.is_file(), "manifest must remain until save_quantized succeeds"

        original_mark_block_done = ResumeState.mark_block_done
        retuned_blocks = []

        def track_block(self, block_name, q_input, input_ids):
            original_mark_block_done(self, block_name, q_input, input_ids)
            retuned_blocks.append(block_name)

        with mock.patch.object(ResumeState, "mark_block_done", track_block):
            ar2 = AutoRound(
                model=untied_model_dir,
                scheme="W4A16",
                iters=1,
                nsamples=2,
                seqlen=10,
                dataset=dataloader,
                quant_lm_head=True,
            )
            _, folders = ar2.quantize_and_save(output_dir=out_dir, format="auto_round")

        assert retuned_blocks == []
        assert os.path.isdir(folders)
        assert not manifest.exists(), "manifest must be cleared once save_quantized succeeds"

    def test_resume_dir_warns_and_skips_manifest_when_persistence_inactive(
        self, tiny_opt_model_path, dataloader, tmp_path
    ):
        import auto_round.compressors.orchestrator as orch_mod

        resume_dir = tmp_path / "resume_inactive"
        os.environ["AR_RESUME_DIR"] = str(resume_dir)

        ar = AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            iters=1,
            nsamples=2,
            seqlen=10,
            dataset=dataloader,
            low_cpu_mem_usage=False,
        )
        ar.post_init()
        orig_compress_block = ar.alg_composer.compress_block
        seen_blocks = []

        def abort_on_second_block(*args, **kwargs):
            seen_blocks.append(1)
            if len(seen_blocks) == 2:
                raise RuntimeError("abort after first block completed")
            return orig_compress_block(*args, **kwargs)

        with (
            mock.patch.object(orch_mod.logger, "warning", wraps=orch_mod.logger.warning) as warn_spy,
            mock.patch.object(ar.alg_composer, "compress_block", side_effect=abort_on_second_block),
            pytest.raises(RuntimeError, match="abort after first block completed"),
        ):
            ar.quantize()

        warn_msgs = " ".join(str(call.args[0]) for call in warn_spy.call_args_list if call.args)
        assert "neither immediate saving nor low_cpu_mem_usage is active" in warn_msgs
        assert not (resume_dir / "group_0" / "resume_manifest.json").exists()
        assert not resume_dir.exists()

    def test_resume_bit_exact_with_multibatch_shuffling(self, tiny_opt_model_path, tmp_path):
        from safetensors import safe_open

        torch.manual_seed(777)
        samples = [{"input_ids": torch.randint(1, 200, (1, 10))} for _ in range(6)]
        loader = torch.utils.data.DataLoader(samples, batch_size=None)

        ref_out = str(tmp_path / "ref_out")
        ar_ref = AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            iters=4,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=loader,
            seed=42,
        )
        _, ref_folder = ar_ref.quantize_and_save(output_dir=ref_out, format="auto_round")

        resume_dir = str(tmp_path / "resume_rng")
        resumed_out = str(tmp_path / "resumed_out")
        os.environ["AR_RESUME_DIR"] = resume_dir

        original_mark = ResumeState.mark_block_done
        crashed = []

        def crash_after_block_0(self, block_name, q_input, input_ids):
            original_mark(self, block_name, q_input, input_ids)
            crashed.append(block_name)
            if len(crashed) == 1:
                raise RuntimeError("crash after block 0")

        with (
            mock.patch.object(ResumeState, "mark_block_done", crash_after_block_0),
            pytest.raises(RuntimeError, match="crash after block 0"),
        ):
            ar1 = AutoRound(
                model=tiny_opt_model_path,
                scheme="W4A16",
                iters=4,
                nsamples=6,
                batch_size=2,
                seqlen=10,
                dataset=loader,
                seed=42,
            )
            ar1.quantize_and_save(output_dir=resumed_out, format="auto_round")

        ar2 = AutoRound(
            model=tiny_opt_model_path,
            scheme="W4A16",
            iters=4,
            nsamples=6,
            batch_size=2,
            seqlen=10,
            dataset=loader,
            seed=42,
        )
        _, resumed_folder = ar2.quantize_and_save(output_dir=resumed_out, format="auto_round")

        def _load_all_safetensors(folder):
            tensors = {}
            for fn in sorted(os.listdir(folder)):
                if fn.endswith(".safetensors"):
                    with safe_open(os.path.join(folder, fn), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            tensors[k] = f.get_tensor(k)
            return tensors

        ref_tensors = _load_all_safetensors(ref_folder)
        resumed_tensors = _load_all_safetensors(resumed_folder)
        assert set(ref_tensors) == set(resumed_tensors)
        for k in ref_tensors:
            assert torch.equal(ref_tensors[k], resumed_tensors[k]), f"RNG resume mismatch on {k}"
