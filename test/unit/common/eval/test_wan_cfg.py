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

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from auto_round.compressors.diffusion import cfg_prediction_nmse, evaluate_wan_cfg


@pytest.fixture(params=[torch.float32, torch.bfloat16])
def wan_pair(request, tmp_path):
    pytest.importorskip("diffusers", minversion="0.40.0")
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline, WanTransformer3DModel

    torch.manual_seed(7)
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=12,
        in_channels=16,
        out_channels=16,
        text_dim=32,
        freq_dim=32,
        ffn_dim=32,
        num_layers=1,
        rope_max_seq_len=32,
    ).eval()
    transformer.save_pretrained(tmp_path)
    transformer = WanTransformer3DModel.from_pretrained(tmp_path, torch_dtype=request.param)

    def make_pipe(high, low):
        pipe = WanPipeline(
            tokenizer=None,
            text_encoder=None,
            vae=None,
            scheduler=FlowMatchEulerDiscreteScheduler(shift=1.0),
            transformer=high,
            transformer_2=low,
            boundary_ratio=0.6,
        )
        pipe.set_progress_bar_config(disable=True)
        return pipe

    reference = make_pipe(transformer, deepcopy(transformer))
    candidate = make_pipe(deepcopy(transformer), deepcopy(transformer))
    return reference, candidate


def inputs():
    generator = torch.Generator().manual_seed(42)
    return {
        "prompt_embeds": torch.randn(1, 4, 32, generator=generator),
        "negative_prompt_embeds": torch.randn(1, 4, 32, generator=generator),
        "latents": torch.randn(1, 16, 1, 2, 2, generator=generator),
        "height": 16,
        "width": 16,
        "num_frames": 1,
        "num_inference_steps": 4,
        "guidance_scale": 4.0,
        "guidance_scale_2": 3.0,
    }


def test_wan_cfg_identical_models(wan_pair):
    reference, candidate = wan_pair
    records = evaluate_wan_cfg(reference, candidate, **inputs())
    assert len(records) == 4
    assert [row["expert"] for row in records] == ["transformer"] * 2 + ["transformer_2"] * 2
    assert all(row[key] == 0.0 for row in records for key in ("positive_nmse", "negative_nmse", "cfg_nmse"))
    assert not reference.transformer._forward_hooks
    assert not reference.transformer_2._forward_hooks


def test_wan_cfg_matches_reference_scheduler_input(wan_pair):
    reference, candidate = wan_pair
    # Simulate symmetric 4-bit weight rounding without requiring a GPU kernel.
    with torch.no_grad():
        for expert in (candidate.transformer, candidate.transformer_2):
            for layer in expert.modules():
                if isinstance(layer, torch.nn.Linear):
                    scale = layer.weight.abs().max() / 7
                    layer.weight.copy_((layer.weight / scale).round().clamp(-7, 7) * scale)

    def capture(calls):
        def hook(module, args, kwargs, result):
            calls.append(
                tuple(kwargs[name].detach().clone() for name in ("hidden_states", "timestep", "encoder_hidden_states"))
                + (result[0].detach().clone(),)
            )

        return hook

    reference_calls, candidate_calls = [], []
    handles = []
    for pipe, calls in ((reference, reference_calls), (candidate, candidate_calls)):
        for expert in (pipe.transformer, pipe.transformer_2):
            handles.append(expert.register_forward_hook(capture(calls), with_kwargs=True))
    original_step = reference.scheduler.step

    def checked_step(*args, **kwargs):
        assert metric.call_count == scheduler_step.call_count
        return original_step(*args, **kwargs)

    try:
        with (
            patch("auto_round.compressors.diffusion.wan.cfg_prediction_nmse", wraps=cfg_prediction_nmse) as metric,
            patch.object(reference.scheduler, "step", side_effect=checked_step) as scheduler_step,
        ):
            records = evaluate_wan_cfg(reference, candidate, **inputs())
        for reference_call, candidate_call in zip(reference_calls, candidate_calls, strict=True):
            for ref_input, candidate_input in zip(reference_call[:3], candidate_call[:3], strict=True):
                torch.testing.assert_close(ref_input, candidate_input, rtol=0, atol=0)

        for row, scheduler_call in zip(records, scheduler_step.call_args_list, strict=True):
            step = row["step"]
            ref_positive, ref_negative = (call[-1] for call in reference_calls[2 * step : 2 * step + 2])
            positive, negative = (call[-1] for call in candidate_calls[2 * step : 2 * step + 2])
            scale = 4.0 if row["expert"] == "transformer" else 3.0
            ref_guided = scheduler_call.args[0]
            guided = negative + scale * (positive - negative)
            expected = {}
            for key, value, target in (
                ("positive_nmse", positive, ref_positive),
                ("negative_nmse", negative, ref_negative),
                ("cfg_nmse", guided, ref_guided),
            ):
                expected[key] = ((value.float() - target.float()).square().sum() / target.float().square().sum()).item()
            assert {key: row[key] for key in expected} == pytest.approx(expected)
            assert row["cfg_nmse"] > 0
    finally:
        for handle in handles:
            handle.remove()


def test_wan_cfg_removes_hooks_on_error(wan_pair):
    reference, candidate = wan_pair
    with (
        patch.object(candidate.transformer, "forward", side_effect=RuntimeError("candidate failed")),
        pytest.raises(RuntimeError, match="candidate failed"),
    ):
        evaluate_wan_cfg(reference, candidate, **inputs())
    assert not reference.transformer._forward_hooks
    assert not reference.transformer_2._forward_hooks


def test_wan_cfg_eval_entrypoint(wan_pair, monkeypatch):
    from diffusers import WanPipeline

    from auto_round.eval.eval_cli import EvalArgumentParser
    from auto_round.eval.evaluation import evaluate_diffusion_model

    reference, candidate = wan_pair
    model_inputs = inputs()
    # The tiny denoisers use precomputed prompt embeddings to avoid a model download.
    monkeypatch.setattr(
        reference,
        "encode_prompt",
        lambda **kwargs: (model_inputs["prompt_embeds"], model_inputs["negative_prompt_embeds"]),
    )
    loaded = []

    def load_reference(path, **kwargs):
        loaded.append((path, kwargs))
        return reference

    monkeypatch.setattr(WanPipeline, "from_pretrained", load_reference)
    args = EvalArgumentParser().parse_args(
        [
            "--prompt",
            "a cat",
            "--cfg_reference_model",
            "reference",
            "--device",
            "cpu",
            "--guidance_scale",
            "4",
            "--guidance_scale_2",
            "3",
            "--negative_prompt",
            "blur",
            "--height",
            "16",
            "--width",
            "16",
            "--num_frames",
            "1",
            "--num_inference_steps",
            "4",
            "--generator_seed",
            "42",
        ]
    )
    records = evaluate_diffusion_model(args, pipe=candidate)
    assert loaded[0][0] == "reference"
    assert len(records) == 4
    assert all(row["prompt"] == "a cat" and row["cfg_nmse"] == 0 for row in records)


def test_wan_cfg_single_expert(wan_pair, monkeypatch):
    reference, candidate = wan_pair
    monkeypatch.setattr(candidate.transformer, "cache_context", None)
    for pipe in (reference, candidate):
        pipe.register_modules(transformer_2=None)
        pipe.register_to_config(boundary_ratio=None)
    model_inputs = inputs()
    del model_inputs["guidance_scale_2"]
    records = evaluate_wan_cfg(reference, candidate, **model_inputs)
    assert len(records) == 4
    assert all(row["expert"] == "transformer" and row["cfg_nmse"] == 0 for row in records)
