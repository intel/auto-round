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

from contextlib import ExitStack, nullcontext
from functools import partial

import torch

from auto_round.compressors.diffusion.eval import cfg_prediction_nmse


@torch.no_grad()
def evaluate_wan_cfg(reference_pipe, quantized_pipe, *, guidance_scale, guidance_scale_2=None, **generation_kwargs):
    """Evaluate the Wan text-to-video denoisers along the reference trajectory.

    The reference pipeline owns the scheduler and prompt encoding. At each
    step, run the corresponding quantized expert with the exact same model
    inputs, then compare the conditional, unconditional and guided outputs.
    Only one step's predictions are retained. Both pipelines must already
    be in evaluation mode on the same device and at matching inference dtypes.
    Returns one NMSE record per denoising step and does not decode video.
    """
    from diffusers import WanPipeline

    if not isinstance(reference_pipe, WanPipeline) or not isinstance(quantized_pipe, WanPipeline):
        raise ValueError("Matched CFG evaluation currently supports Wan text-to-video pipelines only.")
    if guidance_scale <= 1:
        raise ValueError("Matched CFG evaluation requires guidance_scale > 1.")
    if reference_pipe.config.boundary_ratio != quantized_pipe.config.boundary_ratio:
        raise ValueError("Reference and quantized pipelines must have the same expert boundary.")
    if reference_pipe.config.expand_timesteps != quantized_pipe.config.expand_timesteps:
        raise ValueError("Reference and quantized pipelines must use the same timestep expansion.")
    if any(
        key in generation_kwargs
        for key in ("output_type", "callback_on_step_end", "callback_on_step_end_tensor_inputs")
    ):
        raise ValueError("Matched CFG evaluation manages output type and step callbacks internally.")

    predictions = []
    records = []

    def capture(expert, candidate, module, args, kwargs, output):
        # Wan calls the positive branch, then the negative branch, on the
        # same expert before its step-end callback.
        if predictions and predictions[0][0] != expert:
            raise RuntimeError("Unexpected Wan classifier-free guidance forward sequence.")
        if candidate is module:
            candidate_output = output[0]
        else:
            cache_context = getattr(candidate, "cache_context", None)
            branch_context = cache_context("uncond" if predictions else "cond") if cache_context else nullcontext()
            with branch_context:
                candidate_output = candidate(*args, **kwargs)[0]
        if not predictions:
            predictions.append((expert, output[0], candidate_output))
            return

        _, reference_positive, positive = predictions.pop()
        scale = guidance_scale_2 if expert == "transformer_2" and guidance_scale_2 is not None else guidance_scale
        timestep = reference_pipe.current_timestep.item()
        scores = cfg_prediction_nmse(
            reference_positive,
            output[0],
            positive,
            candidate_output,
            scale,
            timestep=timestep,
            expert=expert,
            log=True,
        )
        records.append({"step": len(records), "timestep": timestep, "expert": expert, **scores})

    def step_end(pipe, step, timestep, callback_kwargs):
        if predictions or len(records) != step + 1 or records[-1]["timestep"] != timestep.item():
            raise RuntimeError("Expected positive and negative Wan predictions at each denoising step.")
        return callback_kwargs

    with ExitStack() as hooks:
        for expert in ("transformer", "transformer_2"):
            reference = getattr(reference_pipe, expert)
            candidate = getattr(quantized_pipe, expert)
            if reference is None and candidate is None:
                continue
            if reference is None or candidate is None:
                raise ValueError(f"Reference and quantized pipelines must both provide {expert}.")
            if reference.dtype != candidate.dtype or reference.device != candidate.device:
                raise ValueError(f"Reference and quantized {expert} must have the same dtype and device.")
            if reference.training or candidate.training:
                raise ValueError(f"Reference and quantized {expert} must be in evaluation mode.")
            handle = reference.register_forward_hook(partial(capture, expert, candidate), with_kwargs=True)
            hooks.callback(handle.remove)
        reference_pipe(
            guidance_scale=guidance_scale,
            guidance_scale_2=guidance_scale_2,
            output_type="latent",
            callback_on_step_end=step_end,
            callback_on_step_end_tensor_inputs=[],
            **generation_kwargs,
        )
    if predictions or not records:
        raise RuntimeError("Wan classifier-free guidance evaluation did not complete a denoising step.")
    return records
