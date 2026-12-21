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

import importlib
import os

import numpy as np
import torch
from tqdm import tqdm

from auto_round.compressors.diffusion.dataset import get_diffusion_dataloader
from auto_round.utils import LazyImport, logger

metrics = LazyImport("torchmetrics.multimodal")
reward = LazyImport("ImageReward")
Image = LazyImport("PIL.Image")


def _normalized_mse(prediction, reference):
    squared_error = (prediction - reference).square().sum().item()
    reference_energy = reference.square().sum().item()
    if reference_energy == 0:
        return 0.0 if squared_error == 0 else float("inf")
    return squared_error / reference_energy


@torch.no_grad()
def cfg_prediction_nmse(
    reference_positive,
    reference_negative,
    positive,
    negative,
    guidance_scale: float,
    *,
    timestep=None,
    expert=None,
    log: bool = False,
):
    """Measure branch and guided prediction errors for standard affine CFG.

    All four predictions must come from the same latent, timestep and expert.
    Pass the pipeline's effective guidance scale for that step. Guidance and
    NMSE are calculated in FP32, with each error normalized by the squared
    norm of its own reference prediction. Zero reference energy yields zero
    for an identical prediction and infinity otherwise.
    """
    if (
        not (reference_positive.shape == reference_negative.shape == positive.shape == negative.shape)
        or not positive.numel()
    ):
        raise ValueError("CFG predictions must have the same non-empty shape.")

    reference_positive = reference_positive.float()
    reference_negative = reference_negative.float()
    positive = positive.float()
    negative = negative.float()

    reference_guided = reference_negative + guidance_scale * (reference_positive - reference_negative)
    guided = negative + guidance_scale * (positive - negative)
    result = {
        "positive_nmse": _normalized_mse(positive, reference_positive),
        "negative_nmse": _normalized_mse(negative, reference_negative),
        "cfg_nmse": _normalized_mse(guided, reference_guided),
    }
    if log:
        logger.info(
            f"CFG prediction NMSE (timestep={timestep}, expert={expert}): "
            f"positive={result['positive_nmse']:.6g}, negative={result['negative_nmse']:.6g}, "
            f"guided={result['cfg_nmse']:.6g}"
        )
    return result


def compute_clip(prompts, images, device: str = "cuda"):
    clip_model = metrics.CLIPScore(model_name_or_path="openai/clip-vit-large-patch14").to(device)
    for prompt, img_path in tqdm(zip(prompts, images), desc="Computing CLIP score"):
        image_data = Image.open(img_path).convert("RGB")
        image_tensor = torch.from_numpy(np.array(image_data)).permute(2, 0, 1)
        clip_model.update(image_tensor.to(torch.float32).to(device).unsqueeze(0), prompt)
    result = clip_model.compute().mean().item()
    return {"CLIP": result}


def compute_clip_iqa(prompts, images, device: str = "cuda"):
    clip_model = metrics.CLIPImageQualityAssessment(model_name_or_path="openai/clip-vit-large-patch14").to(device)
    for prompt, img_path in tqdm(zip(prompts, images), desc="Computing CLIP-IQA score"):
        image_data = Image.open(img_path).convert("RGB")
        image_tensor = torch.from_numpy(np.array(image_data)).permute(2, 0, 1)
        clip_model.update(image_tensor.to(torch.float32).to(device).unsqueeze(0))
    result = clip_model.compute().mean().item()
    return {"CLIP-IQA": result}


def compute_image_reward_metrics(prompts, images, device="cuda"):
    image_reward_model = reward.load("ImageReward-v1.0", device=device)
    scores = []
    for prompt, img_path in tqdm(zip(prompts, images), desc="Computing image reward metrics"):
        score = image_reward_model.score(prompt, img_path)
        scores.append(score)
    return {"ImageReward": np.mean(scores)}


metric_map = {
    "clip": compute_clip,
    "clip-iqa": compute_clip_iqa,
    "imagereward": compute_image_reward_metrics,
}


def diffusion_eval(
    pipe,
    prompt_file,
    metrics,
    image_save_dir,
    batch_size,
    gen_kwargs,
    limit=None,
):
    if (
        not importlib.util.find_spec("clip")
        or not importlib.util.find_spec("ImageReward")
        or not importlib.util.find_spec("torchmetrics")
    ):
        raise ImportError(
            "Please make sure clip, image-reward and torchmetrics are installed for diffusion model evaluation."
        )
    dataloader, _, _ = get_diffusion_dataloader(prompt_file, nsamples=-1, bs=batch_size)
    prompt_list = []
    image_list = []
    num_samples = 0
    for image_ids, prompts in dataloader:
        prompt_list.extend(prompts)

        new_ids = []
        new_prompts = []
        for idx, image_id in enumerate(image_ids):
            image_id = image_id.item()
            image_list.append(os.path.join(image_save_dir, str(image_id) + ".png"))

            if os.path.exists(os.path.join(image_save_dir, str(image_id) + ".png")):
                continue
            new_ids.append(image_id)
            new_prompts.append(prompts[idx])
            num_samples += 1
            if limit is not None and num_samples >= limit > 0:
                break

        if len(new_prompts) == 0:
            continue

        output = pipe(prompt=new_prompts, **gen_kwargs)
        for idx, image_id in enumerate(new_ids):
            output.images[idx].save(os.path.join(image_save_dir, str(image_id) + ".png"))

        if limit is not None and num_samples >= limit > 0:
            break

    result = {}
    for metric in metrics:
        result.update(metric_map[metric](prompt_list, image_list, pipe.device))

    import tabulate  # pylint: disable=E0401

    print(tabulate.tabulate(result.items(), tablefmt="grid"))
