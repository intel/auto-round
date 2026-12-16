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
"""Inference probes for quantized artifacts, executed as a standalone subprocess.

Each probe prints one ``E2E_RESULT {json}`` line; the pytest side owns all assertions.
Usage: ``python probes.py <generate|gguf|vllm|vlm|omni|diffusion> --model ... [--device ...]``
"""

import argparse
import glob
import inspect
import json
import os
import sys

PROMPT = "The capital of France is"
VLM_QUESTION = "What color is the circle in the image? Answer with one word."
IMAGE_PROMPT = "a red apple on a white table, studio photo"


def emit(**result):
    print("E2E_RESULT " + json.dumps(result), flush=True)


def _all_finite(tensor) -> bool:
    import torch

    return bool(torch.isfinite(tensor.float()).all())


def probe_generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import auto_round  # noqa: F401  # registers the auto-round HF quantizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", device_map=args.device)
    inputs = tok(PROMPT, return_tensors="pt").to(model.device)
    with torch.no_grad():
        finite = _all_finite(model(**inputs).logits)
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    emit(text=tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True), finite=finite)


def probe_gguf(args):
    from llama_cpp import Llama

    llm = Llama(model_path=args.model, n_ctx=512, seed=0, verbose=False)
    out = llm(PROMPT, max_tokens=16, temperature=0.0)
    emit(text=out["choices"][0]["text"], finite=True)


def probe_vllm(args):
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, max_model_len=1024, enforce_eager=True, gpu_memory_utilization=0.6)
    out = llm.generate([PROMPT], SamplingParams(temperature=0.0, max_tokens=16))
    emit(text=out[0].outputs[0].text, finite=True)


def _synthetic_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(img).ellipse((96, 96, 352, 352), fill=(220, 20, 20))
    return img


def probe_vlm(args):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import auto_round  # noqa: F401

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype="auto", device_map=args.device)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_QUESTION}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=[text], images=[_synthetic_image()], return_tensors="pt").to(model.device)
    with torch.no_grad():
        finite = _all_finite(model(**inputs).logits)
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    answer = processor.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    emit(text=answer, finite=finite)


def _quantized_tensor_prefixes(model_dir):
    """Top-level module prefixes (e.g. ``thinker``) owning packed/quantized tensors."""
    from safetensors import safe_open

    markers = ("qweight", "weight_packed", "weight_scale", "scales")
    prefixes = {}
    for name in sorted(os.listdir(model_dir)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(model_dir, name), "pt") as f:
            for key in f.keys():
                if key.rsplit(".", 1)[-1] in markers:
                    prefix = key.split(".", 1)[0]
                    prefixes[prefix] = prefixes.get(prefix, 0) + 1
    return prefixes


def probe_omni(args):
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    import auto_round  # noqa: F401

    layout = _quantized_tensor_prefixes(args.model)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(args.model, dtype="auto", device_map=args.device)
    if hasattr(model, "disable_talker"):
        model.disable_talker()
    messages = [{"role": "user", "content": [{"type": "text", "text": PROMPT}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[text], return_tensors="pt").to(model.device)
    # transformers 5.x replaced ``return_audio`` with ``generation_mode``; newer releases dropped the alias.
    if "return_audio" in inspect.signature(model.generate).parameters:
        text_only = {"return_audio": False}
    else:
        text_only = {"generation_mode": "text"}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False, **text_only)
    seq = out[0] if isinstance(out, tuple) else getattr(out, "sequences", out)
    answer = processor.batch_decode(seq[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
    emit(text=answer, finite=True, quantized_prefixes=layout)


def _quant_config(path):
    for name in ("quantization_config.json", "config.json"):
        file = os.path.join(path, name)
        if os.path.isfile(file):
            with open(file, encoding="utf-8") as f:
                cfg = json.load(f)
            cfg = cfg.get("quantization_config", cfg) if name == "config.json" else cfg
            if isinstance(cfg, dict) and "quant_method" in cfg:
                return cfg
    return None


def _load_quantized_denoiser(cls, path, dtype, device):
    """Rebuild an AutoRound-exported denoiser: diffusers has no AutoRound quantizer, so use AutoRound's loader."""
    from types import SimpleNamespace

    from safetensors.torch import load_file

    from auto_round.inference.convert_model import convert_hf_model, post_init

    model = cls.from_config(cls.load_config(path)).to(dtype)
    model.register_to_config(quantization_config=SimpleNamespace(**_quant_config(path)))
    model, backends = convert_hf_model(model, target_device=device)
    state = {}
    for file in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        state.update(load_file(file))
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if unexpected:
        raise RuntimeError(f"unexpected keys in {path}: {unexpected[:5]} (+{max(len(unexpected) - 5, 0)})")
    print(f"[probe] loaded {len(state)} tensors, {len(missing)} missing: {missing[:5]}", flush=True)
    model = model.to(device)
    post_init(model, backends)
    return model


def _load_pipeline(path, reference, dtype, device):
    from diffusers import DiffusionPipeline

    is_pipeline = os.path.isfile(os.path.join(path, "model_index.json"))
    pipe = DiffusionPipeline.from_pretrained(reference, torch_dtype=dtype)
    if path == reference:
        return pipe
    # Graft the quantized denoiser(s) of the exported pipeline (or component-only checkpoint) onto the reference.
    for name in ("transformer", "transformer_2", "unet"):
        if getattr(pipe, name, None) is None:
            continue
        comp = os.path.join(path, name) if is_pipeline else path
        if not os.path.isdir(comp):
            continue
        cls = type(getattr(pipe, name))
        if _quant_config(comp) is None:
            setattr(pipe, name, cls.from_pretrained(comp, torch_dtype=dtype))
        else:
            setattr(pipe, name, _load_quantized_denoiser(cls, comp, dtype, device))
        if not is_pipeline:
            break
    return pipe


def _render(pipe, args):
    import numpy as np
    import torch

    pipe.to(args.device)
    gen = torch.Generator("cpu").manual_seed(0)
    kwargs = dict(num_inference_steps=args.steps, height=args.size, width=args.size, generator=gen, output_type="np")
    if args.guidance is not None:
        kwargs["guidance_scale"] = args.guidance
    with torch.no_grad():
        return np.asarray(pipe(IMAGE_PROMPT, **kwargs).images[0], dtype=np.float32)


def probe_diffusion(args):
    import numpy as np
    import torch

    import auto_round  # noqa: F401

    dtype = torch.bfloat16
    if args.ref_cache and os.path.isfile(args.ref_cache):
        ref = np.load(args.ref_cache)
    else:
        ref = _render(_load_pipeline(args.reference, args.reference, dtype, args.device), args)
        if args.ref_cache:
            os.makedirs(os.path.dirname(args.ref_cache), exist_ok=True)
            np.save(args.ref_cache, ref)
    img = _render(_load_pipeline(args.model, args.reference, dtype, args.device), args)
    finite = bool(np.isfinite(img).all())
    a, b = img.reshape(-1).astype(np.float64), ref.reshape(-1).astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    emit(finite=finite, cosine=cos, mae=float(np.abs(a - b).mean()), std=float(img.std()))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["generate", "gguf", "vllm", "vlm", "omni", "diffusion"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--ref_cache", default=None)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--guidance", type=float, default=None)
    args = parser.parse_args(argv)
    globals()[f"probe_{args.kind}"](args)


if __name__ == "__main__":
    sys.exit(main())
