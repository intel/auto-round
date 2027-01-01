# Copyright (c) 2024 Intel Corporation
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

import os
import sys

from auto_round.logger import logger
from auto_round.utils import dispatch_model_block_wise

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _collect_model_floating_dtypes(model) -> set:
    floating_dtypes = set()
    for parameter in model.parameters():
        if parameter.is_floating_point():
            floating_dtypes.add(parameter.dtype)
    for buffer in model.buffers():
        if buffer.is_floating_point():
            floating_dtypes.add(buffer.dtype)
    return floating_dtypes


def _normalize_model_eval_dtype(model, eval_model_dtype):
    import torch

    floating_dtypes = _collect_model_floating_dtypes(model)
    if not floating_dtypes:
        return model

    if eval_model_dtype == "auto":
        if len(floating_dtypes) > 1:
            target_dtype = torch.bfloat16 if torch.bfloat16 in floating_dtypes else getattr(model, "dtype", None)
            if target_dtype is None or not getattr(target_dtype, "is_floating_point", False):
                return model
            logger.info("Normalizing mixed floating dtypes to %s for evaluation.", target_dtype)
            return model.to(target_dtype)
        return model

    target_dtype = getattr(torch, eval_model_dtype)
    if floating_dtypes != {target_dtype}:
        return model.to(target_dtype)
    return model


def simple_evaluate_user_model(
    user_model,
    tokenizer,
    batch_size: int | None = 1,
    limit: float | None = None,
    max_batch_size: int | None = 64,
    eval_model_dtype="auto",
    add_bos_token: bool = False,
    mllm: bool = False,
    **kwargs,
):
    import lm_eval  # pylint: disable=E0401
    from lm_eval.models.huggingface import HFLM  # pylint: disable=E0401

    if mllm:
        from lm_eval.models.hf_vlms import HFMultimodalLM  # pylint: disable=E0401

        if batch_size is None or batch_size == "auto":
            logger.warning("hf-multimodal models does not support auto currently, reset eval_bs to 16")
            batch_size = 16
        hflm = HFMultimodalLM(
            pretrained=user_model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_batch_size=max_batch_size,
            dtype=eval_model_dtype,
            add_bos_token=add_bos_token,
        )
    else:
        hflm = HFLM(
            pretrained=user_model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_batch_size=max_batch_size,
            dtype=eval_model_dtype,
            add_bos_token=add_bos_token,
        )
    return lm_eval.simple_evaluate(
        model=hflm, model_args=None, batch_size=batch_size, max_batch_size=max_batch_size, limit=limit, **kwargs
    )


def simple_evaluate(
    model,
    model_args: str | dict | None = None,
    batch_size: int | None = None,
    limit: float | None = None,
    max_batch_size: int | None = None,
    device: str | None = None,
    **kwargs,
):
    import lm_eval  # pylint: disable=E0401

    return lm_eval.simple_evaluate(
        model=model,
        model_args=model_args,
        batch_size=batch_size,
        limit=limit,
        max_batch_size=max_batch_size,
        device=device,
        **kwargs,
    )


def evaluate_diffusion_model(args, autoround=None, model=None, pipe=None):
    """
    Evaluate diffusion models.

    Args:
        args: Command line arguments
        autoround: AutoRound instance (option 1)
        model: Diffusion model instance (option 1)
        pipe: Diffusion pipeline instance (option 2)
    """
    if pipe is None and (autoround is None or model is None):
        raise ValueError("Either 'pipe' must be provided, or both 'autoround' and 'model' must be provided.")

    import torch

    from auto_round.utils import get_major_device, get_model_dtype, logger, unsupported_meta_device

    # Prepare inference pipeline
    if pipe is None:
        if model is not None and unsupported_meta_device(model):
            logger.error(
                "Quantized model is meta and diffusers doesn't support loading auto-round quantized model now. Exit."
            )
            sys.exit(0)
        pipe = autoround.pipe
        pipe.to(model.dtype)
        pipe.transformer = model
    device_str = get_major_device(args.device_map if hasattr(args, "device_map") else "0")
    pipe = pipe.to(device_str)

    # Set evaluation dtype
    eval_model_dtype = get_model_dtype(args.eval_model_dtype, "auto")
    if pipe.dtype != eval_model_dtype and eval_model_dtype != "auto":
        pipe.to(getattr(torch, eval_model_dtype))

    # Prepare generation kwargs
    gen_kwargs = {
        "guidance_scale": args.guidance_scale,
        "output_type": "pil",
        "num_inference_steps": args.num_inference_steps,
        "generator": (
            None
            if args.generator_seed is None
            else torch.Generator(device=pipe.device).manual_seed(args.generator_seed)
        ),
    }

    if getattr(args, "cfg_reference_model", None) is not None:
        return _evaluate_diffusion_cfg(args, pipe, gen_kwargs, device_str)

    # Create image save directory
    if not os.path.exists(args.image_save_dir):
        os.makedirs(args.image_save_dir)

    # Single prompt generation
    if args.prompt is not None:
        outputs = pipe(prompt=args.prompt, **gen_kwargs)
        save_path = os.path.join(args.image_save_dir, "img.png")
        outputs.images[0].save(save_path)
        logger.info(f"Image generated with prompt {args.prompt} is saved as {save_path}")

    # Batch prompt evaluation
    elif args.prompt_file is not None:
        from auto_round.compressors.diffusion import diffusion_eval

        metrics = args.metrics.split(",")
        diffusion_eval(pipe, args.prompt_file, metrics, args.image_save_dir, 1, gen_kwargs, args.limit)


def _evaluate_diffusion_cfg(args, pipe, gen_kwargs, device):
    from diffusers import WanPipeline

    from auto_round.compressors.diffusion import evaluate_wan_cfg, get_diffusion_dataloader

    if not isinstance(pipe, WanPipeline):
        raise ValueError("--cfg_reference_model currently supports Wan text-to-video pipelines only.")
    if args.prompt is None and args.prompt_file is None:
        raise ValueError("--cfg_reference_model requires --prompt or --prompt_file.")
    if args.guidance_scale <= 1:
        raise ValueError("--cfg_reference_model requires guidance_scale > 1.")

    # AutoRound only quantizes the denoiser. Share the other modules so the
    # reference evaluation does not load a second text encoder or VAE.
    transformer = pipe.transformer if pipe.transformer is not None else pipe.transformer_2
    reference_pipe = WanPipeline.from_pretrained(
        args.cfg_reference_model,
        torch_dtype=transformer.dtype,
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        vae=pipe.vae,
    ).to(device)
    gen_kwargs = {key: value for key, value in gen_kwargs.items() if key != "output_type"}
    for key in ("guidance_scale_2", "negative_prompt", "height", "width", "num_frames"):
        value = getattr(args, key, None)
        if value is not None:
            gen_kwargs[key] = value

    if args.prompt is not None:
        prompts = [args.prompt]
    else:
        dataloader, _ = get_diffusion_dataloader(args.prompt_file, nsamples=-1, bs=1)
        prompts = (batch[0] for _, batch in dataloader)

    records = []
    for index, prompt in enumerate(prompts):
        if args.limit is not None and 0 < args.limit <= index:
            break
        logger.info(f"Matched CFG evaluation: {prompt}")
        scores = evaluate_wan_cfg(reference_pipe, pipe, prompt=prompt, **gen_kwargs)
        records.extend({"prompt": prompt, **row} for row in scores)
    return records


def select_gguf_eval_file(eval_folder, formats):
    """Select the text GGUF file used for HF-based evaluation."""
    gguf_format = None
    for format in formats:
        if format.startswith("gguf"):
            gguf_format = format.split(":")[-1].upper()
            break

    if gguf_format is None:
        return None, []

    gguf_files = sorted(
        file for file in os.listdir(eval_folder) if file.endswith(".gguf") and file != "mmproj-model.gguf"
    )
    matched_files = [file for file in gguf_files if gguf_format in file]
    if matched_files:
        return matched_files[0], gguf_files
    if len(gguf_files) == 1:
        return gguf_files[0], gguf_files
    return None, gguf_files


def load_gguf_model_for_eval(eval_folder, formats, args):
    """
    Load GGUF model for evaluation.

    Args:
        eval_folder: Path to saved model
        formats: List of export formats
        args: Command line arguments

    Returns:
        model, tokenizer: Loaded model and tokenizer
    """
    import sys

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from auto_round.utils import get_model_dtype, logger

    gguf_file, gguf_files = select_gguf_eval_file(eval_folder, formats)
    if not any(format.startswith("gguf") for format in formats):
        logger.error("No valid gguf format found in formats. Please check the input.")
        sys.exit(-1)

    if gguf_file is None:
        logger.error("Cannot find correct gguf file for evaluation, candidates=%s", gguf_files)
        sys.exit(-1)

    # Load model and tokenizer
    logger.warning("evaluating gguf model is an experimental feature, the accuracy may be not correct.")
    eval_model_dtype = get_model_dtype(args.eval_model_dtype, "auto")

    if eval_model_dtype in ["float32", "auto"]:
        logger.warning(
            "set '--eval_model_dtype bf16' can significantly speed up evaluation for gguf model,"
            " but may affect accuracy."
        )

    model = AutoModelForCausalLM.from_pretrained(
        eval_folder, gguf_file=gguf_file, device_map="auto", torch_dtype=eval_model_dtype
    )
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(eval_folder, gguf_file=gguf_file)

    return model, tokenizer


def prepare_model_for_eval(model, device_map, eval_model_dtype):
    """
    Prepare model for evaluation.

    Args:
        model: Quantized model
        device_map: Device string
        eval_model_dtype: Evaluation data type

    Returns:
        model: Prepared model
    """
    model = _normalize_model_eval_dtype(model, eval_model_dtype)

    # Handle multi-device model
    if hasattr(model, "hf_device_map") and len(model.hf_device_map) > 1:
        from accelerate.big_modeling import dispatch_model

        dispatch_model(model, model.hf_device_map)
    else:
        dispatch_model_block_wise(model, device_map)

    return model


def evaluate_with_model_instance(model, tokenizer, device_str, args):
    """
    Evaluate with model instance.
    Applicable to fake quantization and GGUF models.

    Args:
        model: Model instance
        tokenizer: Tokenizer
        device_str: Device string
        args: Command line arguments
    """
    import time

    from lm_eval.utils import make_table  # pylint: disable=E0401

    from auto_round.eval.eval_cli import eval_task_by_task
    from auto_round.utils import get_model_dtype, logger

    tasks = args.tasks
    if isinstance(tasks, str):
        tasks = tasks.split(",")

    # Task-by-task evaluation
    if args.eval_task_by_task:
        eval_task_by_task(
            model,
            tokenizer=tokenizer,
            device=device_str,
            tasks=args.tasks,
            limit=args.limit,
            batch_size=args.eval_bs,
            eval_model_dtype=get_model_dtype(args.eval_model_dtype, "auto"),
            add_bos_token=args.add_bos_token,
            num_fewshot=getattr(args, "num_fewshot", None),
            gen_kwargs=getattr(args, "eval_gen_kwargs", None),
            fewshot_as_multiturn=getattr(args, "fewshot_as_multiturn", False),
        )
    else:
        # Batch evaluation
        eval_bs = args.eval_bs
        if eval_bs is None or eval_bs == "auto":
            logger.warning("This API does not support auto currently, reset eval_bs to 16")
            eval_bs = 16

        st = time.time()
        res = simple_evaluate_user_model(
            model,
            tokenizer,
            tasks=tasks,
            batch_size=eval_bs,
            limit=args.limit,
            device=device_str,
            eval_model_dtype=get_model_dtype(args.eval_model_dtype, "auto"),
            add_bos_token=args.add_bos_token,
            num_fewshot=getattr(args, "num_fewshot", None),
            gen_kwargs=getattr(args, "eval_gen_kwargs", None),
            fewshot_as_multiturn=getattr(args, "fewshot_as_multiturn", False),
        )
        print(make_table(res))
        print(f"evaluation running time={int(time.time() - st)}s")


def evaluate_with_model_path(eval_folder, device_str, autoround, args):
    """
    Evaluate with model path.
    Applicable to other quantization formats.

    Args:
        eval_folder: Path to saved model
        device_str: Device string
        autoround: AutoRound instance
        args: Command line arguments
    """
    import time

    from lm_eval.utils import make_table  # pylint: disable=E0401

    from auto_round.eval.eval_cli import _eval_init, eval_task_by_task
    from auto_round.utils import get_model_dtype, logger

    # tasks = args.tasks
    # if isinstance(tasks, str):
    #     tasks = tasks.split(",")

    # Task-by-task evaluation
    if args.eval_task_by_task:
        eval_task_by_task(
            eval_folder,
            device=device_str,
            tasks=args.tasks,
            batch_size=args.eval_bs,
            limit=args.limit,
            eval_model_dtype=get_model_dtype(args.eval_model_dtype, "auto"),
            mllm=getattr(autoround, "mllm", False),
            trust_remote_code=not getattr(args, "disable_trust_remote_code", True),
            add_bos_token=args.add_bos_token,
            num_fewshot=getattr(args, "num_fewshot", None),
            gen_kwargs=getattr(args, "eval_gen_kwargs", None),
            fewshot_as_multiturn=getattr(args, "fewshot_as_multiturn", False),
        )
    else:
        # Batch evaluation
        tasks, model_args, device_str = _eval_init(
            args.tasks,
            eval_folder,
            args.device_map,
            args.disable_trust_remote_code,
            dtype=get_model_dtype(args.eval_model_dtype, "auto"),
        )

        st = time.time()
        model_args += f",add_bos_token={args.add_bos_token}"

        # Choose evaluation method based on model type
        if getattr(autoround, "mllm", False):
            model_type = "hf-multimodal"
            eval_bs = args.eval_bs
            if eval_bs is None or eval_bs == "auto":
                logger.warning("hf-multimodal models does not support auto currently, reset eval_bs to 16")
                eval_bs = 16
        else:
            model_type = "hf"
            eval_bs = args.eval_bs

        res = simple_evaluate(
            model=model_type,
            model_args=model_args,
            tasks=tasks,
            device=device_str,
            batch_size=eval_bs,
            limit=args.limit,
            num_fewshot=getattr(args, "num_fewshot", None),
            gen_kwargs=getattr(args, "eval_gen_kwargs", None),
            fewshot_as_multiturn=getattr(args, "fewshot_as_multiturn", False),
        )
        print(make_table(res))
        print(f"evaluation running time={int(time.time() - st)}s")


def run_model_evaluation(model, tokenizer, autoround, folders, formats, args):
    """
    Run model evaluation.
    Unified evaluation entry point that dispatches to different evaluation logic based on model type.

    Args:
        model: Quantized model
        tokenizer: Tokenizer
        autoround: AutoRound instance
        folders: List of export folders
        formats: List of export formats
        args: Command line arguments
    """
    from auto_round.utils import get_library_version, get_model_dtype, logger

    if model is not None:
        model.eval()

    # Detect model type for compatibility with evaluation code
    from auto_round.utils.model import detect_model_type

    # Check if evaluation Compressoris needed for language models
    if isinstance(folders, list):
        eval_folder = folders[-1] if folders else None
    else:
        eval_folder = folders

    # set model_type for ModelFreeCompressor.
    # Fake format now always saves, so eval_folder is the canonical probe.
    type_probe = eval_folder
    model_type = detect_model_type(type_probe)
    if hasattr(autoround, "model_context") and model_type in ("mllm", "diffusion"):
        setattr(autoround.model_context, f"is_{model_type}", True)
    else:
        setattr(autoround, model_type, True)

    # Handle diffusion models separately
    if getattr(autoround, "diffusion", False):
        prompt = getattr(args, "prompt", None)
        prompt_file = getattr(args, "prompt_file", None)
        if prompt is None and prompt_file is None:
            return
        evaluate_diffusion_model(args, autoround=autoround, model=model)
        return

    if args.tasks is None or args.tasks == "" or eval_folder is None:
        return
    from auto_round.utils.device_manager import device_manager, get_device_and_parallelism

    device_str, _ = get_device_and_parallelism(device_manager.device_map)
    # Handle vllm backend evaluation
    if hasattr(args, "eval_backend") and args.eval_backend == "vllm":
        from auto_round.eval.eval_cli import eval_with_vllm

        # Create a minimal args object with essential parameters
        vllm_args = type("Args", (), {})()
        # Required parameters
        vllm_args.model_name = eval_folder
        vllm_args.tasks = args.tasks
        vllm_args.device_map = getattr(args, "device_map", device_str)
        # Optional common parameters
        vllm_args.eval_bs = getattr(args, "eval_bs", None)
        vllm_args.mllm = getattr(args, "mllm", None)
        vllm_args.limit = getattr(args, "limit", None)
        vllm_args.eval_model_dtype = getattr(args, "eval_model_dtype", None)
        vllm_args.disable_trust_remote_code = getattr(args, "disable_trust_remote_code", True)
        vllm_args.add_bos_token = getattr(args, "add_bos_token", False)
        vllm_args.seed = getattr(args, "seed", 42)
        vllm_args.num_fewshot = getattr(args, "num_fewshot", None)
        vllm_args.eval_gen_kwargs = getattr(args, "eval_gen_kwargs", None)
        vllm_args.fewshot_as_multiturn = getattr(args, "fewshot_as_multiturn", False)
        # VLLM-specific parameters
        vllm_args.vllm_args = getattr(args, "vllm_args", None)
        eval_with_vllm(vllm_args)
        return

    lm_eval_version = get_library_version("lm-eval")
    logger.info(f"Using lm-eval version {lm_eval_version}")

    # Handle Llama model special case
    if "llama" in args.model.lower() and not args.add_bos_token:
        logger.warning("set add_bos_token=True for llama model.")
        args.add_bos_token = True

    # Check if GGUF model in exported eval folder.
    eval_gguf_model = (
        eval_folder is not None
        and os.path.isdir(eval_folder)
        and any(file.endswith("gguf") for file in os.listdir(eval_folder))
    )

    # Determine if model instance evaluation is needed
    need_model_instance = formats[-1] == "fake" or eval_gguf_model

    if need_model_instance:
        # Load or prepare model instance
        if eval_gguf_model:
            model, tokenizer = load_gguf_model_for_eval(eval_folder, formats, args)
            if model is None:
                return
        else:
            if model is None:
                eval_model_dtype = get_model_dtype(args.eval_model_dtype, "auto")
                if getattr(autoround, "mllm", False):
                    from auto_round.utils.model import mllm_load_model

                    model, _, loaded_tokenizer, _ = mllm_load_model(
                        eval_folder,
                        device=device_str,
                        torch_dtype=eval_model_dtype,
                        trust_remote_code=not args.disable_trust_remote_code,
                    )
                    if tokenizer is None:
                        tokenizer = loaded_tokenizer
                else:
                    from auto_round.utils.model import llm_load_model

                    model, loaded_tokenizer = llm_load_model(
                        eval_folder,
                        device=device_str,
                        torch_dtype=eval_model_dtype,
                        trust_remote_code=not args.disable_trust_remote_code,
                    )
                    model.eval()
                    if tokenizer is None:
                        tokenizer = loaded_tokenizer
            elif not args.eval_task_by_task:
                # eval_task_by_task dispatches by itself; HFLM never moves a passed-in model.
                model = prepare_model_for_eval(
                    model, device_manager.device_map, get_model_dtype(args.eval_model_dtype, "auto")
                )

        # Evaluate with model instance
        evaluate_with_model_instance(model, tokenizer, device_str, args)
    else:
        # Evaluate with model path
        evaluate_with_model_path(eval_folder, device_str, autoround, args)
