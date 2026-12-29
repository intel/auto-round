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
import shutil
import tempfile
import time
from functools import wraps
from pathlib import Path

import requests
import torch

from auto_round import envs
from auto_round.export.formats.gguf.config import ModelType
from auto_round.export.formats.gguf.convert import is_mmproj_tensor_name, wrapper_model_instance
from auto_round.export.formats.gguf.llama_cpp_conversion import get_conversion
from auto_round.export.formats.gguf.special_handle import handle_special_model
from auto_round.logger import logger
from auto_round.utils import (
    LazyImport,
    check_to_quantized,
    clear_memory,
    download_or_get_path,
    flatten_list,
    get_block_names,
    get_gguf_architecture,
    get_module,
)

TMP_DIR_NAME = "tmp_dir"

gguf = LazyImport("gguf")


def _snapshot_existing_gguf_files(output_dir, instances=()) -> dict[str, tuple[int, int]]:
    """Record (mtime_ns, size) of pre-existing output files so failure cleanup never deletes untouched artifacts."""
    snapshot: dict[str, tuple[int, int]] = {}
    candidates: list[str] = []
    if isinstance(output_dir, (str, os.PathLike)) and os.path.isdir(output_dir):
        try:
            for entry in os.scandir(output_dir):
                if entry.is_file() and entry.name.endswith(".gguf"):
                    candidates.append(entry.path)
        except OSError:
            pass
    for inst in instances:
        for target in (inst, getattr(inst, "impl", None)):
            if target is None:
                continue
            fname_out = getattr(target, "fname_out", None)
            if isinstance(fname_out, (str, os.PathLike)):
                candidates.append(os.fspath(fname_out))
    for path in candidates:
        abs_path = os.path.abspath(path)
        if abs_path in snapshot:
            continue
        try:
            st = os.stat(abs_path)
            if os.path.isfile(abs_path):
                snapshot[abs_path] = (st.st_mtime_ns, st.st_size)
        except OSError:
            pass
    return snapshot


def _remove_incomplete_gguf_outputs(inst, pre_existing_files: dict[str, tuple[int, int]] | None = None) -> None:
    """Close any open output handles and delete truncated target GGUF files written by this invocation."""
    opened_paths: list[str] = []
    fname_paths: list[str] = []
    for target in (inst, getattr(inst, "impl", None)):
        if target is None:
            continue
        writer = getattr(target, "gguf_writer", None)
        if writer is not None:
            fout_list = getattr(writer, "fout", None)
            if isinstance(fout_list, (list, tuple)):
                for fh in fout_list:
                    path = getattr(fh, "name", None)
                    if isinstance(path, (str, os.PathLike)):
                        opened_paths.append(os.fspath(path))
                    try:
                        fh.close()
                    except Exception:
                        pass
            elif fout_list is not None:
                path = getattr(fout_list, "name", None)
                if isinstance(path, (str, os.PathLike)):
                    opened_paths.append(os.fspath(path))
                try:
                    fout_list.close()
                except Exception:
                    pass
        fname_out = getattr(target, "fname_out", None)
        if isinstance(fname_out, (str, os.PathLike)):
            fname_paths.append(os.fspath(fname_out))

    paths_to_remove: list[str] = list(opened_paths)
    prior = pre_existing_files or {}
    for path in fname_paths:
        abs_path = os.path.abspath(path)
        if not os.path.isfile(abs_path):
            continue
        if abs_path not in prior:
            paths_to_remove.append(abs_path)
        else:
            try:
                st = os.stat(abs_path)
                if (st.st_mtime_ns, st.st_size) != prior[abs_path]:
                    paths_to_remove.append(abs_path)
            except OSError:
                pass

    for path in dict.fromkeys(paths_to_remove):
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError as exc:
                logger.warning("Failed to remove incomplete GGUF output %s: %s", path, exc)


def _clear_gguf_model_instances(
    *,
    remove_incomplete_outputs: bool = False,
    completed_instances: set[int] | None = None,
    pre_existing_files: dict[str, tuple[int, int]] | None = None,
) -> None:
    instances = globals().pop("gguf_model_instance_global", None)
    if not instances:
        return
    completed = completed_instances or set()
    for inst in instances:
        for target in (inst, getattr(inst, "impl", None)):
            writer = getattr(target, "gguf_writer", None)
            temp_file = getattr(writer, "temp_file", None)
            if temp_file is not None:
                try:
                    temp_file.close()
                except Exception:
                    pass
        if remove_incomplete_outputs and id(inst) not in completed:
            _remove_incomplete_gguf_outputs(inst, pre_existing_files=pre_existing_files)


def _clear_gguf_model_instances_on_error(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:
            _clear_gguf_model_instances(remove_incomplete_outputs=True)
            raise

    return wrapper


FTYPE_MAP: dict[str, gguf.LlamaFileType] = {
    "f32": gguf.LlamaFileType.ALL_F32,
    "f16": gguf.LlamaFileType.MOSTLY_F16,
    "bf16": gguf.LlamaFileType.MOSTLY_BF16,
    "q4_0": gguf.LlamaFileType.MOSTLY_Q4_0,
    "q4_1": gguf.LlamaFileType.MOSTLY_Q4_1,
    "q5_0": gguf.LlamaFileType.MOSTLY_Q5_0,
    "q5_1": gguf.LlamaFileType.MOSTLY_Q5_1,
    "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    "q2_k_s": gguf.LlamaFileType.MOSTLY_Q2_K_S,
    "q3_k_s": gguf.LlamaFileType.MOSTLY_Q3_K_S,
    "q3_k_m": gguf.LlamaFileType.MOSTLY_Q3_K_M,
    "q3_k_l": gguf.LlamaFileType.MOSTLY_Q3_K_L,
    "q4_k_s": gguf.LlamaFileType.MOSTLY_Q4_K_S,
    "q4_k_m": gguf.LlamaFileType.MOSTLY_Q4_K_M,
    "q5_k_s": gguf.LlamaFileType.MOSTLY_Q5_K_S,
    "q5_k_m": gguf.LlamaFileType.MOSTLY_Q5_K_M,
    "q6_k": gguf.LlamaFileType.MOSTLY_Q6_K,
    "q6_k_s": gguf.LlamaFileType.MOSTLY_Q6_K,
    "auto": gguf.LlamaFileType.GUESSED,
}


def _use_native_nontext_gguf_export(model_type, quant_nontext_module: bool) -> bool:
    return model_type == ModelType.MMPROJ and not quant_nontext_module


def _set_mmproj_output_path(model_instance):
    if model_instance.fname_out.is_dir():
        model_instance.fname_out = model_instance.fname_out / "mmproj-model.gguf"
    return model_instance


def create_model_class(
    output_dir,
    model,
    layer_config,
    backend="gguf:q4_0",
    low_cpu_mem_usage=False,
    model_type=ModelType.TEXT,
    device="cpu",
    quant_nontext_module: bool = False,
    is_auto_scheme: bool = False,
):
    tmp_work_dir = model.name_or_path
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isdir(tmp_work_dir):
        tmp_work_dir = download_or_get_path(tmp_work_dir)
    with torch.inference_mode():
        conversion = get_conversion(tmp_work_dir, model_type=model_type)
        is_mistral_format = "mistral" in model.config.model_type and "params.json" in os.listdir(tmp_work_dir)
        hparams = conversion.ModelBase.load_hparams(Path(tmp_work_dir), is_mistral_format)
        model_architecture = conversion.get_model_architecture(hparams, conversion.model_type(model_type))
        try:
            model_class = conversion.get_model_class(model_architecture, model_type=model_type)
        except NotImplementedError as exc:
            logger.error(f"Model {model_architecture} is not supported to export gguf format.")
            raise NotImplementedError(f"Model {model_architecture} is not supported to export gguf format.") from exc
        model_name = model.name_or_path.split("/")
        if len(model_name[-1]) == 0:
            model_name = model_name[-2]
        else:
            model_name = model_name[-1]

        native_nontext_export = _use_native_nontext_gguf_export(model_type, quant_nontext_module)
        output_type = "f32" if native_nontext_export else backend.split(":")[-1]
        if output_type.lower() not in FTYPE_MAP:
            raise TypeError(f"{output_type} type is not supported")
        output_type = FTYPE_MAP.get(output_type.lower())

        hparams.pop("quantization_config", None)
        if envs.AR_DISABLE_GGUF_MTP_EXPORT and getattr(model_class, "supports_mtp_export", False):
            model_class = type(
                f"AutoRound{model_class.__name__}",
                (model_class,),
                {"model_arch": model_class.model_arch, "no_mtp": True},
            )
        model_instance = model_class(
            dir_model=Path(tmp_work_dir),
            ftype=output_type,
            fname_out=Path(output_dir),
            is_big_endian=False,
            model_name=model_name,
            split_max_tensors=False,
            split_max_size=0,
            dry_run=False,
            small_first_shard=False,
            hparams=hparams,
        )
        if native_nontext_export:
            logger.info("Using native llama.cpp F32 export for non-text GGUF model")
            model_instance = _set_mmproj_output_path(model_instance)
        else:
            model_instance = wrapper_model_instance(
                model_instance,
                model=model,
                layer_config=layer_config,
                low_cpu_mem_usage=low_cpu_mem_usage,
                device=device,
                quant_nontext_module=quant_nontext_module,
                is_auto_scheme=is_auto_scheme,
            )
        model_instance = handle_special_model(model_instance, model_architecture)
        if os.path.isdir(output_dir):
            for target in (model_instance, getattr(model_instance, "impl", None)):
                writer = getattr(target, "gguf_writer", None)
                if (
                    writer is not None
                    and getattr(writer, "temp_file", None) is None
                    and getattr(writer, "split_max_tensors", 0) == 0
                    and getattr(writer, "split_max_size", 0) == 0
                    and len(getattr(writer, "tensors", ())) == 1
                    and len(writer.tensors[0]) == 0
                ):
                    writer.use_temp_file = True
                    writer.temp_file = tempfile.TemporaryFile(mode="w+b", dir=output_dir)  # noqa: SIM115
    return model_instance


@torch.inference_mode()
@_clear_gguf_model_instances_on_error
def pack_layer(
    name,
    model,
    backend,
    output_dir,
    layer_config,
    tokenizer,
    processor=None,
    image_processor=None,
    model_type=ModelType.TEXT,
    device="cpu",
    quant_nontext_module=False,
    is_auto_scheme=False,
):
    """Export the model to gguf format."""
    global gguf_model_instance_global
    if "gguf_model_instance_global" not in globals():
        gguf_model_instance_global = [
            create_model_class(
                output_dir,
                model,
                layer_config,
                backend,
                low_cpu_mem_usage=True,
                model_type=ModelType.TEXT,
                device=device,
                quant_nontext_module=quant_nontext_module,
                is_auto_scheme=is_auto_scheme,
            )
        ]
        if model_type == ModelType.MMPROJ:
            gguf_model_instance_global.append(
                create_model_class(
                    output_dir,
                    model,
                    layer_config,
                    backend,
                    low_cpu_mem_usage=True,
                    model_type=ModelType.MMPROJ,
                    device=device,
                    quant_nontext_module=quant_nontext_module,
                    is_auto_scheme=is_auto_scheme,
                )
            )

    if not hasattr(model, "last_layer_name_to_block_name"):
        block_name_to_last_layer_name = {}
        block_names = get_block_names(model, quant_vision=True)
        block_names_flatten = flatten_list(block_names)
        all_qlayer_name = []
        for n, m in model.named_modules():
            if not check_to_quantized(m):
                continue
            all_qlayer_name.append(n)
            for block_name in block_names_flatten:
                block_name_split = block_name.split(".")
                name_split = n.split(".")
                if len(name_split) < len(block_name_split) or name_split[: len(block_name_split)] != block_name_split:
                    continue
                block_name_to_last_layer_name[block_name] = n
        last_layer_name_to_block_name = {v: k for k, v in block_name_to_last_layer_name.items()}
        model.last_layer_name_to_block_name = last_layer_name_to_block_name
        names_in_blocks = []
        for block_name in block_names_flatten:
            block = get_module(model, block_name)
            for n, m in block.named_modules():
                if check_to_quantized(m):
                    names_in_blocks.append(m.global_name)

    if name in model.last_layer_name_to_block_name:
        # Packing block
        block = get_module(model, model.last_layer_name_to_block_name[name])
        for gguf_model in gguf_model_instance_global:
            is_mmproj_model = gguf_model.model_arch == gguf.MODEL_ARCH.MMPROJ
            if is_mmproj_model != is_mmproj_tensor_name(model.last_layer_name_to_block_name[name]):
                continue
            gguf_model.current_packing_block = model.last_layer_name_to_block_name[name]
            gguf_model.prepare_tensors()

        for n, m in block.named_modules():
            if hasattr(m, "weight"):
                m.weight = None
            if hasattr(m, "bias"):
                m.bias = None
        model.last_layer_name_to_block_name.pop(name)
        if len(model.last_layer_name_to_block_name) == 0:
            for gguf_model in gguf_model_instance_global:
                gguf_model.current_packing_block = None


@torch.inference_mode()
def save_quantized(
    output_dir,
    model=None,
    backend="gguf:q4_0",
    layer_config=None,
    mllm=False,
    device="cpu",
    quant_nontext_module=False,
    is_auto_scheme=False,
    **kwargs,
):
    """Export the model to gguf format."""
    st = time.time()
    global gguf_model_instance_global

    succeeded = False
    completed_instances: set[int] = set()
    pre_existing_files: dict[str, tuple[int, int]] = {}
    try:
        if "gguf_model_instance_global" not in globals():
            gguf_model_instance_global = [
                create_model_class(
                    output_dir,
                    model,
                    layer_config,
                    backend,
                    model_type=ModelType.TEXT,
                    device=device,
                    quant_nontext_module=quant_nontext_module,
                    is_auto_scheme=is_auto_scheme,
                )
            ]
            if mllm:
                gguf_model_instance_global.append(
                    create_model_class(
                        output_dir,
                        model,
                        layer_config,
                        backend,
                        model_type=ModelType.MMPROJ,
                        device=device,
                        quant_nontext_module=quant_nontext_module,
                        is_auto_scheme=is_auto_scheme,
                    )
                )

        pre_existing_files = _snapshot_existing_gguf_files(output_dir, gguf_model_instance_global)

        for gguf_model in gguf_model_instance_global:
            model_kind = "mmproj" if gguf_model.model_arch == gguf.MODEL_ARCH.MMPROJ else "text"
            logger.info("Start writing %s GGUF model to %s", model_kind, gguf_model.fname_out)
            gguf_model.write()
            completed_instances.add(id(gguf_model))
            rt = time.time() - st
            logger.info(f"Model successfully exported to {gguf_model.fname_out}, running time={rt}")
        succeeded = True
    finally:
        _clear_gguf_model_instances(
            remove_incomplete_outputs=not succeeded,
            completed_instances=completed_instances,
            pre_existing_files=pre_existing_files,
        )
        staging_writer = getattr(model, "_gguf_staging_writer", None)
        if staging_writer is not None:
            should_retain = not succeeded and (
                staging_writer.should_retain_on_failure()
                if hasattr(staging_writer, "should_retain_on_failure")
                else bool(getattr(staging_writer, "_resume_bound", False))
            )
            if not should_retain:
                try:
                    staging_writer.cleanup()
                except Exception as exc:
                    logger.warning("Failed to clean up GGUF staging directory: %s", exc)

    return model
