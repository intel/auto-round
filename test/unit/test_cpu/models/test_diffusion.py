import json
import os
import shutil
from test.helpers import get_model_path, transformers_version
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from packaging import version

from auto_round import AutoRound
from auto_round.calibration.diffusion import _prepare_pipeline_for_calibration
from auto_round.utils.model import diffusion_load_model

flux_name_or_path = get_model_path("black-forest-labs/FLUX.1-dev")


def test_diffusion_load_preserves_declared_fp32_modules(tmp_path):
    from diffusers import WanTransformer3DModel

    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        num_attention_heads=2,
        attention_head_dim=8,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=8,
        ffn_dim=32,
        num_layers=1,
        rope_max_seq_len=16,
    )
    transformer.save_pretrained(tmp_path / "transformer")
    model_index = {
        "_class_name": "TestPipeline",
        "transformer": ["diffusers", "WanTransformer3DModel"],
    }
    (tmp_path / "model_index.json").write_text(json.dumps(model_index))

    class Config(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    class TestPipeline:
        def __init__(self, model):
            self.transformer = model
            self.config = Config()
            self.components = {"transformer": model}

        @classmethod
        def from_pretrained(cls, path, torch_dtype, trust_remote_code=False):
            transformer_dtype = torch_dtype["transformer"] if isinstance(torch_dtype, dict) else torch_dtype
            model = WanTransformer3DModel.from_pretrained(
                os.path.join(path, "transformer"), torch_dtype=transformer_dtype
            )
            return cls(model)

        @staticmethod
        def load_config(path):
            return json.loads((tmp_path / "model_index.json").read_text())

    pipelines = SimpleNamespace(pipeline_utils=SimpleNamespace(DiffusionPipeline=TestPipeline))
    with patch("auto_round.utils.common.LazyImport", return_value=pipelines):
        for load_kwargs in ({"default_torch_dtype": torch.bfloat16}, {"model_dtype": "bf16"}):
            _, loaded = diffusion_load_model(str(tmp_path), **load_kwargs)

            assert loaded.dtype == torch.bfloat16
            assert loaded.patch_embedding.weight.dtype == torch.bfloat16
            assert loaded.condition_embedder.time_embedder.linear_1.weight.dtype == torch.float32
            assert loaded.blocks[0].norm2.weight.dtype == torch.float32


def test_diffusion_load_keeps_nextstep_repo_id():
    fake_pipe = SimpleNamespace(model="nextstep-model")

    with (
        patch(
            "transformers.AutoConfig.from_pretrained",
            return_value=SimpleNamespace(model_type="nextstep"),
        ) as auto_config,
        patch(
            "auto_round.special_model_handler.load_next_step_diffusion",
            return_value=(fake_pipe, fake_pipe.model),
        ) as nextstep_loader,
    ):
        pipe, model = diffusion_load_model("stepfun-ai/NextStep-1.1")

    auto_config.assert_called_once_with("stepfun-ai/NextStep-1.1", trust_remote_code=False)
    assert nextstep_loader.call_args.args[0] == "stepfun-ai/NextStep-1.1"
    assert pipe is fake_pipe
    assert model == "nextstep-model"


def test_diffusion_load_resolves_hub_repo_id(tmp_path):
    model_index = {
        "_class_name": "FakePipeline",
        "transformer": ["diffusers", "FakeTransformer"],
    }
    partial_cache = tmp_path / "partial-cache"
    partial_cache.mkdir()
    (partial_cache / "model_index.json").write_text(json.dumps(model_index))

    snapshot = tmp_path / "snapshot"
    (snapshot / "transformer").mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps(model_index))
    (snapshot / "transformer" / "config.json").write_text(json.dumps({"torch_dtype": "float32"}))

    class Config(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    download_calls = []

    class FakePipeline:
        def __init__(self, model):
            self.transformer = model
            self.config = Config()
            self.components = {"transformer": model}

        @classmethod
        def download(cls, repo_id, trust_remote_code=False):
            download_calls.append((repo_id, trust_remote_code))
            return snapshot

        @classmethod
        def from_pretrained(cls, path, torch_dtype, trust_remote_code=False):
            # The Hub repo id must have been downloaded with its components.
            assert os.path.isfile(os.path.join(path, "transformer", "config.json"))
            model = torch.nn.Linear(2, 2)
            model.config = Config({"torch_dtype": "float32"})
            return cls(model)

        @staticmethod
        def load_config(path):
            return json.loads((snapshot / "model_index.json").read_text())

    pipelines = SimpleNamespace(pipeline_utils=SimpleNamespace(DiffusionPipeline=FakePipeline))
    with (
        patch(
            "auto_round.utils.model.download_or_get_path",
            return_value=str(partial_cache),
        ),
        patch("auto_round.utils.common.LazyImport", return_value=pipelines),
        patch("transformers.AutoConfig.from_pretrained", side_effect=OSError("offline")),
    ):
        _, loaded = diffusion_load_model("org/fake-diffusion-repo", trust_remote_code=True)

    assert download_calls == [("org/fake-diffusion-repo", True)]
    assert isinstance(loaded, torch.nn.Linear)


def test_low_gpu_memory_diffusion_calibration_uses_model_cpu_offload():
    class Pipeline:
        device = torch.device("cpu")

        def __init__(self):
            self.offload_device = None

        def enable_model_cpu_offload(self, *, device):
            self.offload_device = device

        def to(self, _device):
            raise AssertionError("low GPU memory calibration must not move the full pipeline")

    pipe = Pipeline()

    mode = _prepare_pipeline_for_calibration(pipe, "cuda:0", low_gpu_mem_usage=True)

    assert mode == "model"
    assert pipe.offload_device == torch.device("cuda:0")


def test_regular_diffusion_calibration_moves_pipeline_to_device():
    class Pipeline:
        device = None

        def __init__(self):
            self.target_device = None

        def to(self, device):
            self.target_device = device

    pipe = Pipeline()
    target_device = torch.device("cpu")

    mode = _prepare_pipeline_for_calibration(pipe, target_device, low_gpu_mem_usage=False)

    assert mode is None
    assert pipe.target_device == target_device


def test_regular_diffusion_calibration_moves_all_components_when_pipeline_reports_target_device():
    class Pipeline:
        device = torch.device("cuda:0")

        def __init__(self):
            self.target_device = None

        def to(self, device):
            self.target_device = device

    pipe = Pipeline()
    target_device = torch.device("cuda:0")

    _prepare_pipeline_for_calibration(pipe, target_device, low_gpu_mem_usage=False)

    assert pipe.target_device == target_device


@pytest.fixture
def setup_flux():
    """Fixture to set up the Flux model and tokenizer."""
    from diffusers import AutoPipelineForText2Image

    model_name = flux_name_or_path
    # use bf16 to reduce the saved model size
    pipe = AutoPipelineForText2Image.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    output_dir = "./tmp/test_quantized_flux"
    return pipe, output_dir


def test_flux_saving(setup_flux):
    pipe, output_dir = setup_flux
    autoround = AutoRound(
        pipe,
        tokenizer=None,
        scheme="W4A16",
        iters=0,
        calib_num_inference_steps=2,
        disable_opt_rtn=True,
    )
    autoround.quantize_and_save(output_dir)
    assert os.path.exists(os.path.join(output_dir, "model_index.json"))
    assert os.path.exists(os.path.join(output_dir, "transformer", "quantization_config.json"))
    shutil.rmtree(output_dir, ignore_errors=True)


def test_flux(setup_flux):
    pipe, output_dir = setup_flux
    autoround = AutoRound(
        pipe,
        tokenizer=None,
        scheme="MXFP4",
        iters=0,
        calib_num_inference_steps=2,
        disable_opt_rtn=True,  # We change the logic, for opt-rtn, we always do calibration which is slow on cpu
    )
    # skip model saving since it takes much time
    autoround.quantize()
    shutil.rmtree(output_dir, ignore_errors=True)


def _build_empty_modular_pipeline():
    """A ModularPipeline with no components, so nothing is downloaded or loaded."""
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    class EmptyBlocks(SequentialPipelineBlocks):
        block_classes = []
        block_names = []

    return EmptyBlocks().init_pipeline()


def test_modular_pipeline_is_detected_as_diffusion():
    """A ModularPipeline is not a DiffusionPipeline, but it is still a diffusion model."""
    pytest.importorskip("diffusers.modular_pipelines")

    from auto_round.utils.model import detect_model_type, is_diffusion_model, is_mllm_model

    pipe = _build_empty_modular_pipeline()

    assert is_mllm_model(pipe) is False
    assert is_diffusion_model(pipe) is True
    assert detect_model_type(pipe) == "diffusion"


def test_pathless_models_do_not_share_mllm_cache_entry():
    """Each in-process model without a path must be inspected independently."""
    from auto_round.utils.model import _is_mllm_model_cache, is_mllm_model

    class VisionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = torch.nn.Linear(1, 1)

    _is_mllm_model_cache.clear()
    assert is_mllm_model(torch.nn.Linear(1, 1)) is False
    assert is_mllm_model(VisionModel()) is True
    assert None not in _is_mllm_model_cache


def test_modular_model_index_dir_is_detected_as_diffusion(tmp_path):
    """Modular Diffusers ships modular_model_index.json instead of model_index.json."""
    pytest.importorskip("diffusers.modular_pipelines")

    from auto_round.utils.model import diffusion_load_model, is_diffusion_model

    (tmp_path / "modular_model_index.json").write_text("{}", encoding="utf-8")

    assert is_diffusion_model(str(tmp_path)) is True
    with pytest.raises(NotImplementedError, match="Modular Diffusers"):
        diffusion_load_model(str(tmp_path))


@pytest.mark.parametrize("index_name", ["model_index.json", "modular_model_index.json"])
def test_pipeline_index_fallback_when_auto_config_fails(tmp_path, monkeypatch, index_name):
    from auto_round.utils import model as model_utils

    monkeypatch.setattr(model_utils, "check_diffusers_installed", lambda: None)
    (tmp_path / "config.json").write_text('{"model_type":', encoding="utf-8")
    (tmp_path / index_name).write_text("{}", encoding="utf-8")

    assert model_utils.detect_model_type(str(tmp_path)) == "diffusion"


@pytest.mark.parametrize("config_contents", [None, '{"model_type":', '{"model_type": "diffusers"}'])
def test_model_detection_reports_local_config_error(tmp_path, config_contents):
    from auto_round.utils.model import detect_model_type

    config_path = tmp_path / "config.json"
    if config_contents is not None:
        config_path.write_text(config_contents, encoding="utf-8")

    with pytest.raises(FileNotFoundError if config_contents is None else ValueError) as error:
        detect_model_type(str(tmp_path))

    assert str(config_path) in str(error.value)
    assert error.value.__cause__ is not None


# def test_flux_calib(setup_flux):
#     pipe, output_dir = setup_flux
#     autoround = AutoRound(
#         pipe,
#         tokenizer=None,
#         scheme="NVFP4",
#         iters=1,
#         calib_num_inference_steps=2,
#         nsamples=2,
#         dataset="coco2014",
#     )
#     # skip model saving since it takes much time
#     all_inputs = autoround.cache_inter_data(["transformer_blocks.0"], 2)
#     assert len(all_inputs["transformer_blocks.0"]["hidden_states"]) == 4
#     shutil.rmtree(output_dir, ignore_errors=True)
