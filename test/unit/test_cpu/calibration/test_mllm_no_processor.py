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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from auto_round.calibration.mllm import MLLMCalibrator


@pytest.fixture
def calibrator():
    cal = MLLMCalibrator.__new__(MLLMCalibrator)
    cal.model = Mock(config=SimpleNamespace(model_type="qwen2_vl"), device=torch.device("cpu"))
    cal.model.name_or_path = ""
    cal.tokenizer = object()
    cal.processor = None
    cal.image_processor = None
    cal.template = None
    cal.dataset = "NeelNanda/pile-10k"
    cal.quant_nontext_module = False
    cal.trust_remote_code = False
    cal.seed = 42
    cal.seqlen = 8
    return cal


@pytest.mark.unit
@pytest.mark.parametrize("dataset", [None, "NeelNanda/pile-10k"])
def test_text_calibration_without_processor(calibrator, monkeypatch, dataset):
    from auto_round import calib_dataset
    from auto_round.compressors.mllm.processor import HFProcessor

    calibrator.dataset = dataset
    post_init = Mock(side_effect=AssertionError("multimodal processor must not be initialized"))
    monkeypatch.setattr(HFProcessor, "post_init", post_init)
    monkeypatch.setattr(calib_dataset, "get_default_calibration_dataset", lambda tokenizer: "NeelNanda/pile-10k")
    input_ids = torch.tensor([[1, 2, 3]])
    get_dataloader = Mock(return_value=[{"input_ids": input_ids}])
    monkeypatch.setattr(calib_dataset, "get_dataloader", get_dataloader)

    calibrator.calib(nsamples=1, bs=1)

    post_init.assert_not_called()
    get_dataloader.assert_called_once_with(
        calibrator.tokenizer, calibrator.seqlen, "NeelNanda/pile-10k", calibrator.seed, 1, 1, trust_remote_code=False
    )
    calibrator.model.assert_called_once_with(input_ids=input_ids)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("model_type", "quant_nontext", "dataset", "message"),
    [
        ("mllama", False, "NeelNanda/pile-10k", "does not support text-only calibration"),
        ("qwen2_vl", True, "NeelNanda/pile-10k", "quant_nontext_module=True"),
        ("qwen2_vl", False, "liuhaotian/llava_conv_58k", "Calibration dataset"),
        ("qwen2_vl", False, [{"text": "describe", "image": "image.png"}], "Raw calibration records"),
    ],
)
def test_missing_processor_rejects_multimodal_calibration(calibrator, model_type, quant_nontext, dataset, message):
    calibrator.model.config.model_type = model_type
    calibrator.quant_nontext_module = quant_nontext
    calibrator.dataset = dataset

    with pytest.raises(ValueError, match=message):
        calibrator.calib(nsamples=1, bs=1)

    calibrator.model.assert_not_called()


@pytest.mark.unit
def test_existing_template_without_hf_processor(calibrator, monkeypatch):
    from auto_round.compressors.mllm import dataset

    calibrator.model.config.model_type = "mistral3_2"
    calibrator.dataset = "liuhaotian/llava_conv_58k"
    calibrator.quant_nontext_module = True
    calibrator.batch_size = 1
    calibrator.extra_data_dir = None
    get_mllm_dataloader = Mock(return_value=([{"input_ids": torch.tensor([[1, 2, 3]])}], 1, 8))
    monkeypatch.setattr(dataset, "get_mllm_dataloader", get_mllm_dataloader)

    calibrator.calib(nsamples=1, bs=1)

    get_mllm_dataloader.assert_called_once()
    calibrator.model.assert_called_once()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dataset", "quant_nontext", "message"),
    [
        ("NeelNanda/pile-10k", True, "multimodal calibration"),
        ("liuhaotian/llava_conv_58k", False, "multimodal calibration"),
        ([{"text": "describe", "image": "image.png"}], False, "image calibration records"),
    ],
)
def test_llava_image_calibration_requires_image_processor(calibrator, monkeypatch, dataset, quant_nontext, message):
    from auto_round.compressors.mllm.processor import LlavaProcessor

    # Avoid loading the optional LLaVA package while selecting its real template.
    monkeypatch.setattr(LlavaProcessor, "post_init", Mock())
    calibrator.template = "llava"
    calibrator.dataset = dataset
    calibrator.quant_nontext_module = quant_nontext

    with pytest.raises(ValueError, match=message + " require[s]? a loaded image processor"):
        calibrator.calib(nsamples=1, bs=1)

    calibrator.model.assert_not_called()
