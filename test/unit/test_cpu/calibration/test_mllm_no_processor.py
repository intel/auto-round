import pytest
import torch

from auto_round.calibration.mllm import MLLMCalibrator


class _DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = type("Config", (), {"model_type": "qwen2_vl"})()
        self.calls = 0

    @property
    def device(self):
        return torch.device("cpu")

    def forward(self, **kwargs):
        self.calls += 1


def _make_calibrator(model, quant_nontext_module=False):
    cal = MLLMCalibrator.__new__(MLLMCalibrator)
    cal.model = model
    cal.tokenizer = object()
    cal.processor = None
    cal.image_processor = None
    cal.template = "default"
    cal.quant_nontext_module = quant_nontext_module
    cal.extra_data_dir = None
    cal.dataset = "NeelNanda/pile-10k"
    cal.seqlen = 8
    cal.seed = 42
    cal.batch_size = 1
    cal.trust_remote_code = False
    return cal


@pytest.mark.unit
def test_mllm_calib_text_only_fallback_without_processor(monkeypatch):
    import auto_round.calib_dataset as calib_dataset
    import auto_round.compressors.mllm.template as template_mod

    def _no_template(*args, **kwargs):
        raise AssertionError("get_template must not be called without a processor")

    monkeypatch.setattr(template_mod, "get_template", _no_template)
    monkeypatch.setattr(
        calib_dataset,
        "get_dataloader",
        lambda *args, **kwargs: [
            {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.ones(1, 3, dtype=torch.long),
            }
        ],
    )

    model = _DummyModel()
    cal = _make_calibrator(model)
    cal.calib(nsamples=1, bs=1)

    assert model.calls == 1


@pytest.mark.unit
def test_mllm_calib_rejects_nontext_quantization_without_processor():
    model = _DummyModel()
    cal = _make_calibrator(model, quant_nontext_module=True)

    with pytest.raises(ValueError, match="quant_nontext_module=True requires"):
        cal.calib(nsamples=1, bs=1)
