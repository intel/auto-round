import pytest

from auto_round.utils.model import is_diffusion_model, is_mllm_model


@pytest.mark.unit
def test_is_diffusion_model_reports_missing_local_config(tmp_path):
    model_dir = tmp_path / "missing"
    model_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="No config.json or model_index.json"):
        is_diffusion_model(str(model_dir))


@pytest.mark.unit
def test_is_diffusion_model_reports_corrupt_local_config(tmp_path):
    model_dir = tmp_path / "corrupt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":', encoding="utf-8")

    with pytest.raises(ValueError, match="Failed to parse config file"):
        is_diffusion_model(str(model_dir))


@pytest.mark.unit
def test_is_mllm_model_reports_corrupt_local_config(tmp_path):
    model_dir = tmp_path / "corrupt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":', encoding="utf-8")

    with pytest.raises(ValueError, match="Failed to read config file"):
        is_mllm_model(str(model_dir))
