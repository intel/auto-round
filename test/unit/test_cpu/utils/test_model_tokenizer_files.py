import pytest

from auto_round.utils import llm_load_model
from auto_round.utils.model import _check_local_model_dir, _resolve_local_model_dir


@pytest.mark.unit
def test_local_model_dir_missing_config(tmp_path):
    model_dir = tmp_path / "empty"
    model_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="missing config"):
        _check_local_model_dir(str(model_dir))


@pytest.mark.unit
def test_local_model_dir_missing_weights(tmp_path):
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="missing weights"):
        _check_local_model_dir(str(model_dir))


@pytest.mark.unit
def test_local_model_dir_resolves_nested_subfolder(tmp_path):
    nested = tmp_path / "snapshot" / "ckpt"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (nested / "model.safetensors").write_bytes(b"")

    assert _resolve_local_model_dir(str(tmp_path / "snapshot")) == str(nested)
    assert _check_local_model_dir(str(tmp_path / "snapshot")) == str(nested)


@pytest.mark.unit
def test_local_model_dir_resolves_pipeline_subfolder(tmp_path):
    root = tmp_path / "pipeline"
    component = root / "transformer"
    component.mkdir(parents=True)
    (root / "model_index.json").write_text('{"transformer": ["diffusers", "Model"]}', encoding="utf-8")
    (component / "config.json").write_text('{"architectures": ["Model"]}', encoding="utf-8")
    (component / "model.safetensors").write_bytes(b"")

    assert _check_local_model_dir(str(root)) == str(component)


@pytest.mark.unit
def test_llm_load_model_reports_missing_tokenizer_files(tmp_path):
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="no (tokenizer files|vocabulary files)"):
        llm_load_model(str(model_dir))

