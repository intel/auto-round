import pytest

from auto_round.utils import llm_load_model


@pytest.mark.unit
def test_llm_load_model_reports_missing_tokenizer_files(tmp_path):
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="No tokenizer files found"):
        llm_load_model(str(model_dir))
