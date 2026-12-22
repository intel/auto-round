import pytest
import transformers

from auto_round.utils import llm_load_model


@pytest.mark.unit
def test_llm_load_model_loads_model_before_tokenizer(tmp_path, monkeypatch):
    model_dir = tmp_path / "ckpt"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")

    tokenizer_calls = []
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *args, **kwargs: tokenizer_calls.append(args)),
    )

    def fail_model(*args, **kwargs):
        raise RuntimeError("incomplete local checkpoint")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(fail_model))

    with pytest.raises(RuntimeError, match="incomplete local checkpoint"):
        llm_load_model(str(model_dir))

    assert tokenizer_calls == []
