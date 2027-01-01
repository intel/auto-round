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
"""Tests for the small pure helpers in ``auto_round/calib_dataset.py``."""

import ssl
import sys
import types
from unittest.mock import MagicMock

import pytest
from datasets import Dataset, Features, Sequence, Value


# ---------------------------------------------------------------------------
# register_dataset decorator
# ---------------------------------------------------------------------------
class TestRegisterDataset:
    def test_register_single_name(self):
        from auto_round.calib_dataset import CALIB_DATASETS, register_dataset

        @register_dataset("_test_ds_zzz_")
        class _StubDataset:
            pass

        try:
            assert "_test_ds_zzz_" in CALIB_DATASETS
            assert CALIB_DATASETS["_test_ds_zzz_"] is _StubDataset
        finally:
            CALIB_DATASETS.pop("_test_ds_zzz_", None)

    def test_register_multiple_names(self):
        from auto_round.calib_dataset import CALIB_DATASETS, register_dataset

        @register_dataset(["_a_", "_b_"])
        class _Dual:
            pass

        try:
            assert "_a_" in CALIB_DATASETS
            assert "_b_" in CALIB_DATASETS
        finally:
            CALIB_DATASETS.pop("_a_", None)
            CALIB_DATASETS.pop("_b_", None)

    def test_register_returns_class_unchanged(self):
        from auto_round.calib_dataset import CALIB_DATASETS, register_dataset

        @register_dataset("_return_check_")
        class _Returned:
            pass

        try:
            assert CALIB_DATASETS["_return_check_"] is _Returned
        finally:
            CALIB_DATASETS.pop("_return_check_", None)


# ---------------------------------------------------------------------------
# network failures and FineWeb-Edu routing
# ---------------------------------------------------------------------------
class TestDatasetNetworkErrors:
    def test_network_error_without_modelscope_prompts_install(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        monkeypatch.setattr(calib_dataset, "version", MagicMock(side_effect=calib_dataset.PackageNotFoundError))

        with pytest.raises(RuntimeError, match="pip install modelscope"):
            calib_dataset._fallback_to_fineweb_edu(
                ssl.SSLError("proxy unavailable"), MagicMock(), 128, "dataset", 42, 1
            )

    def test_network_error_with_modelscope_switches_to_fineweb_edu(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        fallback_dataset = MagicMock()
        load_dataset = MagicMock(return_value=fallback_dataset)
        warning = MagicMock()
        monkeypatch.setattr(calib_dataset, "version", MagicMock(return_value="1.0"))
        monkeypatch.setattr(calib_dataset, "_get_dataset_impl", load_dataset)
        monkeypatch.setattr(calib_dataset.logger, "warning", warning)
        tokenizer = MagicMock()

        result = calib_dataset._fallback_to_fineweb_edu(
            ssl.SSLError("proxy unavailable"), tokenizer, 128, "dataset", 42, 2
        )

        assert result is fallback_dataset
        load_dataset.assert_called_once_with(tokenizer, 128, "AI-ModelScope/fineweb-edu", 42, 2, False)
        assert "Automatically switching" in warning.call_args.args[0]

    def test_closed_http_client_is_treated_as_network_error(self):
        import auto_round.calib_dataset as calib_dataset

        error = RuntimeError("Cannot send a request, as the client has been closed.")

        assert calib_dataset._get_dataset_network_error(error) is error

    def test_modelscope_fineweb_network_error_is_not_retried(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        monkeypatch.setattr(calib_dataset, "version", MagicMock(return_value="1.0"))
        load_dataset = MagicMock()
        monkeypatch.setattr(calib_dataset, "_get_dataset_impl", load_dataset)
        error = ConnectionError("ModelScope is unavailable")

        with pytest.raises(ConnectionError, match="ModelScope is unavailable"):
            calib_dataset._fallback_to_fineweb_edu(error, MagicMock(), 128, "AI-ModelScope/fineweb-edu", 42, 1)

        load_dataset.assert_not_called()


class TestFineWebEduDataset:
    @staticmethod
    def _streaming_dataset_mock():
        dataset = MagicMock()
        dataset.n_shards = 1
        dataset.shuffle.return_value = dataset
        dataset.take.return_value = dataset
        dataset.map.return_value = dataset
        return dataset

    def test_alias_loads_huggingface_sample_without_modelscope(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        dataset = self._streaming_dataset_mock()
        load_dataset = MagicMock(return_value=dataset)
        monkeypatch.setattr(calib_dataset, "load_dataset", load_dataset)
        monkeypatch.delenv("AR_USE_MODELSCOPE", raising=False)
        monkeypatch.setitem(sys.modules, "modelscope", None)

        result = calib_dataset.get_fineweb_edu_dataset(MagicMock(), 128)

        assert result is dataset
        load_dataset.assert_called_once_with(
            "HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True
        )
        dataset.shuffle.assert_called_once_with(seed=42)
        dataset.take.assert_called_once_with(10000)

    def test_alias_loads_modelscope_sample_when_enabled(self, monkeypatch):
        import transformers.utils.versions as transformers_versions

        import auto_round.calib_dataset as calib_dataset

        streamed_samples = [
            {
                "text": "sample text",
                "input_ids": [1, 2, 3],
                "attention_mask": [1, 1, 1],
            }
        ]
        dataset = self._streaming_dataset_mock()
        dataset.take.return_value = streamed_samples
        load = MagicMock(return_value=dataset)
        modelscope = types.ModuleType("modelscope")
        modelscope.MsDataset = types.SimpleNamespace(load=load)
        monkeypatch.setitem(sys.modules, "modelscope", modelscope)
        monkeypatch.setenv("AR_USE_MODELSCOPE", "1")
        monkeypatch.setattr(transformers_versions, "require_version", MagicMock())

        tokenizer = MagicMock(
            side_effect=lambda texts, **kwargs: {
                "input_ids": [[1, 2, 3] for _ in texts],
                "attention_mask": [[1, 1, 1] for _ in texts],
            }
        )
        result = calib_dataset.get_fineweb_edu_dataset(tokenizer, 128)

        assert isinstance(result, Dataset)
        assert len(result) == 1
        load.assert_called_once_with(
            "AI-ModelScope/fineweb-edu", subset_name="sample-10BT", split="train", use_streaming=True
        )
        dataset.take.assert_called_once_with(10000)


class TestNemotronPretrainingDataset:
    @pytest.mark.parametrize("split,expected", [(None, "train"), ("validation", "validation"), (["train"], "train")])
    def test_split_is_forwarded(self, monkeypatch, split, expected):
        import auto_round.calib_dataset as calib_dataset

        streamed = MagicMock()
        streamed.shuffle.return_value = streamed
        streamed.take.return_value = [{"text": "sample text"}]
        load_dataset = MagicMock(return_value=streamed)
        monkeypatch.setattr(calib_dataset, "load_dataset", load_dataset)
        monkeypatch.setattr(calib_dataset, "_make_map_fingerprint", lambda *a, **k: "nemotron-test")
        tokenizer = MagicMock(
            side_effect=lambda texts, **kwargs: {
                "input_ids": [[1, 2, 3] for _ in texts],
                "attention_mask": [[1, 1, 1] for _ in texts],
            }
        )

        result = calib_dataset.get_nemotron_pretraining_dataset(tokenizer, 128, split=split)

        assert len(result) == 1
        load_dataset.assert_called_once_with(
            "nvidia/Nemotron-Pretraining-Dataset-sample",
            name="Nemotron-CC-High-Quality",
            split=expected,
            streaming=True,
        )

    def test_rejects_multiple_splits(self):
        import auto_round.calib_dataset as calib_dataset

        with pytest.raises(ValueError, match="one split"):
            calib_dataset.get_nemotron_pretraining_dataset(MagicMock(), 128, split=["train", "validation"])


# ---------------------------------------------------------------------------
# _make_map_fingerprint
# ---------------------------------------------------------------------------
class TestMakeMapFingerprint:
    def test_deterministic_for_same_inputs(self):
        from auto_round.calib_dataset import _make_map_fingerprint

        ds = MagicMock()
        ds._fingerprint = "fp_abc"
        tok = MagicMock()
        tok.name_or_path = "tok_xyz"

        fp1 = _make_map_fingerprint(ds, tok, 128, False, None)
        fp2 = _make_map_fingerprint(ds, tok, 128, False, None)
        assert fp1 == fp2

    def test_different_seqlen_changes_fingerprint(self):
        from auto_round.calib_dataset import _make_map_fingerprint

        ds = MagicMock()
        ds._fingerprint = "fp_abc"
        tok = MagicMock()
        tok.name_or_path = "tok_xyz"

        fp1 = _make_map_fingerprint(ds, tok, 128, False, None)
        fp2 = _make_map_fingerprint(ds, tok, 256, False, None)
        assert fp1 != fp2

    def test_different_system_prompt_changes_fingerprint(self):
        from auto_round.calib_dataset import _make_map_fingerprint

        ds = MagicMock()
        ds._fingerprint = "fp_abc"
        tok = MagicMock()
        tok.name_or_path = "tok_xyz"

        fp1 = _make_map_fingerprint(ds, tok, 128, False, None)
        fp2 = _make_map_fingerprint(ds, tok, 128, False, "you are a bot")
        assert fp1 != fp2

    def test_different_apply_chat_template_changes_fingerprint(self):
        from auto_round.calib_dataset import _make_map_fingerprint

        ds = MagicMock()
        ds._fingerprint = "fp_abc"
        tok = MagicMock()
        tok.name_or_path = "tok_xyz"

        fp1 = _make_map_fingerprint(ds, tok, 128, False, None)
        fp2 = _make_map_fingerprint(ds, tok, 128, True, None)
        assert fp1 != fp2

    def test_missing_dataset_fingerprint_falls_back(self):
        from auto_round.calib_dataset import _make_map_fingerprint

        ds = object()  # no _fingerprint
        tok = MagicMock()
        tok.name_or_path = "tok_xyz"

        # Should still produce a valid hash without raising
        fp = _make_map_fingerprint(ds, tok, 128, False, None)
        assert isinstance(fp, str)
        assert len(fp) == 64  # sha256 hex digest length

    def test_returns_sha256_hex(self):
        from auto_round.calib_dataset import _make_map_fingerprint

        ds = MagicMock()
        ds._fingerprint = "x"
        tok = MagicMock()
        tok.name_or_path = "y"

        fp = _make_map_fingerprint(ds, tok, 64, True, "sys")
        assert isinstance(fp, str)
        assert all(c in "0123456789abcdef" for c in fp)


# ---------------------------------------------------------------------------
# get_dataset_len
# ---------------------------------------------------------------------------
class TestGetDatasetLen:
    def test_supports_len_protocol(self):
        from auto_round.calib_dataset import get_dataset_len

        class _Sized:
            def __len__(self):
                return 7

        assert get_dataset_len(_Sized()) == 7

    def test_falls_back_to_iteration(self):
        from auto_round.calib_dataset import get_dataset_len

        class _Iterable:
            def __iter__(self):
                return iter([1, 2, 3, 4, 5])

        assert get_dataset_len(_Iterable()) == 5

    def test_empty_iterable(self):
        from auto_round.calib_dataset import get_dataset_len

        class _Empty:
            def __iter__(self):
                return iter([])

        assert get_dataset_len(_Empty()) == 0

    def test_list_input(self):
        from auto_round.calib_dataset import get_dataset_len

        assert get_dataset_len([1, 2, 3]) == 3


# ---------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------
class TestSelect:
    def test_yields_requested_indices(self):
        from auto_round.calib_dataset import select

        data = ["a", "b", "c", "d", "e"]
        result = list(select(data, [1, 3]))
        assert result == ["b", "d"]

    def test_stops_at_max_index(self):
        """Iteration should stop once max requested index is reached."""
        from auto_round.calib_dataset import select

        def _gen():
            yield "a"
            yield "b"
            yield "c"
            yield "d"

        # select only [0] -> should stop after first element
        result = list(select(_gen(), [0]))
        assert result == ["a"]

    def test_empty_indices_raises(self):
        """``select`` requires at least one index (max() on empty raises)."""
        from auto_round.calib_dataset import select

        data = ["a", "b", "c"]
        with pytest.raises(ValueError):
            list(select(data, []))

    def test_out_of_range_indices_ignored(self):
        from auto_round.calib_dataset import select

        data = ["a", "b"]
        # 5 is out of range and greater than max([1, 5])=5; the loop will stop
        # because idx > max(indices) hits when idx=3 > 5? No, 3 < 5.
        # So actually iteration continues until idx > 5.
        result = list(select(data, [5]))
        # The function stops once idx > max; for [5] that's after idx=5,
        # but data only has 2 elements, so the generator simply exhausts.
        assert result == []


# ---------------------------------------------------------------------------
# apply_chat_template_to_samples
# ---------------------------------------------------------------------------
class TestApplyChatTemplateToSamples:
    def test_with_string_samples(self):
        from auto_round.calib_dataset import apply_chat_template_to_samples

        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<rendered text>"
        tokenizer.return_value = {
            "input_ids": [[1, 2, 3]],
            "attention_mask": [[1, 1, 1]],
        }

        result = apply_chat_template_to_samples(
            ["hello", "world"],
            tokenizer,
            seqlen=8,
        )
        assert "input_ids" in result
        # apply_chat_template should have been called for each sample
        assert tokenizer.apply_chat_template.call_count == 2

    def test_with_dict_messages(self):
        from auto_round.calib_dataset import apply_chat_template_to_samples

        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<rendered>"
        tokenizer.return_value = {"input_ids": [[1]]}

        # Each sample is a list of message dicts (multi-turn)
        samples = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]]
        apply_chat_template_to_samples(samples, tokenizer, seqlen=4)
        # The messages should be passed as-is (not wrapped in a new dict)
        args, _ = tokenizer.apply_chat_template.call_args
        msgs_arg = args[0]
        assert len(msgs_arg) == 2
        assert msgs_arg[0]["role"] == "user"
        assert msgs_arg[1]["role"] == "assistant"

    def test_with_system_prompt(self):
        from auto_round.calib_dataset import apply_chat_template_to_samples

        tokenizer = MagicMock()
        tokenizer.apply_chat_template.return_value = "<rendered>"
        tokenizer.return_value = {"input_ids": [[1]]}

        apply_chat_template_to_samples(["hello"], tokenizer, seqlen=4, system_prompt="you are helpful")
        args, _ = tokenizer.apply_chat_template.call_args
        msgs_arg = args[0]
        assert msgs_arg[0]["role"] == "system"
        assert msgs_arg[0]["content"] == "you are helpful"

    def test_fallback_when_template_fails(self):
        from auto_round.calib_dataset import apply_chat_template_to_samples

        tokenizer = MagicMock()
        # First call raises (the one with system prompt), second succeeds (fallback)
        tokenizer.apply_chat_template.side_effect = [
            Exception("template failed"),
            "<rendered without system>",
        ]
        tokenizer.return_value = {"input_ids": [[1]]}

        apply_chat_template_to_samples(["hello"], tokenizer, seqlen=4, system_prompt="system prompt")
        # Fallback call should have stripped the system role
        assert tokenizer.apply_chat_template.call_count == 2
        second_call_args = tokenizer.apply_chat_template.call_args_list[1]
        msgs_arg = second_call_args[0][0]
        assert all(m["role"] != "system" for m in msgs_arg)


def _bos_chat_tokenizer():
    """A tiny fast tokenizer that adds BOS itself and whose chat template also renders BOS (like Llama 3)."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "user:": 3, "assistant:": 4, "hello": 5, "p1": 6, "s1": 7}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>", unk_token="<unk>"
    )
    tokenizer.chat_template = (
        "{{ bos_token }}{% for m in messages %}{{ ' ' + m['role'] + ': ' + m['content'] }}{% endfor %}"
    )
    return tokenizer


class TestChatTemplateSingleBos:
    """Rendered chat text already starts with BOS; tokenizing it must not prepend a second one."""

    def test_apply_chat_template_to_samples(self):
        from auto_round.calib_dataset import apply_chat_template_to_samples

        tokenizer = _bos_chat_tokenizer()
        result = apply_chat_template_to_samples(["hello"], tokenizer, seqlen=16)
        assert result["input_ids"][0] == [1, 3, 5]

    def test_competition_math_with_chat_template(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        rows = Dataset.from_dict({"problem": ["p1"], "solution": ["s1"]})
        monkeypatch.setattr(calib_dataset, "load_dataset", lambda *a, **k: rows)
        tokenizer = _bos_chat_tokenizer()
        dataset = calib_dataset.get_competition_math_dataset(
            tokenizer, seqlen=4, split="train", apply_chat_template=True, nsamples=1
        )
        assert dataset[0]["input_ids"][:4] == [1, 3, 6, 4]


# ---------------------------------------------------------------------------
# _get_dataset_impl
# ---------------------------------------------------------------------------
class TestGetDatasetImpl:
    def test_fineweb_edu_loader_receives_requested_sample_limit(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        dataset = Dataset.from_dict(
            {
                "input_ids": [list(range(8))],
                "attention_mask": [[1] * 8],
            }
        )
        loader = MagicMock(return_value=dataset)
        monkeypatch.setattr(calib_dataset, "get_fineweb_edu_dataset", loader)
        monkeypatch.setattr(calib_dataset, "CALIB_DATASETS", {"fineweb-edu": loader})

        calib_dataset._get_dataset_impl(MagicMock(), 8, "fineweb-edu", nsamples=1)

        assert loader.call_args.kwargs["max_samples"] == calib_dataset._FINEWEB_EDU_MIN_CANDIDATES

    @pytest.mark.parametrize(
        "spec,column,expected",
        [
            ("openbmb/Ultra-FineWeb:split=zh", "content", "zh"),
            ("openbmb/Ultra-FineWeb", "content", "en"),
            ("HuggingFaceH4/ultrachat_200k:split=train_gen", "messages", "train_gen"),
            ("HuggingFaceH4/ultrachat_200k", "messages", "train_sft"),
        ],
    )
    def test_split_option_selects_the_split(self, monkeypatch, spec, column, expected):
        import auto_round.calib_dataset as calib_dataset

        text = "a calibration sample"
        rows = [text if column == "content" else [{"role": "user", "content": text}]] * 2
        load_dataset = MagicMock(return_value=Dataset.from_dict({column: rows}).to_iterable_dataset())
        monkeypatch.setattr(calib_dataset, "load_dataset", load_dataset)

        class Tokenizer:
            def __call__(self, texts, **kwargs):
                return {"input_ids": [list(range(8)) for _ in texts], "attention_mask": [[1] * 8 for _ in texts]}

        dataset = calib_dataset._get_dataset_impl(Tokenizer(), 8, spec, nsamples=2)

        assert load_dataset.call_args.kwargs["split"] == expected
        assert len(dataset) == 2

    def test_combines_sources_with_different_metadata_schemas(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        def dataset_loader(text_feature):
            def load_dataset(*args, **kwargs):
                return Dataset.from_dict(
                    {
                        "text": ["calibration sample"],
                        "input_ids": [list(range(8))],
                        "attention_mask": [[1] * 8],
                    },
                    features=Features(
                        {
                            "text": Value(text_feature),
                            "input_ids": Sequence(Value("int64")),
                            "attention_mask": Sequence(Value("int8")),
                        }
                    ),
                )

            return load_dataset

        monkeypatch.setattr(
            calib_dataset,
            "CALIB_DATASETS",
            {
                "string_metadata": dataset_loader("string"),
                "large_string_metadata": dataset_loader("large_string"),
            },
        )

        dataset = calib_dataset._get_dataset_impl(
            tokenizer=MagicMock(),
            seqlen=8,
            dataset_name="string_metadata,large_string_metadata",
            nsamples=2,
        )

        assert dataset.column_names == ["input_ids", "attention_mask"]
        assert len(dataset) == 2

    def test_preserves_single_source_metadata(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        def load_dataset(*args, **kwargs):
            return Dataset.from_dict(
                {
                    "source": ["unit-test"],
                    "input_ids": [list(range(8))],
                    "attention_mask": [[1] * 8],
                }
            )

        monkeypatch.setattr(calib_dataset, "CALIB_DATASETS", {"single_source": load_dataset})
        dataset = calib_dataset._get_dataset_impl(
            tokenizer=MagicMock(), seqlen=8, dataset_name="single_source", nsamples=1
        )

        assert dataset.column_names == ["source", "input_ids", "attention_mask"]


# ---------------------------------------------------------------------------
# _concat_samples_to_seqlen (sample-level packing of short traces)
# ---------------------------------------------------------------------------
class TestConcatSamplesToSeqlen:
    def test_packs_short_samples_into_full_length(self):
        import auto_round.calib_dataset as calib_dataset

        # Four samples of length 3 packed into seqlen=6 -> two full-length rows.
        ds = Dataset.from_dict({"input_ids": [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]})
        packed = calib_dataset._concat_samples_to_seqlen(ds, seqlen=6)
        assert len(packed) == 2
        for row in packed:
            assert len(row["input_ids"]) == 6
            assert len(row["attention_mask"]) == 6

    def test_oversized_sample_emits_single_sequence(self):
        import auto_round.calib_dataset as calib_dataset

        ds = Dataset.from_dict({"input_ids": [list(range(10))]})
        packed = calib_dataset._concat_samples_to_seqlen(ds, seqlen=4)
        assert len(packed) == 1
        assert len(packed[0]["input_ids"]) == 4

    def test_all_short_returns_original_unpacked(self):
        import auto_round.calib_dataset as calib_dataset

        # Single short sample can never reach seqlen -> original returned.
        ds = Dataset.from_dict({"input_ids": [[1, 2]]})
        packed = calib_dataset._concat_samples_to_seqlen(ds, seqlen=8)
        assert packed is ds


# ---------------------------------------------------------------------------
# competition_math: chat template rendered once (not twice)
# ---------------------------------------------------------------------------
class TestCompetitionMathChatTemplate:
    class _ChatTokenizer:
        name_or_path = "fake-chat"
        bos_token_id = 1
        eos_token_id = 2

        def __init__(self):
            self.chat_calls = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
            self.chat_calls += 1
            return " ".join(f"{m['role']}:{m['content']}" for m in messages)

        def __call__(self, texts, truncation=True, max_length=None, **kwargs):
            if isinstance(texts, str):
                texts = [texts]
            input_ids = [[ord(c) for c in t][:max_length] for t in texts]
            return {"input_ids": input_ids, "attention_mask": [[1] * len(x) for x in input_ids]}

    def test_chat_template_applied_once_per_sample(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        rows = Dataset.from_dict({"problem": ["p1", "p2", "p3"], "solution": ["s1", "s2", "s3"]})
        monkeypatch.setattr(calib_dataset, "load_dataset", lambda *a, **k: rows)

        tok = self._ChatTokenizer()
        calib_dataset.get_competition_math_dataset(tok, seqlen=4, split="train", apply_chat_template=True, nsamples=3)

        # Exactly one render per sample in the loop; the .map() tokenization must
        # NOT re-apply the template (regression guard for double application).
        assert tok.chat_calls == 3


# ---------------------------------------------------------------------------
# Sample allocation when mixing several calibration datasets
# ---------------------------------------------------------------------------
class TestMixedDatasetSampleAllocation:
    @staticmethod
    def _register(monkeypatch, name, num_rows, base):
        import auto_round.calib_dataset as calib_dataset

        def _get(**kwargs):
            input_ids = [[base + i, base + i + 1, base + i + 2, base + i + 3] for i in range(num_rows)]
            return Dataset.from_dict({"input_ids": input_ids, "attention_mask": [[1] * 4] * num_rows})

        monkeypatch.setitem(calib_dataset.CALIB_DATASETS, name, _get)

    @staticmethod
    def _count_by_source(dataset):
        counts = {}
        for row in dataset:
            source = int(row["input_ids"][0]) // 1000
            counts[source] = counts.get(source, 0) + 1
        return counts

    def test_small_dataset_listed_last_does_not_shrink_total(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        self._register(monkeypatch, "_ar_mix_big_", num_rows=100, base=1000)
        self._register(monkeypatch, "_ar_mix_small_", num_rows=5, base=2000)

        dataset = calib_dataset._get_dataset_impl(
            MagicMock(), seqlen=4, dataset_name="_ar_mix_big_,_ar_mix_small_", nsamples=20
        )

        assert len(dataset) == 20
        assert self._count_by_source(dataset) == {1: 15, 2: 5}

    def test_remaining_budget_is_shared_with_num_option(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        self._register(monkeypatch, "_ar_mix_a_", num_rows=100, base=1000)
        self._register(monkeypatch, "_ar_mix_b_", num_rows=100, base=2000)
        self._register(monkeypatch, "_ar_mix_c_", num_rows=100, base=3000)

        dataset = calib_dataset._get_dataset_impl(
            MagicMock(), seqlen=4, dataset_name="_ar_mix_a_:num=4,_ar_mix_b_,_ar_mix_c_", nsamples=20
        )

        assert len(dataset) == 20
        assert self._count_by_source(dataset) == {1: 4, 2: 8, 3: 8}

    @pytest.mark.parametrize(
        "ratios,nsamples,expected",
        [
            ([0.75, 0.25], 128, [96, 32]),
            ([0.75, 0.25], 2, [2, 0]),
            ([0.3333, 0.3333, 0.3333], 8, [3, 3, 2]),
            ([0.4996, 0.4996], 4096, [2048, 2048]),
            ([0.5004, 0.5004], 4096, [2048, 2048]),
        ],
    )
    def test_ratio_tolerance_preserves_exact_quotas(self, monkeypatch, ratios, nsamples, expected):
        import auto_round.calib_dataset as calib_dataset

        names = [f"_ar_ratio_{index}_" for index in range(len(ratios))]
        for index, name in enumerate(names):
            self._register(monkeypatch, name, num_rows=nsamples, base=(index + 1) * 10000)
        dataset_name = ",".join(f"{name}:ratio={ratio}" for name, ratio in zip(names, ratios))

        dataset = calib_dataset._get_dataset_impl(MagicMock(), seqlen=4, dataset_name=dataset_name, nsamples=nsamples)

        counts = [0] * len(ratios)
        for row in dataset:
            counts[int(row["input_ids"][0]) // 10000 - 1] += 1
        assert len(dataset) == nsamples
        assert counts == expected

    @pytest.mark.parametrize(
        "ratios",
        [
            [0.4995, 0.4995],
            [0.5005, 0.5005],
            [0.49, 0.49],
            [0.51, 0.51],
            [-0.1, 1.1],
            [0, 0],
        ],
    )
    def test_invalid_ratio_sum_is_rejected_before_loading(self, monkeypatch, ratios):
        import auto_round.calib_dataset as calib_dataset

        loader = MagicMock()
        monkeypatch.setattr(calib_dataset, "_get_generic_dataset", loader)
        dataset_name = ",".join(f"_ar_ratio_{index}_:ratio={ratio}" for index, ratio in enumerate(ratios))

        with pytest.raises(ValueError, match="Dataset ratios must be between 0 and 1 and sum to 1"):
            calib_dataset._get_dataset_impl(MagicMock(), seqlen=4, dataset_name=dataset_name, nsamples=128)

        loader.assert_not_called()

    @pytest.mark.parametrize(
        "dataset_name",
        [
            "_ar_ratio_a_:ratio=0.75,_ar_ratio_b_",
            "_ar_ratio_a_:ratio=0.75:num=3,_ar_ratio_b_:ratio=0.25",
            "_ar_ratio_a_:ratio=0.75,_ar_ratio_b_:num=1",
        ],
    )
    def test_missing_or_mixed_ratio_is_rejected_before_loading(self, monkeypatch, dataset_name):
        import auto_round.calib_dataset as calib_dataset

        loader = MagicMock()
        monkeypatch.setattr(calib_dataset, "_get_generic_dataset", loader)

        with pytest.raises(ValueError, match="Specify ratio for every dataset, without mixing ratio and num"):
            calib_dataset._get_dataset_impl(MagicMock(), seqlen=4, dataset_name=dataset_name, nsamples=4)

        loader.assert_not_called()

    def test_ratio_quota_shortage_after_filtering(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        dataset = Dataset.from_dict(
            {
                "input_ids": [[1, 2, 3, 4], [1, 2], [1, 2]],
                "attention_mask": [[1] * 4, [1] * 2, [1] * 2],
            }
        )
        loader = MagicMock(return_value=dataset)
        monkeypatch.setitem(calib_dataset.CALIB_DATASETS, "_ar_ratio_short_", loader)
        self._register(monkeypatch, "_ar_ratio_other_", num_rows=4, base=2000)

        with pytest.raises(ValueError, match="requested 3 samples, found 1 after filtering"):
            calib_dataset._get_dataset_impl(
                MagicMock(),
                seqlen=4,
                dataset_name="_ar_ratio_short_:ratio=0.75,_ar_ratio_other_:ratio=0.25",
                nsamples=4,
            )

    def test_multi_config_same_repo_quota_isolation(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        def _get(config=None, **kwargs):
            base = 1000 if config == "cfg_a" else 2000
            input_ids = [[base + i, base + i + 1, base + i + 2, base + i + 3] for i in range(50)]
            return Dataset.from_dict({"input_ids": input_ids, "attention_mask": [[1] * 4] * 50})

        monkeypatch.setitem(calib_dataset.CALIB_DATASETS, "_ar_multi_cfg_", _get)

        dataset = calib_dataset._get_dataset_impl(
            MagicMock(),
            seqlen=4,
            dataset_name="_ar_multi_cfg_:config=cfg_a:num=3,_ar_multi_cfg_:config=cfg_b",
            nsamples=10,
        )

        assert len(dataset) == 10
        assert self._count_by_source(dataset) == {1: 3, 2: 7}

    def test_configured_dataset_under_delivery_frees_budget_for_unconfigured(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        self._register(monkeypatch, "_ar_under_delivering_", num_rows=5, base=1000)
        self._register(monkeypatch, "_ar_unconfigured_", num_rows=50, base=2000)

        dataset = calib_dataset._get_dataset_impl(
            MagicMock(),
            seqlen=4,
            dataset_name="_ar_under_delivering_:num=10,_ar_unconfigured_",
            nsamples=10,
        )

        assert len(dataset) == 10
        assert self._count_by_source(dataset) == {1: 5, 2: 5}

    def test_configured_dataset_under_delivery_with_smaller_unconfigured_dataset(self, monkeypatch):
        import auto_round.calib_dataset as calib_dataset

        self._register(monkeypatch, "_ar_under_delivering_", num_rows=5, base=1000)
        self._register(monkeypatch, "_ar_unconfigured_small_", num_rows=3, base=2000)

        dataset = calib_dataset._get_dataset_impl(
            MagicMock(),
            seqlen=4,
            dataset_name="_ar_under_delivering_:num=10,_ar_unconfigured_small_",
            nsamples=10,
        )

        assert len(dataset) == 8
        assert self._count_by_source(dataset) == {1: 5, 2: 3}


# ---------------------------------------------------------------------------
# select_dataset helper and fallback handling
# ---------------------------------------------------------------------------
class TestSelectDataset:
    def test_select_dataset_fallback_handles_custom_or_failed_select(self):
        import auto_round.calib_dataset as calib_dataset

        class _CustomDataset:
            def __iter__(self):
                return iter(
                    [
                        {"input_ids": [101, 102], "attention_mask": [1, 1]},
                        {"input_ids": [201, 202], "attention_mask": [1, 1]},
                    ]
                )

            def __len__(self):
                return 2

        ds = _CustomDataset()
        result = calib_dataset.select_dataset(ds, [1])
        assert isinstance(result, Dataset)
        assert len(result) == 1
        assert result[0]["input_ids"] == [201, 202]

    def test_select_dataset_empty_indices(self):
        import auto_round.calib_dataset as calib_dataset

        class _CustomDataset:
            def __iter__(self):
                return iter([])

        ds = _CustomDataset()
        result = calib_dataset.select_dataset(ds, [])
        assert isinstance(result, Dataset)
        assert len(result) == 0

    def test_select_dataset_empty_indices_on_hf_dataset(self):
        import auto_round.calib_dataset as calib_dataset

        ds = Dataset.from_dict({"input_ids": [[1]], "attention_mask": [[1]]})
        result = calib_dataset.select_dataset(ds, [])
        assert len(result) == 0


# ---------------------------------------------------------------------------
# get_opencode_instruct_dataset packing
# ---------------------------------------------------------------------------
class TestOpenCodeInstructPacking:
    def test_every_packed_row_is_seqlen_long(self, monkeypatch):
        import auto_round.calib_dataset as cd

        bos, eos, seqlen = 1, 2, 16
        rows = [{"input": f"q{i}", "output": f"a{i}"} for i in range(8)]

        class _Stream:
            def shuffle(self, seed):
                return self

            def take(self, n):
                return rows[:n]

        def fake_tokenizer_function(examples):
            # every sample: BOS + 6 content ids + EOS
            input_ids = [[bos] + list(range(10 + 10 * i, 16 + 10 * i)) + [eos] for i in range(len(examples["text"]))]
            return {"input_ids": input_ids, "attention_mask": [[1] * len(ids) for ids in input_ids]}

        tokenizer = types.SimpleNamespace(bos_token_id=bos, eos_token_id=eos)
        monkeypatch.setattr(cd, "load_dataset", lambda *args, **kwargs: _Stream())
        monkeypatch.setattr(cd, "get_tokenizer_function", lambda *args, **kwargs: fake_tokenizer_function)

        dataset = cd.get_opencode_instruct_dataset(tokenizer, seqlen, nsamples=8)

        # 8 samples x 6 content ids = 48, each row holds BOS + 14 ids + EOS -> 3 full rows
        assert len(dataset) == 3
        for row in dataset:
            assert len(row["input_ids"]) == seqlen
            assert len(row["attention_mask"]) == seqlen
            assert row["input_ids"][0] == bos and row["input_ids"][-1] == eos
