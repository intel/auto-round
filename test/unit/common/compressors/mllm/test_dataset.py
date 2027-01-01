# Copyright (c) 2027 Intel Corporation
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
"""Unit tests for ``auto_round.compressors.mllm.dataset``."""

import dataclasses
import json
from types import SimpleNamespace

import pytest

from auto_round.compressors.mllm.dataset import get_mllm_dataloader
from auto_round.compressors.mllm.processor import BasicProcessor
from auto_round.compressors.mllm.template import TEMPLATES


class EchoProcessor(BasicProcessor):
    """Return the text and the image of a question as they arrive."""

    def get_input(self, text, images, **kwargs):
        return text, images

    @staticmethod
    def data_collator(batch):
        return batch[0]


@pytest.mark.parametrize("nsamples, expected", [(3, 3), (8, 5)])
def test_local_file_with_llava_questions(tmp_path, nsamples, expected):
    """A local file is read in the LLaVA format, also when it has fewer questions than ``nsamples``."""
    questions = [
        {
            "image": f"{i}.jpg",
            "conversations": [
                {"from": "human", "value": "<image>\nWhat is this?"},
                {"from": "gpt", "value": "word " * i},
            ],
        }
        for i in range(5)
    ]
    dataset = tmp_path / "questions.json"
    dataset.write_text(json.dumps(questions), encoding="utf-8")

    dataloader, _, seqlen = get_mllm_dataloader(
        dataclasses.replace(TEMPLATES["default"], processor=EchoProcessor()),
        model=SimpleNamespace(config=SimpleNamespace(model_type="tiny_vlm")),
        tokenizer=None,
        processor=None,
        dataset=str(dataset),
        extra_data_dir=str(tmp_path),
        seqlen=1024,
        nsamples=nsamples,
    )

    assert seqlen == 512
    assert list(dataloader) == [
        (
            [
                {"role": "user", "content": "<image>\nWhat is this?"},
                {"role": "assistant", "content": "word " * i},
            ],
            str(tmp_path / f"{i}.jpg"),
        )
        for i in range(expected)
    ]
