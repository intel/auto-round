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

from unittest.mock import patch

import pytest
import torch

from auto_round.compressors.diffusion import cfg_prediction_nmse


def test_cfg_error_can_increase_when_both_branches_improve():
    reference_positive = torch.full((2,), 2.0, dtype=torch.bfloat16)
    reference_negative = torch.ones_like(reference_positive)
    baseline = cfg_prediction_nmse(
        reference_positive, reference_negative, reference_positive + 0.5, reference_negative + 0.5, guidance_scale=4.0
    )
    candidate = cfg_prediction_nmse(
        reference_positive, reference_negative, reference_positive + 0.25, reference_negative - 0.25, guidance_scale=4.0
    )

    assert baseline == pytest.approx({"positive_nmse": 0.0625, "negative_nmse": 0.25, "cfg_nmse": 0.01})
    assert candidate == pytest.approx({"positive_nmse": 0.015625, "negative_nmse": 0.0625, "cfg_nmse": 0.1225})
    assert candidate["positive_nmse"] < baseline["positive_nmse"]
    assert candidate["negative_nmse"] < baseline["negative_nmse"]
    assert candidate["cfg_nmse"] > baseline["cfg_nmse"]


@pytest.mark.parametrize("scale, branch", [(0.0, "negative_nmse"), (1.0, "positive_nmse")])
def test_cfg_scale_limits(scale, branch):
    positive = torch.tensor([2.0, 3.0])
    negative = torch.tensor([1.0, 4.0])
    result = cfg_prediction_nmse(positive, negative, positive + 0.25, negative - 0.5, guidance_scale=scale)
    assert result["cfg_nmse"] == pytest.approx(result[branch])


def test_cfg_zero_reference():
    reference = torch.zeros(2)
    result = cfg_prediction_nmse(reference, reference, torch.ones(2), reference, guidance_scale=1.0)
    assert result == {"positive_nmse": float("inf"), "negative_nmse": 0.0, "cfg_nmse": float("inf")}


def test_cfg_rejects_mismatched_shapes():
    reference = torch.ones(2)
    with pytest.raises(ValueError, match="same non-empty shape"):
        cfg_prediction_nmse(reference, reference, torch.ones(1), reference, guidance_scale=4.0)


def test_cfg_optional_logging():
    reference = torch.ones(2)
    with patch("auto_round.compressors.diffusion.eval.logger.info") as log:
        cfg_prediction_nmse(reference, reference, reference, reference, guidance_scale=4.0)
        log.assert_not_called()
        cfg_prediction_nmse(
            reference, reference, reference, reference, guidance_scale=4.0, timestep=999, expert="high", log=True
        )
        log.assert_called_once()
        assert "999" in log.call_args.args[0]
        assert "high" in log.call_args.args[0]


def test_cfg_guidance_matches_bfloat16_scheduler_arithmetic():
    reference_positive = torch.tensor([1.02, 2.01], dtype=torch.bfloat16)
    reference_negative = torch.tensor([0.97, 1.23], dtype=torch.bfloat16)
    positive = reference_positive + 0.125
    negative = reference_negative - 0.0625
    scale = 3.7
    reference_guided = (reference_negative + scale * (reference_positive - reference_negative)).float()
    guided = (negative + scale * (positive - negative)).float()
    expected = ((guided - reference_guided).square().sum() / reference_guided.square().sum()).item()
    result = cfg_prediction_nmse(reference_positive, reference_negative, positive, negative, guidance_scale=scale)
    assert result["cfg_nmse"] == pytest.approx(expected)
