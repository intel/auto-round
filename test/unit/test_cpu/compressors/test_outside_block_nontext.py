import pytest
import torch
from torch import nn

from auto_round.compressors.utils import _get_quantized_layer_names_outside_blocks


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_tower = nn.ModuleDict({"encoder": nn.Linear(4, 4)})
        self.lm_head = nn.Linear(4, 4)


@pytest.mark.unit
def test_outside_block_layers_skip_nontext_towers_when_not_quantized():
    model = _Model()
    layer_config = {
        "vision_tower.encoder": {"bits": 4, "data_type": "int"},
        "lm_head": {"bits": 4, "data_type": "int"},
    }

    names = _get_quantized_layer_names_outside_blocks(
        model, layer_config, (nn.Linear,), [], quant_nontext_module=False
    )
    assert names == ["lm_head"]

    names = _get_quantized_layer_names_outside_blocks(
        model, layer_config, (nn.Linear,), [], quant_nontext_module=True
    )
    assert sorted(names) == ["lm_head", "vision_tower.encoder"]
