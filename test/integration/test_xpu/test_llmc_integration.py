import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from llmcompressor import oneshot
from llmcompressor.modifiers.autoround import AutoRoundModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

from auto_round.calib_dataset import get_dataset
from auto_round.experimental.qmodules.nvfp4 import NVFP4QuantLinear

recipe_str = """
quant_stage:
    quant_modifiers:
        AutoRoundModifier:
            ignore: ["lm_head"]
            iters: 10
            config_groups:
                group_0:
                    targets:
                        - "Linear"
                    input_activations: null
                    output_activations: null
                    weights:
                        num_bits: 4
                        type: "int"
                        symmetric: true
                        strategy: group
                        group_size: 128
"""

recipe_modifier_full = AutoRoundModifier(
    ignore=["lm_head"],
    iters=10,
    config_groups={
        "group_0": QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(num_bits=4, strategy="group", group_size=128),
        )
    },
)
recipe_modifier_nvfp4 = AutoRoundModifier(
    ignore=["lm_head"],
    iters=2,
    scheme="NVFP4",
)

recipe_modifier_mxfp4 = AutoRoundModifier(
    ignore=["lm_head"],
    iters=0,
    scheme="MXFP4",
)

w8a8_dynamic_recipe_modifier = AutoRoundModifier(
    ignore=["lm_head"],
    iters=0,
    config_groups={
        "group_0": QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(num_bits=8, type="float", strategy="channel"),
            input_activations=QuantizationArgs(num_bits=8, type="float", strategy="token", dynamic=True),
        )
    },
)

w8a8_static_recipe_modifier = AutoRoundModifier(
    ignore=["lm_head"],
    iters=0,
    config_groups={
        "group_0": QuantizationScheme(
            targets=["Linear"],
            weights=QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
            input_activations=QuantizationArgs(num_bits=8, type="float", strategy="tensor"),
        )
    },
)


@pytest.mark.skipif(torch.xpu.device_count() < 1, reason="test requires at least 1 XPU")
@pytest.mark.parametrize(
    "recipe",
    [
        recipe_str,
        recipe_modifier_full,
        recipe_modifier_nvfp4,
        recipe_modifier_mxfp4,
    ],
)
def test_oneshot_application(recipe, tmp_path, tiny_tiny_llama_model_path):
    output = tmp_path / "oneshot_output"
    model = tiny_tiny_llama_model_path
    tokenizer = AutoTokenizer.from_pretrained(model)
    dataset = get_dataset(
        tokenizer=tokenizer,
        seqlen=1024,
        nsamples=32,
    )

    oneshot(
        model=model,
        dataset=dataset,
        output_dir=output,
        recipe=recipe,
    )
    model_loaded = AutoModelForCausalLM.from_pretrained(output, device_map="xpu")

    # Check that the model is quantized
    # decompress() will attach a quantization_config to the model
    # as we decompress right away
    quantization_config = model_loaded.config.quantization_config.quantization_config
    assert quantization_config is not None

    # check config is set properly
    assert "lm_head" in quantization_config.ignore
    assert len(quantization_config.config_groups) == 1
    quant_scheme = quantization_config.config_groups["group_0"]
    assert isinstance(quant_scheme, QuantizationScheme)

    weight_args = quantization_config.config_groups["group_0"].weights
    assert isinstance(weight_args, QuantizationArgs)
    assert weight_args.num_bits == 4

    # Check a specific layer is quantized
    targeted_linear_layer = model_loaded.model.layers[2].self_attn.q_proj
    # NVFP4 checkpoints are loaded with AutoRound's NVFP4QuantLinear instead of compressed-tensors modules
    assert hasattr(targeted_linear_layer, "quantization_scheme") or isinstance(targeted_linear_layer, NVFP4QuantLinear)

    # Check lm-head is not quantized
    not_targeted = model_loaded.lm_head
    assert not hasattr(not_targeted, "quantization_scheme")
    assert not isinstance(not_targeted, NVFP4QuantLinear)


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="test requires at least 2 XPUs")
def test_oneshot_with_device_ids(tmp_path, tiny_tiny_llama_model_path):
    output = tmp_path / "oneshot_output"
    model = tiny_tiny_llama_model_path
    tokenizer = AutoTokenizer.from_pretrained(model)
    dataset = get_dataset(
        tokenizer=tokenizer,
        seqlen=512,
        nsamples=4,
    )

    recipe = AutoRoundModifier(
        ignore=["lm_head"],
        iters=10,
        config_groups={
            "group_0": QuantizationScheme(
                targets=["Linear"],
                weights=QuantizationArgs(num_bits=4, strategy="group", group_size=128),
            )
        },
        device_ids="0,1",
    )

    oneshot(
        model=model,
        dataset=dataset,
        output_dir=output,
        recipe=recipe,
    )
    model_loaded = AutoModelForCausalLM.from_pretrained(output, device_map="xpu")

    # Check that the model is quantized
    # decompress() will attach a quantization_config to the model
    # as we decompress right away
    quantization_config = model_loaded.config.quantization_config.quantization_config
    assert quantization_config is not None

    # check config is set properly
    assert "lm_head" in quantization_config.ignore
    assert len(quantization_config.config_groups) == 1
    quant_scheme = quantization_config.config_groups["group_0"]
    assert isinstance(quant_scheme, QuantizationScheme)

    weight_args = quantization_config.config_groups["group_0"].weights
    assert isinstance(weight_args, QuantizationArgs)
    assert weight_args.num_bits == 4

    # Check a specific layer is quantized
    targeted_linear_layer = model_loaded.model.layers[2].self_attn.q_proj
    assert hasattr(targeted_linear_layer, "quantization_scheme")

    # Check lm-head is not quantized
    not_targeted = model_loaded.lm_head
    assert not hasattr(not_targeted, "quantization_scheme")


@pytest.mark.skipif(torch.xpu.device_count() < 1, reason="test requires at least 1 XPU")
@pytest.mark.parametrize(
    "recipe",
    [w8a8_dynamic_recipe_modifier, w8a8_static_recipe_modifier],
)
def test_rtn_oneshot(recipe, tmp_path, tiny_tiny_llama_model_path):
    output = tmp_path / "oneshot_output"
    model = tiny_tiny_llama_model_path
    tokenizer = AutoTokenizer.from_pretrained(model)
    dataset = get_dataset(
        tokenizer=tokenizer,
        seqlen=1024,
        nsamples=32,
    )

    oneshot(
        model=model,
        dataset=dataset,
        output_dir=output,
        recipe=recipe,
    )
    model_loaded = AutoModelForCausalLM.from_pretrained(output, device_map="xpu")

    quantization_config = model_loaded.config.quantization_config.quantization_config
    assert quantization_config is not None

    # check config is set properly
    assert "lm_head" in quantization_config.ignore
    assert len(quantization_config.config_groups) == 1
    quant_scheme = quantization_config.config_groups["group_0"]
    assert isinstance(quant_scheme, QuantizationScheme)

    weight_args = quantization_config.config_groups["group_0"].weights
    act_args = quantization_config.config_groups["group_0"].input_activations
    assert isinstance(weight_args, QuantizationArgs)
    assert weight_args.num_bits == recipe.config_groups["group_0"].weights.num_bits
    assert weight_args.strategy == recipe.config_groups["group_0"].weights.strategy
    if act_args is not None:
        assert act_args.num_bits == recipe.config_groups["group_0"].input_activations.num_bits
        assert act_args.strategy == recipe.config_groups["group_0"].input_activations.strategy

    # Check a specific layer is quantized
    targeted_linear_layer = model_loaded.model.layers[2].self_attn.q_proj
    assert hasattr(targeted_linear_layer, "quantization_scheme")

    # Check lm-head is not quantized
    not_targeted = model_loaded.lm_head
    assert not hasattr(not_targeted, "quantization_scheme")
