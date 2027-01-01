# AutoRound for MLLMs

This feature is experimental and may be subject to changes, including potential bug fixes, API modifications, or
adjustments to default parameters

## Quantization

### API Usage (Gaudi2/CPU/GPU) Recommended

By default, AutoRound quantizes only the text modules of VLMs (`quant_nontext_module=False`). For weight quantization at 4 bits and above, omitting `dataset` selects 75% UltraChat with the model's chat template and 25% OpenCode. If the tokenizer has no usable chat template, it falls back to `NeelNanda/pile-10k`. W2/W3 and full multimodal quantization retain their previous defaults and model-specific calibration handling. Explicitly supplied datasets are unchanged. To quantize the entire model, enable `quant_nontext_module=True`; support for this feature is limited.

The following example explicitly selects `NeelNanda/pile-10k`. Omit `dataset` to use automatic selection.

```python
from auto_round import AutoRound  # same as llm, AutoRound can determine mllm automatically

model_name = "Qwen/Qwen2-VL-2B-Instruct"

## quantize the model
autoround = AutoRound(model_name, scheme="W4A16", dataset="NeelNanda/pile-10k", quant_nontext_module=False)
output_dir = "./tmp_autoround"
autoround.quantize_and_save(output_dir, format="auto_round")
```

- `dataset`: the dataset for calibration. Text-only calibration supports the default UltraChat/OpenCode mix and explicit text datasets such as `NeelNanda/pile-10k`. Multimodal calibration datasets include `llava_conv_58k`, `llava_instruct_80k`, and `llava_instruct_150k`; their feasibility has only been validated on five models so far. See the [calibration dataset study](../../../docs/calibration_acc.md) for the default mix and proportional sampling example.

- `quant_nontext_module`: whether to quantize non-text module, e.g. vision component.

for more hyperparameters introduction, please
refer [Homepage Detailed Hyperparameters](../../../README.md#quantization-scheme--configuration)

### Basic Usage

A user guide detailing the full list of supported arguments is provided by calling ```auto-round -h``` on the
terminal. Set the format you want in `format` and
multiple formats exporting has been supported. **Only five model families are supported now.

```bash
auto-round \
    --model Qwen/Qwen2-VL-2B-Instruct \
    --scheme w4a16 \
    --format "auto_round" \
    --output_dir ./tmp_autoround
```

### VLM & Omni Support Matrix

For most VLMs, we typically support the default quantization configuration, which involves quantizing only the language
component while excluding the visual component. Besides, we also support quantizing non-text modules of models that
follow the Hugging Face standard, i.e., those with a typical processor, though inference may have some issues due to
model architecture or kernel limitations. Audio models (MiMo-Audio, Qwen3-TTS, etc.) use text-only calibration
by default.

The dataset column below records calibration recipes for the listed checkpoints, not the current automatic defaults.

| Model                                         | calibration dataset | quant nontext module | Quantized Model Link                                                                                                                                                                                                                                                                                                                                                                                                                                             | 
|-----------------------------------------------|---------------------|----------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| allenai/Molmo                                 | pile                | X                    | [Molmo-7B-D-0924-int4-sym](https://huggingface.co/OPEA/Molmo-7B-D-0924-int4-sym-inc), [Molmo-72B-0924-int4-sym-gptq](https://huggingface.co/OPEA/Molmo-72B-0924-int4-sym-gptq-inc), [Molmo-72B-0924-int4-sym](https://huggingface.co/OPEA/Molmo-72B-0924-int4-sym-inc)                                                                                                                                                                                           |
| deepseek-ai/deepseek-vl2                      | pile/llava          | √                    | [deepseek-vl2-int4-sym-gptq](https://huggingface.co/OPEA/deepseek-vl2-int4-sym-gptq-inc)                                                                                                                                                                                                                                                                                                                                                                         |
| fancyfeast/llama-joycaption-beta-one-hf-llava | pile                | X                    | [NeoChen1024-int4-gptq](https://huggingface.co/NeoChen1024/llama-joycaption-beta-one-hf-llava-GPTQ-4bit-sym-autoround)                                                                                                                                                                                                                                                                                                                                           
| google/gemma-3                                | pile/llava          | √                    | [gemma-3-12b-it-AutoRound-gguf-q4-0](https://huggingface.co/OPEA/gemma-3-12b-it-AutoRound-gguf-q4-0), [gemma-3-27b-it-AutoRound-gguf-q4-0](https://huggingface.co/OPEA/gemma-3-27b-it-AutoRound-gguf-q4-0), [gemma-3-12b-it-int4-AutoRound](https://huggingface.co/OPEA/gemma-3-12b-it-int4-AutoRound), [gemma-3-27b-it-int4-AutoRound](https://huggingface.co/OPEA/gemma-3-27b-it-int4-AutoRound)                                                               |
| HuggingFaceTB/SmolVLM                         | pile/llava          | √                    | [SmolVLM-Instruct-int4-sym](https://huggingface.co/OPEA/SmolVLM-Instruct-int4-sym-inc)                                                                                                                                                                                                                                                                                                                                                                           |
| ibm-granite/granite-vision-3.2                | pile/llava          | -                    |                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| liuhaotian/Llava-v1.5                         | pile/llava          | X                    | [llava-v1.5-7b-int4-sym](https://huggingface.co/OPEA/llava-v1.5-7b-int4-sym-inc)                                                                                                                                                                                                                                                                                                                                                                                 |
| meta-llama/Llama-3.2-Vision                   | llava               | √                    | [Llama-3.2V-11B-cot-int4-sym](https://huggingface.co/OPEA/Llama-3.2V-11B-cot-int4-sym-inc), [Llama-3.2-11B-Vision-Instruct-qvision-int4-sym](https://huggingface.co/OPEA/Llama-3.2-11B-Vision-Instruct-qvision-int4-sym-inc), [Llama-3.2-90B-Vision-Instruct-int4-sym](https://huggingface.co/OPEA/Llama-3.2-90B-Vision-Instruct-int4-sym-inc), [Llama-3.2-11B-Vision-Instruct-int4-sym](https://huggingface.co/OPEA/Llama-3.2-11B-Vision-Instruct-int4-sym-inc) |
| microsoft/Phi3.5-Vision                       | pile/llava          | √                    | [Phi-3.5-vision-instruct-int4-sym](https://huggingface.co/OPEA/Phi-3.5-vision-instruct-int4-sym-inc), [Phi-3.5-vision-instruct-qvision-int4-sym](https://huggingface.co/OPEA/Phi-3.5-vision-instruct-qvision-int4-sym-inc)                                                                                                                                                                                                                                       |
| mistralai/Mistral-Small-3.1                   | pile/llava          | X                    | [Mistral-Small-3.1-24B-Instruct-2503-int4-AutoRound-gptq-sym](https://huggingface.co/OPEA/Mistral-Small-3.1-24B-Instruct-2503-int4-AutoRound-gptq-sym), [Mistral-Small-3.1-24B-Instruct-2503-int4-AutoRound-awq-sym](https://huggingface.co/OPEA/Mistral-Small-3.1-24B-Instruct-2503-int4-AutoRound-awq-sym)                                                                                                                                                     |
| moonshotai/Kimi-VL                            | pile/llava          | √                    |                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Qwen/Qwen2-VL                                 | pile/llava          | -                    | [Qwen2-VL-7B-Instruct-int4-sym](https://huggingface.co/OPEA/Qwen2-VL-7B-Instruct-int4-sym-inc), [Qwen2-VL-72B-Instruct-int4-sym](https://huggingface.co/OPEA/Qwen2-VL-72B-Instruct-int4-sym-inc), [Qwen2-VL-72B-Instruct-int2-sym](https://huggingface.co/OPEA/Qwen2-VL-72B-Instruct-int2-sym-inc)                                                                                                                                                               |
| Qwen/Qwen2.5-Omni                             | pile                | √                    | [Qwen2.5-Omni-7B](https://huggingface.co/Intel/Qwen2.5-Omni-7B-int4-AutoRound)                                                                                                                                                                                                                                                                                                                                                                                                   |
| Qwen/Qwen3-Omni                               | pile                | √                    | [Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound)                                                                                                                                                                                                                                                                                                                                                                          |
| Qwen/Qwen3-TTS                                 | pile/audiocaps                | X                    |                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| XiaomiMiMo/MiMo-Audio                          | pile/audiocaps                | X                    |                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| rhymes-ai/Aria                                | pile/llava          | √                    |                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| THUDM/CogVLM2                                 | pile/llava          | √                    | [cogvlm2-llama3-chat-19B-int4-sym](https://huggingface.co/OPEA/cogvlm2-llama3-chat-19B-int4-sym-inc), [cogvlm2-llama3-chat-19B-qvision-int4-sym](https://huggingface.co/OPEA/cogvlm2-llama3-chat-19B-qvision-int4-sym-inc)                                                                                                                                                                                                                                       |
| THUDM/glm-4v                                  | pile                | X                    | [glm-4v-9b-int4-sym](https://huggingface.co/OPEA/glm-4v-9b-int4-sym-inc)                                                                                                                                                                                                                                                                                                                                                                                         |

√ means support, - means support to export but cannot infer, X means not support.



<details>
<summary style="font-size:17px;">Calibration Dataset</summary>

For MLLMs quantizing only text modules at 4 bits and above, the default is **75% UltraChat + 25% OpenCode** when `dataset` is omitted. UltraChat uses the model's chat template; if no usable template is available, calibration falls back to `NeelNanda/pile-10k`. W2/W3 and full multimodal quantization retain their previous defaults. Model-specific handling still applies: models that do not support plain-text calibration (e.g. Llama-3.2-Vision) automatically switch to a Llava dataset and adjust the hyperparameters. Explicitly supplied datasets are unchanged.

Through argument --dataset(text file), user can use other datasets such as "liuhaotian/llava_conv_58k" "
liuhaotian/llava_instruct_80k", "liuhaotian/llava_instruct_150k" or a file path to use local file.
With `--quant_nontext_module`, a local file is read in the LLaVA format: a JSON list of questions with `image` and `conversations`. Without it, the file is read as text.

</details>

<details>
<summary style="font-size:17px;">Nontext Module Quantization</summary>

### New Models Support

#### Template

For autoround MLLMs, using Template to customize different operations for different models. User can use template to support new model which not in support list.
```python
from auto_round.compressors.mllm.processor import PROCESSORS
from auto_round.compressors.mllm.template import _register_template

model_type = model.config.model_type
_register_template(model_type=model_type, default_dataset="NeelNanda/pile-10k", processor=PROCESSORS["hf"])
```

#### Processor

Processor is callback interface for calling different processors, such as texts or images processors, for MLLMs. User
can define own processor and use registration function to declare. For more information, please refer to the relevant
code in ```auto_round/compressors/mllm/processor.py```.

</details>








