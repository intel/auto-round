### Fake quantization results

We tested with a fake model because the main branch currently has layer name mismatches between Transformers and GGUF.

~~~bash
python3 -m auto_round Qwen/Qwen3-8B     --scheme "gguf:q2_k_s,gguf:q4_k_s"     --bits 3.5     --ignore_scale_zp_bits     --iters 0     --format fake     --output_dir "./test_gguf"
~~~


eval

~~~
# Start vLLM serve
vllm serve ./test_gguf/Qwen3-8B-w2g16/ --port 8000 --max-model-len 8192 --host 127.0.0.1 --served-model-name qwen3-8b

# Perform five repeated evaluations on math_500 and gpqa_diamond.
evalscope eval --model qwen3-8b --api-url http://127.0.0.1:8000/v1   --api-key EMPTY   --datasets math_500 gpqa_diamond  --eval-batch-size 64  --generation-config "{\"n\":5}"

# Evaluate mmlu_pro
evalscope eval --model qwen3-8b --api-url http://127.0.0.1:8001/v1   --api-key EMPTY   --datasets mmlu_pro  --eval-batch-size 128
~~~
| evalscope, options q2ks,q4ks avgbits 3.5, ignore_scale_zp | math_500 (repeat=5) | gpqa_diamond (repeat=5) | mmlu_pro |
|-----------------------------------------------------------|---------------------|-------------------------|----------|
| qwen3-8b: BF16                                            | 0.8083              | 0.4586                  | 0.6934   |
| qwen3-8b: Fake quantized model                            | 0.7924              | 0.4313                  | 0.6751   |

| evalscope, options q2ks,q4ks avgbits 3.5, ignore_scale_zp | math_500 (repeat=5) | gpqa_diamond (repeat=5) | mmlu_pro |
|-----------------------------------------------------------|---------------------|-------------------------|----------|
| qwen3.5-4b: BF16                                          | 0.5365              | 0.3263                  | 0.5891   |
| qwen3.5-4b: Fake quantized model                          | 0.505               | 0.3172                  | 0.5948   |


### GGUF model evaluation results

**Unless explicitly stated otherwise, no AutoRound tuning is applied.**

> **Note:** For GGUF AutoScheme (`mixed[...]`), `default_shared_layers=False` (`--disable_default_shared_layers`) is the default because GGUF stores projections as separate tensors rather than vLLM-style fused kernels. Both `default_shared_layers=False` and `default_shared_layers=True` results are listed below for comparison.

#### Evaluation with lm-eval

```bash
lm_eval --model hf --model_args pretrained=test_gguf/,gguf_file=Qwen3-8B-Q4_K_M.gguf --device cuda:0 --tasks arc_challenge,arc_easy,boolq,hellaswag,lambada_openai,mmlu,openbookqa,piqa,truthfulqa_mc1,winogrande
```
| Qwen3-8B | Quant Type | Actual Bits | Avg Acc | arc_challenge | arc_easy | boolq | hellaswag | lambada_openai | openbookqa | piqa | truthfulqa_mc1 | winogrande | mmlu |
|--------|------------|-------------|---------|---------------|----------|-------|-----------|----------------|------------|------|----------------|------------|------|
| f16 | f16 | 16 | 0.6326 | 0.5546 | 0.8333 | 0.8664 | 0.5717 | 0.6416 | 0.3140 | 0.7671 | 0.3672 | 0.6796 | 0.7301 |
| auto_round | 2.5b mixed[q2,q3,q4] (default_shared_layers=False) | 3.09 | 0.6047 | 0.5009 | 0.8039 | 0.8511 | 0.5130 | 0.6552 | 0.2960 | 0.7470 | 0.3244 | 0.6717 | 0.6844 |
| auto_round | 2.5b mixed[q2,q3,q4] (default_shared_layers=True) | 3.09 | 0.5993 | 0.4846 | 0.7988 | 0.8456 | 0.5004 | 0.6509 | 0.2900 | 0.7476 | 0.3293 | 0.6638 | 0.6824 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] (default_shared_layers=False) | 3.11 | 0.6015 | 0.5009 | 0.8022 | 0.8550 | 0.5038 | 0.6553 | 0.2860 | 0.7443 | 0.3244 | 0.6622 | 0.6812 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] (default_shared_layers=True) | 3.11 | 0.5932 | 0.4881 | 0.7887 | 0.8450 | 0.4980 | 0.6476 | 0.2780 | 0.7427 | 0.3219 | 0.6440 | 0.6785 |
| auto_round | 2.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=False) | 3.11 | 0.6006 | 0.5077 | 0.8064 | 0.8514 | 0.5031 | 0.6567 | 0.2860 | 0.7388 | 0.3121 | 0.6622 | 0.6811 |
| auto_round | 2.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=True) | 3.11 | 0.5932 | 0.4881 | 0.7887 | 0.8450 | 0.4980 | 0.6476 | 0.2780 | 0.7427 | 0.3219 | 0.6440 | 0.6785 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=False) | 3.11 | 0.6119 | 0.5128 | 0.8098 | 0.8483 | 0.5185 | 0.6505 | 0.3080 | 0.7519 | 0.3341 | 0.7001 | 0.6847 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=True) | 3.11 | 0.6085 | 0.5111 | 0.8119 | 0.8471 | 0.5164 | 0.6451 | 0.2980 | 0.7492 | 0.3403 | 0.6835 | 0.6829 |
| unsloth | Q2_K | 3.20 | 0.6075 | 0.5145 | 0.8051 | 0.8526 | 0.5309 | 0.6255 | 0.3166 | 0.7530 | 0.3452 | 0.6590 | 0.6729 |
| bartowski | Q2_K | 3.20 | 0.6071 | 0.5128 | 0.8018 | 0.8511 | 0.5312 | 0.6257 | 0.3100 | 0.7568 | 0.3366 | 0.6677 | 0.6772 |
| unsloth | Q2_K_L | 3.34 | 0.6078 | 0.5128 | 0.8068 | 0.8529 | 0.5295 | 0.6276 | 0.3189 | 0.7546 | 0.3427 | 0.6567 | 0.6750 |
| bartowski | Q2_K_L | 3.79 | 0.6076 | 0.5162 | 0.8018 | 0.8449 | 0.5306 | 0.6266 | 0.3120 | 0.7606 | 0.3305 | 0.6717 | 0.6806 |
| unsloth | Q3_K_M | 4.02 | 0.6260 | 0.5503 | 0.8270 | 0.8596 | 0.5589 | 0.6301 | 0.3120 | 0.7655 | 0.3770 | 0.6677 | 0.7115 |
| bartowski | Q3_K_M | 4.02 | 0.6246 | 0.5478 | 0.8304 | 0.8606 | 0.5554 | 0.6321 | 0.3200 | 0.7661 | 0.3647 | 0.6575 | 0.7118 |
| auto_round | 3.5b mixed[q2,q3,q4] (default_shared_layers=False) | 4.02 | 0.6277 | 0.5478 | 0.8207 | 0.8648 | 0.5568 | 0.6422 | 0.3180 | 0.7661 | 0.3562 | 0.6882 | 0.7161 |
| auto_round | 3.5b mixed[q2,q3,q4] (default_shared_layers=True) | 4.02 | 0.6267 | 0.5486 | 0.8262 | 0.8596 | 0.5550 | 0.6540 | 0.3180 | 0.7579 | 0.3562 | 0.6748 | 0.7168 |
| auto_round | 3.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=False) | 4.04 | 0.6252 | 0.5435 | 0.8253 | 0.8679 | 0.5489 | 0.6484 | 0.3060 | 0.7633 | 0.3550 | 0.6819 | 0.7121 |
| auto_round | 3.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=True) | 4.03 | 0.6257 | 0.5418 | 0.8346 | 0.8612 | 0.5471 | 0.6606 | 0.3180 | 0.7541 | 0.3476 | 0.6725 | 0.7200 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] (default_shared_layers=False) | 4.04 | 0.6246 | 0.5401 | 0.8249 | 0.8648 | 0.5488 | 0.6491 | 0.3060 | 0.7606 | 0.3574 | 0.6803 | 0.7137 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] (default_shared_layers=True) | 4.03 | 0.6278 | 0.5444 | 0.8312 | 0.8621 | 0.5509 | 0.6520 | 0.3240 | 0.7622 | 0.3562 | 0.6748 | 0.7199 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=False) | 4.04 | 0.6293 | 0.5546 | 0.8321 | 0.8557 | 0.5555 | 0.6487 | 0.3280 | 0.7639 | 0.3635 | 0.6740 | 0.7166 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=True) | 4.03 | 0.6269 | 0.5512 | 0.8329 | 0.8602 | 0.5541 | 0.6449 | 0.3080 | 0.7628 | 0.3611 | 0.6725 | 0.7218 |
| unsloth | Q4_K_M | 4.90 | 0.6308 | 0.5520 | 0.8329 | 0.8691 | 0.5685 | 0.6437 | 0.3180 | 0.7568 | 0.3623 | 0.6803 | 0.7248 |
| bartowski | Q4_K_M | 4.90 | 0.6301 | 0.5546 | 0.8359 | 0.8654 | 0.5655 | 0.6443 | 0.3120 | 0.7612 | 0.3599 | 0.6748 | 0.7269 |

#### Evaluation with llama-server and EvalScope

```bash
llama-server \
    --model test_gguf/Qwen3-8B-Q2_K_S.gguf \
    --host 127.0.0.1 \
    --port 8001 \
    --alias qwen \
    --ctx-size 65536 \
    --gpu-layers all \
    --parallel 16 \
    --predict 2048 \
    --reasoning off \
    --no-webui \
```
```bash
evalscope eval \
    --model qwen \
    --api-url http://127.0.0.1:8001/v1 \
    --api-key EMPTY \
    --datasets math_500 gpqa_diamond \
    --eval-batch-size 16
```

| Qwen3-8B | Quant Type | Actual Bits | gpqa_diamond | math_500 |
|--------|------------|-------------|--------------|----------|
| f16 | f16 | 16 | 0.4596 | 0.798 |
| auto_round | 2.5b mixed[q2,q3,q4] (default_shared_layers=False) | 3.09 | 0.3283 | 0.700 |
| auto_round | 2.5b mixed[q2,q3,q4] (default_shared_layers=True) | 3.09 | 0.3232 | 0.686 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] (default_shared_layers=False) | 3.11 | 0.3283 | 0.690 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] (default_shared_layers=True) | 3.11 | 0.3232 | 0.670 |
| auto_round | 2.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=False) | 3.11 | 0.3131 | 0.670 |
| auto_round | 2.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=True) | 3.11 | 0.2929 | 0.668 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=False) | 3.11 | 0.3939 | 0.688 |
| auto_round | 2.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=True) | 3.11 | 0.3232 | 0.610 |
| unsloth | Q2_K | 3.20 | 0.3131 | 0.726 |
| unsloth | Q2_K_L | 3.34 | 0.3788 | 0.732 |
| unsloth | Q3_K_M | 4.02 | 0.4192 | 0.778 |
| auto_round | 3.5b mixed[q2,q3,q4] (default_shared_layers=False) | 4.02 | 0.3990 | 0.788 |
| auto_round | 3.5b mixed[q2,q3,q4] (default_shared_layers=True) | 4.02 | 0.3939 | 0.778 |
| auto_round | 3.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=False) | 4.04 | 0.4141 | 0.776 |
| auto_round | 3.5b mixed[q2,q3,q4] lm_head Q6K (default_shared_layers=True) | 4.03 | 0.4293 | 0.760 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] (default_shared_layers=False) | 4.04 | 0.4343 | 0.784 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] (default_shared_layers=True) | 4.03 | 0.4747 | 0.774 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=False) | 4.04 | 0.4646 | 0.784 |
| auto_round | 3.5b mixed[q2,q3,q4,q6] iters 200 (default_shared_layers=True) | 4.03 | 0.4141 | 0.782 |
| unsloth | Q4_K_M | 4.90 | 0.4545 | 0.792 |

| Qwen3.5-4B | Quant Type | Actual Bits | gpqa_diamond | math_500 |
|-------------|------------------------------------------------------|-------------|--------------|----------|
| f16 | f16 | 16 | 0.4697 | 0.79 |
| auto_round | 2.5 bits mixed[q2,q3,q4,q6] (default_shared_layers=False) | 3.07 | 0.2374 | 0.556 |
| auto_round | 2.5 bits mixed[q2,q3,q4,q6] (default_shared_layers=True) | 3.07 | 0.2576 | 0.548 |
| auto_round | 2.5 bits mixed[q2,q3,q4,q6] tuning iters 200 (default_shared_layers=False) | 3.07 | 0.2879 | 0.642 |
| auto_round | 2.5 bits mixed[q2,q3,q4,q6] tuning iters 200 (default_shared_layers=True) | 3.07 | 0.2677 | 0.592 |
| unsloth | UD-IQ2_M | 3.33 | 0.2273 | 0.594 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] (default_shared_layers=False) | 3.99 | 0.3889 | 0.758 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] (default_shared_layers=True) | 3.98 | 0.3737 | 0.718 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] tuning iters 200 (default_shared_layers=False) | 3.99 | 0.3889 | 0.746 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] tuning iters 200 (default_shared_layers=True) | 3.98 | 0.4343 | 0.750 |
| auto_round | Q3_K_M | 4.27 | 0.4141 | 0.778 |
| unsloth | Q3_K_M | 4.34 | 0.4040 | 0.776 |
| auto_round | Q4_K_M | 5.13 | 0.4798 | 0.786 |
| auto_round | Q4_K_M (repeat 5) | 5.13 | 0.4212 | 0.7711 |
| unsloth | Q4_K_M | 5.19 | 0.3838 | 0.794 |
| unsloth | Q4_K_M (repeat 5) | 5.19 | 0.4424 | 0.7906 |

| Gemma-4-12B-IT | Quant Type | Actual Bits | gpqa_diamond | math_500 |
|-----------------|------------------------------------------------------|-------------|--------------|----------|
| unsloth | Q3_K_M | 3.81 | 0.5253 | 0.886 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] (default_shared_layers=False) | 3.99 | 0.4495 | 0.842 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] (default_shared_layers=True) | 3.99 | 0.4394 | 0.824 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] tuning iters 200 (default_shared_layers=False) | 3.99 | 0.5354 | 0.864 |
| auto_round | 3.5 bits mixed[q2,q3,q4,q6] tuning iters 200 (default_shared_layers=True) | 3.99 | 0.5202 | 0.858 |
| auto_round | Q3_K_M | 4.08 | 0.4949 | 0.892 |
| unsloth | Q4_K_M | 4.77 | 0.5758 | 0.912 |
| auto_round | Q4_K_M | 4.95 | 0.5707 | 0.926 |

### Other results

We use **lm-eval** for evaluation. For LLaMA, we enabled `add_bos_token` and
`removed @use_kernel_forward_from_hub("RMSNorm")`
in [modeling_llama.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L52C1-L52C40)
to stabilize accuracy during evaluation. All other settings follow the default configurations of AutoRound and lm-eval.

We ignore the scale and zp bits in the tables below. The accuracy may change a little as we modified a little of the
implementation. We will rerun all the experiments.

For mxfp experiment, we use fake model while for weight only model we use real model. **No tuning is applied unless
explicitly stated.**

*Average accuracy across `lambada_openai`, `hellaswag`, `piqa`, `winogrande`, and `mmlu`.*

### Table 1 MXFP4/8 mixed accuracy.

| Average bits     | Llama3.1-8B-I  |  Qwen2.5-7B-I  |    Qwen3-8B    |   Qwen3-32B    |
|:-----------------|:--------------:|:--------------:|:--------------:|:--------------:|
| **BF16**         | 0.7076 (100%)  | 0.7075 (100%)  | 0.6764 (100%)  | 0.7321 (100%)  |
| **Pure 4-bit**   | 0.6626 (93.6%) | 0.6550 (92.6%) | 0.6316 (93.4%) | 0.6901 (94.3%) |
| **Ours 4.5-bit** | 0.6808 (96.2%) | 0.6776 (95.8%) | 0.6550 (96.8%) | 0.7176 (98.0%) |
| **Ours 5-bit**   | 0.6857 (96.9%) | 0.6823 (96.4%) | 0.6594 (97.5%) | 0.7201 (98.3%) |
| **Ours 6-bit**   | 0.6975 (98.6%) | 0.6970 (98.5%) | 0.6716 (99.3%) | 0.7303 (99.8%) |

We compare the proposed method against naive layer-wise bit allocation strategies, such as assigning higher
precision to the network’s head((near lm-head) or tailad(close to embedding)) layers, to demonstrate its relative
performance advantages.

### Table 2  Comparison with other recipes at an average of 5 bits of mxfp datatype

| Avg. bits = 5         |   Llama3.1-8B-I    |    Qwen2.5-7B-I    |      Qwen3-8B      |
|:----------------------|:------------------:|:------------------:|:------------------:|
| **Tail layers 8-bit** |   0.6671 (94.3%)   |   0.6616 (93.5%)   |   0.6410 (94.8%)   |
| **Head layers 8-bit** |   0.6657 (94.1%)   |   0.6686 (94.5%)   |   0.6356 (94.0%)   |
| **Ours**              | **0.6857 (96.9%)** | **0.6823 (96.4%)** | **0.6594 (97.5%)** |

### Table 3  Comparison with other recipes at an average of 4.5 bits of mxfp datatype

| Avg. bits = 4.5       |   Llama3.1-8B-I    |    Qwen2.5-7B-I    |      Qwen3-8B      |
|:----------------------|:------------------:|:------------------:|:------------------:|
| **Tail layers 8-bit** |   0.6614 (93.5%)   |   0.6535 (92.4%)   |   0.6373 (94.2%)   |
| **Head layers 8-bit** |   0.6568 (92.8%)   |   0.6642 (93.9%)   |   0.6305 (93.2%)   |
| **Ours**              | **0.6808 (96.2%)** | **0.6776 (95.5%)** | **0.6550 (95.8%)** |

### Table4   Comparison with other recipes at an average of 3 bits of W2G128 and W4G128

| Avg. bits = 4.5       | Llama3.1-8B-I | Qwen2.5-7B-I | Qwen3-8B |
|:----------------------|:-------------:|:------------:|:--------:|
| **Tail layers 4-bit** |    0.6058     |    0.3798    |  0.4536  |
| **Head layers 4-bit** |    0.3198     |    0.3270    |  0.3196  |
| **Ours**              |    0.6148     |    0.4058    |  0.4862  |
