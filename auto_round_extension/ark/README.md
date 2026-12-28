## What is AutoRound Kernel (ARK)?

AutoRound Kernel (ARK) is a low-bit acceleration library for Intel platform, providing three categories of optimized operators for LLM inference.

| Operator Category | CPU | XPU (Battlemage) |
|:------------------|:---:|:----------------:|
| **Weight-Only Quantized Linear** (INT4/INT8/FP8/FP4) | ✅ | ✅ |
| **MoE Grouped GEMM** | ❌ | ✅ |
| **SageAttention** (SDPA / SAGE) | ❌ | ✅ |

**Validated CPU:** Intel Xeon Scalable (Sapphire Rapids / Emerald Rapids), Intel Xeon 6 (Sierra Forest / Granite Rapids)<br>
**Validated GPU:** Intel Arc B-Series / Arc Pro B-Series (Battlemage)

### Highlights — Ecosystem Integration

ARK kernels are integrated into the following projects:

| Project | Integration | Description |
|---------|-------------|-------------|
| [vllm](https://github.com/vllm-project/vllm) | [`inc_wna16_linear.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py#L379-L470) | `INCXPUARKLinearMethod` — weight-only quantized linear on XPU via `auto_round_kernel.qlinear.QuantLinear`. The goal is to support all AutoRound-quantized models. The plan is tracked in [Intel Quantization Support Roadmap](https://github.com/vllm-project/vllm/issues/37979) |
| [vllm-omni](https://github.com/vllm-project/vllm-omni) | [`sage_attn.py`](https://github.com/vllm-project/vllm-omni/blob/f8340d078e4e9c3b793bd92d55d891b29703f0a8/vllm_omni/diffusion/attention/backends/sage_attn.py#L27) | `SageAttentionBackend` — diffusion model attention on XPU via `ARK.sagev1` |
| [Transformers](https://github.com/huggingface/transformers) (via [auto-round](https://github.com/intel/auto-round)) | [`backend.py`](https://github.com/intel/auto-round/blob/main/auto_round/inference/backend.py#L531) | All models quantized by AutoRound automatically use ARK on CPU/XPU by default; no additional configuration required. 6 backends registered: `auto_round_kernel[_xpu]` (GPTQ no-zp), `auto_round_kernel_zp[_xpu]` (GPTQ +zp), `auto_round_kernel_awq[_xpu]` (AWQ).<br>**CPU:** INT2/INT4/INT8; **XPU:** INT4/INT8 |

---

## 1. Linear (Weight-Only Quantized GEMM)

Low-bit weight-only linear for LLM inference. Both CPU and XPU are supported.

### API

| API | Description | Platform |
|-----|-------------|----------|
| `QuantLinear` ([example ↓](#example)) | Unified PyTorch module (GPTQ/AWQ/raw quantized checkpoint) | CPU / XPU |
| `QuantLinearGPTQ` | GPTQ-format checkpoint loader | CPU / XPU |
| `QuantLinearAWQ` | AWQ-format checkpoint loader | CPU / XPU |
| `QuantLinearFP8` | FP8 weight-only linear | CPU / XPU |
| `woqgemm` | Low-level weight-only GEMM (packed format) | CPU / XPU |
| `woqgemm_s8` | Low-level INT8-weight GEMM with scale | CPU / XPU |
| `_repack_quantized_weight` | Repack raw qweight/qzero/scale → ARK format | CPU / XPU |
| `_unpack_weight` | Unpack ARK-format weight back to full precision | CPU / XPU |

### Key Features

> **W4A8 / W2A8 Rescale (QQQ-style)** — On XPU, ARK supports \~[QQQ](https://github.com/HandH1998/QQQ)-style compute: low-bit weights (INT2/INT4) are re-scaled to INT8 and computed via INT8 GEMM, avoiding FP16 dequantization for better throughput. Enabled automatically via environment variable `ARK_AUTO_S8`; see [xpu_wrapper.hpp](auto_round_kernel/wrapper/include/xpu_wrapper.hpp).

### Supported Data Types

#### CPU

| Weight dtype | Compute dtype | Scale dtype | Algorithm |
|--------------|:-------------:|:-----------:|:---------:|
| INT1–INT8 | INT8<sup>[1]</sup> / BF16 / FP32 | BF16 / FP32 | sym / asym |
| FP8 (E4M3, E5M2) | BF16 / FP32 | FP32 / FP8 (E8M0) | NA |
| FP4 (E2M1) | BF16 / FP32 | BF16 / FP32 | NA |

#### XPU

| Weight dtype | Compute dtype | Scale dtype | Algorithm |
|--------------|:-------------:|:-----------:|:---------:|
| INT4, INT8 | INT8 / FP16 | FP16 | sym |
| FP8 (E4M3, E5M2) | FP16 | FP16 / FP8 (E8M0) | NA |

<sup>[1]</sup> INT8 compute includes dynamic activation quantization; results are dequantized to floating-point.

### Example

```python
import auto_round_kernel as ark

# Prepare quantized weight: qweight [K, N] int4/int2, scale [K/G, N] fp16/fp32, zp [K/G, N] int4/int2
packw = ark.repack_quantized_weight(
    qweight,
    scale,
    zp,
    blocksize=128,
    compute_type="fp16",
    weight_type="int4",
    scale_type="fp16",
    asym=False,
)

# Run weight-only quantized GEMM: activation [M, K] → output [M, N]
output = ark.woqgemm(
    activation,  # [M, K] fp16/bf16
    packw,  # packed weight blob (INT8)
    bias,  # [1, N] optional bias
    n,  # output features
    k,  # input features
    groupsize=128,
    compute_type="fp16",
    weight_type="int4",
    scale_type="fp16",
    asym=False,
)

# Decompose back to full precision for verification
decompressed = ark.unpack_weight(
    packw,
    dtype=torch.float16,
    n=n,
    k=k,
    groupsize=128,
    compute_type="fp16",
    weight_type="int4",
    scale_type="fp16",
    asym=False,
)
```

See [test_weightonly.py](test/test_weightonly.py) for an end-to-end example of weight repack, verification, and woqgemm execution on CPU and XPU.

---

## 2. MoE (Mixture-of-Experts Grouped GEMM)

Grouped GEMM for MoE layers where different experts process varying numbers of tokens.

### API

| Function | Description | Platform | Activation Dtype | Weight Dtype |
|----------|-------------|----------|:----------------:|:------------:|
| `ark.moe_gemm(...)` ([example ↓](#example-1)) | Grouped GEMM across experts | XPU | FP16 / BF16 | FP16 / BF16 |
| `ark.moe_gemm(...)` (WIP) | Grouped GEMM with INT4 weight | XPU | FP16 / BF16 | INT4 🚧 |
| `ark.moe_gemm(...)` (WIP) | Grouped GEMM with INT2 weight | XPU | FP16 / BF16 | INT2 🚧 |
| `ark.moe_gemm(...)` (WIP) | Grouped GEMM with INT8 weight | XPU | FP16 / BF16 | INT8 🚧 |

> 🚧 INT2 / INT4 / INT8 weight support is under active development. See [#PR](https://github.com/intel/auto-round/pull).

### Details

| Parameter | Shape | Dtype |
|-----------|-------|-------|
| activations | `[total_tokens, K]` | FP16 / BF16 |
| weights | `[num_experts, K, N]` (row-major) | FP16 / BF16 |
| num_tokens_per_expert | `[num_experts]` | INT32 |
| scales (optional) | `[num_experts, N]` | FP16 / BF16 |
| **output** | `[total_tokens, N]` | same as activations |

### Example

```python
# FP16/BF16 MoE
output = ark.moe_gemm(activations, weights, num_tokens_per_expert)

# INT4 MoE (coming soon)
# output = ark.moe_gemm(activations, q4_weights, num_tokens_per_expert, scales=scales)
```

Build requirement: `ARK_SYCL_TLA=ON`. See [test_moe.py](test/test_moe.py).

---

## 3. SageAttention (XPU SDPA Acceleration)

ARK provides a full family of scaled dot-product attention kernels on XPU, ranging from vanilla FP16 SDPA to INT8-quantized SageAttention variants.

### API Overview

| Function | Description | Q/K/V Input | PV Precision | Head Dim |
|----------|-------------|-------------|:------------:|:--------:|
| `ark.sdpa` ([example ↓](#drop-in-sdpa-replacement)) | FP16/BF16 SDPA (flash attention) | FP16 / BF16 | FP16 | 64, 96, 128, 192 |
| `ark.sage` | Low-level INT8 SAGE (pre-quantized Q/K) | INT8 (Q/K), FP16 (V) | FP16 | 64, 128 |
| `ark.sage_pvi8` | Low-level INT8 SAGE (pre-quantized Q/K/V) | INT8 | INT8 | 64, 128 |
| `ark.sagev1` | High-level FP16 → internal Q/K quant → SAGE | FP16 / BF16 | FP16 | 64, 128 |
| `ark.sagev1_pvi8` | High-level FP16 → internal Q/K/V quant → SAGE PV INT8 | FP16 / BF16 | INT8 | 64, 128 |
| `ark.sageattn` | Dispatcher (sageattention-compatible API) | FP16 / BF16 | FP16 / INT8 | 64, 128 |
| `ark.sage_dynquant` | Dynamic INT8 block-wise Q/K quant → SAGE (drop-in SDPA replacement) | FP16 / BF16 | FP16 | 64, 128 |

### Comparison

| Feature | `sdpa` | `sagev1` | `sagev1_pvi8` | `sage_dynquant` |
|---------|:------:|:--------:|:-------------:|:---------------:|
| Q/K quantization | None | Internal INT8 | Internal INT8 | Internal INT8 |
| PV quantization | None | None | Internal INT8 | None |
| quant_block_size | N/A | 1 / ≥32 | 1 / ≥32 | 1 / ≥32 |
| Additive mask | ✅ [B,1,Sq,Skv] FP32 | ✅ | ✅ | ✅ |
| Causal mask | ✅ | ✅ | ✅ | ✅ |
| GQA | ✅ | ✅ | ✅ | ✅ |
| Tensor layout | HND / NHD | HND / NHD | HND / NHD | HND |

### Drop-in SDPA Replacement

Replace `torch.nn.functional.scaled_dot_product_attention` globally for lm-eval:
#### Replace torch SDPA and run lm-eval
  ARK exposes a standard SDPA interface through `ARK.sdpa(...)`. The implementation borrows from Neural Speed route logic internally, but the public contract is the standard scaled-dot-product-attention surface. If you want to replace `torch.nn.functional.scaled_dot_product_attention` globally for evaluation without editing model code, use the helper launcher in [tools/lm_eval_with_ark_sdpa.py](tools/lm_eval_with_ark_sdpa.py).

```bash
cd /path/to/auto_round_extension/ark
PYTHONPATH=$PWD python tools/lm_eval_with_ark_sdpa.py \
  --model hf \
  --model_args pretrained=/path/to/model,trust_remote_code=True,dtype=bfloat16 \
  --tasks hellaswag,piqa,winogrande \
  --device xpu:0 --batch_size 1
```

The patching logic (in [`auto_round_kernel/torch_sdpa_patch.py`](auto_round_kernel/torch_sdpa_patch.py)) routes to ARK on XPU when constraints are met; otherwise falls back to PyTorch SDPA.

### Constraints

| Constraint | `sdpa` | `sagev1` / `sagev1_pvi8` / `sage_dynquant` |
|------------|:------:|:------------------------------------------:|
| Q/K/V dtype | FP16, BF16 | FP16, BF16 |
| Head dim | 64, 96, 128, 192 | 64, 128 |
| `dropout_p` | must be 0.0 | must be 0.0 |
| Boolean mask | falls back to torch | falls back to torch |
| Additive mask shape | `[B, 1, Sq, Skv]` FP32 | `[B, 1, Sq, Skv]` FP32 |
| quant_block_size | N/A | 1 (per-token) or ≥32 |

---
## 4. NUMA-aware TP / GEMV (CPU)

Multi-socket CPUs (SNC / multi-socket servers) can run large GEMM/GEMV kernels
tensor-parallel across NUMA nodes: every weight byte is read from node-local
DRAM, so aggregate bandwidth scales with the number of sockets instead of
being capped by one node's memory-controller bandwidth. This is the same
pattern as classical LLM tensor parallelism (TP) in an inference server, but
executed by a single CPU process.

Two split modes, driven by one `split_m` flag:

| Mode | Split dim | Shared operand | `split_m` |
|------|:---------:|:--------------:|:---------:|
| Row-parallel | M (A rows, C rows) | B (weights), node 0 | `true` |
| Column-parallel / TP | N (B columns, C columns) | A (activations), node 0 | `false` |

With **N-split** (`split_m=false`) each node owns a slice of weight columns and
the corresponding C columns and never reads B across NUMA; the small activation
is the only shared read. An optional **cloneA** variant replicates A locally on
every node, giving zero cross-node traffic for A/B/C. The `int4 kblock WOQ`
GEMV path (`bench_gemv_dram_tp.cpp`) is fully N-split: per-node B shards +
per-node C + per-node cloned & quantized A → zero UPI, DRAM-cold steady state.

### API (C++)

The NUMA segmentation / allocation / dispatch lives in `bestla`:

| Symbol | File | Role |
|--------|------|------|
| `device::NumaSegments` / `compute_numa_segments(total, step, thread_nodes)` | `bestla_device.h` | Split M (step=MTILE) or N (step=NTILE) across the nodes the pooled threads run on; first-see order of OS node ids |
| `device::NumaAllocator<SplitT, SharedT, CType>::allocate(...)` | `bestla_numa.h` | NUMA-local buffers for the split operand + C + shared operand (`numa_alloc_onnode` via dlopen'd `libnuma.so.1`) |
| `SchedulerBase::set_numa(thread_nodes, split_m, resolved)` | `bestla_parallel.h` | Per-node sub-schedulers (ThreadProblem::node / thread_seg_ / thread_ordinal_), compressed-indexed so node ids need not be 0/1/2 |
| `parallel::GemmRun<Parallel, Launcher>(args, th, split_m)` | `bestla_parallel.h` | Dispatch; activates TP only when `args.node_params != nullptr` |
| `parallel::GemmRunWithA<Parallel, Launcher>(args, th, split_m)` | `bestla_parallel.h` | Prologue-A quantize + dispatch; `split_m=false` is the int4 kblock WOQ path |
| `IThreading::get_thread_numa_node(t)` | `bestla_parallel.h` | Per-thread OS NUMA node. OMP backend: the map recorded by `enable_numa_binding()` (workers pinned once to interleaved cores); StdThreading (C++ bench): its own `thread_cores_` |
| `OMPThreading::enable_numa_binding(n)` | `bestla_parallel.h` | Pin each OpenMP worker (tid>0) once to a deterministic core interleaved across nodes; used by the production NUMA-TP path (no extra threads, no busy-wait) |

The per-node operand layout (the `node_params` array) is what enables the TP
scheduler; when the array is null the plain single-node scheduler is unchanged.

### Reference driver & Python wrapper

The committed C++ driver is [`bestla/ut/bench_numa_integrated.cpp`] (GEMM M/N/N+cloneA)
and [`bestla/ut/bench_gemv_dram_tp.cpp`] (int4 kblock WOQ N-split); both verify
against a single-thread full M×N reference. The Python wrapper builds each from
the committed source (no prebuilt binary needed) and parses correctness + perf:

| Example | Driver | Split | Verified |
|---------|--------|-------|:--------:|
| [`examples/example_tp_gemm.py`](examples/example_tp_gemm.py) | `bench_numa_integrated.cpp` | M / N / N+cloneA | AMX BF16 32×32, AMX INT8 64×16 |
| [`examples/example_tp_woq.py`](examples/example_tp_woq.py) | `bench_gemv_dram_tp.cpp` | N-split (column-parallel TP) | int4 kblock, m=1/2/4, `S4_CLIP`, `bs=128` |
| [`examples/example_tp_woq_batch.py`](examples/example_tp_woq_batch.py) | self-contained (embedded C++) | N-split (column-parallel TP) | int4 kblock, batch sweep m=1..128, **machine-checked L3-eviction guard** |
| [`examples/ark_tp_qwen3_8b.py`](examples/ark_tp_qwen3_8b.py) | real Qwen3-8B W4A16 (HF load → `QuantLinear`) | N-split via `QuantLinear.forward` | prefill/decode, TP off vs on at the same thread count, tokens + logits identical |

```bash
cd /path/to/auto_round_extension/ark
python examples/example_tp_gemm.py        # bf16/int8 GEMM M/N/N+cloneA
python examples/example_tp_woq.py         # int4 kblock WOQ N-split TP GEMV
python examples/example_tp_woq_batch.py   # int4 WOQ multi-batch TP, DRAM-cold guaranteed

# model-level check: real Qwen3-8B W4A16, TP off vs on (44 threads spans all 3 nodes)
OMP_NUM_THREADS=44 python examples/ark_tp_qwen3_8b.py --quantized-dir ./qwen3-8b-ark
# or reuse a saved checkpoint
OMP_NUM_THREADS=44 python examples/ark_tp_qwen3_8b.py --skip-quantize --quantized-dir ./qwen3-8b-ark
```

The model example loads the checkpoint through `AutoModelForCausalLM` →
`auto_round_kernel` `QuantLinear` layers (the only path that exercises the NUMA-TP
switch in `QuantLinear.forward`). Each TP mode runs in its own subprocess so the
comparison uses the same thread count and cannot inherit TP state; the summary
prints prefill/decode speedups plus `tokens identical` / `logits identical`.
Quantization uses `format="auto_round:gptqmodel"` (GPTQ no-zp: no `qzeros`, which
selects the `auto_round_kernel` backend — `QuantLinear`, not `QuantLinearGPTQ`).

### Measured results

Xeon Platinum 8570 (EMR) VM, 3 sockets × 22 cores (node0=0-21, node1=22-43,
node2=44-65), L3=300 MB, C++ bench pool = 66 threads (one per core, StdThreading). All
correctness lines read `PASS (max_err=0)`. GEMM figures are the **median of 11
fresh processes** on this shared host (record the 1-min load — a single sample on
a contended box understates throughput; observed ranges BF16 28.9–57.1, INT8
77.4–138.7 TFLOPS).

GEMM (M=8192, N=4096, K=4096, iters=5):

| Family | Mode | TFLOPS | per-core | ms |
|--------|------|-------:|---------:|----:|
| AMX-BF16 | M | ~49100 | ~744 | 5.60 |
| AMX-BF16 | N | ~49500 | ~750 | 5.55 |
| AMX-BF16 | N+cloneA | ~51800 | ~785 | 5.31 |
| AMX-INT8 | M | ~135500 | ~2053 | 2.03 |
| AMX-INT8 | N | ~126000 | ~1909 | 2.18 |
| AMX-INT8 | N+cloneA | ~125200 | ~1897 | 2.20 |

N+cloneA (activation replicated to every node, zero UPI) is the fastest BF16
config; the three INT8 modes sit within ~8% of each other and M-split is highest
at the medians. INT8 out-throughputs BF16 ~2.7x at equal occupancy (the int8 AMX
tile <64,16> retires 2x the MACs/cycle of the bf16 <32,32> tile). Earlier
single-sample figures (BF16 N ~25000, INT8 M ~104400) were taken under co-tenant
load and are superseded by the medians above; at these medians M/N-split are near
parity because B fits L3 at this tile size, so the tile table alone does not
justify defaulting production to N-split (N-split's demonstrated win is the
DRAM-cold int4 WOQ GEMV below).

INT4 kblock WOQ GEMV (n=4096, k=4096, bs=128, L=64 → 512 MB > L3; DRAM-cold):

| m | ms/iter | weight-band GB/s | per-core GB/s | GFLOPS |
|:-:|--------:|-----------------:|-------------:|-------:|
| 1 | 1.263 | 425.16 | 6.44 | 1700.7 |
| 2 | 1.323 | 405.73 | 6.15 | 3245.8 |
| 4 | 1.520 | 353.28 | 5.35 | 5652.5 |

The weight-band bandwidth at m=1 is **~425 GB/s** across all 3 sockets — i.e.
each node's DRAM controller contributes its own share of bytes, no UPI on the
critical path. This is the deployed int4 decode GEMV path (m≤MaxGemvM) executed
true tensor-parallel across NUMA nodes.

```bash
# AR_TPW_OQ_THREADS / AR_TPW_OQ_L let the example pick pool size and L.
AR_TPW_OQ_THREADS=44 AR_TPW_OQ_L=32 python examples/example_tp_woq.py
```

#### Multi-batch test with a machine-checked L3-eviction guarantee

A small weight footprint re-reads from the 300 MB LLC, so its GB/s is an L3-warm
artifact, not DRAM steady state. To make the DRAM-cold property **explicit and
reproducible at every batch size** — and to answer the "is the TP gain L3-inflated?"
concern directly — [`examples/example_tp_woq_batch.py`](examples/example_tp_woq_batch.py)
sweeps a batch list (default `m=1,2,4,8,16,32,64,128`) over one fixed TP weight arena
whose streamed size is **auto-sized from the real L3 read from sysfs** (not hardcoded):
`L = ceil(margin × L3 / 8 MB)`. The run prints an `EVICT GUARD` line and **exits
non-zero unless streamed > L3**, so a cache-resident number can never be reported as
DRAM-cold. Self-contained: it embeds the C++ driver and compiles it on demand (bootstraps
xbyak `v7.06` if absent), so it runs from a fresh clone.

Xeon 8570 SNC3, 66 threads, margin=2.0 → streamed=600 MB vs L3=300 MB → ratio 2.00x
`[PASS DRAM-cold guaranteed]`; all m≤MaxGemvM=4 rows read `PASS (max_err=0)`:

| m | ms/iter | weight-band GB/s | per-core GB/s | GFLOPS | correct |
|:-:|--------:|-----------------:|-------------:|-------:|:-------:|
| 1 | 1.603 | 392.5 | 5.95 | 1570 | PASS |
| 2 | 1.700 | 370.1 | 5.61 | 2960 | PASS |
| 4 | 1.879 | 334.8 | 5.07 | 5357 | PASS |
| 8 | 2.474 | 254.3 | 3.85 | 8138 | — |
| 16 | 2.586 | 243.3 | 3.69 | 15573 | — |
| 32 | 3.547 | 177.4 | 2.69 | 22707 | — |
| 64 | 5.133 | 122.6 | 1.86 | 31377 | — |
| 128 | 11.601 | 54.2 | 0.82 | 27766 | — |

The weight-band number falls as `m` grows because it counts weight bytes only: each
m-row reuses the same streamed weight once, so the time/iter grows with m while the
weight bytes do not. GFLOPS peaks at m=64 (compute-bound). m=1 ≈ the ~425 GB/s single-
batch table above (same DRAM roofline; here the stream is 600 MB rather than 512 MB,
hence marginally lower). Measured on a shared host; record the 1-min load with the
numbers — an uncontended run is required for a valid DRAM-cold figure.

```bash
# Tune pool, batch list, eviction margin, allocation cap, and correctness check.
AR_TPW_B_THREADS=66 AR_TPW_B_MLIST=1,2,4,8,16,32,64,128 AR_TPW_B_MARGIN=2.0 \
  python examples/example_tp_woq_batch.py
```

#### Why the Python/QLinear path reads lower GB/s than the C++ bench (and prefill)

The `bench_gemv_dram_tp` floor is **~415 GB/s** at m=1 (n=k=4096, one 8 MB layer).
`QuantLinear.forward` -> `tp_woq_run` on the same shape is lower because the bench
**hoists per-call work out of its timed loop**: `bench_gemv_dram_tp.cpp` pre-builds the
per-node `Param` vector (`np[l]`, line 142) and quantizes A **once** before timing
(line 146), whereas `tp_woq_run` does both on every layer call. Measured decomposition
at m=1 (same new .so, DRAM-cold, 64 layers, one shared pool):

| stage | us/layer | GB/s | note |
|---|---:|---:|---|
| C++ bench floor (pre-quantized A, cached `np[l]`) | 19.8 | 413 | kernel-only roofline |
| + per-call A-quantize (sgl) + node-Param build | 23.5 | 342 | 3.8 us quantize + ~2 us params |
| + pybind / `ark.tp_woq_run` wrapper | 28.7 | 310 | wrapper ~1.3 us |
| + `QuantLinear.forward` (bias.to, torch.empty, view/.to) | 35.2 | 253 | ~6.5 us torch tensor plumbing |

The gap is therefore **not** Python bindings (pybind ~1 us) — it is the fixed
per-call overhead (A-quantize + node-Param rebuild + torch tensor ops) that the
C++ bench excludes by construction. It is amortised as layer size grows (DRAM-cold
fit `t(us) ≈ 19.6 + 1.04·MB`): n=4096 (8.4 MB/layer) ~316 GB/s; n=8192 (16.8 MB/layer)
**~440 GB/s**, i.e. the C++ bench's 8 MB layer is the worst case for this overhead.
Real gate/up projections (n=9728, ~20 MB) are in the large-size regime.

**A-quant storage reuse.** Part of the per-call cost is `createStorage()` plus an
`avector<int8_t>` allocation, which zero-initialises the whole slab (270 KB at
m=64) on every call. `tp_woq_run`/`tp_woq_solo` now quantize into a reusable
A-quant storage backed by the process-wide `DeviceMemoryPool` scratch (slot 7,
shared by every layer — no per-state malloc; metadata rebuilt only when `m`
changes; the quantizer overwrites every byte it reads). Measured (same `.so`
before/after, DRAM-cold L=64): prefill TP 1.2–1.6x faster (m=32 1.39→0.92 ms,
m=64 2.20→1.39 ms, m=512 12.6→7.7 ms), and decode TP m=1 285→400 GB/s — within
~5% of the C++ bench floor. Sharing one slab also cuts the prefill memory: a
per-layer buffer would hold `#layers × m·k` bytes (36 layers × 8 MB = 288 MB at
m=2048), the shared scratch holds 8 MB. All outputs bitwise identical.

**The production TP path runs on the shared OpenMP pool (no StdThreading).**
`tp_woq_prepare`/`tp_woq_run` no longer own a private pinned `StdThreading` pool;
they reuse the OpenMP pool that torch and the bestla kernels already run on
(`CpuWrapper::get_threading()`), so NUMA-TP adds **zero OS threads**. That pool's
workers are pinned *once* to a deterministic core order interleaved across nodes
(`OMPThreading::enable_numa_binding`, recorded during a probe region), and
`get_thread_numa_node(t)` reports that recorded map — the same map the scheduler
and the packed B-shard segmentation use. The thread count is the pool's own
(`OMP_NUM_THREADS` / `torch.set_num_threads`); enabling TP never changes it.

Why this matters end-to-end: the old `StdThreading` workers spun in
`std::this_thread::yield()` whenever idle, so 65 busy-wait threads starved every
torch operator that is *not* an ARK GEMM (attention, layernorm, lm_head). On a
Qwen3-8B W4A16 decode step that inflated the non-GEMM part from 26 ms to
190–850 ms (total ~620–900 ms/token vs 63 ms for TP-off). With the shared pool
the same model measures **decode 62.1 → 54.5 and 70.9 → 53.5 ms/token** (TP on
vs off, two alternating process pairs, `OMP_NUM_THREADS=22`, prefill 534 tokens,
decode 16 tokens) with bitwise-identical tokens and logits. Spanning all three
nodes needs 44 or 66 threads: at `OMP_NUM_THREADS=44` decode goes 62.7 → 48.3
ms/token, at 66 threads 90.2 → 56.4 ms/token (same thread count on both sides;
these host-shared runs have load 7–30, so only the paired direction is
meaningful). Prefill is unchanged (within host-load noise):
`QuantLinear.forward` keeps TP gated to `m <= 4`, so prefill still runs the
single-node kernel (on the same bound pool).

More threads do not make the step slower, but they do not help either once the
GEMM is saturated: **48 threads (16 per NUMA node) is the sweet spot**. The
placement is the round-robin interleaved core order, and the master (tid 0) is
pinned to `numa_cores_[0]` too, so a team size that is a multiple of the node
count gives an exact even split (`OMP_NUM_THREADS=48` -> 16/16/16, `66` ->
22/22/22, `44` -> 15/15/14). Decode-step split (one forward, 252 ARK linears,
median of 4 rounds; load 6–17):

| `OMP_NUM_THREADS` | step | `tp_woq_run` (linear) | non-linear (attn/norm/lm_head) |
|:---:|---:|---:|---:|
| 22 | 47.3 ms | 24.9 ms | 22.4 ms |
| 44 | 39.7 ms | 19.8 ms | 19.9 ms |
| **48** | **38.2 ms** | **18.8 ms** | **19.3 ms** |
| 66 | 42.4 ms | 19.7 ms | 22.8 ms |

48 threads beats both 44 (uneven 15/15/14 split) and 66 (non-GEMM torch
operators get slower past ~48 threads and the extra threads add barrier cost).
Pure kernel bandwidth on the Qwen gate/up shape (4096×12288, DRAM-cold 64
layers) is 130 GB/s at 22, 245 at 44, 256 at 48, ~234–289 at 66 (noise).
End-to-end at 48 threads: decode 63.1 → 47.1 ms/token (TP off → on, 1.34x),
prefill flat, tokens/logits identical.

Same-process `tp_woq_run` (N-split) vs `tp_woq_solo` (same pool, same shards,
one full-N problem) vs plain `woqgemm`, DRAM-cold 64×8 MB = 512 MB, interleaved
paired 11 reps, median (load 3.5–4.5):

| threads | m=1 tp / solo / woq | m=2 | m=4 | solo/tp |
|:---:|---|---|---|---|
| 44 | 3.53 / 3.92 / 4.17 ms | 3.55 / 4.07 / 4.37 | 4.43 / 5.29 / 5.37 | 1.11–1.19x (11/11 wins) |
| 66 | 3.85 / 4.36 / 4.91 ms | 5.43 / 6.36 / 7.02 | 5.68 / 7.61 / 8.36 | 1.13–1.34x (9–11/11 wins) |

Worker placement after `tp_woq_prepare`: at 22 threads 21 workers hold
single-core masks (node split 14/14/15 total threads); at 44 threads 43 workers
are pinned; at 66 threads the team fills every core (65 workers, 1/3 distribution
across nodes 0/1/2), so the master gets its own core too (0) instead of colliding
with a pinned worker.

Pool-layout guard: `tp_woq_run`/`tp_woq_solo` verify that the pool still has the
same size and per-thread node map the shards were packed for and return
`RuntimeError` otherwise (caller falls back to `woqgemm`), so a later
`torch.set_num_threads()` / team-size change can never compute on a stale
topology.

**Prefill (m > MaxGemvM) A-quantize is not negligible.** In the production non-TP
`GemmRunWithA` path the A-quantize share of total time stays roughly flat with m
(~24-30% measured as quantize-only / full-path, DRAM-cold L=64): m=8 ~24%,
m=32 ~22-28%, m=64 ~29-32%, m=128 ~24-27% — the activation m×k grows with m, so it
does not amortise away the way weight-bandwidth does. That is why decode (m≤4)
quantizes A single-threaded on the caller thread (A is ≤16 KB; pool dispatch
~8 us vs 1.7 us arithmetic), while prefill keeps the pool-parallel
`GemmRunWithA` and pool A-quantize.

---
## Installation

### Install via pip
```bash
pip install auto-round-lib
```

### Install from Source
```bash
pip install . --no-build-isolation
# or
python setup.py bdist_wheel; pip install dist/*
```

Build with MoE / SageAttention support requires `ARK_SYCL_TLA=ON`.

For oneAPI/SYCL-TLA builds, template compilation can require several gigabytes
per compiler process. If the build host runs out of memory, limit concurrent
XPU compilations with `ARK_SYCL_TLA_JOBS`:

```bash
ARK_SYCL_TLA_JOBS=1 pip install . --no-build-isolation
```

On a oneAPI-equipped build host, configure an XPU build with compile commands
enabled and measure each translation unit before choosing a higher job count:

```bash
python tools/measure_sycl_tla_compile_memory.py \
  --build-dir /path/to/ark/xbuild \
  --output /tmp/ark-sycl-tla-rss.json
```

The measurement tool runs compiler commands serially and reports peak RSS,
direct dispatch count, and reachable template declarations. The current
environment must provide `icx` and a generated `compile_commands.json` for
these measurements to represent the SYCL-TLA build.

---

## Tests

| Test | Description |
|------|-------------|
| [test_weightonly.py](test/test_weightonly.py) | WOQ GEMM pack/unpack/run on CPU & XPU |
| [test_moe.py](test/test_moe.py) | MoE grouped GEMM |
| [test_flash_attn.py](test/test_flash_attn.py) | SDPA (flash attention) prefill |
| [test_sdpa.py](test/test_sdpa.py) | SDPA benchmark suite |
| [test_sdpa_parity.py](test/test_sdpa_parity.py) | SDPA vs PyTorch parity check |
| [test_sage_dynquant.py](test/test_sage_dynquant.py) | SageAttention dynamic INT8 quant benchmarks |
| [test_bench_bmg.py](test/test_bench_bmg.py) | BMG SDPA / SageAttention benchmarking |
| [test_matmul.py](test/test_matmul.py) | Low-level matmul |
| [test_packq.py](test/test_packq.py) | Weight packing utilities |
