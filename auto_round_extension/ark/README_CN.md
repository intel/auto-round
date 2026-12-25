## 什么是 AutoRound Kernel（ARK）？

AutoRound Kernel（ARK）是面向 Intel 平台的低比特加速库，为大语言模型推理提供三类优化算子。

| 算子类别 | CPU | XPU（Battlemage） |
|:--|:--:|:--:|
| **仅权重量化线性层**（INT4/INT8/FP8/FP4） | ✅ | ✅ |
| **MoE 分组 GEMM** | ❌ | ✅ |
| **SageAttention**（SDPA / SAGE） | ❌ | ✅ |

**已验证 CPU：** Intel Xeon Scalable（Sapphire Rapids / Emerald Rapids）、Intel Xeon 6（Sierra Forest / Granite Rapids）<br>
**已验证 GPU：** Intel Arc B 系列 / Arc Pro B 系列（Battlemage）

### 生态集成

ARK 算子已集成到以下项目：

| 项目 | 集成 | 说明 |
|--|--|--|
| [vllm](https://github.com/vllm-project/vllm) | [`inc_wna16_linear.py`](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/inc/schemes/inc_wna16_linear.py#L379-L470) | `INCXPUARKLinearMethod` 通过 `auto_round_kernel.qlinear.QuantLinear` 在 XPU 上提供仅权重量化线性层。 |
| [vllm-omni](https://github.com/vllm-project/vllm-omni) | [`sage_attn.py`](https://github.com/vllm-project/vllm-omni/blob/f8340d078e4e9c3b793bd92d55d891b29703f0a8/vllm_omni/diffusion/attention/backends/sage_attn.py#L27) | `SageAttentionBackend` 通过 `ARK.sagev1` 在 XPU 上加速扩散模型注意力。 |
| [Transformers](https://github.com/huggingface/transformers)（通过 [auto-round](https://github.com/intel/auto-round)） | [`backend.py`](https://github.com/intel/auto-round/blob/main/auto_round/inference/backend.py#L531) | AutoRound 量化的模型默认在 CPU/XPU 上使用 ARK，无需额外配置。 |

---

## 1. 线性层（仅权重量化 GEMM）

面向大语言模型推理的低比特仅权重量化线性层，支持 CPU 和 XPU。

### API

| API | 说明 | 平台 |
|--|--|--|
| `QuantLinear` | 统一的 PyTorch 模块（GPTQ/AWQ/原始量化检查点） | CPU / XPU |
| `QuantLinearGPTQ` | GPTQ 格式检查点加载器 | CPU / XPU |
| `QuantLinearAWQ` | AWQ 格式检查点加载器 | CPU / XPU |
| `QuantLinearFP8` | FP8 仅权重量化线性层 | CPU / XPU |
| `woqgemm` | 低层仅权重量化 GEMM（打包格式） | CPU / XPU |
| `woqgemm_s8` | 带 scale 的低层 INT8 权重 GEMM | CPU / XPU |
| `_repack_quantized_weight` | 将原始 qweight/qzero/scale 重新打包为 ARK 格式 | CPU / XPU |
| `_unpack_weight` | 将 ARK 格式权重解包回全精度 | CPU / XPU |

### 关键特性

> **W4A8 / W2A8 重缩放（QQQ 风格）**：XPU 上支持将低比特权重（INT2/INT4）重缩放为 INT8，并通过 INT8 GEMM 计算，避免 FP16 反量化。该功能通过环境变量 `ARK_AUTO_S8` 自动启用，详见 [xpu_wrapper.hpp](auto_round_kernel/wrapper/include/xpu_wrapper.hpp)。

**XPU 上的稠密 W4A16（SYCL TLA）**

K64 split-K4（`M=1`）**默认开启**。调用满足以下条件时走 split-K4：`N <= 65536` 且 `N % 128 == 0`，`K` 可均分为 4 段且每段与分组边界对齐（`K % (4*max(64, blocksize)) == 0`），打包权重大于 8 MiB（INT4 元素数 `K*N > 16 * 1024 * 1024`）。设置 `ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0` 可显式回退到 GEMV。

split-K4 路由支持 `32` 到 `4096` 范围内为 2 的幂的 group size，与 `M>1` dense S4 DPAS 路由一致。该路由还要求对称 INT4 权重、FP16 内核输入输出、group-major FP16 scale，以及有序队列。Eager 执行时，`M=1` 从同一队列与多行路由共享的缓冲区申请 1 MiB FP32 临时空间（`4 * 65536` 个 float），缓冲区按需增长。PyTorch XPU Graph 录制时，单行和多行都改为从图内存池分配 `4 * M * N` 个 FP32 元素，不依赖 eager 缓冲区，也不需要预热临时空间。四份 FP32 partial 求和后加一次可选 bias，再转为 FP16。Split-K 改变累加顺序，输出不保证与不切分 DPAS 逐位相等。

不满足这些条件的单行调用回退到 GEMV。dtype 转换不变。split-K4 调度检查的是内核 dtype，因此已转为 FP16 的 BF16 输入也可能命中。8 MiB 打包权重门槛让小规模调用继续走 GEMV，避免内核启动与临时空间开销抵消 split-K4 的收益。

对于符合条件且 group size 为 `256` 到 `4096` 的权重，ARK 现在在 XPU 打包权重末尾追加 group-major scale 区段，不改变已有字段的偏移。满足其他守卫条件时，`M=1` 可命中 split-K4，`M>1` 不切分 DPAS 也可使用 group-major scale。旧版 ARK 会忽略新增区段；新版读取不含该区段的权重时，仍会回退到 GEMV 或原有 scale 布局。若要让已保存的 ARK 打包权重使用新路径，请重新打包。

**XPU 上的稠密 W4A16（SYCL TLA），`M=2..128`**

默认策略不区分设备架构。在 `256 <= N <= 3072` 且满足其余条件时，`M=2..32` 使用 K64 split-K4，`M=33..128` 使用 K32 split-K4。

不满足 split-K4 条件但仍支持稠密 DPAS 的调用保持原有不切分路径。

split-K4 保留上述保护条件，但 `N` 需按所选 tile 对齐（`M<=32` 时为 128，`M>32` 时为 256）。`M=32` 且只有一组时回退到不切分 DPAS。临时空间使用 `4 * M * N` 个 FP32 值（每个输出元素 16 字节）。

### 支持的数据类型

#### CPU

| 权重类型 | 计算类型 | Scale 类型 | 算法 |
|--|:--:|:--:|:--:|
| INT1–INT8 | INT8<sup>[1]</sup> / BF16 / FP32 | BF16 / FP32 | 对称 / 非对称 |
| FP8（E4M3、E5M2） | BF16 / FP32 | FP32 / FP8（E8M0） | 不适用 |
| FP4（E2M1） | BF16 / FP32 | BF16 / FP32 | 不适用 |

#### XPU

| 权重类型 | 计算类型 | Scale 类型 | 算法 |
|--|:--:|:--:|:--:|
| INT4、INT8 | INT8 / FP16 | FP16 | 对称 |
| FP8（E4M3、E5M2） | FP16 | FP16 / FP8（E8M0） | 不适用 |

<sup>[1]</sup> INT8 计算包含动态激活量化，结果会反量化为浮点类型。

### 示例

```python
import auto_round_kernel as ark

# 准备量化权重：qweight [K, N] int4/int2，scale [K/G, N] fp16/fp32，zp [K/G, N] int4/int2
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

# 运行仅权重量化 GEMM：activation [M, K] -> output [M, N]
output = ark.woqgemm(
    activation,
    packw,
    bias,
    n,
    k,
    groupsize=128,
    compute_type="fp16",
    weight_type="int4",
    scale_type="fp16",
    asym=False,
)

# 解包回全精度以便验证
_decompressed = ark.unpack_weight(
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

详见 [test_weightonly.py](test/test_weightonly.py)，其中包含 CPU 和 XPU 上的权重重新打包、验证和 `woqgemm` 运行示例。

---

## 2. MoE（混合专家分组 GEMM）

面向 MoE 层的分组 GEMM，不同专家可以处理不同数量的 token。

### API

| 函数 | 说明 | 平台 | 激活类型 | 权重类型 |
|--|--|--|:--:|:--:|
| `ark.moe_gemm(...)` | 专家分组 GEMM | XPU | FP16 / BF16 | FP16 / BF16 |
| `ark.moe_gemm(...)`（开发中） | INT4 权重分组 GEMM | XPU | FP16 / BF16 | INT4 🚧 |
| `ark.moe_gemm(...)`（开发中） | INT2 权重分组 GEMM | XPU | FP16 / BF16 | INT2 🚧 |
| `ark.moe_gemm(...)`（开发中） | INT8 权重分组 GEMM | XPU | FP16 / BF16 | INT8 🚧 |

> 🚧 INT2 / INT4 / INT8 权重支持仍在开发中，详见 [#PR](https://github.com/intel/auto-round/pull)。

### 细节

| 参数 | 形状 | 类型 |
|--|--|--|
| activations | `[total_tokens, K]` | FP16 / BF16 |
| weights | `[num_experts, K, N]`（行主序） | FP16 / BF16 |
| num_tokens_per_expert | `[num_experts]` | INT32 |
| scales（可选） | `[num_experts, N]` | FP16 / BF16 |
| **output** | `[total_tokens, N]` | 与激活相同 |

### 示例

```python
# FP16/BF16 MoE
output = ark.moe_gemm(activations, weights, num_tokens_per_expert)

# INT4 MoE（即将支持）
# output = ark.moe_gemm(activations, q4_weights, num_tokens_per_expert, scales=scales)
```

构建要求：`ARK_SYCL_TLA=ON`。详见 [test_moe.py](test/test_moe.py)。

---

## 3. SageAttention（XPU SDPA 加速）

ARK 在 XPU 上提供完整的缩放点积注意力内核族，从原生 FP16 SDPA 到 INT8 量化 SageAttention 变体均可使用。

### API 概览

| 函数 | 说明 | Q/K/V 输入 | PV 精度 | Head Dim |
|--|--|--|:--:|:--:|
| `ark.sdpa` | FP16/BF16 SDPA（flash attention） | FP16 / BF16 | FP16 | 64、96、128、192 |
| `ark.sage` | 低层 INT8 SAGE（预量化 Q/K） | INT8（Q/K）、FP16（V） | FP16 | 64、128 |
| `ark.sage_pvi8` | 低层 INT8 SAGE（预量化 Q/K/V） | INT8 | INT8 | 64、128 |
| `ark.sagev1` | 高层 FP16 -> 内部 Q/K 量化 -> SAGE | FP16 / BF16 | FP16 | 64、128 |
| `ark.sagev1_pvi8` | 高层 FP16 -> 内部 Q/K/V 量化 -> SAGE PV INT8 | FP16 / BF16 | INT8 | 64、128 |
| `ark.sageattn` | SageAttention 兼容 API 的分发器 | FP16 / BF16 | FP16 / INT8 | 64、128 |
| `ark.sage_dynquant` | 动态 INT8 分块 Q/K 量化 -> SAGE（可替换 SDPA） | FP16 / BF16 | FP16 | 64、128 |

### 约束

| 约束 | `sdpa` | `sagev1` / `sagev1_pvi8` / `sage_dynquant` |
|--|:--:|:--:|
| Q/K/V 类型 | FP16、BF16 | FP16、BF16 |
| Head dim | 64、96、128、192 | 64、128 |
| `dropout_p` | 必须为 0.0 | 必须为 0.0 |
| 布尔 mask | 回退到 PyTorch | 回退到 PyTorch |
| 加性 mask 形状 | `[B, 1, Sq, Skv]` FP32 | `[B, 1, Sq, Skv]` FP32 |
| `quant_block_size` | 不适用 | 1（逐 token）或 >=32 |

---

## 4. NUMA 感知 TP / GEMV（CPU）

多插槽 CPU（SNC / 多路服务器）可以跨 NUMA 节点张量并行（TP）运行大型 GEMM/GEMV
内核：每个权重字节都从本节点 DRAM 读取，整体带宽随插槽数线性增加，而不是被
单节点的内存控制器带宽封顶。这是经典 LLM 张量并行（TP）推理范式，区别只是它
由单个 CPU 进程完成。

两种切分模式，由 `split_m` 一个标志控制：

| 模式 | 切分维 | 共享操作数 | `split_m` |
|------|:------:|:----------:|:---------:|
| 行并行 | M（A 行、C 行） | B（权重），node 0 | `true` |
| 列并行 / TP | N（B 列、C 列） | A（激活），node 0 | `false` |

**N-split**（`split_m=false`）下每个节点持有权重列的一个切片及对应的 C 列，
不跨 NUMA 读 B；唯一共享读的是小型激活。可选的 **cloneA** 变体把 A 在每个节点
各复制一份，A/B/C 三者完全无跨节点流量。`int4 kblock WOQ` GEMV 路径
（`bench_gemv_dram_tp.cpp`）是全量 N-split：每节点 B 分片 + 每节点 C + 每节点
克隆并量化的 A → 零 UPI，DRAM 冷态稳定态。

### API（C++）

NUMA 分段/分配/调度逻辑全部在 `bestla`：

| 符号 | 文件 | 作用 |
|------|------|------|
| `device::NumaSegments` / `compute_numa_segments(total, step, thread_nodes)` | `bestla_device.h` | 在运行线程所属的节点间切 M（step=MTILE）或 N（step=NTILE）；节点 id 取首次出现顺序 |
| `device::NumaAllocator<SplitT, SharedT, CType>::allocate(...)` | `bestla_numa.h` | 切分操作数 + C + 共享操作数的 NUMA 本地缓冲（`libnuma.so.1` 经 dlopen 加载） |
| `SchedulerBase::set_numa(thread_nodes, split_m, resolved)` | `bestla_parallel.h` | 每节点子调度器（`ThreadProblem::node` / `thread_seg_` / `thread_ordinal_`），压缩索引，节点 id 无需是 0/1/2 |
| `parallel::GemmRun<Parallel, Launcher>(args, th, split_m)` | `bestla_parallel.h` | 仅当 `args.node_params != nullptr` 时激活 TP |
| `parallel::GemmRunWithA<Parallel, Launcher>(args, th, split_m)` | `bestla_parallel.h` | 前导 A 量化 + 调度；`split_m=false` 是 int4 kblock WOQ 路径 |
| `IThreading::get_thread_numa_node(t)` | `bestla_parallel.h` | 每线程 OS NUMA 节点（StdThreading 固定 worker 并精确映射，OMP 读亲和） |

每节点操作数布局（`node_params` 数组）就是激活 TP 调度器的开关；当它为 null
时走原有的单节点调度器。

### 参考驱动与 Python 包装

已提交的 C++ 驱动是 [`bestla/ut/bench_numa_integrated.cpp`]（GEMM M/N/N+cloneA）
和 [`bestla/ut/bench_gemv_dram_tp.cpp`]（int4 kblock WOQ N-split），二者都通过
单线程全 M×N 参考逐元素校验。Python 包装从已提交源码构建（无需预编译二进制），
解析正确性与性能：

| 示例 | 驱动 | 切分 | 校验 |
|------|------|------|:----:|
| [`examples/example_tp_gemm.py`](examples/example_tp_gemm.py) | `bench_numa_integrated.cpp` | M / N / N+cloneA | AMX BF16 32×32, AMX INT8 64×16 |
| [`examples/example_tp_woq.py`](examples/example_tp_woq.py) | `bench_gemv_dram_tp.cpp` | N-split（列并行 TP） | int4 kblock, m=1/2/4, `S4_CLIP`, `bs=128` |
| [`examples/example_tp_woq_batch.py`](examples/example_tp_woq_batch.py) | 自包含（内嵌 C++） | N-split（列并行 TP） | int4 kblock，批量扫描 m=1..128，**机器校验的 L3 驱离护栏** |

```bash
cd /path/to/auto_round_extension/ark
python examples/example_tp_gemm.py        # bf16/int8 GEMM M/N/N+cloneA
python examples/example_tp_woq.py         # int4 kblock WOQ N-split TP GEMV
python examples/example_tp_woq_batch.py   # int4 WOQ 多批量 TP，保证 DRAM 冷态
```

### 实测结果

Xeon Platinum 8570（EMR）VM，3 插槽 × 22 核（node0=0-21, node1=22-43,
node2=44-65），L3=300 MB，StdThreading 线程池 = 66 线程（一核一线程）。
所有正确性行均输出 `PASS (max_err=0)`。GEMM 数字为共享主机上 **11 次全新进程的
中位数**（须记录 1 分钟负载——争抢主机上的单次采样会低估吞吐；观测区间 BF16
28.9–57.1、INT8 77.4–138.7 TFLOPS）。

GEMM（M=8192, N=4096, K=4096, iters=5）：

| 族 | 模式 | TFLOPS | 每核 | ms |
|----|------|-------:|-----:|----:|
| AMX-BF16 | M | ~49100 | ~744 | 5.60 |
| AMX-BF16 | N | ~49500 | ~750 | 5.55 |
| AMX-BF16 | N+cloneA | ~51800 | ~785 | 5.31 |
| AMX-INT8 | M | ~135500 | ~2053 | 2.03 |
| AMX-INT8 | N | ~126000 | ~1909 | 2.18 |
| AMX-INT8 | N+cloneA | ~125200 | ~1897 | 2.20 |

BF16 上 N+cloneA（激活在每个节点各复制一份，零 UPI）最快；INT8 三种模式彼此
相差约 8%，中位数下 M-split 最高。INT8 吞吐约为 BF16 的 2.7 倍（相同占用率下，
int8 AMX tile <64,16> 每周期完成的 MAC 数是 bf16 <32,32> 的 2 倍）。较早的单次
采样值（BF16 N ~25000、INT8 M ~104400）是在他人负载下测得，已被上述中位数取代；
在这些中位数下 M/N-split 近乎打平（此 tile 尺寸下 B 可驻留 L3），因此该 tile 表
身不足以支持将生产默认切到 N-split（N-split 已被证实的收益是下方的 DRAM 冷态
int4 WOQ GEMV）。

INT4 kblock WOQ GEMV（n=4096, k=4096, bs=128, L=64 → 512 MB > L3；DRAM 冷态）：

| m | ms/iter | 权重带宽 GB/s | 每核 GB/s | GFLOPS |
|:-:|--------:|--------------:|----------:|-------:|
| 1 | 1.263 | 425.16 | 6.44 | 1700.7 |
| 2 | 1.323 | 405.73 | 6.15 | 3245.8 |
| 4 | 1.520 | 353.28 | 5.35 | 5652.5 |

m=1 时权重带宽为 **~425 GB/s**（3 插槽）——即每个节点的 DRAM 控制器贡献自己
的字节份额，关键路径上没有 UPI。这就是已部署的 int4 解码 GEMV 路径
（m≤MaxGemvM）在 NUMA 节点间真实张量并行的结果。

```bash
# AR_TPW_OQ_THREADS / AR_TPW_OQ_L 可指定线程池大小与 L。
AR_TPW_OQ_THREADS=44 AR_TPW_OQ_L=32 python examples/example_tp_woq.py
```

#### 带机器校验 L3 驱离护栏的多批量测试

较小的权重足迹会从 300 MB 的 LLC 重读，因此其 GB/s 是 L3 预热的人工产物，而非
DRAM 稳定态。为了让 DRAM 冷态属性在**每个批量大小下都显式且可复现**——并直接
回应“TP 加速比是否被 L3 抬高”的质疑——
[`examples/example_tp_woq_batch.py`](examples/example_tp_woq_batch.py) 在一份固定的
TP 权重区上扫描批量列表（默认 `m=1,2,4,8,16,32,64,128`），其流式大小**依据从
sysfs 读到的真实 L3 自动定尺**（而非硬编码）：`L = ceil(margin × L3 / 8 MB)`。
运行会打印一行 `EVICT GUARD`，**且除非 streamed > L3 就以非零退出**，因此
一个常驻缓存的数字绝不会被当作 DRAM 冷态报告。自包含：内嵌 C++ 驱动并按需
编译（缺失时自动拉取 xbyak `v7.06`），从全新克隆即可运行。

Xeon 8570 SNC3，66 线程，margin=2.0 → streamed=600 MB 对 L3=300 MB → 比值 2.00x
`[PASS 保证 DRAM 冷态]`；所有 m≤MaxGemvM=4 的行均读作 `PASS (max_err=0)`：

| m | ms/iter | 权重带宽 GB/s | 每核 GB/s | GFLOPS | 校验 |
|:-:|--------:|--------------:|----------:|-------:|:----:|
| 1 | 1.603 | 392.5 | 5.95 | 1570 | PASS |
| 2 | 1.700 | 370.1 | 5.61 | 2960 | PASS |
| 4 | 1.879 | 334.8 | 5.07 | 5357 | PASS |
| 8 | 2.474 | 254.3 | 3.85 | 8138 | — |
| 16 | 2.586 | 243.3 | 3.69 | 15573 | — |
| 32 | 3.547 | 177.4 | 2.69 | 22707 | — |
| 64 | 5.133 | 122.6 | 1.86 | 31377 | — |
| 128 | 11.601 | 54.2 | 0.82 | 27766 | — |

权重带宽随 `m` 增大而下降，因为它只计权重字节：每一 m 行把同一份流式权重复用
一次，因此 ms/iter 随 m 增长而权重字节不变。GFLOPS 在 m=64 达到峰值（计算
受限）。m=1 ≈ 上方 ~425 GB/s 的单批量表（同一 DRAM 屋顶线；此处流为 600 MB
而非 512 MB，故略低）。在共享主机上测得；须连同 1 分钟负载记录数字——有效的
DRAM 冷态数字需要一次无争抢的运行。

```bash
# 可调线程池、批量列表、驱离裕度、分配上限与正确性校验。
AR_TPW_B_THREADS=66 AR_TPW_B_MLIST=1,2,4,8,16,32,64,128 AR_TPW_B_MARGIN=2.0 \
  python examples/example_tp_woq_batch.py
```

#### 为什么 Python/QLinear 路径的 GB/s 低于 C++ bench（以及 prefill）

`bench_gemv_dram_tp` 地板在 m=1（n=k=4096，单层 8 MB）为 **~415 GB/s**。
`QuantLinear.forward` → `tp_woq_run` 同形状更低，是因为 bench 把每调用开销**移出了
计时循环**：`bench_gemv_dram_tp.cpp` 预先 build 好 per-node `Param` 向量（`np[l]`，
第 142 行）并只量化一次 A（第 146 行），而 `tp_woq_run` 每次层调用都做这两件。
m=1 实测分解（同一新版 .so，DRAM 冷态，64 层，同一共享线程池）：

| 阶段 | us/层 | GB/s | 说明 |
|---|---:|---:|---|
| C++ bench 地板（A 预量化、`np[l]` 预建） | 19.8 | 413 | 纯 kernel 屋顶线 |
| + 每调用 A 量化（单线程）+ node-Param 构建 | 23.5 | 342 | 量化 3.8 us + Param ~2 us |
| + pybind / `ark.tp_woq_run` 封装 | 28.7 | 310 | 封装 ~1.3 us |
| + `QuantLinear.forward`（bias.to、torch.empty、view/.to） | 35.2 | 253 | torch 张量管道 ~6.5 us |

所以差距**不是** Python 绑定（pybind ~1 us）—— 而是 C++ bench 构造上排除掉的固定
每调用开销（A 量化 + node-Param 重建 + torch 张量操作）。它随层尺寸增大而被摊薄
（DRAM 冷态拟合 `t(us) ≈ 19.6 + 1.04·MB`）：n=4096（8.4 MB/层）~316 GB/s；n=8192
（16.8 MB/层）**~440 GB/s**，即 C++ bench 的 8 MB 层正是该开销的最差情形。真实的
gate/up 投影（n=9728，~20 MB）处于大尺寸区间。

**A 量化存储复用。** 每调用开销的一部分来自 `createStorage()` 加 `avector<int8_t>`
分配——后者每次调用都会零初始化整块（m=64 时 270 KB）。`tp_woq_run`/`tp_woq_solo`
现在在 `TpWoqState` 里各自保留一份可复用的 A 量化 storage+buffer（仅当 m 变化时重建；
量化器会覆写它读到的每个字节）。实测（同一 .so 前后对比，DRAM 冷态 L=64）：prefill TP
快 1.2–1.6 倍（m=32 1.39→0.92 ms、m=64 2.20→1.39 ms、m=512 12.6→7.7 ms）；decode TP
m=1 从 285→400 GB/s——距 C++ bench 地板 ~5% 以内。所有输出逐位一致。

**Prefill（m > MaxGemvM）的 A 量化不可忽略。** 生产非 TP 的 `GemmRunWithA` 路径中，
A 量化占总时间比例随 m 大致持平（实测 DRAM 冷态 L=64，按「仅量化 / 完整路径」计：
m=8 ~24%、m=32 ~22-28%、m=64 ~29-32%、m=128 ~24-27%）—— 激活 m×k 随 m 增长，不会
像权重带宽那样被摊平。这就是 decode（m≤4）在调用线程单线程量化 A（A ≤16 KB；池派发
~8 us vs 算术 1.7 us），而 prefill 保留池并行的 `GemmRunWithA` 与池 A 量化的原因。

---

## 安装

### 通过 pip 安装

```bash
pip install auto-round-lib
```

### 从源码安装

```bash
pip install . --no-build-isolation
# 或
python setup.py bdist_wheel; pip install dist/*
```

启用 MoE / SageAttention 支持需要 `ARK_SYCL_TLA=ON`。

对于 oneAPI/SYCL-TLA 构建，每个编译进程的模板编译可能需要数 GB 内存。如果构建主机内存不足，可以通过 `ARK_SYCL_TLA_JOBS` 限制并发的 XPU 编译数量：

```bash
ARK_SYCL_TLA_JOBS=1 pip install . --no-build-isolation
```

在配备 oneAPI 的构建主机上，建议启用编译命令并测量每个翻译单元，再选择更高的并发数：

```bash
python tools/measure_sycl_tla_compile_memory.py \
  --build-dir /path/to/ark/xbuild \
  --output /tmp/ark-sycl-tla-rss.json
```

该工具会串行运行编译器命令，并报告峰值 RSS、直接分发数量和可达模板声明数量。要使测量结果反映 SYCL-TLA 构建，当前环境必须提供 `icx` 以及生成的 `compile_commands.json`。

---

## 测试

| 测试 | 说明 |
|--|--|
| [test_weightonly.py](test/test_weightonly.py) | WOQ GEMM 打包、解包和运行（CPU/XPU） |
| [test_moe.py](test/test_moe.py) | MoE 分组 GEMM |
| [test_flash_attn.py](test/test_flash_attn.py) | SDPA（flash attention）prefill |
| [test_sdpa.py](test/test_sdpa.py) | SDPA 基准测试 |
| [test_sdpa_parity.py](test/test_sdpa_parity.py) | SDPA 与 PyTorch 的一致性测试 |
| [test_sage_dynquant.py](test/test_sage_dynquant.py) | SageAttention 动态 INT8 量化基准测试 |
| [test_bench_bmg.py](test/test_bench_bmg.py) | BMG SDPA / SageAttention 基准测试 |
| [test_matmul.py](test/test_matmul.py) | 低层 matmul |
| [test_packq.py](test/test_packq.py) | 权重打包工具 |
