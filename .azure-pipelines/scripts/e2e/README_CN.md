# 端到端（E2E）测试

E2E 测试覆盖完整的用户流程：通过 `auto_round` CLI 量化模型并导出，再加载并使用产物（lm-eval
精度、文本生成、llama.cpp、vLLM、VLM/Omni 探针、扩散模型图像相似度）。每一步都在独立子进程中运行并带超时，
因此一次崩溃或卡死只会让单个用例失败。

测试覆盖 CPU 和 XPU。入口为 `test_e2e_matrix.py`，用例表在 `cases/`；
CI：`.azure-pipelines/weekly-test-e2e.yml`（每周）。

## 用例矩阵（CPU / XPU）

### 目录结构

| 路径 | 内容 |
|------|------|
| `cases/*.py` | 用例表：每个场景一行 `Case(...)`，按模型类型分文件 |
| `framework/cases.py` | `Case` / `OrderCheck` 定义、默认超时、用例筛选 |
| `framework/models.py` | 模型注册表（真实 checkpoint 与缓存的 tiny 模型） |
| `framework/runner.py` | 命令构造、子进程执行、日志解析 |
| `framework/probes.py` | 独立检查器：`generate`、`gguf`、`vllm`、`vlm`、`omni`、`diffusion` |
| `framework/report.py` | 写 `summary_*.tsv` / `results_*.jsonl`，以及 `summarize` / `compare` / `html` 命令行 |
| `framework/case_doc.py` | 生成 [`CASES.md`](CASES.md)：列出每个用例及其完整命令 |
| `CASES.md` | 自动生成的全部用例与命令列表（英文，请勿手动修改） |
| `conftest.py` | `--e2e-*` 选项与共享的 BF16 基线缓存 |
| `run_e2e.sh` | CI 入口：安装额外依赖并运行一个设备/分组 |

### 分组

| 分组 | 设备 | 覆盖内容 |
|------|------|----------|
| `smoke_dense` | CPU、XPU | OPT-125M 与 2 层 Qwen3：RTN、opt-RTN、AutoRound（iters 1/10/完整、关闭 compile、low-mem、v2）、asym、W2/W8、MXFP4、NVFP4、FP8 static/block、KV FP8、AWQ/TEQ/Hadamard/QuaRot、AutoScheme、GGUF、model-free、FP8 输入模型 |
| `acc_dense` | CPU（子集）、XPU | Qwen3-0.6B 的 lambada 精度对比 BF16（`min_ratio`），以及排序检查（如 AutoRound ≥ RTN） |
| `cov_llama` | XPU | Llama 算法覆盖（RTN、AutoRound、AWQ、TEQ、Hadamard、QuaRot、SpinQuant） |
| `train` | XPU | QAT、QAD、AutoRound + QAD |
| `moe` | XPU | Tiny Qwen3-MoE 与 OLMoE-1B-7B |
| `vlm_omni` | XPU | Qwen2.5-VL（仅文本 / 含非文本模块量化）与 Qwen2.5-Omni |
| `diffusion` | XPU | FLUX.1-schnell、SDXL、SVDQuant |
| `multimodal_light` | CPU | Tiny MoE / VL / FLUX 模型 |
| `gguf_llamacpp` | CPU | 用 llama.cpp 运行 GGUF 导出产物 |
| `engine_vllm` | XPU | 用 vLLM 加载 `auto_round` / `auto_gptq` / `auto_awq` / `llm_compressor` 产物 |
| `multi_card` | XPU（2 卡，pool `B60-2C`） | 用 `--device_map auto` 量化（另有一个 `0,1` 用例）：Qwen3-0.6B / Llama-3.2-1B AutoRound、AutoScheme、tiny MoE / OLMoE、Qwen2.5-VL；产物在单卡上检查；不足 2 卡时记为 `SKIP-deps` |

汇总中的用例状态：`PASS`、`SKIP-deps`（缺少检查器依赖）、`FAIL-timeout`、`FAIL-quant`、`FAIL-nan`、
`FAIL-compile`（仅 XPU）、`FAIL-export`、`FAIL-load`（eval/探针加载产物失败）、`FAIL-infer`（加载成功后运行失败）、`FAIL-acc`、`FAIL-keyword`、`FAIL-layout`、
`FAIL-baseline`、`FAIL-order`。

### 运行

该测试自成一体（不依赖 `test/` 包），在本目录下运行：

```bash
cd .azure-pipelines/scripts/e2e
pip install -r requirements.txt

# 只列出用例及生成的命令，不实际执行
pytest test_e2e_matrix.py --e2e-device=xpu --e2e-dry-run

# 按分组 / tier / 用例正则筛选
pytest test_e2e_matrix.py --e2e-device=cpu --e2e-group=smoke_dense
pytest test_e2e_matrix.py --e2e-device=xpu --e2e-group=acc_dense --e2e-tier=accuracy
pytest test_e2e_matrix.py --e2e-device=cpu --e2e-case='^opt-(rtn|ar)$'

# XPU 上的全部用例（所有分组，约 9 小时）；HF_TOKEN 需能访问 CI 一节列出的 gated 模型
pytest test_e2e_matrix.py --e2e-device=xpu

# 汇总及与上周结果对比
python framework/report.py summarize --root <out>
python framework/report.py compare --current <out> --previous <old_out> --tol 0.02
python framework/report.py html --current <out> --previous <old_out> --output report.html
```

结果写入 `--e2e-out`（默认 `.azure-pipelines/scripts/e2e/tmp/out`）：`summary_<device>.tsv`、`results_<device>.jsonl`，
以及 `logs/` 下每一步的日志。每行记录的 `cmd` 字段保存该用例实际执行的命令（先量化，再 eval/probe，用 ` && ` 连接），
HTML 报告在 *All cases* 表的 *Command* 列中展示。除非设置 `E2E_KEEP_ARTIFACTS=1`，每个用例结束后会删除量化产物。

环境变量：

| 变量 | 默认值 | 含义 |
|------|--------|------|
| `E2E_CACHE_DIR` | `.azure-pipelines/scripts/e2e/tmp` | tiny 模型、BF16 基线和扩散参考图的缓存目录 |
| `E2E_EVAL_TASK` | `lambada_openai` | lm-eval 任务 |
| `E2E_EVAL_LIMIT` / `E2E_SMOKE_LIMIT` | `1000` / `32` | 精度用例 / smoke 用例的 lm-eval 样本数上限 |
| `E2E_EVAL_BS` | `16` | lm-eval batch size |
| `E2E_SMOKE_PPL_RATIO` | `3.0` | smoke（`load`）用例：同一批样本上量化模型与 BF16 的 lambada 困惑度之比上限 |
| `E2E_PYTHON` | 当前解释器 | 子进程使用的 Python |
| `E2E_KEEP_ARTIFACTS` | 未设置 | 保留量化产物 |

### 新增用例

1. 在 `cases/` 中对应文件里加一行 `Case(...)`（设置 `group`、`model`、CLI `args`、`devices`、`tier`、`check`）。
2. `check="acc"` 需设置 `min_ratio`；`check="load"` 与 BF16 比较困惑度（可用 `max_ppl_ratio` 覆盖）；关键字检查设置 `expect`；设置 `compile="on"/"off"` 可在 XPU 上断言
   `torch.compile` 状态。多卡量化设置 `device_map`（如 `"auto"`）和 `min_cards`。
3. 已知问题用 `xfail="<原因及 issue 链接>"` 标记；它以 `strict=True` 运行，bug 修复后必须移除该标记。
4. 新模型加到 `framework/models.py`，新检查器加到 `framework/probes.py`。
5. 提交前用 `--e2e-dry-run` 检查生成结果。
6. 用 `python framework/case_doc.py` 重新生成 [`CASES.md`](CASES.md)（`cases/` 或 `framework/models.py`
   有改动时都需要）并一起提交；`python framework/case_doc.py --check` 会在文档过期时报错。

### CI

`weekly-test-e2e.yml` 每周六 02:00（北京时间）运行。每个分组是一个独立 job（CPU 在 `INTEL-CPU`，
XPU 在 `B60`），有各自的 job 超时。`Summary` stage 合并所有 `results_*.jsonl`，发布 `e2e_summary`
artifact（含 `summary.txt`、`regressions.txt` 和自包含的 `report.html`），并与 `main` 上一次每周运行对比报告回退；没有该基线时，报告中的回退数显示为 `N/A`，并在该 stage 给出警告。不由 PR 触发；也可手动运行，并可通过 `cpuGroups`/`xpuGroups` 参数和 `caseFilter`（在选中分组内按用例 id 正则过滤）缩小范围。例如只跑 XPU `multi_card`：`cpuGroups` 填写 `[]`（清空输入框会回退到默认列表），`xpuGroups` 填写 `[{ name: multi_card, timeout: 480, pool: B60-2C }]`；分组列表为空的设备不会生成 stage。

在 Azure Pipelines 运行结果页打开 **Extensions**，点击 **Download E2E report (HTML)**。
只要报告已生成，即使 E2E 用例失败也会发布下载链接。也可以通过
**Summary → Published artifacts → `e2e_summary` → `report.html`** 下载文件。

所有模型都直接从 Hugging Face Hub 下载（不使用本地镜像）。pipeline 需要配置 secret 变量 `HF_TOKEN`，
且该 token 需已获得 gated 模型 `meta-llama/Llama-3.2-1B`、`black-forest-labs/FLUX.1-schnell`
和 `black-forest-labs/FLUX.1-dev`（tiny FLUX 冒烟用例仅使用其配置文件构建，不下载权重）的访问权限。
XPU 镜像中未预装 vLLM 时，`engine_vllm` 的用例记为 `SKIP-deps`。

### 已知问题 / TODO

每周运行（build 20261216.2）发现、待后续处理的问题：

| 类别 | 用例 | 问题 | 状态 |
|---|---|---|---|
| 框架 | `opt-mxfp4`（XPU） | 32 条样本下 PPL 58.04 超过 BF16 3 倍门限 47.26（CPU 为 37.85），门限或样本量可能过紧 | TODO：用更多样本重新评估 |
| 框架 | `engine_vllm` | 未安装 vLLM-XPU，用例全部记为 `SKIP-deps` | TODO |
