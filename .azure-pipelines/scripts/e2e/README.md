# End-to-End Tests

E2E tests run the full user workflow: quantize a model through the `auto_round` CLI, export it,
then load and use the artifact (lm-eval accuracy, text generation, llama.cpp, vLLM, VLM/Omni
probes, diffusion image similarity). Each step runs in its own subprocess with a timeout, so a
crash or hang fails only one case.

The suite covers CPU and XPU. Entry point: `test_e2e_matrix.py` with the case tables in `cases/`;
CI: `.azure-pipelines/weekly-test-e2e.yml` (weekly).

## Case matrix (CPU / XPU)

### Layout

| Path | Content |
|------|---------|
| `cases/*.py` | Case tables: one `Case(...)` row per scenario, grouped by model type |
| `framework/cases.py` | `Case` / `OrderCheck` definitions, default timeouts, selection |
| `framework/models.py` | Model registry (real checkpoints and cached tiny models) |
| `framework/runner.py` | Command construction, subprocess runner, log parsing |
| `framework/probes.py` | Stand-alone checkers: `generate`, `gguf`, `vllm`, `vlm`, `omni`, `diffusion` |
| `framework/report.py` | `summary_*.tsv` / `results_*.jsonl` writer and `summarize` / `compare` / `html` CLI |
| `framework/case_doc.py` | Generates [`CASES.md`](CASES.md): every case with its full commands |
| `CASES.md` | Generated list of all cases and commands (do not edit by hand) |
| `conftest.py` | `--e2e-*` options and the shared BF16 baseline cache |
| `run_e2e.sh` | CI entry: installs extra deps and runs one device/group |

### Groups

| Group | Devices | Covers |
|-------|---------|--------|
| `smoke_dense` | CPU, XPU | OPT-125M and 2-layer Qwen3: RTN, opt-RTN, AutoRound (iters 1/10/full, no-compile, low-mem, v2), asym, W2/W8, MXFP4, NVFP4, FP8 static/block, KV FP8, AWQ/TEQ/Hadamard/QuaRot, AutoScheme, GGUF, model-free, FP8 input model |
| `acc_dense` | CPU (subset), XPU | Qwen3-0.6B lambada accuracy vs BF16 (`min_ratio`) plus ordering checks (e.g. AutoRound ≥ RTN) |
| `cov_llama` | XPU | Llama algorithm coverage (RTN, AutoRound, AWQ, TEQ, Hadamard, QuaRot, SpinQuant) |
| `train` | XPU | QAT, QAD, AutoRound + QAD |
| `moe` | XPU | Tiny Qwen3-MoE and OLMoE-1B-7B |
| `vlm_omni` | XPU | Qwen2.5-VL (text / non-text quantization) and Qwen2.5-Omni |
| `diffusion` | XPU | FLUX.1-schnell, SDXL, SVDQuant |
| `multimodal_light` | CPU | Tiny MoE / VL / FLUX models |
| `gguf_llamacpp` | CPU | GGUF export run with llama.cpp |
| `engine_vllm` | XPU | vLLM serving of `auto_round` / `auto_gptq` / `auto_awq` / `llm_compressor` |
| `multi_card` | XPU (2 cards, pool `B60-2C`) | Quantization with `--device_map auto` (one case with `0,1`): Qwen3-0.6B / Llama-3.2-1B AutoRound, AutoScheme, tiny MoE / OLMoE, Qwen2.5-VL; artifacts checked on one card; `SKIP-deps` with fewer than 2 cards |

Case status values in the summary: `PASS`, `SKIP-deps` (checker module missing),
`FAIL-timeout`, `FAIL-quant`, `FAIL-nan`, `FAIL-compile` (XPU only), `FAIL-export`,
`FAIL-load` (artifact failed to load for eval/probe), `FAIL-infer` (loaded, then failed while running), `FAIL-acc`, `FAIL-keyword`, `FAIL-layout`, `FAIL-baseline`, `FAIL-order`.

### Running

The suite is self-contained (it does not use the `test/` package); run it from this directory:

```bash
cd .azure-pipelines/scripts/e2e
pip install -r requirements.txt

# List cases and the generated commands without running them
pytest test_e2e_matrix.py --e2e-device=xpu --e2e-dry-run

# One group / tier / case regex
pytest test_e2e_matrix.py --e2e-device=cpu --e2e-group=smoke_dense
pytest test_e2e_matrix.py --e2e-device=xpu --e2e-group=acc_dense --e2e-tier=accuracy
pytest test_e2e_matrix.py --e2e-device=cpu --e2e-case='^opt-(rtn|ar)$'

# All XPU cases (all groups, ~9 h); needs HF_TOKEN with access to the gated models listed under CI
pytest test_e2e_matrix.py --e2e-device=xpu

# Summaries and week-over-week comparison
python framework/report.py summarize --root <out>
python framework/report.py compare --current <out> --previous <old_out> --tol 0.02
python framework/report.py html --current <out> --previous <old_out> --output report.html
```

Results go to `--e2e-out` (default `.azure-pipelines/scripts/e2e/tmp/out`): `summary_<device>.tsv`,
`results_<device>.jsonl` and per-step logs under `logs/`. Each row's `cmd` field holds the commands the case
actually ran (quantize, then eval/probe, joined by ` && `); the HTML report shows it in the *Command* column of
*All cases*. Quantized checkpoints are deleted after each case unless `E2E_KEEP_ARTIFACTS=1` is set.

Environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `E2E_CACHE_DIR` | `.azure-pipelines/scripts/e2e/tmp` | Cache for tiny models, BF16 baselines and diffusion references |
| `E2E_EVAL_TASK` | `lambada_openai` | lm-eval task |
| `E2E_EVAL_LIMIT` / `E2E_SMOKE_LIMIT` | `1000` / `32` | lm-eval sample limit for accuracy / smoke cases |
| `E2E_EVAL_BS` | `16` | lm-eval batch size |
| `E2E_SMOKE_PPL_RATIO` | `3.0` | Smoke (`load`) cases: max quantized/BF16 lambada perplexity on the same samples |
| `E2E_PYTHON` | current interpreter | Python used for the subprocesses |
| `E2E_KEEP_ARTIFACTS` | unset | Keep quantized checkpoints |

### Adding a case

1. Add a `Case(...)` row to the matching file in `cases/` (set `group`, `model`, CLI `args`,
   `devices`, `tier` and `check`).
2. For `check="acc"` set `min_ratio`; `check="load"` compares perplexity with BF16 (override with `max_ppl_ratio`); for keyword checks set `expect`; set `compile="on"/"off"`
   to assert the `torch.compile` state on XPU. For multi-card quantization set `device_map` (e.g. `"auto"`) and `min_cards`.
3. A known failure gets `xfail="<reason and issue link>"`; it runs with `strict=True`, so the
   marker must be removed once the bug is fixed.
4. New models go into `framework/models.py`; new checkers into `framework/probes.py`.
5. Check the result with `--e2e-dry-run` before pushing.
6. Regenerate [`CASES.md`](CASES.md) with `python framework/case_doc.py` (whenever `cases/` or
   `framework/models.py` changes) and commit it; `python framework/case_doc.py --check` fails if it is stale.

### CI

`weekly-test-e2e.yml` runs every Saturday 02:00 (Asia/Shanghai). Each group is a separate job
(CPU on `INTEL-CPU`, XPU on `B60`) with its own job timeout. A `Summary` stage merges all
`results_*.jsonl`, publishes the `e2e_summary` artifact (`summary.txt`, `regressions.txt` and a self-contained
`report.html`) and reports regressions against the previous weekly run on `main`; without that baseline the report shows regressions as `N/A` and the stage raises a warning. It is not triggered by PRs; it can also be run manually, narrowed via the `cpuGroups`/`xpuGroups` parameters and `caseFilter` (case-id regex inside the selected groups). For example, to run only XPU `multi_card`, type `[]` for `cpuGroups` (a cleared box falls back to the default list) and `[{ name: multi_card, timeout: 480, pool: B60-2C }]` for `xpuGroups`; a device with an empty group list gets no stage.

On the Azure Pipelines run page, open **Extensions** and select **Download E2E report (HTML)**.
The link is published when the report is available, even if E2E tests failed. You can also download the file from
**Summary → Published artifacts → `e2e_summary` → `report.html`**.

All models are downloaded from the Hugging Face Hub (no local mirrors). The pipeline needs the `HF_TOKEN` secret
variable, and the token must have access to the gated `meta-llama/Llama-3.2-1B`, `black-forest-labs/FLUX.1-schnell`
and `black-forest-labs/FLUX.1-dev` (tiny FLUX smoke case builds from its configs only, no weights).
`engine_vllm` cases are `SKIP-deps` unless vLLM is already installed in the XPU image.

### Known issues / TODO

Open items found by the weekly run (build 20261216.2), to be handled later:

| Area | Cases | Issue | Status |
|---|---|---|---|
| Framework | `opt-mxfp4` (XPU) | PPL 58.04 > 3× BF16 ceiling 47.26 on 32 samples (CPU 37.85); threshold/sample size may be too tight | TODO: re-evaluate with more samples |
| Framework | `engine_vllm` | vLLM-XPU is not installed, so all cases are `SKIP-deps` | TODO |
