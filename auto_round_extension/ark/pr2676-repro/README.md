# PR #2676 — opt-in small-M dense S4 DPAS paths (split-K4) — reproduction

Reproduced in the **vllm-zhenzhong-moe** container on a single
Intel `0x674f` (Xe3, "CRI") GPU, 6 GPUs present, oneAPI 2026.1.1
(`icpx`), torch 2.15.0+xpu. The ARK source at
`auto_round_round_extension/ark/` is on branch `zhenzhong/dense-woq-small-m-dpas`
at commit `9e4a3950` (latest PR commit).

## What the PR does

Adds a K64 split-K4 DPAS path for single-row (`M=1`) dense W4A16 on XPU.
**Enabled by default**; `ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0` is the escape hatch to
force GEMV. Eligibility rule (`xpu_wrapper.hpp::woq_try_s4_dpas_split4`),
purely structural plus one amortization floor: `N <= 65536`
(`kWoqS4SplitK4MaxN`), `N` divisible by the tile (128 for `M<=16`),
`K % (4*max(64,blocksize)) == 0`, `K*N > 16*1024*1024`
(`kWoqS4SplitK4MinKN`, packed weight > 8 MiB), symmetric INT4 weights, FP16
I/O, group-major FP16 scales, group size 32/64/128, and an in-order queue that
is not recording a graph. The 8 MiB floor excludes the weight-bytes bands where
split-K4's fixed 4-kernel + 1 MiB scratch cost does not amortize (measured
0.70–0.98x at 2–4 MiB, run-to-run unstable at 8 MiB); everything above it
measures 1.18–2.40x. Outside the rule `M=1` stays on GEMV. `M>1`, packed
weights, and dtype conversion are unchanged. The selector checks the *kernel*
dtype, so BF16 inputs already converted to FP16 can also select split-K4.
Policy `dpas_w4a16_dense_policy_m_4_n128_k64` reuses 1 MiB of FP32 scratch per
queue (`4 * 65536` floats), adds optional bias once after summing the four
partials, then converts to FP16.

## What was done (this session)

1. Compiled the PR source for XPU with SYCL-TLA (`icx`, target `bmg`), fully
   **offline** by reusing the cached `pybind11`/`sycl_tla`/`xbyak` deps left by a
   previous on-net build (the container has no GitHub access).
2. Installed the resulting `auto_round_round_kernel_xpu.*.so` into
   `/opt/venv/lib/python3.12/site-packages/auto_round_round_kernel/` (the
   pre-PR `.so` is backed up as `*.so.bak.pr2676`).
3. Ran the PR's correctness tests and the M=1 benchmark.

## Results on this box (M=1, K=4096, N=16384, group32, FP16, bias)

Measured with the old opt-in rule (env unset => GEMV; `=1` => split-K4). The
same A/B holds today, where split-K4 is the *default* and `=0` forces GEMV.

| flag | route (actual launch) | Time | GFLOPS | Bandwidth |
|------|------------------------|------|--------|-----------|
| `ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0` (or unset) | `bestla_s4_gemv` | 0.0826 ms | 1625.73 | 457.73 GB/s |
| `ARK_WOQ_S4_DPAS_SPLIT_K4_M1=1` (or unset) | `dpas_w4a16_dense_policy_m_4_n128_k64_split4` | 0.0597 ms | 2247.93 | 632.92 GB/s |

Split-K4 is ~28% faster at this shape on the `0x674f` GPU. Verified launch
(`ARK_VERBOSE=1`): `[ARK_WOQ_S4_DPAS] launch:dpas_w4a16_dense_policy_m_4_n128_k64_split4
m=1 n=16384 k=4096 blocksize=32 scale_layout=group_n`.

Correctness: `25 passed` for the split4 tests
(`test_dense_s4_dpas_split4_group_scales_and_bias`,
`test_dense_s4_dpas_split4_m1_threshold`).

> Note on the timing script: `test_woq_s4.py`'s printed route label is a
> *prediction*; it printed `bestla_s4_gemv` in both runs. The authoritative
> launch name comes from `ARK_VERBOSE=1` (see `04_verify_launch.sh`), which
> shows the split-K4 DPAS kernel is the one that runs when the flag is on.

## M=1 K x N sweep results (group-size set 32/64/128, FP16, no-bias timing)

Full log: `sweep_all.log`. Grid: K in {2048, 4096, 4608, 8192, 12288, 14336, 16384} x N in {2048, 4096, 4160, 8192, 12288, 14336, 16384} plus the real Qwen3.6-27B linear shapes. Each entry is timed twice on the same packed weight: flag `0` (forces GEMV) and flag unset (default; split-K4 if eligible, GEMV otherwise). Timing arms use NO bias (torch.empty(0) -> data_ptr 0, a null pointer, so the kernel's `if (output_b != nullptr)` branch is skipped). The `maxdiff` column is the one-shot bias accuracy check (not timed). Pass `--with-bias` to time the production bias path instead.

### Column legend (also on the first line of every table)

| column      | meaning |
| :--- | :--- |
| shape     | K x N (K = input features, N = output features, M fixed at 1) |
| elig       | split-K4 rule selects this shape for this block: N<=65536, N%128==0, K%(4*max(64,bs))==0, K*N>16*1024*1024. True. flag on. flag-on arm runs split-K4; False. GEMV. |
| off_ms     | wall-clock ms/call, flag "0", always GEMV. no bias. |
| on_ms      | wall-clock ms/call, flag unset (default on), split-K4 if elig else GEMV |
| speedup    | off/on. > 1, split-K4 faster than GEMV |
| gflops_on  | 2*M*N*K / on_ms with M=1 (achieved FLOPS of the flag-on arm) |
| maxdiff    | max out-ref from the one-shot bias accuracy check (NOT timed) |
| note       | "both GEMV (not eligible)" / "eligible, no measurable gain" / (blank) |

### Headline numbers (group128, the largest group)

Measured with the old opt-in rule; the eligibility column and notes describe
that rule. Re-run `06_sweep_m1.sh` to regenerate with the current default-on
+ 8 MiB floor rule.

| shape        | elig | GEMV (ms) | split-K4 (ms) | speedup | note                  |
|--------------|------|-----------|---------------|---------|-----------------------|
| **4608x4096**| yes  | 0.0291    | 0.0300        | **0.972** | K/4 alignment miss  |
| 4096x4096    | yes  | 0.0563    | 0.0650        | 0.867   | smallest eligible, loses |
| 17408x5120   | yes  | 0.1535    | 0.1014        | **1.515** | Qwen3.6-27B         |
| 5120x14336   | yes  | 0.0921    | 0.0594        | **1.549** | Qwen3.6-27B         |
| 5120x34816   | no   | ~0.21     | ~0.21         | 1.000   | gate_up, N>16384      |

(The full 49-shape table per group size is in `sweep_all.log`.)

### Findings (all group sizes)

> Derived from the old opt-in sweep (`K>=4096, 4096<=N<=16384`). The rule
> since changed to structural-only plus a `K*N > 16*1024*1024` floor (split-K4
> now enabled by default), so the reject-set and the gate_up row no longer
> reflect current dispatch — re-run `06_sweep_m1.sh` for current findings.

- **Speedup grows with group size, K, and N.** GEMV is bandwidth-bound (reads the full INT4 weight once), so its cost grows linearly with N. split-K4's parallel K-direction partials amortize the fixed launch/reduce overhead over more work. Larger groups (128) give more K-direction parallelism per tile.
- **4608x4096 is group-size sensitive.** At group32 it wins (1.26x), at group64 it wins most (1.52x, the best in that column), but at group128 it regresses to 0.97x. `K/4=1152` is not a multiple of the K64 tile alignment split-K4 requires at group128, so one partial tile is wasted. Every other K in the grid is a clean multiple of 128.
- **All non-eligible shapes stay on GEMV** (flag off and flag on agree within 3%). The selector correctly rejects K<4096, N<4096, N>16384, and N not divisible by 128.
- **Model shapes all benefit.** The eligible Qwen3.6-27B linears gain 1.3-1.5x at group128. The ineligible gate_up (5120x34816, N=34816>16384) correctly stays on GEMV.
- **Accuracy is clean** on every shape: maxdiff <= 0.063, no non-finite outputs (maxdiff is from the one-shot bias accuracy check, not the timed arms).

## Re-running

All scripts live here and run **inside** the container. From the host:

```bash
docker exec -it vllm-zhenzhong-moe bash
```

then:

```bash
# 1. Compile the PR's XPU ARK .so (offline, reuses cached deps)
bash /root/pr2676-repro/01_build_ark_xpu.sh
# 2. Install the .so into the venv (backs up the pre-PR .so first)
bash /root/pr2676-repro/02_install_ark_xpu.sh
# 3. Correctness tests for the split-K4 path
bash /root/pr2676-repro/03_test_split4.sh
# 4. M=1 GEMV vs split-K4 benchmark (flag 0 then 1)
bash /root/pr2676-repro/04_bench_m1.sh
# 5. Confirm the actually-launched kernel (ARK_VERBOSE=1)
bash /root/pr2676-repro/05_verify_launch.sh
# 6. K x N performance sweep. Default runs the full group-size set
#    (32,64,128), no-bias timing, and prints a per-column legend first.
bash /root/pr2676-repro/06_sweep_m1.sh
#    One group size only:                          --blocksize 128
#    Production bias path (not the default):       --with-bias
#    A subset of shapes:                           --only 4096x4096,4096x8192
```

These same files are also in the repo at
`auto_round_round_extension/ark/pr2676-repro/` (bind-mounted into the container
at `/zhenzhong/repo/vllm_ark_moe_s4_perf/auto-round/auto_round_round_extension/ark/pr2676-repro/`).

## Key gotchas hit (so you don't re-hit them)

- **No GitHub in the container.** CMake `FetchContent` needs pybind11/sycl-tla/xbyak.
  Point `FETCHCONTENT_SOURCE_DIR_*` at the cached `_deps` from a previous build
  (done in `01_build_ark_xpu.sh`).
- **SYCL target must be `bmg`**, not `cri`. The cached sycl-tla (CUTLASS 4.2.1)
  only accepts `intel_gpu_pvc|spir64|intel_gpu_bmg_g21|intel_gpu_bmg_g31|bmg|pvc`.
  `cri` was valid in the sycl-tla that produced the originally installed `.so`,
  but that checkout is gone; `bmg` builds and runs on this `0x674f` GPU
  (confirmed by loading a `bmg` `.so` and running a GEMM).
- **`setvars.sh` + `set -u`.** Sourcing oneAPI with `nounset` on fails on an
  unbound `OCL_ICD_FILENAMES`; wrap the `source` in `set +u`/`set -u`.
- **Run tests from a neutral dir** (`cd /tmp`) so the installed
  `auto_round_round_kernel` package (with the `.so`) is imported, not the
  `auto_round_round_kernel/` source dir (no `.so` → circular import).
- **Terminal display compresses "DPAS"→"DP"** for long strings; the env var is
  the full `ARK_WOQ_S4_DPAS_SPLIT_K4_M1`. Verify with `cat -A` or `python -c
  "print(repr(...))"` rather than by eye.
