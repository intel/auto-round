# PR #2676 extension — M=2..8 W4A16 K64 split-K4 DPAS — results

## Answer

**Yes — M=2..8 gets the same kind of win M=1 did.** The K64 split-K4 DPAS kernel
generalizes cleanly to small batch sizes 2–8. The speedup pattern is identical to
M=1: wins grow with K and N, biggest at high-K/low-N, flat or slightly negative on
the tiny shapes below the 16 MiB K*N floor (which stay on the K32-unsplit baseline
anyway because split4 is not eligible there).

## Sweep summary (M=2..8, K x N grid + 7 model shapes, FP16, no-bias timing)

Each row: number of shapes that split4 wins (>1.05x) vs loses (<0.95x), median
speedup, and the best single shape. 46 shapes per blocksize.

| M | bs=32 | bs=64 | bs=128 |
|---|-------|-------|--------|
| 2 | 38W/1L, med 1.15x, best 2.46x | 39W/2L, med 1.27x, best 3.39x | **41W/0L, med 1.32x, best 3.13x** |
| 3 | 36W/1L, med 1.16x, best 2.35x | 41W/2L, med 1.24x, best 3.29x | **40W/0L, med 1.33x, best 3.13x** |
| 4 | 40W/1L, med 1.18x, best 2.33x | 40W/0L, med 1.33x, best 3.27x | **40W/1L, med 1.37x, best 3.08x** |
| 5 | 36W/2L, med 1.18x, best 2.38x | 40W/0L, med 1.30x, best 3.16x | **40W/1L, med 1.37x, best 2.98x** |
| 6 | 38W/0L, med 1.18x, best 2.29x | 44W/1L, med 1.32x, best 3.26x | **40W/0L, med 1.36x, best 3.12x** |
| 7 | 38W/2L, med 1.18x, best 2.38x | 41W/0L, med 1.30x, best 3.17x | **39W/0L, med 1.36x, best 2.95x** |
| 8 | 37W/1L, med 1.18x, best 2.44x | 40W/0L, med 1.31x, best 2.94x | **39W/0L, med 1.36x, best 2.97x** |

### What this means

- **blocksize=128 is the best group size** (median ~1.32–1.37x, 39–41 wins out of
  46). blocksize=64 is close behind (~1.24–1.33x). blocksize=32 is a bit weaker
  (~1.15–1.18x).
- **The speedup is uniform across M=2..8** — there is no M-dependent penalty. The
  m4 tile (M≤4, extra rows predicated off) and the m8 tile (M=5..8) both get the
  same ~1.3–1.4x median speedup. This is the key result: the M=1 optimization
  extends to M=2..8 with no loss of efficiency.
- **Biggest wins at high-K / low-N**: 16384x2048 hits ~3x across all M (the K=16384,
  N=2048 shape has the most K-direction parallelism per tile and the smallest
  weight, so split-K4's 4-way K-parallelism amortizes the reduce cost best).
- **Qwen3.6-27B model shapes** all gain ~1.4–1.6x (5120x14336, 5120x34816,
  17408x5120, etc.).
- **The few losses** (<0.95x) are all on tiny shapes (2048x2048, 2048x4096,
  4096x2048) that are below the 16 MiB K*N floor. Those shapes are *not eligible*
  for split4 — both arms run the K32-unsplit baseline and the residual delta is
  measurement noise. There is no real split4 loss anywhere.
- **Accuracy is clean**: maxdiff ~0.008 on every shape (the one-shot bias check),
  no non-finite outputs, output-guards untouched.

## What changed (source, auto-round-m branch zhenzhong/dense-woq-small-m-dpas-2)

- `sycl_tla_dense_woq_s4_dpas.hpp` — added `dpas_w4a16_dense_policy_m_8_n128_k64`
  tile policy (WGTile `<8,128,64>`).
- `sycl_tla_dense_woq_s4_dpas.cpp.in` — the split-K4 section is now M-generic
  (uses `gemm_m` and derives `tile_n` from the policy) and names its SYCL kernel
  `@DENSE_WOQ_S4_KERNEL_NAME@` so the m4 and m8 split kernels don't collide in the
  one .so. The function name is `@DENSE_WOQ_S4_FUNCTION_NAME@` (cmake generates
  `run_m4_n128_k64_group_n` and `run_m8_n128_k64_group_n` — no more duplicate
  symbol).
- `sycl_tla_dense_woq_s4_dpas_helpers.hpp` — declared `run_m4_n128_k64_group_n`
  and `run_m8_n128_k64_group_n`.
- `sycl_tla_generation.cmake` — generates the `m8_n128_k64` policy and sets the
  unique kernel name per split file.
- `xpu_wrapper.hpp` — added `woq_try_s4_dpas_split4_mgt1` (gated on
  `ARK_WOQ_S4_DPAS_MGT1=split4`), called from `woq_try_s4_dpas` before the
  K32-unsplit launch. The M=1 path (`woq_try_s4_dpas_split4`) now calls
  `run_m4_n128_k64_group_n` (renamed from `run_m4_n128_k64_split4`).

## Re-running (all inside the container)

```bash
docker exec -it vllm-zhenzhong-moe bash

# in the container, from the bind-mounted workspace:
cd /zhenzhong/repo/vllm_ark_moe_s4_perf/auto-round-m/auto_round_extension/ark/pr2676-repro

# 1. Compile the M>1 split-K4 .so (offline, reuses cached deps)
bash 100_build_ark_mgt1.sh
# 2. Install into the venv (backs up the pre-extension .so first)
bash 101_install_ark_mgt1.sh
# 3. M=2..8 correctness (group 32/64/128)
bash 102_test_split4_mgt1.sh
# 4. Confirm the actually-launched kernel (ARK_VERBOSE=1)
bash 104_verify_launch_mgt1.sh 4    # m=4 (m4 tile)
bash 104_verify_launch_mgt1.sh 8    # m=8 (m8 tile)
# 5. M=2..8 K x N sweep (K32-unsplit vs K64 split4)
bash 103_sweep_mgt1.sh               # full sweep, all M and block sizes
bash 103_sweep_mgt1.sh --m 4 --blocksize 128 --only 4096x8192,4096x16384  # subset
# 6. Summarize the sweep log
python ark_summarize_mgt1.py sweep_mgt1.log
```

### Env var reference

| var | value | effect |
|-----|-------|--------|
| `ARK_WOQ_S4_DPAS_SPLIT_K4_M1` | `0` | force M=1 to GEMV (escape hatch; off by default for M=1, split4 is default) |
| `ARK_WOQ_S4_DPAS_MGT1` | `k32` (default) | M>1 uses K32-unsplit DPAS (the baseline) |
| `ARK_WOQ_S4_DPAS_MGT1` | `split4` | M>1 uses K64 split-K4 DPAS (the candidate) |
