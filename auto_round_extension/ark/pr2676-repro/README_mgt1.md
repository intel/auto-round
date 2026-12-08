# PR #2676 extension — M=2..8 W4A16 K64 split-K4 DPAS (auto-round-m)

Extends the PR #2676 M=1 split-K4 optimization to small batch sizes M=2..8 and
measures whether the same speedup holds. Branch `zhenzhong/dense-woq-small-m-dpas-2`,
container `vllm-zhenzhong-moe`, one Intel `0x674f` (Xe3) GPU.

## Background

For M=1 the PR replaced the bandwidth-bound GEMV with a K64 split-K4 DPAS kernel
(4 K-partials reduced by a second kernel) and won 1.2–1.9x on large N. For M>1
the baseline is different: M=2..8 already use the unsplit DPAS (`run_m4_n128` K32
for M<=4, `run_m8_n128` K32 for M<=8). So the real question is whether the K64
split-K4 form beats the K32-unsplit DPAS at the same M.

Two distinct kernels:
- `run_m4_n128_k64_split4` — m4 tile (4 rows, extra rows predicated off). The
  existing M=1 launcher is already M-generic over `gemm_m`, so **M=2,3,4 need no
  new kernel** — only dispatch changes.
- `run_m8_n128_k64_split4` — new m8 tile (8 rows) for **M=5,6,7,8**.

Scratch is sized `4 * m * n` floats (was `4 * 65536` for M=1). The M>1 path is
**off by default**; `ARK_WOQ_S4_DPAS_MGT1=split4` enables it (k32 is the
baseline and is the implicit default). The M=1 escape hatch
`ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0` is forced off during M>1 sweeps so it cannot
interfere.

## Source changes (auto-round-m)

- `wrapper/include/sycl_tla_dense_woq_s4_dpas.hpp` — added the
  `dpas_w4a16_dense_policy_m_8_n128_k64` tile policy (WGTile `<8,128,64>`).
- `wrapper/include/sycl_tla_dense_woq_s4_dpas.cpp.in` — the split-K4 section is
  now M-generic (uses `gemm_m` and derives `tile_n` from the policy) and names
  its SYCL kernel `@DENSE_WOQ_S4_KERNEL_NAME@` so the m4 and m8 split kernels do
  not collide in the one .so.
- `wrapper/include/sycl_tla_dense_woq_s4_dpas_helpers.hpp` — declared
  `run_m8_n128_k64_split4`.
- `sycl_tla_generation.cmake` — generates the `m8_n128_k64` policy and sets the
  unique kernel name per split file.
- `wrapper/include/xpu_wrapper.hpp` — added `woq_try_s4_dpas_split4_mgt1`
  (gated on `ARK_WOQ_S4_DPAS_MGT1=split4`) and call it from `woq_try_s4_dpas`
  before the K32-unsplit launch.

## Re-running (all inside the container)

```bash
docker exec -it vllm-zhenzhong-moe bash
# in the container, from the bind-mounted workspace:
cd /zhenzhong/repo/vllm_ark_moe_s4_perf/auto-round-m/auto_round_extension/ark/pr2676-repro
bash 100_build_ark_mgt1.sh          # offline compile of the M>1 split-K4 .so
bash 101_install_ark_mgt1.sh        # install into venv (backs up the pre-extension .so)
bash 102_test_split4_mgt1.sh        # M=2..8 correctness (group 32/64/128)
bash 104_verify_launch_mgt1.sh 4    # ARK_VERBOSE=1: real launched kernel (m=4)
bash 103_sweep_mgt1.sh              # M=2..8 K x N sweep, K32-unsplit vs K64 split4
```

Sweep options: `--m 4,8 --blocksize 128 --only 4096x4096,4096x8192 --runs 1000`.

## Reading the sweep table

| column    | meaning |
|-----------|---------|
| shape     | K x N |
| off_ms    | baseline K32-unsplit DPAS, wall-clock ms/call (no bias) |
| on_ms     | candidate K64 split-K4, ms/call |
| speedup   | off/on. >1.000 => split4 faster |
| gflops_on | 2*M*N*K / on_ms |
| maxdiff   | max \|out-ref\| from the one-shot bias accuracy check (not timed) |

The OLD .so (pre-extension) ignores `ARK_WOQ_S4_DPAS_MGT1`, so on an un-updated
build every arm reports the same K32 number — that is the clean baseline. After
rebuilding, the split4 arm takes effect and the A/B is meaningful.
