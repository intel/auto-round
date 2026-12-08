# PR #2676 — M=2..128 K64 split-K4 DPAS — performance data (blocksize=128)

Benchmark: baseline = K32-unsplit DPAS (`ARK_WOQ_S4_DPAS_MGT1=k32`), candidate =
K64 split-K4 DPAS (`=split4`). FP16, symmetric INT4, group-major FP16 scales,
no-bias timing arms. GPU 0x674f (Xe3), oneAPI 2026.1.1, torch 2.15.0+xpu.
512 timed runs, 128 warmup, batch 8. speedup = baseline_ms / split4_ms (>1 win).

## Per-M summary (46 shapes each, blocksize=128)

| M   | win(>1.05x) | lose(<0.95x) | flat | median | mean  | best | worst |
|-----|-------------|--------------|------|--------|-------|------|-------|
| 2   | 41 | 0 | 5  | 1.329x | 1.430x | 3.227x @16384x2048 | 0.981x @2048x2048 |
| 4   | 40 | 1 | 5  | 1.351x | 1.425x | 3.101x @16384x2048 | 0.937x @4096x2048 |
| 8   | 41 | 1 | 4  | 1.381x | 1.471x | 3.028x @16384x2048 | 0.945x @8192x2048 |
| 16  | 41 | 1 | 4  | 1.321x | 1.401x | 2.941x @16384x2048 | 0.922x @2048x4096 |
| 32  | 39 | 3 | 4  | 1.223x | 1.315x | 3.082x @16384x2048 | 0.908x @4608x2048 |
| 64  |  9 | 30 | 7 | 0.802x | 0.795x | 1.819x @16384x2048 | 0.481x @4096x14336 |
| 128 |  6 | 31 | 9 | 0.680x | 0.649x | 2.069x @14336x2048 | 0.300x @2048x16384 |

## Conclusion

split-K4 helps up to M=32 and hurts from M=64 onward. The dispatch is therefore
capped at M=32: `woq_try_s4_dpas_split4_mgt1` returns false for M>32 so those
calls keep the K32-unsplit baseline (the existing DPAS path already fills the
GPU at those sizes). The K64 kernels for m64_n256 and m128_n256 are still
compiled and correct (verified by the correctness sweep), but are not reached
by the dispatcher.
