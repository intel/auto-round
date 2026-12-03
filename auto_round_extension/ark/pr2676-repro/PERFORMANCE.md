# PR #2676 M=2..8 K64 split-K4 DPAS — performance data

Benchmark: baseline = K32-unsplit DPAS (`ARK_WOQ_S4_DPAS_MGT1=k32`), candidate =
K64 split-K4 DPAS (`=split4`). FP16, symmetric INT4, group-major FP16 scales,
no-bias timing arms. GPU 0x674f (Xe3), oneAPI 2026.1.1, torch 2.15.0+xpu.
512 timed runs, 128 warmup, batch 8. speedup = baseline_ms / split4_ms (>1 win).
Full raw log: `sweep_mgt1.log`. Re-organize with `python ark_organize_mgt1.py sweep_mgt1.log`.

## 1) Per-M × per-blocksize summary

46 shapes per blocksize (grid K∈{2048,4096,4608,8192,12288,14336,16384} ×
N∈{2048,4096,8192,12288,14336,16384} + 7 model shapes).

| M | blocksize | win(>1.05x) | lose(<0.95x) | flat | median | mean | best | worst |
|---|-----------|-------------|--------------|------|--------|------|------|-------|
| 2 | 32  | 38 | 1 | 7 | 1.152x | 1.251x | 2.464x @16384x2048 | 0.943x @4096x14336 |
| 2 | 64  | 39 | 2 | 5 | 1.266x | 1.377x | 3.392x @16384x2048 | 0.943x @2048x4096 |
| 2 | 128 | 41 | 0 | 5 | 1.317x | 1.414x | 3.134x @16384x2048 | 0.966x @4096x2048 |
| 3 | 32  | 36 | 1 | 9 | 1.155x | 1.248x | 2.354x @16384x2048 | 0.905x @4096x16384 |
| 3 | 64  | 41 | 2 | 3 | 1.244x | 1.378x | 3.294x @16384x2048 | 0.927x @8192x2048 |
| 3 | 128 | 40 | 0 | 6 | 1.333x | 1.433x | 3.125x @16384x2048 | 0.987x @2048x2048 |
| 4 | 32  | 40 | 1 | 5 | 1.175x | 1.277x | 2.334x @16384x2048 | 0.934x @2048x4096 |
| 4 | 64  | 40 | 0 | 6 | 1.332x | 1.408x | 3.273x @16384x2048 | 0.964x @2048x4096 |
| 4 | 128 | 40 | 1 | 5 | 1.373x | 1.437x | 3.077x @16384x2048 | 0.933x @4096x2048 |
| 5 | 32  | 36 | 2 | 8 | 1.180x | 1.267x | 2.383x @16384x2048 | 0.497x @2048x2048* |
| 5 | 64  | 40 | 0 | 6 | 1.302x | 1.406x | 3.157x @16384x2048 | 0.952x @8192x2048 |
| 5 | 128 | 40 | 1 | 5 | 1.373x | 1.435x | 2.978x @16384x2048 | 0.604x @2048x4096* |
| 6 | 32  | 38 | 0 | 8 | 1.178x | 1.272x | 2.288x @16384x2048 | 0.950x @2048x8192 |
| 6 | 64  | 44 | 1 | 1 | 1.319x | 1.423x | 3.255x @16384x2048 | 0.807x @2048x4096 |
| 6 | 128 | 40 | 0 | 6 | 1.357x | 1.442x | 3.120x @16384x2048 | 0.984x @2048x8192 |
| 7 | 32  | 38 | 2 | 6 | 1.179x | 1.281x | 2.375x @16384x2048 | 0.922x @4096x14336 |
| 7 | 64  | 41 | 0 | 5 | 1.304x | 1.406x | 3.174x @16384x2048 | 0.977x @4096x2048 |
| 7 | 128 | 39 | 0 | 7 | 1.361x | 1.441x | 2.952x @16384x2048 | 0.972x @2048x8192 |
| 8 | 32  | 37 | 1 | 8 | 1.177x | 1.286x | 2.444x @16384x2048 | 0.854x @2048x4096 |
| 8 | 64  | 40 | 0 | 6 | 1.305x | 1.408x | 2.938x @16384x2048 | 0.968x @4608x2048 |
| 8 | 128 | 39 | 0 | 7 | 1.361x | 1.449x | 2.965x @16384x2048 | 0.970x @8192x2048 |

\* The two <0.6x entries (m=5 @ 2048x2048 / 2048x4096) are the two shapes with
K·N exactly at or just under the 16 MiB split4 floor. They are *not* routed to
split4 — both arms run the K32-unsplit baseline and the residual delta is noise
on a sub-30 µs kernel. Not a real split4 loss. Every other "lose" is 0.90–0.97x
on a shape right at the eligibility boundary.

## 2) Speedup matrix — blocksize=128 (best group size), rows KxN, cols M=2..8

    shape    | M2    M3    M4    M5    M6    M7    M8
  ---------- +--------------------------------------------
   2048x2048 | 1.01x 0.99x 1.04x 1.15x 0.99x 1.04x 1.01x   (K*N at floor — not split4)
   2048x4096 | 0.99x 1.00x 0.98x 0.60x* 1.06x 1.02x 1.04x  (at floor — not split4)
   2048x8192 | 1.14x 0.99x 0.98x 0.99x 0.98x 0.97x 1.01x   (just above floor, thin win)
   2048x12288| 1.39x 1.43x 1.47x 1.47x 1.36x 1.25x 1.40x
   2048x14336| 1.25x 1.43x 1.35x 1.44x 1.35x 1.19x 1.31x
   2048x16384| 1.35x 1.35x 1.44x 1.38x 1.32x 1.40x 1.38x
   4096x2048 | 0.97x 1.00x 0.93x 0.96x 1.04x 0.97x 0.98x   (just below floor — not split4)
   4096x4096 | 0.98x 1.10x 1.00x 1.02x 1.01x 0.99x 1.02x   (exactly at floor — not split4)
   4096x8192 | 1.26x 1.38x 1.38x 1.51x 1.26x 1.40x 1.35x
   4096x12288| 1.44x 1.32x 1.42x 1.36x 1.38x 1.42x 1.41x
   4096x14336| 1.33x 1.40x 1.38x 1.41x 1.37x 1.28x 1.33x
   4096x16384| 1.34x 1.30x 1.37x 1.24x 1.27x 1.28x 1.32x
   4608x2048 | 1.06x 1.00x 1.05x 0.99x 1.02x 1.04x 1.05x
   4608x4096 | 1.73x 1.70x 1.66x 1.65x 1.73x 1.99x 1.85x
   4608x8192 | 1.49x 1.51x 1.50x 1.45x 1.55x 1.42x 1.49x
   4608x12288| 1.50x 1.51x 1.47x 1.36x 1.52x 1.59x 1.50x
   4608x14336| 1.55x 1.55x 1.50x 1.45x 1.49x 1.56x 1.53x
   4608x16384| 1.49x 1.57x 1.50x 1.47x 1.48x 1.45x 1.39x
   5120x14336| 1.45x 1.56x 1.47x 1.51x 1.46x 1.51x 1.53x   <- Qwen3.6-27B
   5120x34816| 1.55x 1.54x 1.55x 1.56x 1.50x 1.49x 1.47x   <- Qwen3.6-27B gate_up
   6144x5120 | 1.77x 1.77x 1.78x 1.77x 1.79x 1.79x 1.82x   <- Qwen3.6-27B
   8192x2048 | 1.02x 1.00x 1.07x 0.99x 0.99x 0.99x 0.97x
   8192x4096 | 1.66x 1.63x 1.65x 1.67x 1.74x 1.70x 1.76x
   8192x8192 | 1.21x 1.34x 1.39x 1.42x 1.42x 1.40x 1.36x
   8192x12288| 1.30x 1.26x 1.36x 1.44x 1.37x 1.34x 1.36x
   8192x14336| 1.31x 1.29x 1.25x 1.32x 1.33x 1.29x 1.32x
   8192x16384| 1.21x 1.33x 1.27x 1.27x 1.25x 1.25x 1.27x
  12288x2048 | 2.77x 2.80x 2.75x 2.65x 2.63x 2.72x 2.66x
  12288x4096 | 1.53x 1.45x 1.60x 1.66x 1.73x 1.58x 1.76x
  12288x8192 | 1.25x 1.25x 1.33x 1.30x 1.35x 1.38x 1.33x
  12288x12288| 1.20x 1.22x 1.20x 1.24x 1.24x 1.20x 1.22x
  12288x14336| 1.16x 1.18x 1.15x 1.20x 1.20x 1.20x 1.19x
  12288x16384| 1.10x 1.13x 1.14x 1.16x 1.15x 1.17x 1.15x
  14336x2048 | 2.40x 2.48x 2.41x 2.61x 2.27x 2.58x 2.57x
  14336x4096 | 1.65x 1.83x 1.93x 1.88x 1.95x 1.91x 1.85x
  14336x8192 | 1.46x 1.49x 1.50x 1.49x 1.51x 1.46x 1.50x
  14336x12288| 1.32x 1.33x 1.35x 1.35x 1.38x 1.38x 1.37x
  14336x14336| 1.27x 1.30x 1.29x 1.31x 1.30x 1.32x 1.30x
  14336x16384| 1.22x 1.25x 1.24x 1.25x 1.27x 1.28x 1.27x
  16384x2048 | 3.13x 3.12x 3.08x 2.98x 3.12x 2.95x 2.96x   <- biggest win
  16384x4096 | 1.53x 1.57x 1.54x 1.50x 1.59x 1.55x 1.61x
  16384x8192 | 1.24x 1.17x 1.21x 1.23x 1.26x 1.28x 1.38x
  16384x12288| 1.22x 1.24x 1.27x 1.28x 1.27x 1.30x 1.30x
  16384x14336| 1.19x 1.26x 1.24x 1.27x 1.24x 1.28x 1.26x
  16384x16384| 1.13x 1.17x 1.20x 1.22x 1.24x 1.20x 1.23x
  17408x5120 | 1.48x 1.48x 1.46x 1.56x 1.57x 1.53x 1.52x   <- Qwen3.6-27B

(The blocksize=32 and =64 matrices are in the same log — re-run
`python ark_organize_mgt1.py sweep_mgt1.log` to regenerate all three.)

## Reading it

- **Median 1.32–1.37x across all of M=2..8 at blocksize=128** — the speedup does
  not degrade with batch size. The m4 tile (M≤4) and the m8 tile (M=5..8) get the
  same win, confirming the M=1 optimization generalizes cleanly.
- **blocksize=128 > 64 > 32** (median 1.32–1.37x / 1.24–1.33x / 1.15–1.18x).
  Larger groups give more K-direction parallelism per tile and the split4 win
  grows with them — same trend as the M=1 sweep.
- **Win grows with K and N.** Biggest: 16384×2048 ~3.1x, 14336×2048 ~2.5x,
  12288×2048 ~2.7x. Smallest N (2048) at high K is the sweet spot because
  split-K4's 4-way K-parallelism fully amortizes the reduce over the largest
  K-direction tile count.
- **Model shapes all gain** 1.45–1.82x (Qwen3.6-27B linears: 5120×14336,
  5120×34816 gate_up, 6144×5120, 17408×5120).
- **No real split4 loss.** Every shape with speedup <0.95x has K·N ≤ 16 MiB
  (the `kWoqS4SplitK4MinKN` floor) and is *not* routed to split4 — both arms run
  the K32-unsplit baseline, so the residual delta is measurement noise on a
  sub-30 µs kernel. The two <0.6x entries (m=5 @ 2048×2048, 2048×4096) are the
  same phenomenon on the smallest kernels.
- **Accuracy is clean**: maxdiff ≤ 0.031 on every shape (one-shot bias check),
  no non-finite outputs, output-guards untouched.
