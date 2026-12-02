#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Organize the M>1 split4 sweep into compact tables.

Prints:
  1. Per-M x per-blocksize summary (wins/losses/median/best/worst).
  2. A per-shape x per-M speedup matrix for blocksize=128 (the best group).
  3. The same matrix for blocksize=32 and 64, so the group-size trend is visible.
"""

import re
import sys
from statistics import median

LOG = sys.argv[1] if len(sys.argv) > 1 else "sweep_mgt1.log"

ROW = re.compile(
    r"\s*(\d+)x(\d+)\s+off\s+([\d.]+)ms\s+on\s+([\d.]+)ms\s+spd\s+([\d.]+)x\s+GFLOPS_on\s+([\d.]+)\s+maxdiff\s+([\d.]+)"
)
HDR = re.compile(r"^########## M=(\d+) blocksize=(\d+)")

data = {}  # (m, bs) -> {shape: (off, on, spd, gf, md)}
m = bs = None
for line in open(LOG):
    h = HDR.match(line)
    if h:
        m, bs = int(h.group(1)), int(h.group(2))
        data[(m, bs)] = {}
        continue
    if m is None:
        continue
    r = ROW.match(line)
    if r:
        shape = (int(r.group(1)), int(r.group(2)))
        data[(m, bs)][shape] = (
            float(r.group(3)),
            float(r.group(4)),
            float(r.group(5)),
            float(r.group(6)),
            float(r.group(7)),
        )

ms = sorted({k[0] for k in data})
bss = sorted({k[1] for k in data})
shapes = sorted({s for v in data.values() for s in v})

print("=== 1) per-M x per-blocksize summary ===")
print(
    f"{'M':>3} {'bs':>4} | {'win>1.05':>8} {'lose<0.95':>9} {'flat':>4} | {'median':>7} {'mean':>7} | {'best':>8} {'worst':>8}"
)
for m in ms:
    for b in bss:
        rows = data[(m, b)].values()
        spds = [r[2] for r in rows]
        win = sum(1 for s in spds if s > 1.05)
        lose = sum(1 for s in spds if s < 0.95)
        flat = len(spds) - win - lose
        mean = sum(spds) / len(spds)
        best = max(rows, key=lambda r: r[2])
        worst = min(rows, key=lambda r: r[2])
        print(
            f"{m:>3} {b:>4} | {win:>8} {lose:>9} {flat:>4} | {median(spds):>6.3f}x {mean:>6.3f}x | "
            f"{best[2]:>6.3f}x {worst[2]:>6.3f}x"
        )

for b in bss:
    print(f"\n=== 2) speedup matrix, blocksize={b}: rows=KxN, cols=M=2..8 (off/on) ===")
    hdr = f"{'shape':>12} | " + " ".join(f"M{m:>2}" for m in ms)
    print(hdr)
    print("-" * len(hdr))
    for s in shapes:
        cells = []
        for m in ms:
            row = data[(m, b)].get(s)
            cells.append(f"{row[2]:>5.2f}x" if row else "   -  ")
        print(f"{s[0]:>6}x{s[1]:<5} | " + " ".join(cells))
