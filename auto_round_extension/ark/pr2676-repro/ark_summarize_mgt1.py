#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Summarize the M>1 split4 sweep log.

For every M, prints the headline: how many shapes split4 wins (>1.05x), how many
it loses (<0.95x), and the median/worst/best speedup. Also prints the per-M
winner/loser extremes.

Usage (inside the container):
    python ark_summarize_mgt1.py sweep_mgt1.log
"""

import re
import sys
from statistics import median

ROW = re.compile(
    r"\s*(\d+)x(\d+)\s+off\s+([\d.]+)ms\s+on\s+([\d.]+)ms\s+spd\s+([\d.]+)x\s+"
    r"GFLOPS_on\s+[\d.]+\s+maxdiff\s+[\d.]+(\s+(.*))?$"
)
HDR = re.compile(r"^########## M=(\d+) blocksize=(\d+)")


def main(path):
    by_m = {}
    m = bs = None
    for line in open(path):
        h = HDR.match(line)
        if h:
            m, bs = int(h.group(1)), int(h.group(2))
            by_m.setdefault(m, {}).setdefault(bs, [])
            continue
        if m is None:
            continue
        r = ROW.match(line)
        if r:
            k, n, off, on, spd, note = (
                int(r.group(1)),
                int(r.group(2)),
                float(r.group(3)),
                float(r.group(4)),
                float(r.group(5)),
                (r.group(7) or "").strip(),
            )
            by_m[m].setdefault(bs, []).append((k, n, off, on, spd, note))

    for m in sorted(by_m):
        for bs in sorted(by_m[m]):
            rows = by_m[m][bs]
            spds = [r[4] for r in rows]
            win = sum(1 for s in spds if s > 1.05)
            lose = sum(1 for s in spds if s < 0.95)
            best = max(rows, key=lambda r: r[4])
            worst = min(rows, key=lambda r: r[4])
            print(
                f"M={m} bs={bs}: {len(rows)} shapes | "
                f"win(>1.05x) {win}  lose(<0.95x) {lose}  "
                f"median {median(spds):.3f}x | "
                f"best {best[4]:.3f}x @{best[0]}x{best[1]}  "
                f"worst {worst[4]:.3f}x @{worst[0]}x{worst[1]}"
            )
    print("\n(done.)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sweep_mgt1.log")
