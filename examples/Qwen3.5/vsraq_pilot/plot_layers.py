# SPDX-License-Identifier: Apache-2.0
"""Plot measured per-layer routing from the three-block Qwen W4A16 pilot; no GPU required.

    python plot_layers.py /path/to/run [--output /path/to/plots]

Reads summary.json, or baseline/metrics.json, topk/metrics.json and
vsraq/metrics.json. Dashed lines mark quantized blocks; all 40 routers are
evaluated against the same floating-point reference.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

METHODS = {"baseline": "AutoRound", "topk": "TopK-MSE", "vsraq": "VSRAQ"}
SELECTED = (0, 19, 39)
LAYERS = range(40)


def curves(root):
    summary = root / "summary.json"
    if summary.exists():
        rows = json.loads(summary.read_text())
    else:
        rows = [json.loads((root / method / "metrics.json").read_text()) for method in METHODS]
    scores = {}
    fingerprints = set()
    keys = [f"model.language_model.layers.{i}.mlp.gate" for i in LAYERS]
    for row in rows:
        method = row["method"]
        if method not in METHODS:
            continue
        routing = row["routing"]
        if method in scores or set(routing["layers"]) != set(keys) or routing["top_k"] != 8:
            raise ValueError(f"{method}: expected one record with all 40 distinct top-8 routers")
        values = [routing["layers"][k] for k in keys]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError(f"{method}: invalid Jaccard score")
        for actual, expected in (
            (mean(values), routing["overall_jaccard"]),
            (mean(values[i] for i in SELECTED), row["selected_blocks_jaccard"]),
        ):
            if not math.isclose(actual, expected, abs_tol=1e-7):
                raise ValueError(f"{method}: layer scores do not reproduce the recorded pilot averages")
        scores[method] = values
        fingerprints.add(row["fingerprint"])
    if scores.keys() != METHODS.keys() or len(fingerprints) != 1 or not all(fingerprints):
        raise ValueError("Expected matched baseline, topk and vsraq pilot measurements")
    return scores


def plot(root, output):
    scores = curves(root)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    figure, (absolute, delta) = plt.subplots(2, 1, sharex=True, figsize=(10, 6), layout="constrained")
    for method, label in METHODS.items():
        absolute.plot(LAYERS, scores[method], marker=".", label=label)
    differences = {}
    for control in ("baseline", "topk"):
        differences[control] = [v - c for v, c in zip(scores["vsraq"], scores[control])]
        delta.plot(LAYERS, differences[control], marker=".", label=f"VSRAQ - {METHODS[control]}")
    for ax in (absolute, delta):
        for i in SELECTED:
            ax.axvline(i, color="0.6", linestyle="--", linewidth=1, zorder=0)
        ax.legend()
    absolute.set(title="W4A16 pilot: dashed lines mark quantized blocks", ylabel="Top-8 Jaccard vs. BF16")
    delta.axhline(0, color="0.3", linewidth=0.8)
    delta.set(xlabel="Text decoder block (zero-based)", ylabel="Jaccard difference")
    figure.savefig(output / "routing-by-layer.png", dpi=160)
    plt.close(figure)
    with (output / "routing-by-layer.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layer", "quantized", *METHODS, "vsraq_minus_baseline", "vsraq_minus_topk"])
        for i in LAYERS:
            writer.writerow(
                [
                    i,
                    int(i in SELECTED),
                    *(scores[m][i] for m in METHODS),
                    differences["baseline"][i],
                    differences["topk"][i],
                ]
            )
    print(f"Wrote routing-by-layer.png and routing-by-layer.csv to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to the input run directory.")
    args = parser.parse_args()
    plot(args.run, args.output or args.run)
