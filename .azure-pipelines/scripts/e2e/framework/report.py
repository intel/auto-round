# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Result recording for the e2e matrix, plus a stdlib-only CLI used by the CI Summary stage.

python report.py summarize --root <dir with results*.jsonl>
python report.py compare --current <dir> --previous <dir> [--tol 0.02]
python report.py html --current <dir> [--previous <dir>] --output report.html [--title ...] [--meta ...]
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

# ``cmd`` stays last so the TSV remains readable; it holds the executed commands joined by " && ".
COLUMNS = ("device", "group", "tier", "case", "status", "rc", "secs", "compile", "metric", "baseline", "note", "cmd")


class Recorder:
    """Append-only summary.tsv (human) + results.jsonl (machine) under ``out_dir``."""

    def __init__(self, out_dir: Path, tag: str):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tsv = self.out_dir / f"summary_{tag}.tsv"
        self.jsonl = self.out_dir / f"results_{tag}.jsonl"
        if not self.tsv.exists():
            self.tsv.write_text("\t".join(COLUMNS) + "\n", encoding="utf-8")

    def record(self, **row) -> dict:
        row = {k: row.get(k) for k in COLUMNS} | {"time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(self.tsv, "a", encoding="utf-8") as f:
            f.write("\t".join("-" if row[k] is None else str(row[k]) for k in COLUMNS) + "\n")
        with open(self.jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print("[e2e] " + "  ".join(f"{k}={row[k]}" for k in COLUMNS if row[k] is not None), flush=True)
        return row


def load_results(root: Path) -> dict[tuple[str, str], dict]:
    """Latest row per (device, case) from every results*.jsonl below ``root``."""
    rows: dict[tuple[str, str], dict] = {}
    for path in sorted(Path(root).rglob("results*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[(row["device"], row["case"])] = row
    return rows


def summarize(root: Path) -> int:
    rows = load_results(root)
    if not rows:
        print(f"no results under {root}")
        return 1
    width = max(len(c) for _, c in rows) + 2
    counts: dict[str, int] = {}
    for (device, case), row in sorted(rows.items()):
        status = row["status"]
        counts[status] = counts.get(status, 0) + 1
        print(f"{device:<5}{row['group']:<18}{case:<{width}}{status:<14}{row.get('metric') or '-'}")
    print("totals: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 1 if any(s.startswith("FAIL") for s in counts) else 0


def _score(row: dict) -> float | None:
    metric = row.get("metric")
    return metric if isinstance(metric, (int, float)) else None


def find_regressions(cur: dict, prev: dict, tol: float) -> dict[tuple[str, str], str]:
    """Cases whose metric dropped by more than ``tol`` or that went PASS -> FAIL, with a description.

    Smoke rows are gated absolutely (their metric is a perplexity, where lower is better) and skip the delta check.
    """
    found = {}
    for key, row in sorted(cur.items()):
        old = prev.get(key)
        if old is None:
            continue
        if old["status"] == "PASS" and row["status"].startswith("FAIL"):
            found[key] = f"{old['status']} -> {row['status']}"
            continue
        if row.get("tier") == "smoke":
            continue
        a, b = _score(row), _score(old)
        if a is not None and b is not None and a < b - tol:
            found[key] = f"metric {b:.4f} -> {a:.4f} (tol {tol})"
    return found


def compare(current: Path, previous: Path, tol: float) -> int:
    cur, prev = load_results(current), load_results(previous)
    if not prev:
        print(f"NO_BASELINE: no previous results under {previous}; regressions were not checked")
        return 0
    regressions = find_regressions(cur, prev, tol)
    for (device, case), text in regressions.items():
        print(f"REGRESS {device}/{case}: {text}")
    print(f"compared {len(cur)} cases against {len(prev)}; regressions: {len(regressions)}")
    return 1 if regressions else 0


_CSS = """
:root{color-scheme:light dark;--fg:#1f2328;--muted:#656d76;--bd:#d0d7de;--panel:#f6f8fa;
--ok:#1a7f37;--bad:#cf222e;--warn:#9a6700}
@media (prefers-color-scheme:dark){:root{--fg:#e6edf3;--muted:#8d96a0;--bd:#30363d;--panel:#161b22;
--ok:#3fb950;--bad:#f85149;--warn:#d29922}}
body{font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--fg);max-width:1200px;
margin:0 auto;padding:16px}
h1{margin-bottom:4px}.muted{color:var(--muted)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:12px 0}
.kpi{border:1px solid var(--bd);border-radius:6px;padding:8px 12px;background:var(--panel)}
.kpi b{display:block;font-size:1.6em}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.92em;margin-bottom:8px}
th,td{border-bottom:1px solid var(--bd);padding:4px 8px;text-align:left;vertical-align:top}
th{background:var(--panel)}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.PASS{color:var(--ok)}.FAIL{color:var(--bad);font-weight:600}.SKIP,.REG{color:var(--warn)}
code{font-family:ui-monospace,Consolas,monospace}td.cmd{min-width:28em;font-size:.85em;word-break:break-all}
td.cmd code{white-space:pre-wrap}details{margin:6px 0}summary{cursor:pointer}
"""


def _cls(status: str) -> str:
    return status.split("-")[0] if status.split("-")[0] in ("PASS", "FAIL", "SKIP") else ""


def _mark(status: str) -> str:
    return {"PASS": "\u2714 ", "FAIL": "\u2716 ", "SKIP": "\u26a0 "}.get(_cls(status), "") + status


def _fmt(value, digits=4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return "-" if value is None else str(value)


def _cmd_html(cmd: str | None) -> str:
    """One executed command per line (quantize, then eval/probe)."""
    if not cmd:
        return "-"
    return "<code>" + " &amp;&amp;\n".join(html.escape(c) for c in cmd.split(" && ")) + "</code>"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """``rows`` hold pre-escaped HTML cells; a cell may be ``(html, css_class)``."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for cell in row:
            text, cls = cell if isinstance(cell, tuple) else (cell, "")
            cells.append(f'<td class="{cls}">{text}</td>' if cls else f"<td>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def render_html(cur: dict, prev: dict, tol: float, title: str, meta: str) -> str:
    esc = html.escape
    regressions = find_regressions(cur, prev, tol) if prev else {}
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    groups: dict[tuple[str, str], dict] = {}
    for (device, _), row in cur.items():
        kind = _cls(row["status"]) or "SKIP"
        counts[kind] += 1
        g = groups.setdefault((device, row["group"]), {"PASS": 0, "FAIL": 0, "SKIP": 0, "secs": 0})
        g[kind] += 1
        g["secs"] += row.get("secs") or 0
    total = len(cur)
    devices = sorted({d for d, _ in cur})
    verdict = "\u2716 FAILED" if counts["FAIL"] or regressions else "\u2714 PASSED"
    per_device = " &middot; ".join(f"{d.upper()} {sum(1 for k in cur if k[0] == d)}" for d in devices)
    kpis = [
        ("muted", "Cases", total, per_device),
        ("PASS", "\u2714 PASS", counts["PASS"], f'{100 * counts["PASS"] / max(total, 1):.1f}%'),
        ("FAIL", "\u2716 FAIL", counts["FAIL"], ""),
        ("SKIP", "\u26a0 SKIP", counts["SKIP"], ""),
        ("REG", "\u2193 Regressions", len(regressions) if prev else "N/A", f"tol {tol}" if prev else "no baseline"),
        ("muted", "Machine time", f'{sum(g["secs"] for g in groups.values()) / 3600:.1f} h', ""),
    ]
    compared = "compared with previous run" if prev else "no previous run: regressions not checked"
    reg_text = f"{len(regressions)} regressions" if prev else "regressions not checked"
    parts = [
        f"<h1>{esc(title)}</h1>",
        f'<p class="muted">{esc(meta)} &middot; generated {time.strftime("%Y-%m-%d %H:%M:%S")} &middot; {compared}</p>',
        '<nav><a href="#groups">Groups</a> | <a href="#issues">Failures &amp; regressions</a> | '
        + '<a href="#accuracy">Accuracy</a> | <a href="#all">All cases</a></nav>',
        f'<h2 class="{verdict.split()[1][:4]}">{verdict}: {counts["FAIL"]} failed, {reg_text}</h2>',
        '<div class="kpis">'
        + "".join(f'<div class="kpi"><span class="{c}">{t}</span><b>{v}</b>{sub}</div>' for c, t, v, sub in kpis)
        + "</div>",
    ]

    rows = []
    for (device, group), g in sorted(groups.items()):
        status = "FAIL" if g["FAIL"] else ("SKIP" if g["SKIP"] else "PASS")
        rows.append(
            [
                device.upper(),
                esc(group),
                (str(g["PASS"]), "num"),
                (str(g["FAIL"]), "num"),
                (str(g["SKIP"]), "num"),
                (f'{g["secs"] / 60:.0f}', "num"),
                (_mark(status), status),
            ]
        )
    parts += [
        '<h2 id="groups">Groups</h2>',
        _table(["Device", "Group", "PASS", "FAIL", "SKIP", "Time (min)", "Result"], rows),
    ]

    rows = []
    for key, row in sorted(cur.items()):
        if not row["status"].startswith("FAIL") and key not in regressions:
            continue
        old = prev.get(key, {})
        shown = row["status"] if row["status"].startswith("FAIL") else "REGRESS"
        rows.append(
            [
                f"<code>{esc(key[0])}/{esc(key[1])}</code>",
                esc(row["group"]),
                (_mark(shown) if shown != "REGRESS" else "\u2193 metric", _cls(shown) or "REG"),
                esc(old.get("status", "-")),
                esc(regressions.get(key, "")),
                esc(row.get("note") or ""),
            ]
        )
    parts += [
        '<h2 id="issues">Failures &amp; regressions</h2>',
        (
            _table(["Case", "Group", "Status", "Previous", "Regression", "Note"], rows)
            if rows
            else '<p class="PASS">\u2714 none</p>'
        ),
    ]
    skipped = [
        f"<li><code>{esc(d)}/{esc(c)}</code>: {esc(r['status'])} &mdash; {esc(r.get('note') or '')}</li>"
        for (d, c), r in sorted(cur.items())
        if r["status"].startswith("SKIP")
    ]
    if skipped:
        parts.append(f"<details><summary>Skipped cases ({len(skipped)})</summary><ul>{''.join(skipped)}</ul></details>")

    rows = []
    for key, row in sorted(cur.items()):
        if row.get("tier") != "accuracy":
            continue
        metric, base = _score(row), row.get("baseline")
        old = _score(prev.get(key, {}))
        ratio = f"{100 * metric / base:.1f}%" if metric is not None and isinstance(base, (int, float)) and base else "-"
        delta = f"{metric - old:+.4f}" if metric is not None and old is not None else "-"
        rows.append(
            [
                f"<code>{esc(key[0])}/{esc(key[1])}</code>",
                (_fmt(metric), "num"),
                (_fmt(base), "num"),
                (ratio, "num"),
                (_fmt(old), "num"),
                (delta, "REG num" if key in regressions else "num"),
                (_mark(row["status"]), _cls(row["status"])),
            ]
        )
    parts += [
        '<h2 id="accuracy">Accuracy</h2>',
        (
            _table(["Case", "Metric", "Baseline", "Ratio", "Previous", "\u0394", "Status"], rows)
            if rows
            else '<p class="muted">no accuracy cases</p>'
        ),
    ]

    parts.append('<h2 id="all">All cases</h2>')
    for device in devices:
        rows = [
            [
                esc(r["group"]),
                esc(r.get("tier") or "-"),
                f"<code>{esc(c)}</code>",
                (_cmd_html(r.get("cmd")), "cmd"),
                (_mark(r["status"]), _cls(r["status"])),
                (_fmt(r.get("metric")), "num"),
                (_fmt(r.get("secs")), "num"),
                esc(r.get("compile") or "-"),
                esc(r.get("note") or ""),
            ]
            for (d, c), r in sorted(cur.items(), key=lambda kv: (kv[1]["group"], kv[0][1]))
            if d == device
        ]
        parts.append(
            f"<details><summary>{device.upper()} ({len(rows)} cases)</summary>"
            + _table(["Group", "Tier", "Case", "Command", "Status", "Metric", "Secs", "Compile", "Note"], rows)
            + "</details>"
        )
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title>'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><style>{_CSS}</style></head>'
        f'<body>{"".join(parts)}</body></html>\n'
    )


def write_html(current: Path, previous: Path | None, output: Path, tol: float, title: str, meta: str) -> int:
    cur = load_results(current)
    if not cur:
        print(f"no results under {current}")
        return 1
    prev = load_results(previous) if previous and Path(previous).exists() else {}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(cur, prev, tol, title, meta), encoding="utf-8")
    print(f"wrote {output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--root", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--current", type=Path, required=True)
    c.add_argument("--previous", type=Path, required=True)
    c.add_argument("--tol", type=float, default=0.02)
    h = sub.add_parser("html")
    h.add_argument("--current", type=Path, required=True)
    h.add_argument("--previous", type=Path)
    h.add_argument("--output", type=Path, required=True)
    h.add_argument("--tol", type=float, default=0.02)
    h.add_argument("--title", default="AutoRound weekly e2e report")
    h.add_argument("--meta", default="", help="free text shown under the title, e.g. branch/commit/build")
    args = parser.parse_args(argv)
    if args.cmd == "summarize":
        return summarize(args.root)
    if args.cmd == "html":
        return write_html(args.current, args.previous, args.output, args.tol, args.title, args.meta)
    return compare(args.current, args.previous, args.tol)


if __name__ == "__main__":
    sys.exit(main())
