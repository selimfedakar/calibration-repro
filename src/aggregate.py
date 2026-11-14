"""Aggregate metrics across seeds into mean +/- std tables.

Reads a set of ``runs/<name>/metrics.json`` files (selected with a glob) and
reports mean +/- (population) standard deviation of the key quantities --
accuracy, ECE, MCE, NLL before/after temperature scaling, and the fitted T --
as both a Markdown table and a LaTeX ``tabular``.

Example:
    python -m src.aggregate --glob "runs/c10_r110_s*/metrics.json" \
        --dataset cifar10
"""

from __future__ import annotations

import argparse
import glob as globmod
import json
import math
from pathlib import Path

# (json key path, human label, is it a percentage, decimals).
# Each row is pulled from metrics.json produced by src.evaluate.
_FIELDS = [
    (("test_before", "accuracy"), "Accuracy (%)", True, 2),
    (("test_before", "ece"), "ECE before (%)", True, 2),
    (("test_after", "ece"), "ECE after (%)", True, 2),
    (("test_before", "mce"), "MCE before (%)", True, 2),
    (("test_after", "mce"), "MCE after (%)", True, 2),
    (("test_before", "nll"), "NLL before", False, 4),
    (("test_after", "nll"), "NLL after", False, 4),
    (("temperature",), "Fitted T", False, 4),
]


def _dig(d: dict, path: tuple[str, ...]) -> float:
    for key in path:
        d = d[key]
    return float(d)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Population mean and standard deviation of a list of floats.

    Uses the population (divide-by-N) convention so a single run reports a
    std of exactly 0 rather than being undefined.
    """
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def collect(paths: list[str]) -> dict:
    """Load metrics.json files and compute mean/std per field.

    Returns a dict with the run names, the count, and a per-field mapping to
    ``{"mean", "std", "pct", "decimals", "values"}``.
    """
    records = []
    names = []
    for p in sorted(paths):
        data = json.loads(Path(p).read_text())
        records.append(data)
        names.append(data.get("run", Path(p).parent.name))
    if not records:
        raise ValueError("no metrics.json files matched")

    rows = {}
    for path, label, pct, dec in _FIELDS:
        vals = [_dig(r, path) for r in records]
        if pct:
            vals = [v * 100.0 for v in vals]
        m, s = mean_std(vals)
        rows[label] = {"mean": m, "std": s, "pct": pct,
                       "decimals": dec, "values": vals}
    return {"names": names, "n": len(records), "rows": rows}


def _fmt(cell: dict) -> str:
    dec = cell["decimals"]
    return f"{cell['mean']:.{dec}f} +/- {cell['std']:.{dec}f}"


def _fmt_tex(cell: dict) -> str:
    dec = cell["decimals"]
    return f"{cell['mean']:.{dec}f} $\\pm$ {cell['std']:.{dec}f}"


def to_markdown(summary: dict, dataset: str) -> str:
    lines = [
        f"## Aggregated results -- {dataset} ({summary['n']} seeds)",
        "",
        f"Runs: {', '.join(summary['names'])}",
        "",
        "| Metric | Mean +/- Std |",
        "|--------|--------------|",
    ]
    for label, cell in summary["rows"].items():
        lines.append(f"| {label} | {_fmt(cell)} |")
    lines.append("")
    return "\n".join(lines)


def to_latex(summary: dict, dataset: str) -> str:
    lines = [
        "\\begin{tabular}{lc}",
        "\\hline",
        f"\\multicolumn{{2}}{{c}}{{{dataset} "
        f"({summary['n']} seeds)}} \\\\",
        "\\hline",
        "Metric & Mean $\\pm$ Std \\\\",
        "\\hline",
    ]
    for label, cell in summary["rows"].items():
        lines.append(f"{label} & {_fmt_tex(cell)} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate metrics across seeds")
    p.add_argument("--glob", required=True,
                   help='Glob for metrics.json, e.g. "runs/c10_r110_s*/metrics.json".')
    p.add_argument("--dataset", default="dataset",
                   help="Label used in headings and output filenames.")
    p.add_argument("--results-dir", default="results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = globmod.glob(args.glob)
    summary = collect(paths)

    md = to_markdown(summary, args.dataset)
    tex = to_latex(summary, args.dataset)

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"summary_{args.dataset}.md"
    tex_path = out_dir / f"summary_{args.dataset}.tex"
    md_path.write_text(md + "\n")
    tex_path.write_text(tex + "\n")

    print(md)
    print()
    print(tex)
    print()
    print(f"wrote {md_path}")
    print(f"wrote {tex_path}")


if __name__ == "__main__":
    main()
