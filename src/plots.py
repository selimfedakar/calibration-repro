"""Reliability diagrams and confidence histograms (paper Fig. 1).

From saved logits, produce a reliability diagram (accuracy vs confidence bars
with the calibration gap) and a confidence histogram, both before and after
temperature scaling. Figures are written as PNG and PDF.

Example:
    python -m src.plots --name c10_r110
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.calibration import (  # noqa: E402
    TemperatureScaling,
    compute_accuracy,
    compute_ece,
    reliability_bins,
)

N_BINS = 15


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot reliability diagrams")
    p.add_argument("--name", required=True)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--n-bins", type=int, default=N_BINS)
    return p.parse_args()


def _reliability_ax(ax, logits, labels, n_bins, title):
    centers, accs, _ = reliability_bins(logits, labels, n_bins)
    width = 1.0 / n_bins
    x = centers.numpy()
    acc = accs.numpy()
    conf = x  # perfect calibration reference equals the bin confidence/center

    valid = ~torch.isnan(accs).numpy()
    # Blue: observed accuracy per bin. Red hatched: gap to the diagonal.
    ax.bar(x[valid], acc[valid], width=width, edgecolor="black",
           color="#1f77b4", label="Outputs", zorder=2)
    ax.bar(x[valid], (conf[valid] - acc[valid]), width=width,
           bottom=acc[valid], edgecolor="black", color="#d62728",
           alpha=0.5, hatch="//", label="Gap", zorder=3)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, zorder=1)
    ece = compute_ece(logits, labels, n_bins) * 100
    acc_all = compute_accuracy(logits, labels) * 100
    ax.text(0.05, 0.92, f"ECE={ece:.2f}%\nAcc={acc_all:.2f}%",
            transform=ax.transAxes, va="top",
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right")


def _hist_ax(ax, logits, labels, n_bins, title):
    probs = F.softmax(logits, dim=1)
    conf = probs.max(dim=1).values.numpy()
    acc = compute_accuracy(logits, labels)
    avg_conf = float(conf.mean())
    ax.hist(conf, bins=n_bins, range=(0, 1), color="#1f77b4",
            edgecolor="black")
    ax.axvline(acc, color="black", linestyle="--", label=f"Accuracy={acc:.3f}")
    ax.axvline(avg_conf, color="gray", linestyle=":",
               label=f"Avg conf={avg_conf:.3f}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(loc="upper left")


def _figure(logits, labels, n_bins, suptitle):
    fig, axes = plt.subplots(2, 1, figsize=(5, 8))
    _hist_ax(axes[0], logits, labels, n_bins, "Confidence histogram")
    _reliability_ax(axes[1], logits, labels, n_bins, "Reliability diagram")
    fig.suptitle(suptitle)
    fig.tight_layout()
    return fig


def main() -> None:
    args = parse_args()
    run_dir = Path(args.runs_dir) / args.name
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    val = torch.load(run_dir / "logits_val.pt")
    test = torch.load(run_dir / "logits_test.pt")
    temp = TemperatureScaling().fit(val["logits"], val["labels"])

    cases = {
        "before": test["logits"].detach(),
        "after": temp.transform(test["logits"]).detach(),
    }
    outputs = []
    for tag, logits in cases.items():
        title = (f"{args.name} test ({tag} temperature scaling"
                 + (f", T={temp.T:.3f}" if tag == "after" else "") + ")")
        fig = _figure(logits, test["labels"], args.n_bins, title)
        for ext in ("png", "pdf"):
            path = fig_dir / f"reliability_{tag}.{ext}"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            outputs.append(str(path))
        plt.close(fig)

    print(f"fitted T={temp.T:.4f}")
    print("wrote:")
    for p in outputs:
        print(f"  {p}")


if __name__ == "__main__":
    main()
