"""Temperature sweep ablation (a free by-product of saved logits).

Temperature scaling fits a single T on validation NLL with LBFGS. This script
sweeps T over a log-spaced grid on [0.5, 5.0] and plots test-set ECE(T) and
NLL(T), marking the LBFGS-fitted T. It is "free" because it reuses the logits
already dumped by ``src.evaluate`` -- no retraining or extra forward passes.

Example:
    python -m src.t_sweep --name c10_r110_s0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from src.calibration import (  # noqa: E402
    TemperatureScaling,
    compute_ece,
    compute_nll,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep temperature; plot ECE/NLL(T)")
    p.add_argument("--name", required=True, help="Run name under runs/.")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--n-bins", type=int, default=15)
    p.add_argument("--t-min", type=float, default=0.5)
    p.add_argument("--t-max", type=float, default=5.0)
    p.add_argument("--n-points", type=int, default=50)
    return p.parse_args()


def sweep(
    test_logits: torch.Tensor,
    test_labels: torch.Tensor,
    grid: torch.Tensor,
    n_bins: int,
) -> tuple[list[float], list[float]]:
    """Return (ECE, NLL) on the test set for each T in ``grid``."""
    eces, nlls = [], []
    for t in grid.tolist():
        scaled = test_logits / t
        eces.append(compute_ece(scaled, test_labels, n_bins))
        nlls.append(compute_nll(scaled, test_labels))
    return eces, nlls


def main() -> None:
    args = parse_args()
    run_dir = Path(args.runs_dir) / args.name
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    val = torch.load(run_dir / "logits_val.pt")
    test = torch.load(run_dir / "logits_test.pt")

    # The reference T is the one LBFGS fits on validation NLL (as in evaluate).
    fitted = TemperatureScaling().fit(val["logits"], val["labels"]).T

    grid = torch.logspace(
        torch.log10(torch.tensor(args.t_min)).item(),
        torch.log10(torch.tensor(args.t_max)).item(),
        args.n_points,
    )
    eces, nlls = sweep(test["logits"], test["labels"], grid, args.n_bins)
    g = grid.tolist()

    # ECE/NLL reported at the fitted T (for the marker annotation).
    fitted_ece = compute_ece(test["logits"] / fitted, test["labels"], args.n_bins)
    fitted_nll = compute_nll(test["logits"] / fitted, test["labels"])

    fig, (ax_ece, ax_nll) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ys, label, marked in (
        (ax_ece, [e * 100 for e in eces], "Test ECE (%)", fitted_ece * 100),
        (ax_nll, nlls, "Test NLL", fitted_nll),
    ):
        ax.plot(g, ys, color="#1f77b4", zorder=2)
        ax.axvline(fitted, color="#d62728", linestyle="--", zorder=1,
                   label=f"fitted T={fitted:.3f}")
        ax.scatter([fitted], [marked], color="#d62728", zorder=3)
        ax.axvline(1.0, color="gray", linestyle=":", zorder=1, label="T=1")
        ax.set_xscale("log")
        ax.set_xlabel("Temperature T")
        ax.set_ylabel(label)
        ax.set_title(label + " vs T")
        ax.legend(loc="best")
    fig.suptitle(f"{args.name}: temperature sweep on test set")
    fig.tight_layout()

    outputs = []
    for ext in ("png", "pdf"):
        path = fig_dir / f"t_sweep.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        outputs.append(str(path))
    plt.close(fig)

    print(f"fitted T={fitted:.4f}  test ECE@T={fitted_ece * 100:.2f}%  "
          f"test NLL@T={fitted_nll:.4f}")
    print("wrote:")
    for p in outputs:
        print(f"  {p}")


if __name__ == "__main__":
    main()
