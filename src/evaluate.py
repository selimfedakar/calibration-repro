"""Evaluate a checkpoint: dump logits, fit temperature, report metrics.

Example:
    python -m src.evaluate --name c10_r110 --checkpoint best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from src.calibration import (
    TemperatureScaling,
    compute_accuracy,
    compute_ece,
    compute_mce,
    compute_nll,
)
from src.data import get_loaders
from src.models import build_resnet
from src.utils import select_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate + temperature scale")
    p.add_argument("--name", required=True, help="Run name under runs/.")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-bins", type=int, default=15)
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


@torch.no_grad()
def collect_logits(
    model: nn.Module, loader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_all, labels_all = [], []
    for x, y in loader:
        logits_all.append(model(x.to(device)).cpu())
        labels_all.append(y)
    return torch.cat(logits_all), torch.cat(labels_all)


def _metrics(logits, labels, n_bins):
    return {
        "accuracy": compute_accuracy(logits, labels),
        "nll": compute_nll(logits, labels),
        "ece": compute_ece(logits, labels, n_bins),
        "mce": compute_mce(logits, labels, n_bins),
    }


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    run_dir = Path(args.runs_dir) / args.name
    ckpt = torch.load(run_dir / args.checkpoint, map_location=device)

    data = get_loaders(
        ckpt["dataset"], data_dir=args.data_dir, batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = build_resnet(ckpt["depth"], ckpt["num_classes"]).to(device)
    model.load_state_dict(ckpt["model"])

    val_logits, val_labels = collect_logits(model, data.val, device)
    test_logits, test_labels = collect_logits(model, data.test, device)
    torch.save({"logits": val_logits, "labels": val_labels},
               run_dir / "logits_val.pt")
    torch.save({"logits": test_logits, "labels": test_labels},
               run_dir / "logits_test.pt")

    temp = TemperatureScaling().fit(val_logits, val_labels)
    test_scaled = temp.transform(test_logits)

    metrics = {
        "run": args.name,
        "checkpoint": args.checkpoint,
        "temperature": temp.T,
        "test_before": _metrics(test_logits, test_labels, args.n_bins),
        "test_after": _metrics(test_scaled, test_labels, args.n_bins),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    b, a = metrics["test_before"], metrics["test_after"]
    print(f"run={args.name}  T={temp.T:.4f}")
    print(f"  test acc = {b['accuracy'] * 100:.2f}%")
    print(f"  {'':8s}{'NLL':>10s}{'ECE':>10s}{'MCE':>10s}")
    print(f"  before  {b['nll']:>10.4f}{b['ece']:>10.4f}{b['mce']:>10.4f}")
    print(f"  after   {a['nll']:>10.4f}{a['ece']:>10.4f}{a['mce']:>10.4f}")
    print(f"metrics written to {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
