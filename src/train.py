"""Train a CIFAR ResNet with the standard SGD recipe.

Example:
    python -m src.train --dataset cifar10 --depth 110 --epochs 200 --name c10_r110
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.calibration import compute_accuracy, compute_ece
from src.data import get_loaders
from src.models import build_resnet
from src.utils import select_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CIFAR ResNet")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--depth", type=int, default=110, help="6n+2: 20/32/56/110")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--milestones", type=int, nargs="+", default=[100, 150])
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--limit-train", type=int, default=None,
                   help="Use only N training examples (smoke tests).")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--name", default=None, help="Run name under runs/.")
    p.add_argument("--device", default="auto")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0,
                   help="Training seed (torch/numpy/random). The 45k/5k "
                        "val split is fixed separately, so every seed shares "
                        "the same validation and test sets.")
    p.add_argument("--amp", action="store_true",
                   help="Mixed-precision training (CUDA only; no-op elsewhere).")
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = select_device(args.device)

    # Free speedups on CUDA; both are safe no-ops on MPS/CPU.
    use_amp = bool(args.amp) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    if args.amp and not use_amp:
        print("--amp requested but device is not CUDA; running full precision.")

    name = args.name or f"{args.dataset}_r{args.depth}_s{args.seed}"
    run_dir = Path(args.runs_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    data = get_loaders(
        args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit_train=args.limit_train,
    )
    model = build_resnet(args.depth, data.num_classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay, nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=args.milestones, gamma=args.gamma
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    log_path = run_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["epoch", "lr", "train_loss", "val_acc", "val_ece", "seconds"]
        )

    print(f"device={device} run={run_dir} classes={data.num_classes}")
    best_val_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n_seen = 0
        pbar = tqdm(data.train, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
            n_seen += x.size(0)
            pbar.set_postfix(loss=running / max(n_seen, 1))
        scheduler.step()

        train_loss = running / max(n_seen, 1)
        val_logits, val_labels = collect_logits(model, data.val, device)
        val_acc = compute_accuracy(val_logits, val_labels)
        val_ece = compute_ece(val_logits, val_labels)
        secs = time.time() - t0

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, optimizer.param_groups[0]["lr"],
                 f"{train_loss:.4f}", f"{val_acc:.4f}",
                 f"{val_ece:.4f}", f"{secs:.1f}"]
            )
        print(f"epoch {epoch}: train_loss={train_loss:.4f} "
              f"val_acc={val_acc:.4f} val_ece={val_ece:.4f} ({secs:.1f}s)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"model": model.state_dict(), "epoch": epoch,
                 "val_acc": val_acc, "depth": args.depth,
                 "dataset": args.dataset, "num_classes": data.num_classes},
                run_dir / "best.pt",
            )

    torch.save(
        {"model": model.state_dict(), "epoch": args.epochs,
         "val_acc": val_acc, "depth": args.depth,
         "dataset": args.dataset, "num_classes": data.num_classes},
        run_dir / "final.pt",
    )
    print(f"done. best_val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
