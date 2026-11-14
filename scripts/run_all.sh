#!/usr/bin/env bash
# Full reproduction plan for "On Calibration of Modern Neural Networks"
# (Guo et al., ICML 2017), CIFAR ResNet-110 on CIFAR-10 and CIFAR-100.
#
# Multi-seed protocol: each dataset is trained with 3 seeds {0,1,2}; results
# are aggregated into a mean +/- std table. The 45k/5k validation split is
# fixed (seed 42 in src/data.py) regardless of training seed, so every seed
# shares the same validation and test sets.
#
# Run from the project root. Training 200 epochs of ResNet-110 needs a GPU for
# a reasonable wall-clock (target <=~1h/run on a T4; pass --amp on CUDA). On
# CPU/MPS use the smoke-test line at the bottom.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(0 1 2)
# Pass EXTRA="--amp" on a CUDA box for mixed-precision speedups.
EXTRA="${EXTRA:-}"

for DS in cifar10 cifar100; do
  case "$DS" in
    cifar10)  PREFIX=c10_r110 ;;
    cifar100) PREFIX=c100_r110 ;;
  esac

  for SEED in "${SEEDS[@]}"; do
    NAME="${PREFIX}_s${SEED}"
    python -m src.train    --dataset "$DS" --depth 110 --epochs 200 \
                           --seed "$SEED" --name "$NAME" $EXTRA
    python -m src.evaluate --name "$NAME" --checkpoint best.pt
    python -m src.plots    --name "$NAME"
    python -m src.t_sweep  --name "$NAME"
  done

  python -m src.aggregate --glob "runs/${PREFIX}_s*/metrics.json" --dataset "$DS"
done

echo "All runs complete."
echo "  per-run:   runs/<name>/metrics.json and runs/<name>/figures/"
echo "  aggregated: results/summary_cifar10.{md,tex} and summary_cifar100.{md,tex}"

# ---- Smoke test (CPU/MPS, a few minutes) ------------------------------------
# python -m src.train    --dataset cifar10 --depth 20 --epochs 1 --limit-train 2000 --seed 0 --name smoke_s0 && \
# python -m src.evaluate --name smoke_s0 --checkpoint final.pt && \
# python -m src.plots    --name smoke_s0 && \
# python -m src.t_sweep  --name smoke_s0 && \
# python -m src.aggregate --glob "runs/smoke_s*/metrics.json" --dataset cifar10_smoke
