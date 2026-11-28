# calibration-repro

A clean, from-scratch PyTorch reproduction of the central result in Guo et al.,
**"On Calibration of Modern Neural Networks"** (ICML 2017). Train a CIFAR ResNet,
watch it become badly *overconfident*, then fix it with a single number.

<p>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg?logo=pytorch&logoColor=white">
  <img alt="tests 11 passed" src="https://img.shields.io/badge/tests-11%20passed-brightgreen.svg">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-black.svg">
  <img alt="paper arXiv:1706.04599" src="https://img.shields.io/badge/paper-arXiv%3A1706.04599-b31b1b.svg">
</p>

Clone it, run one smoke-test line, and you have the whole pipeline executing on a
laptop CPU in a couple of minutes. Point it at a free Colab/Kaggle T4 and it
reproduces two cells of the paper's Table 1 end to end. See [Quickstart](#quickstart).

```mermaid
flowchart LR
  A[CIFAR-10 / CIFAR-100] --> B[ResNet-110 training<br/>SGD, 200 epochs, seeds 0 1 2]
  B --> C[cached logits<br/>val 5k and test 10k]
  C --> D[uncalibrated metrics<br/>ECE MCE NLL]
  C --> E[temperature scaling<br/>fit T on val via LBFGS]
  E --> F[calibrated metrics<br/>ECE MCE NLL]
  D --> G[reliability diagrams<br/>and confidence histograms]
  F --> G
  D --> H[aggregate over 3 seeds<br/>mean plus-minus std table]
  F --> H
```

## The paper in three sentences

Over the years that network accuracy kept climbing, calibration quietly got
*worse*: a modern ResNet will tell you it is 99% sure and be right only 90% of the
time, because long training with weight decay keeps shrinking cross-entropy loss by
inflating confidences long after accuracy has saturated. Guo et al. measure this gap
with **Expected Calibration Error (ECE)** and show it is large for every modern
architecture they test. Their fix is almost embarrassingly simple — divide the
pre-softmax logits by one learned scalar **temperature** `T`, fit after training on a
held-out validation set — and it cuts ECE by roughly an order of magnitude while
leaving top-1 accuracy *exactly* unchanged.

**The central claim we reproduce.** For ResNet-110, temperature scaling drops ECE
from **4.60% to 0.83%** on CIFAR-10 and from **16.53% to 1.26%** on CIFAR-100
(Table 1), at no cost to accuracy. Why it matters: anything that acts on a
*probability* rather than just the top label — medical triage, autonomous control,
any system that abstains below a confidence threshold — is only as trustworthy as its
calibration, and this is the cheapest known way to get it.

## The math

A model is **perfectly calibrated** when, among all predictions made with confidence
$p$, exactly a fraction $p$ are correct. We estimate the gap by binning the $N$ test
confidences into $M = 15$ equal-width bins $B_1,\dots,B_M$ over $(0, 1]$ and averaging
the per-bin gap between accuracy and confidence, weighted by bin population:

$$
\mathrm{ECE} \;=\; \sum_{m=1}^{M} \frac{|B_m|}{N}\,
\bigl|\, \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \,\bigr|,
\qquad
\mathrm{MCE} \;=\; \max_{m}\,
\bigl|\, \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \,\bigr|.
$$

**Temperature scaling** replaces the softmax with a tempered softmax on the logits
$\mathbf{z} \in \mathbb{R}^{K}$, using a single scalar $T > 0$:

$$
\hat{q}_k(\mathbf{z}; T) \;=\;
\frac{\exp(z_k / T)}{\sum_{j=1}^{K} \exp(z_j / T)} .
$$

$T$ is fit *after* training, on the held-out validation logits, by minimizing the
negative log-likelihood of the tempered model:

$$
T^{\star} \;=\; \arg\min_{T > 0}\;
-\sum_{i=1}^{N_{\mathrm{val}}} \log \hat{q}_{\,y_i}(\mathbf{z}_i; T).
$$

Because $T > 0$ is a strictly increasing rescaling of every logit,
$\arg\max_k (z_k / T) = \arg\max_k z_k$ for any $T$ — so temperature scaling changes
*which probabilities* are reported but never *which class* is predicted. Top-1
accuracy is therefore invariant, and only the confidence-dependent metrics (ECE, MCE,
NLL) move. We use this invariance as a built-in correctness check on the pipeline.

## Results

ResNet-110, before vs. after temperature scaling, against the two cells of
Guo et al. Table 1 we target. "Ours" is **mean ± std over seeds {0, 1, 2}**; the
paper reports single values.

| Dataset   | Model      | ECE before (paper → ours)       | ECE after (paper → ours)        |
|-----------|------------|---------------------------------|---------------------------------|
| CIFAR-10  | ResNet-110 | 4.60% → **3.75 ± 0.13%**        | 0.83% → **0.84 ± 0.16%**        |
| CIFAR-100 | ResNet-110 | 16.53% → **13.93 ± 0.49%**      | 1.26% → **1.63 ± 0.27%**        |

> **Status: reproduced.** Full 3-seed matrix (2 datasets × ResNet-110 × seeds {0,1,2},
> 200 epochs each) completed on a single RTX 4090, both datasets trained as parallel
> streams, ~3 GPU-hours total. Full per-metric tables live in
> `results/summary_cifar10.md` and `results/summary_cifar100.md`. The `\ece…` macros in
> `report/main.tex` are filled in **by hand** from those summaries (there is no
> automatic `\input` wiring between the two).

The expected pattern held: fitted `T > 1` on both datasets (1.64 ± 0.12 on CIFAR-10,
1.74 ± 0.03 on CIFAR-100), ECE down by roughly an order of magnitude, accuracy
identical to the bit before and after scaling (93.29 ± 0.53% / 72.23 ± 0.09%), and
test NLL down as well — the improvement is genuine recalibration, not a metric
artifact.

### Our figures (CIFAR-100, ResNet-110, seed 0)

| Before scaling | After scaling |
|---|---|
| ![Reliability diagram before temperature scaling](assets/results_c100_reliability_before.png) | ![Reliability diagram after temperature scaling](assets/results_c100_reliability_after.png) |

![Temperature sweep: test ECE and NLL as a function of T; the fitted T lands at the minimum](assets/results_c100_t_sweep.png)

*Top: confidence histogram and reliability diagram before vs. after scaling — the red
hatched gap (the per-bin term of ECE) all but disappears. Bottom: the T-sweep; the T
fitted on the validation set lands at the bottom of the test ECE/NLL curves. Every
run's figures are regenerated by `src/plots.py` and `src/t_sweep.py` under
`runs/<name>/figures/`.*

## Quickstart

Requires Python 3.10+. CPU-only PyTorch is enough for the tests and the smoke test; a
GPU is wanted only for the full 200-epoch runs.

```bash
pip install -r requirements.txt
```

**Smoke test** — the entire pipeline (train → evaluate → plot → sweep) on a tiny
config, a few minutes on CPU/MPS, proves the wiring end to end:

```bash
python -m src.train    --dataset cifar10 --depth 20 --epochs 1 --limit-train 2000 --seed 0 --name smoke_s0
python -m src.evaluate --name smoke_s0 --checkpoint final.pt
python -m src.plots    --name smoke_s0
python -m src.t_sweep  --name smoke_s0
```

**Unit tests** — ECE/MCE/NLL math, temperature recovery, and the aggregation on
synthetic logits (no data download, no GPU):

```bash
python -m pytest tests/ -q      # 11 passed
```

**Full reproduction matrix** — both datasets × 3 seeds, with aggregation and the
temperature sweep, driven by one script:

```bash
bash scripts/run_all.sh         # pass EXTRA="--amp" on a CUDA box for mixed precision
```

**Colab / Kaggle** — [`notebooks/reproduce.ipynb`](notebooks/reproduce.ipynb) runs the
whole thing top to bottom on a free GPU. It clones the repo (it must be public),
installs `requirements.txt`, and exposes a `SMOKE_MODE` flag: `True` for a
minutes-long sanity check, `False` (default) for the real ResNet-110 / 200-epoch
matrix.

## How it works, command by command

Device is auto-selected (`cuda` > `mps` > `cpu`).

```bash
# train one model (checkpoints + CSV log under runs/<name>/)
python -m src.train --dataset cifar10 --depth 110 --epochs 200 --name c10_r110

# dump val/test logits, fit T on val, write metrics.json
python -m src.evaluate --name c10_r110 --checkpoint best.pt

# reliability diagrams + confidence histograms, before and after scaling
python -m src.plots --name c10_r110

# free ablation: test ECE(T) / NLL(T) over a log grid, marking the fitted T
python -m src.t_sweep --name c10_r110

# mean +/- std across seeds -> Markdown + LaTeX tables in results/
python -m src.aggregate --glob "runs/c10_r110_s*/metrics.json" --dataset cifar10
```

## Compute budget

A single full ResNet-110 / 200-epoch run targets **≤ ~1 hour on a Colab T4** with
mixed precision on (`--amp`; CUDA only, a safe no-op on MPS/CPU). The full matrix is
6 runs (2 datasets × 3 seeds), so roughly **6 GPU-hours** end to end — split across
sessions if your free tier caps runtime (Kaggle gives ~30 GPU-hours/week). If
ResNet-110 overruns the per-run budget, the documented fallback is `--depth 56`, a
shallower 6n+2 CIFAR ResNet; expect somewhat smaller absolute ECE but the same
qualitative result.

## Multi-seed protocol

The full reproduction trains **3 seeds {0, 1, 2}** per dataset and reports
**mean ± population std** of every metric. `--seed` seeds Python / NumPy / Torch
(CUDA- and MPS-safe) and goes into the run name (`c10_r110_s0`, `…_s1`, `…_s2`).

Crucially, the **45k/5k validation split stays fixed** across seeds: it uses its own
constant seed (`SPLIT_SEED = 42` in `src/data.py`, via a dedicated `torch.Generator`)
independent of the training seed, so every seed shares the exact same validation and
test sets. Only weight init, data shuffling, and augmentation sampling vary with
`--seed`. `src/aggregate.py` globs the per-seed `metrics.json` files and emits the
mean ± std table as both Markdown and LaTeX.

### Data split

Following the paper, the 50,000 CIFAR training images are split once with a fixed seed
into **45,000 train / 5,000 validation**; the standard **10,000** images form the test
set. Validation is used only to fit `T`. Training uses random crop (32, pad 4) +
horizontal flip; all splits use per-dataset normalization.

## Deviations from the paper

- **Multiple seeds + mean/std.** The paper reports single runs; we report mean ± std
  over 3 seeds for robustness.
- **ResNet-56 fallback.** `--depth 56` is offered as a compute fallback when
  ResNet-110 overruns a free-tier GPU budget. A shallower net is typically *less*
  overconfident, so uncalibrated ECE may come out below the paper's.
- **Temperature sweep ablation.** `src/t_sweep.py` adds a T-sweep of test ECE/NLL that
  is not in the paper; it is a free by-product of the dumped logits and visually
  confirms the LBFGS-fitted `T` sits at the ECE/NLL minimum.
- **Mixed precision.** Optional `--amp` (CUDA) trades a little numerical precision for
  speed; it does not change the training recipe otherwise.
- **Smoke mode** exists only to validate the pipeline; its numbers are near-random and
  are not a reproduction of any paper result.

## Repository layout

```
calibration-repro/
  src/
    models/resnet.py   CIFAR ResNet (6n+2), He init, batch norm
    data.py            CIFAR-10/100 loaders, fixed 45k/5k/10k split
    train.py           SGD training loop (+ --seed, --amp) + checkpoints + CSV log
    calibration.py     ECE / MCE / NLL + TemperatureScaling (LBFGS)
    evaluate.py        dump logits, fit T, write metrics.json
    plots.py           reliability diagrams + confidence histograms
    aggregate.py       mean +/- std across seeds -> Markdown + LaTeX tables
    t_sweep.py         temperature-sweep ablation: ECE(T) / NLL(T) on test
  tests/               pytest unit tests (synthetic logits + aggregate math)
  scripts/run_all.sh   full reproduction plan (2 datasets x 3 seeds)
  notebooks/
    reproduce.ipynb    Colab/Kaggle end-to-end notebook (SMOKE_MODE flag)
  report/
    main.tex           reproduction report (CMP4509 term project)
    references.bib     BibTeX for the paper and its dependencies
  assets/              README figures
  results/             aggregated summary tables (created by aggregate.py)
```

## Authors

Term project for **BAU CMP4509 — Introduction to Deep Learning**.

- Ahmet Selim Fedakar
- İhsan Tanrıverdi
- Kaan Develioğlu

## Citation

The reproduced paper:

```bibtex
@inproceedings{guo2017calibration,
  title     = {On Calibration of Modern Neural Networks},
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  booktitle = {Proceedings of the 34th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {70},
  pages     = {1321--1330},
  year      = {2017},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v70/guo17a.html}
}
```

## License

[MIT](LICENSE) © 2026 Ahmet Selim Fedakar.
