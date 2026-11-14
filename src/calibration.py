"""Calibration metrics and temperature scaling (Guo et al., 2017).

All functions take raw logits and integer labels and work on CPU tensors, so
they can be unit-tested without a GPU.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _confidence_and_correct(logits: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(labels).float()
    return conf, correct


def compute_ece(logits: Tensor, labels: Tensor, n_bins: int = 15) -> float:
    """Expected Calibration Error with equal-width confidence bins.

    ECE = sum_m (|B_m| / n) * |acc(B_m) - conf(B_m)| over `n_bins` bins that
    partition [0, 1] into equal-width intervals (paper's definition).
    """
    conf, correct = _confidence_and_correct(logits, labels)
    n = conf.numel()
    if n == 0:
        return 0.0
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        # Right-inclusive bins; left-inclusive for the very first bin.
        in_bin = (conf > lo) & (conf <= hi)
        if lo.item() == 0.0:
            in_bin = in_bin | (conf == 0.0)
        prop = in_bin.float().mean()
        if prop.item() > 0:
            acc_bin = correct[in_bin].mean()
            conf_bin = conf[in_bin].mean()
            ece += prop * (acc_bin - conf_bin).abs()
    return ece.item()


def compute_mce(logits: Tensor, labels: Tensor, n_bins: int = 15) -> float:
    """Maximum Calibration Error: the largest per-bin |acc - conf| gap."""
    conf, correct = _confidence_and_correct(logits, labels)
    if conf.numel() == 0:
        return 0.0
    bins = torch.linspace(0, 1, n_bins + 1)
    mce = torch.zeros(1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if lo.item() == 0.0:
            in_bin = in_bin | (conf == 0.0)
        if in_bin.any():
            gap = (correct[in_bin].mean() - conf[in_bin].mean()).abs()
            mce = torch.maximum(mce, gap)
    return mce.item()


def compute_nll(logits: Tensor, labels: Tensor) -> float:
    """Mean negative log-likelihood (cross-entropy) over the batch."""
    if labels.numel() == 0:
        return 0.0
    return F.cross_entropy(logits, labels).item()


def compute_accuracy(logits: Tensor, labels: Tensor) -> float:
    if labels.numel() == 0:
        return 0.0
    return logits.argmax(dim=1).eq(labels).float().mean().item()


def reliability_bins(
    logits: Tensor, labels: Tensor, n_bins: int = 15
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (bin_centers, accuracy, confidence) for a reliability diagram.

    Empty bins report accuracy/confidence of NaN so plotting can skip them.
    """
    conf, correct = _confidence_and_correct(logits, labels)
    bins = torch.linspace(0, 1, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    accs = torch.full((n_bins,), float("nan"))
    confs = torch.full((n_bins,), float("nan"))
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        in_bin = (conf > lo) & (conf <= hi)
        if lo.item() == 0.0:
            in_bin = in_bin | (conf == 0.0)
        if in_bin.any():
            accs[i] = correct[in_bin].mean()
            confs[i] = conf[in_bin].mean()
    return centers, accs, confs


class TemperatureScaling(torch.nn.Module):
    """Single-parameter temperature scaling (Guo et al., 2017, Sec. 4.2).

    A scalar temperature T > 0 is fit on validation logits by minimizing NLL
    with LBFGS. `transform` divides logits by the learned T.
    """

    def __init__(self, init_temp: float = 1.5) -> None:
        super().__init__()
        self.temperature = torch.nn.Parameter(torch.tensor(init_temp))

    @property
    def T(self) -> float:
        return self.temperature.item()

    def transform(self, logits: Tensor) -> Tensor:
        return logits / self.temperature

    forward = transform

    def fit(
        self, logits: Tensor, labels: Tensor, lr: float = 0.1, max_iter: int = 100
    ) -> "TemperatureScaling":
        """Fit T on held-out (validation) logits by minimizing NLL."""
        logits = logits.detach()
        labels = labels.detach()
        optimizer = torch.optim.LBFGS(
            [self.temperature], lr=lr, max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.transform(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        # Temperature is a positive scale; guard against degenerate steps.
        with torch.no_grad():
            self.temperature.clamp_(min=1e-3)
        return self
