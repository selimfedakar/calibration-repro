"""Unit tests for calibration metrics and temperature scaling."""

from __future__ import annotations

import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.aggregate import collect, mean_std  # noqa: E402
from src.calibration import (  # noqa: E402
    TemperatureScaling,
    compute_ece,
    compute_mce,
    compute_nll,
    reliability_bins,
)


def _logits_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Invert softmax up to a constant: log-probs are valid logits."""
    return torch.log(probs.clamp_min(1e-12))


def test_perfectly_calibrated_low_ece():
    """A two-class model whose confidence matches accuracy has tiny ECE.

    Construct 10000 examples where the predicted top-class probability p is
    uniform in [0.5, 1], and the label is correct with probability exactly p.
    """
    torch.manual_seed(0)
    n = 20000
    p = torch.empty(n).uniform_(0.5, 1.0)
    logits = torch.stack([torch.log(p), torch.log(1 - p)], dim=1)
    correct = torch.bernoulli(p).bool()
    labels = torch.where(correct, torch.zeros(n, dtype=torch.long),
                         torch.ones(n, dtype=torch.long))
    ece = compute_ece(logits, labels, n_bins=15)
    assert ece < 0.03, f"expected near-zero ECE, got {ece}"


def test_overconfident_large_ece_and_scaling_helps():
    """An overconfident model has large ECE; temperature scaling reduces it."""
    torch.manual_seed(1)
    n = 8000
    true = torch.randint(0, 10, (n,))
    # Sharp logits: correct class only 60% of the time -> overconfident.
    logits = torch.randn(n, 10) * 0.5
    correct_mask = torch.rand(n) < 0.6
    pred = torch.where(correct_mask, true, (true + 1) % 10)
    logits[torch.arange(n), pred] += 8.0  # huge margin -> high confidence

    ece_before = compute_ece(logits, true, n_bins=15)
    assert ece_before > 0.2, f"expected large ECE, got {ece_before}"

    temp = TemperatureScaling().fit(logits, true)
    ece_after = compute_ece(temp.transform(logits), true, n_bins=15)
    assert ece_after < ece_before, (ece_before, ece_after)
    assert temp.T > 1.0, f"overconfident model should give T>1, got {temp.T}"


def test_temperature_recovered_for_softened_labels():
    """If logits are a known T times sharper than calibrated, recover ~T.

    `base` are calibrated logits (labels are sampled from softmax(base)), so
    multiplying by `true_T` yields an overconfident model whose NLL-optimal
    temperature is `true_T`. With many samples the fit recovers it closely.
    """
    torch.manual_seed(2)
    n, k = 40000, 5
    base = torch.randn(n, k) * 1.5
    probs = torch.softmax(base, dim=1)
    labels = torch.multinomial(probs, 1).squeeze(1)  # labels ~ calibrated probs
    true_T = 2.5
    sharp_logits = base * true_T  # model that is `true_T` too confident
    temp = TemperatureScaling().fit(sharp_logits, labels)
    assert abs(temp.T - true_T) < 0.3, f"recovered T={temp.T}, want ~{true_T}"


def test_transform_divides_by_temperature():
    logits = torch.randn(4, 3)
    temp = TemperatureScaling(init_temp=2.0)
    out = temp.transform(logits)
    assert torch.allclose(out, logits / 2.0)


def test_temperature_scaling_preserves_argmax():
    """Dividing logits by any T > 0 leaves the predicted class unchanged.

    This is the invariance the whole method relies on: temperature scaling moves
    confidences (and hence ECE/MCE/NLL) but never top-1 accuracy. We assert the
    argmax is bit-for-bit identical to the raw logits' argmax across a range of
    temperatures, both below and well above 1.
    """
    torch.manual_seed(5)
    logits = torch.randn(256, 10)
    base_pred = logits.argmax(dim=1)
    for t in (0.5, 1.0, 2.5, 10.0):
        temp = TemperatureScaling(init_temp=t)
        scaled_pred = temp.transform(logits).argmax(dim=1)
        assert torch.equal(scaled_pred, base_pred), f"argmax changed at T={t}"
        # same result via plain division, independent of the module
        assert torch.equal((logits / t).argmax(dim=1), base_pred), f"T={t}"


def test_mce_at_least_ece():
    torch.manual_seed(3)
    logits = torch.randn(500, 4) * 3
    labels = torch.randint(0, 4, (500,))
    ece = compute_ece(logits, labels)
    mce = compute_mce(logits, labels)
    assert mce >= ece - 1e-6


def test_nll_matches_cross_entropy():
    logits = torch.randn(10, 3)
    labels = torch.randint(0, 3, (10,))
    nll = compute_nll(logits, labels)
    ref = torch.nn.functional.cross_entropy(logits, labels).item()
    assert abs(nll - ref) < 1e-6


def test_empty_input_edge_cases():
    empty_logits = torch.empty(0, 5)
    empty_labels = torch.empty(0, dtype=torch.long)
    assert compute_ece(empty_logits, empty_labels) == 0.0
    assert compute_mce(empty_logits, empty_labels) == 0.0
    assert compute_nll(empty_logits, empty_labels) == 0.0


def test_reliability_bins_shapes_and_empty_bins():
    torch.manual_seed(4)
    # All confidences high -> low-confidence bins are empty (NaN).
    logits = torch.zeros(100, 2)
    logits[:, 0] = 10.0  # confidence ~1.0 for class 0
    labels = torch.zeros(100, dtype=torch.long)
    centers, accs, confs = reliability_bins(logits, labels, n_bins=15)
    assert centers.shape == accs.shape == confs.shape == (15,)
    # Low bins should be NaN (empty); the top bin should be populated.
    assert math.isnan(accs[0].item())
    assert not math.isnan(accs[-1].item())


# ---- Aggregation (src.aggregate) --------------------------------------------


def test_mean_std_known_values():
    """Population mean/std of a simple list, checked by hand."""
    m, s = mean_std([1.0, 2.0, 3.0])
    assert abs(m - 2.0) < 1e-12
    # population std of {1,2,3} = sqrt(2/3)
    assert abs(s - math.sqrt(2.0 / 3.0)) < 1e-12


def test_mean_std_single_value_zero_std():
    m, s = mean_std([4.2])
    assert abs(m - 4.2) < 1e-12
    assert s == 0.0


def _write_metrics(tmp_path, name, acc, ece_b, ece_a, mce_b, mce_a,
                   nll_b, nll_a, temp):
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": name,
        "temperature": temp,
        "test_before": {"accuracy": acc, "nll": nll_b, "ece": ece_b, "mce": mce_b},
        "test_after": {"accuracy": acc, "nll": nll_a, "ece": ece_a, "mce": mce_a},
    }
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(payload))
    return path


def test_collect_aggregates_synthetic_metrics(tmp_path):
    """Two synthetic metrics.json files aggregate to the expected mean/std."""
    # seed 0 and seed 1 with hand-picked numbers.
    _write_metrics(tmp_path, "r_s0", acc=0.90, ece_b=0.10, ece_a=0.02,
                   mce_b=0.20, mce_a=0.05, nll_b=0.40, nll_a=0.30, temp=1.4)
    _write_metrics(tmp_path, "r_s1", acc=0.92, ece_b=0.14, ece_a=0.04,
                   mce_b=0.24, mce_a=0.07, nll_b=0.50, nll_a=0.34, temp=1.8)

    summary = collect([str(tmp_path / "r_s0" / "metrics.json"),
                       str(tmp_path / "r_s1" / "metrics.json")])
    assert summary["n"] == 2
    assert summary["names"] == ["r_s0", "r_s1"]

    rows = summary["rows"]
    # Accuracy is reported as a percentage: mean of 90 and 92 is 91, std 1.
    assert abs(rows["Accuracy (%)"]["mean"] - 91.0) < 1e-9
    assert abs(rows["Accuracy (%)"]["std"] - 1.0) < 1e-9
    # ECE before as percent: mean of 10 and 14 = 12, std 2.
    assert abs(rows["ECE before (%)"]["mean"] - 12.0) < 1e-9
    assert abs(rows["ECE before (%)"]["std"] - 2.0) < 1e-9
    # Fitted T is not a percentage: mean of 1.4 and 1.8 = 1.6, std 0.2.
    assert abs(rows["Fitted T"]["mean"] - 1.6) < 1e-9
    assert abs(rows["Fitted T"]["std"] - 0.2) < 1e-9
    # NLL after: mean of 0.30 and 0.34 = 0.32.
    assert abs(rows["NLL after"]["mean"] - 0.32) < 1e-9
