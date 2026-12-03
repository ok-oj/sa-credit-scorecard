"""Tests for binning: monotonicity, coverage, IV and rare-level pooling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sa_credit_scorecard.binning import woe_bins, woe_categories


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 2000)
    logit = -3 + 7 * x + rng.normal(0, 0.5, 2000)
    bad = rng.binomial(1, 1 / (1 + np.exp(-logit))).astype(np.int64)
    return pd.Series(x), bad


def test_bins_cover_every_record(sample):
    x, bad = sample
    bins = woe_bins(x, bad, n_bins=8)
    assert sum(b.count for b in bins) == len(x)


def test_first_and_last_bin_are_open_ended(sample):
    x, bad = sample
    bins = woe_bins(x, bad)
    assert bins[0].lower == float("-inf")
    assert bins[-1].upper == float("inf")


def test_woe_is_monotonic(sample):
    """A credit scorecard must be monotone, or nobody can defend it."""
    x, bad = sample
    bins = woe_bins(x, bad)
    woe = [b.woe for b in bins]
    increasing = all(b >= a - 1e-9 for a, b in zip(woe, woe[1:], strict=False))
    decreasing = all(b <= a + 1e-9 for a, b in zip(woe, woe[1:], strict=False))
    assert increasing or decreasing, woe


def test_woe_reflects_risk_direction(sample):
    x, bad = sample
    bins = woe_bins(x, bad)
    # Default risk rises with x, so the top bin must be riskier than the bottom.
    assert bins[-1].bad_rate > bins[0].bad_rate
    assert bins[-1].woe > bins[0].woe


def test_iv_is_non_negative(sample):
    x, bad = sample
    bins = woe_bins(x, bad)
    assert all(b.iv >= 0 for b in bins)
    assert sum(b.iv for b in bins) > 0.1  # the fixture has real signal


def test_zero_bad_bin_does_not_explode():
    # Continuity correction: a bin with no bads must still yield a finite WOE.
    x = pd.Series(np.r_[np.zeros(500), np.ones(500)])
    bad = np.r_[np.zeros(500), np.ones(500)].astype(np.int64)
    bins = woe_bins(x, bad, n_bins=4)
    assert all(np.isfinite(b.woe) for b in bins)


def test_bin_labels_are_readable(sample):
    x, bad = sample
    bins = woe_bins(x, bad)
    assert bins[0].label.startswith("[-inf")
    assert bins[-1].label.endswith("inf)")


def test_ratio_features_get_decimal_labels():
    """A 0-1 feature must not label every bin "[0, 0)"."""
    rng = np.random.default_rng(11)
    x = pd.Series(rng.uniform(0.0, 0.6, 4000))
    bad = rng.binomial(1, 0.2, 4000).astype(np.int64)

    labels = [b.label for b in woe_bins(x, bad, n_bins=6)]

    assert len(set(labels)) == len(labels), labels
    assert any("." in label for label in labels), labels
    assert all(label != "[0, 0)" for label in labels)


def test_categories_cover_population():
    values = pd.Series(["A"] * 200 + ["B"] * 150 + ["C"] * 50)
    bad = np.r_[
        np.zeros(150), np.ones(50), np.zeros(120), np.ones(30), np.ones(50)
    ].astype(np.int64)
    cats = woe_categories(values, bad, min_count=40)
    assert sum(c.count for c in cats) == len(values)


def test_rare_categories_are_pooled():
    values = pd.Series(["common"] * 300 + ["rare1", "rare2", "rare3"])
    bad = np.r_[np.zeros(200), np.ones(100), np.ones(3)].astype(np.int64)
    cats = woe_categories(values, bad, min_count=30)
    labels = {c.category for c in cats}
    assert "OTHER" in labels
    assert "rare1" not in labels


def test_categories_are_sorted_by_risk_finiteness():
    values = pd.Series(["good"] * 200 + ["bad"] * 200)
    bad = np.r_[np.zeros(200), np.ones(200)].astype(np.int64)
    cats = {c.category: c for c in woe_categories(values, bad, min_count=30)}
    assert cats["bad"].woe > cats["good"].woe
