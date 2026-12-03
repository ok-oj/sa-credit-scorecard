"""Guard against degenerate binning.

Regression tests for the bug where a quantile cut at the feature minimum
created an empty first bin; the continuity correction then gave that empty bin
a large spurious IV, and every applicant fell into one constant bin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sa_credit_scorecard.binning import woe_bins


def test_no_empty_bins_when_values_are_skewed_to_zero():
    rng = np.random.default_rng(0)
    # The shape that broke it: most values at/near zero, plus a long right tail.
    x = pd.Series(np.r_[np.zeros(4000), rng.uniform(0.01, 0.6, 1000)])
    bad = np.r_[np.zeros(3500), np.ones(500), np.ones(600), np.zeros(400)].astype(
        np.int64
    )

    bins = woe_bins(x, bad, n_bins=8)

    assert all(b.count > 0 for b in bins), [b.label for b in bins]
    assert len(bins) >= 2


def test_iv_is_not_inflated_by_empty_bins():
    rng = np.random.default_rng(7)
    # Skewed feature, labels independent of it: true IV is near zero, so any
    # large value here can only come from a degenerate (empty) bin.
    x = pd.Series(np.r_[np.zeros(4000), rng.uniform(0.01, 0.6, 1000)])
    bad = rng.binomial(1, 0.2, len(x)).astype(np.int64)

    bins = woe_bins(x, bad, n_bins=8)
    total_iv = sum(b.iv for b in bins)

    assert all(b.count > 0 for b in bins)
    assert total_iv < 0.15, total_iv


def test_every_record_lands_in_exactly_one_bin_for_skewed_data():
    rng = np.random.default_rng(3)
    x = pd.Series(np.r_[np.zeros(3000), rng.uniform(0.05, 0.9, 3000)])
    bad = rng.binomial(1, 0.2, 6000).astype(np.int64)

    bins = woe_bins(x, bad, n_bins=8)

    assert sum(b.count for b in bins) == len(x)
    # Bins must tile the range without gaps or overlaps.
    for left, right in zip(bins, bins[1:], strict=False):
        assert left.upper == right.lower
