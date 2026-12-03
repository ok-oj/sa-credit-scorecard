"""Tests for Gini, KS, PSI and the score-band table."""

from __future__ import annotations

import numpy as np
import pytest

from sa_credit_scorecard.metrics import evaluate, gini, ks, psi, psi_band, score_bands


@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(0)
    pd_bad = rng.uniform(0, 1, 4000)
    bad = rng.binomial(1, pd_bad).astype(np.int64)
    score = 600 - 200 * pd_bad
    return bad, pd_bad, score


def test_gini_equals_two_auc_minus_one(scored):
    bad, pd_bad, score = scored
    from sklearn.metrics import roc_auc_score

    # The score rises as risk falls, so AUC uses the negated score.
    auc = roc_auc_score(bad, -score)
    assert gini(bad, score) == pytest.approx(2 * auc - 1, abs=1e-12)


def test_gini_is_positive_for_a_working_scorecard(scored):
    bad, _, score = scored
    # A sign error here reads as a broken model, so pin the direction.
    assert gini(bad, score) > 0.2


def test_gini_is_zero_for_random_scores():
    rng = np.random.default_rng(1)
    bad = rng.binomial(1, 0.3, 5000).astype(np.int64)
    assert abs(gini(bad, rng.uniform(size=5000))) < 0.05


def test_ks_is_bounded(scored):
    bad, pd_bad, _ = scored
    value = ks(bad, pd_bad)
    assert 0.0 <= value <= 1.0
    assert value > 0.2  # the fixture's scores carry real signal


def test_psi_is_zero_for_identical_samples(scored):
    _, _, score = scored
    assert psi(score, score) == pytest.approx(0.0, abs=1e-9)


def test_psi_flags_a_shifted_population():
    rng = np.random.default_rng(2)
    reference = rng.normal(600, 40, 5000)
    shifted = rng.normal(700, 40, 5000)
    value = psi(reference, shifted)
    assert value > 0.25
    assert psi_band(value) == "shifted"


def test_psi_band_thresholds():
    assert psi_band(0.05) == "stable"
    assert psi_band(0.15) == "monitor"
    assert psi_band(0.30) == "shifted"


def test_psi_rejects_empty_samples():
    with pytest.raises(ValueError, match="non-empty"):
        psi(np.array([]), np.array([1.0]))


def test_evaluate_returns_the_validation_set(scored):
    bad, pd_bad, score = scored
    values = evaluate(bad, pd_bad, score)
    assert set(values) == {"auc", "gini", "ks", "pr_auc", "brier"}
    assert 0.0 <= values["auc"] <= 1.0
    assert -1.0 <= values["gini"] <= 1.0  # Gini is 2*AUC-1, so it can go negative
    assert 0.0 <= values["ks"] <= 1.0
    assert 0.0 <= values["brier"] <= 1.0
    assert 0.0 <= values["pr_auc"] <= 1.0


def test_bands_partition_the_population(scored):
    bad, _, score = scored
    table = score_bands(bad, score)
    assert int(table["applicants"].sum()) == len(score)
    # Bad rate should fall as the score rises.
    rates = table["bad_rate"].to_numpy()
    assert rates[0] > rates[-1]


def test_bands_are_readable(scored):
    bad, _, score = scored
    table = score_bands(bad, score)
    assert all(str(label).startswith("[") for label in table["band"])
