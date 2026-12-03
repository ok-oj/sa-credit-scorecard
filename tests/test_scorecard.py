"""Tests for the scorecard: scaling, points additivity, and reason codes."""

from __future__ import annotations

import numpy as np
import pytest

from sa_credit_scorecard.data import TARGET, bad_indicator, feature_frame
from sa_credit_scorecard.reasons import adverse_reasons
from sa_credit_scorecard.scorecard import ScoreScale, fit_scorecard


@pytest.fixture(scope="module")
def fitted(credit):
    X, _ = feature_frame(credit.frame)
    y = bad_indicator(credit.frame[TARGET])
    return fit_scorecard(X, y, scale=ScoreScale(), n_bins=6), X, y


def test_pd_is_a_probability(fitted):
    card, X, _ = fitted
    pd_bad = card.predict_pd(X)
    assert ((pd_bad > 0) & (pd_bad < 1)).all()


def test_score_falls_as_risk_rises(fitted):
    """Higher score must mean lower risk, or the scale is upside down."""
    card, X, _ = fitted
    pd_bad = card.predict_pd(X)
    score = card.score(X)
    order = np.argsort(pd_bad)
    assert np.all(np.diff(score[order]) <= 0)


def test_scale_factor_and_offset():
    scale = ScoreScale(base_score=600, base_odds=20, pdo=20)
    assert scale.factor == pytest.approx(20 / np.log(2))
    assert scale.offset == pytest.approx(600 - scale.factor * np.log(20))


def test_pdo_means_20_points_per_doubling():
    scale = ScoreScale(base_score=600, base_odds=20, pdo=20)
    # Doubling good:bad odds adds exactly one PDO to the score.
    s1 = scale.offset + scale.factor * np.log(20)
    s2 = scale.offset + scale.factor * np.log(40)
    assert s2 - s1 == pytest.approx(20, abs=1e-9)
    assert s1 == pytest.approx(600)


def test_feature_points_sum_to_total_score(fitted):
    card, X, _ = fitted
    contributions = card.contributions(X)
    reconstructed = contributions.sum(axis=1).to_numpy()
    assert np.allclose(reconstructed, card.score(X), atol=1.0)


def test_points_table_is_complete(fitted):
    card, _, _ = fitted
    table = card.points_table()
    assert set(table.columns) == {
        "feature",
        "bin",
        "count",
        "bad_rate",
        "woe",
        "points",
    }
    assert set(table["feature"]) == set(card.features)
    assert len(table) >= len(card.features) * 2


def test_unseen_category_is_absorbed(fitted):
    card, X, _ = fitted
    novel = X.copy()
    novel["person_home_ownership"] = "UNSEEN_LEVEL"
    assert card.score(novel).shape == (len(novel),)


def test_iv_summary_covers_every_feature(fitted):
    card, _, _ = fitted
    iv = card.encoder.iv_summary()
    assert set(iv["feature"]) == set(card.features)
    assert (iv["iv"] >= 0).all()


def test_fitting_is_deterministic(credit):
    X, _ = feature_frame(credit.frame)
    y = bad_indicator(credit.frame[TARGET])
    a = fit_scorecard(X, y, n_bins=6, seed=3).score(X)
    b = fit_scorecard(X, y, n_bins=6, seed=3).score(X)
    assert np.array_equal(a, b)


def test_reasons_are_ranked_worst_first(fitted):
    card, X, _ = fitted
    sample = X.head(5)
    reasons = adverse_reasons(card, sample, X, n=3)
    assert len(reasons) == len(sample)
    for triplet in reasons:
        assert len(triplet) == 3
        shortfalls = [r.shortfall for r in triplet]
        assert shortfalls == sorted(shortfalls)
        assert all(r.describe() for r in triplet)


def test_reasons_name_real_features(fitted):
    card, X, _ = fitted
    reasons = adverse_reasons(card, X.head(3), X, n=2)
    for pair in reasons:
        for reason in pair:
            assert reason.feature in card.features
            assert reason.bin_label
