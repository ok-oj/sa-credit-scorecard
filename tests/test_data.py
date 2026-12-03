"""Tests for loading, leakage removal and cleaning."""

from __future__ import annotations

import pandas as pd
import pytest

from sa_credit_scorecard.data import (
    AGE_RANGE,
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET,
    DataError,
    bad_indicator,
    feature_frame,
    load_credit_risk,
)


def test_leakage_columns_are_dropped(credit):
    for column in LEAKAGE_COLUMNS:
        assert column not in credit.frame.columns


def test_features_are_kept(credit):
    assert set(NUMERIC_FEATURES).issubset(credit.frame.columns)
    assert set(CATEGORICAL_FEATURES).issubset(credit.frame.columns)


def test_target_is_binary(credit):
    assert set(credit.frame[TARGET].unique()) <= {0, 1}
    assert 0.0 < credit.default_rate < 1.0


def test_age_is_clipped_into_a_plausible_range(credit):
    age = credit.frame["person_age"]
    assert age.min() >= AGE_RANGE[0]
    assert age.max() <= AGE_RANGE[1]
    assert credit.n_clipped > 0  # the fixture plants impossible ages


def test_missing_rows_are_dropped(raw_frame, applications_csv):
    credit = load_credit_risk(applications_csv)
    assert credit.n_dropped_missing >= 2  # planted NaN income and null ownership
    assert credit.frame[list(NUMERIC_FEATURES)].notna().all().all()


def test_missing_file_raises_actionable_error(tmp_path):
    with pytest.raises(DataError, match="fetch_data"):
        load_credit_risk(tmp_path / "absent.csv")


def test_missing_column_is_rejected(raw_frame, tmp_path):
    broken = raw_frame.drop(columns=["loan_percent_income"])
    path = tmp_path / "broken.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(DataError, match="missing expected columns"):
        load_credit_risk(path)


def test_non_binary_target_is_rejected(raw_frame, tmp_path):
    broken = raw_frame.copy()
    broken.loc[0, TARGET] = 2
    path = tmp_path / "target.csv"
    broken.to_csv(path, index=False)
    with pytest.raises(DataError, match="binary"):
        load_credit_risk(path)


def test_feature_frame_matches_declared_columns(credit):
    X, cats = feature_frame(credit.frame)
    assert cats == list(CATEGORICAL_FEATURES)
    assert list(X.columns) == [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    assert len(X) == len(credit.frame)


def test_bad_indicator_is_int64(credit):
    values = bad_indicator(credit.frame[TARGET])
    assert values.dtype.name == "int64"
    assert set(pd.unique(values)) <= {0, 1}
