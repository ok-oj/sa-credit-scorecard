"""Data loading and cleaning for the retail credit scorecard.

Source: Kaggle "Credit Risk Dataset" (laotse), 32,581 consumer loan applications.
Public proxy for the kind of application data a South African retail bank holds;
no SA book is public, so the method is the transferable part, not the numbers.

Two columns are dropped as leakage rather than kept for a better score:

* ``loan_grade`` - the lender's own ordinal risk grade, assigned at decision
  time. A scorecard that predicts it learns the decision, not the risk.
* ``loan_int_rate`` - the rate is set *from* the risk assessment, so it is an
  outcome of the process being modelled.

Both would inflate AUC and make the model useless for the one thing a scorecard
is for: deciding on applicants whose grade and rate do not exist yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LEAKAGE_COLUMNS: tuple[str, ...] = ("loan_grade", "loan_int_rate")

NUMERIC_FEATURES: tuple[str, ...] = (
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
)

TARGET = "loan_status"

# Values beyond these are data-entry errors rather than real applicants
# (the raw file contains ages of 144 and employment lengths of 123 years).
AGE_RANGE = (18.0, 100.0)
EMP_LENGTH_RANGE = (0.0, 60.0)

DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parents[2] / "data" / "raw" / "credit_risk_dataset.csv"
)


class DataError(RuntimeError):
    """Raised when the dataset is missing or not in the expected shape."""


@dataclass(frozen=True)
class CreditFrame:
    frame: pd.DataFrame
    n_dropped_missing: int
    n_clipped: int

    @property
    def n_rows(self) -> int:
        return len(self.frame)

    @property
    def default_rate(self) -> float:
        return float(self.frame[TARGET].mean())


def load_credit_risk(path: Path | str | None = None) -> CreditFrame:
    """Load, clip and validate the application dataset."""
    path = Path(path) if path is not None else DEFAULT_DATA_FILE
    if not path.exists():
        raise DataError(
            f"dataset not found at {path}\n"
            "run: uv run python -m sa_credit_scorecard.fetch_data"
        )

    raw = pd.read_csv(path)
    required = {*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET, *LEAKAGE_COLUMNS}
    missing = required.difference(raw.columns)
    if missing:
        raise DataError(f"missing expected columns: {sorted(missing)}")

    df = raw.drop(columns=list(LEAKAGE_COLUMNS)).copy()

    before = len(df)
    df = df.dropna(subset=[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET])
    dropped = before - len(df)

    if not set(df[TARGET].unique()) <= {0, 1}:
        raise DataError("target 'loan_status' must be binary 0/1")

    clipped = 0
    for column, (low, high) in (
        ("person_age", AGE_RANGE),
        ("person_emp_length", EMP_LENGTH_RANGE),
    ):
        out_of_range = (df[column] < low) | (df[column] > high)
        clipped += int(out_of_range.sum())
        df[column] = df[column].clip(low, high)

    df["person_emp_length"] = df["person_emp_length"].fillna(0.0)
    df[TARGET] = df[TARGET].astype(int)
    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype(str)

    return CreditFrame(
        frame=df.reset_index(drop=True), n_dropped_missing=dropped, n_clipped=clipped
    )


def feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (features, categorical names)."""
    columns = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    X = df[list(columns)].copy()
    return X, list(CATEGORICAL_FEATURES)


def bad_indicator(series: pd.Series) -> np.ndarray:
    """1 = bad (default), the convention every credit metric below assumes."""
    return np.asarray(series.to_numpy(dtype=np.int64), dtype=np.int64)
