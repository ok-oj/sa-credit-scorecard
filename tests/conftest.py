"""Synthetic application data with the same schema as the Kaggle file.

Tests must run without the dataset (it is fetched, not committed), so the
fixture generates a book where default probability rises with
``loan_percent_income`` - a signal a scorecard should be able to recover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sa_credit_scorecard.data import load_credit_risk


def build_applications(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pct = rng.uniform(0.05, 0.65, n)
    income = rng.lognormal(11.2, 0.45, n)

    logit = -4.2 + 6.5 * pct + rng.normal(0.0, 0.7, n)
    probability = 1.0 / (1.0 + np.exp(-logit))
    bad = rng.binomial(1, probability)

    frame = pd.DataFrame(
        {
            "person_age": rng.integers(19, 62, n).astype(float),
            "person_income": income,
            "person_home_ownership": rng.choice(
                ["RENT", "OWN", "MORTGAGE", "OTHER"], n, p=[0.5, 0.1, 0.39, 0.01]
            ),
            "person_emp_length": rng.integers(0, 30, n).astype(float),
            "loan_intent": rng.choice(
                ["EDUCATION", "MEDICAL", "PERSONAL", "VENTURE", "HOMEIMPROVEMENT"], n
            ),
            "loan_grade": rng.choice(["A", "B", "C", "D", "E"], n),
            "loan_amnt": rng.uniform(1_000, 25_000, n).round(0),
            "loan_int_rate": rng.uniform(5.0, 20.0, n).round(2),
            "loan_status": bad,
            "loan_percent_income": pct.round(3),
            "cb_person_default_on_file": rng.choice(["Y", "N"], n, p=[0.2, 0.8]),
            "cb_person_cred_hist_length": rng.integers(0, 22, n).astype(float),
        }
    )

    # A few dirt rows of the kind the real file contains: impossible ages,
    # an impossible employment length and missing numeric values.
    frame.loc[0:2, "person_age"] = 144.0
    frame.loc[3, "person_emp_length"] = 123.0
    frame.loc[4, "person_income"] = np.nan
    frame.loc[5, "person_home_ownership"] = None
    return frame


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    return build_applications()


@pytest.fixture(scope="session")
def applications_csv(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("data") / "credit_risk_dataset.csv"
    build_applications().to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="session")
def credit(raw_frame: pd.DataFrame, applications_csv: str):
    """Cleaned frame, as the modelling code sees it."""
    return load_credit_risk(applications_csv)
