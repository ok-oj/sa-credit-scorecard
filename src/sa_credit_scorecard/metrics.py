"""Scorecard metrics: Gini, KS, PSI.

These three are the vocabulary of a credit model validation report in a bank.
AUC alone does not get through a model risk committee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def gini(bad: NDArray[np.int64], score: NDArray[np.float64]) -> float:
    """Gini = 2 * AUC - 1 for a score where higher means safer.

    ``roc_auc_score`` expects higher values to mean "more likely bad", so the
    score is negated. Getting this backwards yields a negative Gini on a good
    scorecard, which reads as a broken model rather than a broken convention.
    """
    auc = roc_auc_score(bad, -np.asarray(score, dtype=float))
    return float(2.0 * auc - 1.0)


def ks(bad: NDArray[np.int64], pd_bad: NDArray[np.float64]) -> float:
    """Kolmogorov-Smirnov: the widest gap between the good and bad CDFs."""
    order = np.argsort(pd_bad)  # ascending risk
    sorted_bad = bad[order]
    n_bad = max(int(sorted_bad.sum()), 1)
    n_good = max(int(len(sorted_bad) - sorted_bad.sum()), 1)
    cum_bad = np.cumsum(sorted_bad) / n_bad
    cum_good = np.cumsum(1 - sorted_bad) / n_good
    return float(np.max(np.abs(cum_good - cum_bad)))


def psi(
    expected: NDArray[np.float64], actual: NDArray[np.float64], n_bins: int = 10
) -> float:
    """Population Stability Index between a reference and a new score distribution.

    Under 0.10 is usually treated as stable, 0.10-0.25 as worth investigating,
    above 0.25 as a materially shifted population.
    """
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("PSI needs two non-empty samples")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    expected_share = np.histogram(expected, bins=edges)[0] / len(expected)
    actual_share = np.histogram(actual, bins=edges)[0] / len(actual)
    eps = 1e-6
    return float(
        np.sum(
            (actual_share - expected_share)
            * np.log((actual_share + eps) / (expected_share + eps))
        )
    )


def psi_band(value: float) -> str:
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "monitor"
    return "shifted"


def evaluate(
    bad: NDArray[np.int64], pd_bad: NDArray[np.float64], score: NDArray[np.float64]
) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(bad, pd_bad)),
        "gini": gini(bad, score),
        "ks": ks(bad, pd_bad),
        "pr_auc": float(average_precision_score(bad, pd_bad)),
        "brier": float(brier_score_loss(bad, pd_bad)),
    }


def score_bands(
    bad: NDArray[np.int64], score: NDArray[np.float64], edges: list[float] | None = None
) -> pd.DataFrame:
    """Applicants and bad rate per score band, the table a credit committee reads."""
    if edges is None:
        edges = [float(x) for x in np.quantile(score, np.linspace(0, 1, 6))]
    # The final edge must be open-ended, or the highest-scoring applicant is
    # silently dropped from the table (pd.cut is [low, high)).
    edges = [*edges[:-1], float("inf")]
    labels = [f"[{edges[i]:.0f}, {edges[i + 1]:.0f})" for i in range(len(edges) - 1)]
    labels[-1] = f"[{edges[-2]:.0f}, inf)"
    bucket = pd.cut(score, bins=edges, labels=labels, include_lowest=True, right=False)
    frame = pd.DataFrame({"band": bucket, "bad": bad})
    table = frame.groupby("band", observed=False)["bad"].agg(["size", "sum"])
    table["bad_rate"] = table["sum"] / table["size"].replace(0, np.nan)
    table.columns = ["applicants", "bads", "bad_rate"]
    return table.reset_index()
