"""Adverse-action reason codes.

South Africa's National Credit Act requires a lender to tell a declined
applicant why. In practice that means naming the two or three characteristics
that cost the applicant the most points, in language a call-centre agent can
read out. This module produces exactly that from the scorecard's additive
structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sa_credit_scorecard.scorecard import Scorecard


@dataclass(frozen=True)
class Reason:
    feature: str
    bin_label: str
    points: float
    shortfall: float

    def describe(self) -> str:
        return f"{self.feature} = {self.bin_label} ({self.points:.0f} pts)"


def adverse_reasons(
    scorecard: Scorecard,
    X: pd.DataFrame,
    baseline: pd.DataFrame | None = None,
    n: int = 3,
) -> list[list[Reason]]:
    """Top ``n`` reasons per applicant, worst first.

    ``baseline`` is the population to compare against, as a *feature* frame
    (typically the whole holdout). ``shortfall`` is how many points the
    applicant's value for a feature costs them relative to the average
    applicant. Ranking by shortfall rather than raw points stops a feature that
    is simply worth few points overall from never appearing - the applicant
    lost more, in relative terms.
    """
    contributions = scorecard.contributions(X)
    baseline_contributions = (
        contributions if baseline is None else scorecard.contributions(baseline)
    )
    means = baseline_contributions.mean()

    out: list[list[Reason]] = []
    for idx, row in X.iterrows():
        shortfalls = contributions.loc[idx] - means
        order = np.argsort(shortfalls.to_numpy())
        out.append(
            [
                Reason(
                    feature=scorecard.features[j],
                    bin_label=scorecard.encoder.bin_label(
                        scorecard.features[j], row[scorecard.features[j]]
                    ),
                    points=float(contributions.loc[idx, scorecard.features[j]]),
                    shortfall=float(shortfalls.iloc[j]),
                )
                for j in order[:n]
            ]
        )
    return out
