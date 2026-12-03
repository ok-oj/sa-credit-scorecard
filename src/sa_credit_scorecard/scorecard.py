"""WOE encoder, logistic scorecard, and points scaling.

The scaling follows the conventional scorecard form: a score is a linear
function of the log-odds, defined by two business parameters.

    factor = PDO / ln(2)
    offset = base_score - factor * ln(base_odds_good_bad)

    score = offset + factor * ln(odds_good)

so that score rises by ``PDO`` points every time the good:bad odds double.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from sa_credit_scorecard.binning import Bin, CategoryStat, woe_bins, woe_categories


@dataclass(frozen=True)
class ScoreScale:
    base_score: float = 600.0
    base_odds: float = 20.0  # good:bad at base_score
    pdo: float = 20.0  # points to double the odds

    @property
    def factor(self) -> float:
        return float(self.pdo / np.log(2.0))

    @property
    def offset(self) -> float:
        return float(self.base_score - self.factor * np.log(self.base_odds))


class WoeEncoder:
    """Per-feature binning fitted on the training population only."""

    def __init__(self, n_bins: int = 8, min_count: int = 30) -> None:
        self.n_bins = n_bins
        self.min_count = min_count
        self.bins: dict[str, list[Bin]] = {}
        self.categories: dict[str, list[CategoryStat]] = {}
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, bad: NDArray[np.int64]) -> WoeEncoder:
        self.feature_names = list(X.columns)
        for feature in self.feature_names:
            column = X[feature]
            if pd.api.types.is_numeric_dtype(column):
                self.bins[feature] = woe_bins(column, bad, n_bins=self.n_bins)
            else:
                self.categories[feature] = woe_categories(
                    column, bad, min_count=self.min_count
                )
        return self

    def _woe_for(self, feature: str, value: object) -> float:
        if feature in self.bins:
            x = float(value)  # type: ignore[arg-type]
            for b in self.bins[feature]:
                if b.lower <= x < b.upper:
                    return b.woe
            return 0.0
        mapping = {c.category: c.woe for c in self.categories[feature]}
        return mapping.get(str(value), mapping.get("OTHER", 0.0))

    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]:
        values = [
            [self._woe_for(f, row[f]) for f in self.feature_names]
            for _, row in X.iterrows()
        ]
        return np.asarray(values, dtype=np.float64)

    def bin_label(self, feature: str, value: object) -> str:
        if feature in self.bins:
            x = float(value)  # type: ignore[arg-type]
            for b in self.bins[feature]:
                if b.lower <= x < b.upper:
                    return b.label
            return "outside fitted range"
        return str(value)

    def iv_summary(self) -> pd.DataFrame:
        rows = [
            {"feature": f, "iv": float(np.sum([b.iv for b in bins]))}
            for f, bins in self.bins.items()
        ]
        rows += [
            {"feature": f, "iv": float(np.sum([c.iv for c in cats]))}
            for f, cats in self.categories.items()
        ]
        return (
            pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
        )


@dataclass
class Scorecard:
    encoder: WoeEncoder
    model: LogisticRegression
    scale: ScoreScale
    features: list[str]

    def predict_pd(self, X: pd.DataFrame) -> NDArray[np.float64]:
        return np.asarray(
            self.model.predict_proba(self.encoder.transform(X))[:, 1], dtype=float
        )

    def score(self, X: pd.DataFrame) -> NDArray[np.float64]:
        """Points, rounded to integers the way a real scorecard reports them."""
        pd_bad = np.clip(self.predict_pd(X), 1e-9, 1 - 1e-9)
        odds_good = (1.0 - pd_bad) / pd_bad
        return np.round(self.scale.offset + self.scale.factor * np.log(odds_good))

    def _constant_share(self) -> float:
        intercept = float(self.model.intercept_[0])
        return (self.scale.offset - self.scale.factor * intercept) / len(self.features)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Points contributed by each feature, per applicant."""
        woe = self.encoder.transform(X)
        betas = self.model.coef_[0]
        points = -self.scale.factor * woe * betas + self._constant_share()
        return pd.DataFrame(points, columns=self.features, index=X.index)

    def points_table(self) -> pd.DataFrame:
        """The scorecard itself: every bin, its WOE and its points."""
        betas = dict(zip(self.features, self.model.coef_[0], strict=True))
        rows: list[dict[str, object]] = []
        for feature in self.features:
            share = self._constant_share()
            if feature in self.encoder.bins:
                for b in self.encoder.bins[feature]:
                    rows.append(
                        {
                            "feature": feature,
                            "bin": b.label,
                            "count": b.count,
                            "bad_rate": round(b.bad_rate, 4),
                            "woe": round(b.woe, 4),
                            "points": round(
                                -self.scale.factor * betas[feature] * b.woe + share
                            ),
                        }
                    )
            else:
                for c in self.encoder.categories[feature]:
                    rows.append(
                        {
                            "feature": feature,
                            "bin": c.category,
                            "count": c.count,
                            "bad_rate": round(c.bad / c.count if c.count else 0.0, 4),
                            "woe": round(c.woe, 4),
                            "points": round(
                                -self.scale.factor * betas[feature] * c.woe + share
                            ),
                        }
                    )
        return pd.DataFrame(rows)


def fit_scorecard(
    X: pd.DataFrame,
    bad: NDArray[np.int64],
    scale: ScoreScale | None = None,
    n_bins: int = 8,
    seed: int = 0,
) -> Scorecard:
    encoder = WoeEncoder(n_bins=n_bins).fit(X, bad)
    woe = encoder.transform(X)
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(woe, bad)
    return Scorecard(
        encoder=encoder,
        model=model,
        scale=scale or ScoreScale(),
        features=list(X.columns),
    )
