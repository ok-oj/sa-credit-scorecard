"""Weight-of-evidence binning.

A bank scorecard does not feed raw ratios to a model. It bins each variable,
replaces every bin with its weight of evidence, and fits a logistic regression
on those. Two reasons: the result is monotone and auditable, and regulators
expect to see the bin-level table.

WOE for bin i = ln( share of bads in bin / share of goods in bin ).
IV  for bin i = (share of bads - share of goods) * WOE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Continuity correction: without it a bin containing zero bads sends WOE to
# infinity and the whole scorecard becomes unusable.
ALPHA = 0.5


@dataclass(frozen=True)
class Bin:
    label: str
    lower: float
    upper: float  # exclusive; np.inf for the top bin
    count: int
    bad: int
    good: int
    woe: float
    iv: float

    @property
    def bad_rate(self) -> float:
        return self.bad / self.count if self.count else 0.0


def _woe_iv(bad: np.ndarray, good: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bad_dist = (bad + ALPHA) / (bad.sum() + ALPHA * len(bad))
    good_dist = (good + ALPHA) / (good.sum() + ALPHA * len(good))
    woe = np.log(bad_dist / good_dist)
    iv = (bad_dist - good_dist) * woe
    return woe, iv


def _is_monotonic(values: np.ndarray, increasing: bool) -> bool:
    diffs = np.diff(values)
    return bool(np.all(diffs >= 0)) if increasing else bool(np.all(diffs <= 0))


def _monotonic_merge(
    edges: list[float], bad: np.ndarray, good: np.ndarray
) -> tuple[list[float], np.ndarray, np.ndarray]:
    """Merge adjacent bins until WOE is monotone.

    Adjacent bins that disagree on direction are merged cheapest-first (the
    pair whose WOE values are closest), which removes the fewest cut points
    consistent with a monotone relationship. Both directions are tried and the
    result with more surviving bins is kept.
    """
    best: tuple[list[float], np.ndarray, np.ndarray] | None = None
    for increasing in (True, False):
        e = list(edges)
        b = bad.astype(float).copy()
        g = good.astype(float).copy()
        while len(b) > 2:
            woe, _ = _woe_iv(b, g)
            if _is_monotonic(woe, increasing):
                break
            diffs = np.abs(np.diff(woe))
            i = int(np.argmin(diffs))
            b[i] += b[i + 1]
            g[i] += g[i + 1]
            b = np.delete(b, i + 1)
            g = np.delete(g, i + 1)
            del e[i + 1]
        if best is None or len(b) > len(best[2]):
            best = (e, b, g)
    assert best is not None
    return best


def _number(value: float) -> str:
    """Format a cut point at a precision that suits its magnitude.

    Ratio features live between 0 and 1, so rounding to zero decimals turns
    every cut into "[0, 0)" - unreadable in a points table and wrong in a
    reason code.
    """
    if np.isneginf(value):
        return "-inf"
    if np.isposinf(value):
        return "inf"
    if abs(value) < 10:
        return f"{value:.2f}"
    return f"{value:,.0f}"


def _format(label_lower: float, label_upper: float) -> str:
    return f"[{_number(label_lower)}, {_number(label_upper)})"


def woe_bins(
    values: pd.Series, bad: np.ndarray, n_bins: int = 8, min_share: float = 0.05
) -> list[Bin]:
    """Quantile-bin a numeric feature and return monotone WOE bins."""
    x = values.to_numpy(dtype=float)
    lo, hi = float(np.min(x)), float(np.max(x))

    # Quantile cuts at the extremes create empty bins, and an empty bin gets a
    # huge spurious IV from the continuity correction. Only interior cuts.
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    cuts = [float(c) for c in np.unique(np.quantile(x, quantiles)) if lo < c < hi]

    edges = [float("-inf"), *cuts, float("inf")]
    edges = _merge_thin(edges, x, min_share)
    idx = np.digitize(x, edges[1:-1])
    n = len(edges) - 1
    bad_counts = np.array([int(bad[idx == i].sum()) for i in range(n)], dtype=float)
    good_counts = np.array(
        [int((~bad.astype(bool))[idx == i].sum()) for i in range(n)], dtype=float
    )

    edges, bad_counts, good_counts = _monotonic_merge(edges, bad_counts, good_counts)
    woe, iv = _woe_iv(bad_counts, good_counts)

    return [
        Bin(
            label=_format(edges[i], edges[i + 1]),
            lower=edges[i],
            upper=edges[i + 1],
            count=int(bad_counts[i] + good_counts[i]),
            bad=int(bad_counts[i]),
            good=int(good_counts[i]),
            woe=float(woe[i]),
            iv=float(iv[i]),
        )
        for i in range(len(woe))
    ]


def _merge_thin(edges: list[float], x: np.ndarray, min_share: float) -> list[float]:
    """Drop cut points that leave a bin thinner than ``min_share`` of the data."""
    if len(edges) <= 3:
        return edges
    minimum = max(1, int(min_share * len(x)))
    while len(edges) > 3:
        counts = np.histogram(x, bins=edges)[0]
        thin = [i for i in range(len(counts)) if counts[i] < minimum]
        if not thin:
            break
        # Remove the cut to the right of the thinnest bin (or to its left if it
        # is the last bin), which is the cheaper of the two merges.
        i = thin[0]
        cut_index = i + 1 if i + 1 < len(edges) - 1 else i
        del edges[cut_index]
    return edges


@dataclass(frozen=True)
class CategoryStat:
    category: str
    count: int
    bad: int
    good: int
    woe: float
    iv: float


def woe_categories(
    values: pd.Series, bad: np.ndarray, min_count: int = 30
) -> list[CategoryStat]:
    """WOE per category, with rare levels pooled into 'OTHER'."""
    frame = pd.DataFrame({"cat": values.astype(str).to_numpy(), "bad": bad})
    counts = frame.groupby("cat")["bad"].agg(["size", "sum"])
    rare = counts[counts["size"] < min_count].index
    frame["cat"] = frame["cat"].where(~frame["cat"].isin(rare), "OTHER")
    counts = frame.groupby("cat")["bad"].agg(["size", "sum"])

    bad_counts = counts["sum"].to_numpy(dtype=float)
    good_counts = (counts["size"] - counts["sum"]).to_numpy(dtype=float)
    woe, iv = _woe_iv(bad_counts, good_counts)

    return [
        CategoryStat(
            category=str(name),
            count=int(counts.loc[name, "size"]),
            bad=int(counts.loc[name, "sum"]),
            good=int(counts.loc[name, "size"] - counts.loc[name, "sum"]),
            woe=float(woe[i]),
            iv=float(iv[i]),
        )
        for i, name in enumerate(counts.index)
    ]
