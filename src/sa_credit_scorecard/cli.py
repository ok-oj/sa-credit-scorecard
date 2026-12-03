"""Command-line entry point.

uv run sa-credit-scorecard                 # fit, validate, print the scorecard
uv run sa-credit-scorecard --json          # machine-readable
uv run sa-credit-scorecard --monitor       # PSI between development and holdout
uv run sa-credit-scorecard --write-points reports/scorecard_points.csv
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from sa_credit_scorecard.data import (
    TARGET,
    bad_indicator,
    feature_frame,
    load_credit_risk,
)
from sa_credit_scorecard.metrics import evaluate, psi, psi_band, score_bands
from sa_credit_scorecard.reasons import adverse_reasons
from sa_credit_scorecard.scorecard import ScoreScale, fit_scorecard


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sa-credit-scorecard",
        description="Fit and validate a WOE/logistic application scorecard.",
    )
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--holdout", type=float, default=0.3, help="validation fraction")
    p.add_argument(
        "--bins", type=int, default=8, help="quantile bins per numeric feature"
    )
    p.add_argument("--base-score", type=float, default=600.0)
    p.add_argument(
        "--base-odds", type=float, default=20.0, help="good:bad odds at base score"
    )
    p.add_argument("--pdo", type=float, default=20.0, help="points to double the odds")
    p.add_argument(
        "--cutoff", type=float, default=560.0, help="decline below this score"
    )
    p.add_argument("--monitor", action="store_true", help="report PSI on the holdout")
    p.add_argument("--write-points", type=Path, default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def split(
    frame: pd.DataFrame, holdout: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split, done explicitly so the test set never touches fitting."""
    rng = np.random.default_rng(seed)
    bad = frame[TARGET].to_numpy()
    test_mask = np.zeros(len(frame), dtype=bool)
    for value in (0, 1):
        idx = np.flatnonzero(bad == value)
        chosen = rng.choice(idx, size=int(round(len(idx) * holdout)), replace=False)
        test_mask[chosen] = True
    return (
        frame.loc[~test_mask].reset_index(drop=True),
        frame.loc[test_mask].reset_index(drop=True),
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    console = Console()

    credit = load_credit_risk(args.data)
    df = credit.frame
    train, test = split(df, args.holdout, args.seed)

    X_train, _ = feature_frame(train)
    X_test, _ = feature_frame(test)
    y_train = bad_indicator(train[TARGET])
    y_test = bad_indicator(test[TARGET])

    scorecard = fit_scorecard(
        X_train,
        y_train,
        scale=ScoreScale(
            base_score=args.base_score, base_odds=args.base_odds, pdo=args.pdo
        ),
        n_bins=args.bins,
        seed=args.seed,
    )

    pd_train, pd_test = scorecard.predict_pd(X_train), scorecard.predict_pd(X_test)
    score_train, score_test = scorecard.score(X_train), scorecard.score(X_test)

    train_metrics = evaluate(y_train, pd_train, score_train)
    test_metrics = evaluate(y_test, pd_test, score_test)
    bands = score_bands(y_test, score_test)
    stability = psi(score_train, score_test)
    iv = scorecard.encoder.iv_summary()

    declined = score_test < args.cutoff
    approval_rate = float(1.0 - declined.mean())
    bad_rate_declined = float(y_test[declined].mean()) if declined.any() else 0.0

    payload: dict[str, Any] = {
        "data": {
            "rows": credit.n_rows,
            "default_rate": round(credit.default_rate, 4),
            "dropped_missing": credit.n_dropped_missing,
            "clipped_out_of_range": credit.n_clipped,
            "train_rows": len(train),
            "holdout_rows": len(test),
        },
        "scale": {
            "base_score": args.base_score,
            "base_odds": args.base_odds,
            "pdo": args.pdo,
            "cutoff": args.cutoff,
            "factor": round(scorecard.scale.factor, 4),
            "offset": round(scorecard.scale.offset, 4),
        },
        "metrics": {"train": train_metrics, "holdout": test_metrics},
        "psi_holdout": {"value": round(stability, 4), "band": psi_band(stability)},
        "cutoff_effect": {
            "approval_rate": round(approval_rate, 4),
            "bad_rate_among_declined": round(bad_rate_declined, 4),
        },
        "top_iv": iv.head(5).to_dict(orient="records"),
        "bands": bands.to_dict(orient="records"),
    }

    if args.write_points is not None:
        args.write_points.parent.mkdir(parents=True, exist_ok=True)
        scorecard.points_table().to_csv(args.write_points, index=False)
        payload["points_written"] = str(args.write_points)

    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0

    console.print(
        f"[bold]{credit.n_rows:,} applications[/] / default rate "
        f"{credit.default_rate:.1%}; {len(train):,} development, {len(test):,} holdout"
    )
    m = Table(title="Validation metrics (holdout)")
    m.add_column("metric")
    for col in ("development", "holdout"):
        m.add_column(col, justify="right")
    for key in ("auc", "gini", "ks", "pr_auc", "brier"):
        m.add_row(
            key,
            f"{train_metrics[key]:.3f}",
            f"{test_metrics[key]:.3f}",
        )
    console.print(m)

    console.print(
        f"PSI (development vs holdout): [bold]{stability:.3f}[/] "
        f"- {psi_band(stability)}"
    )
    console.print(
        f"At cutoff {args.cutoff:.0f}: approve {approval_rate:.1%} of applicants; "
        f"bad rate among declined {bad_rate_declined:.1%}"
    )

    b = Table(title="Holdout by score band")
    for col in ("band", "applicants", "bads", "bad_rate"):
        b.add_column(col, justify="right" if col != "band" else "left")
    for row in bands.itertuples(index=False):
        b.add_row(
            str(row.band),
            f"{row.applicants:,}",
            f"{row.bads:,}",
            f"{row.bad_rate:.1%}" if row.bad_rate == row.bad_rate else "-",
        )
    console.print(b)

    i = Table(title="Information value by feature")
    i.add_column("feature")
    i.add_column("IV", justify="right")
    for row in iv.itertuples(index=False):
        i.add_row(row.feature, f"{row.iv:.3f}")
    console.print(i)

    # Three declined applicants, with the reasons a call centre would read out.
    declined_idx = X_test.index[declined][:3]
    if len(declined_idx):
        example = Table(title="Adverse-action reasons (declined applicants)")
        example.add_column("score", justify="right")
        example.add_column("reasons")
        reasons = adverse_reasons(scorecard, X_test.loc[declined_idx], X_test, n=3)
        for idx, why in zip(declined_idx, reasons, strict=True):
            example.add_row(
                f"{score_test[list(X_test.index).index(idx)]:.0f}",
                " | ".join(r.describe() for r in why),
            )
        console.print(example)

    return 0
