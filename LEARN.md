# How to read this repo

Prerequisites: loading a CSV in pandas, a train/test split, and what AUC means.
If those are new, spend an afternoon with the pandas "10 minutes" guide and the
scikit-learn getting-started page first; everything below builds on them.

This file is the order to read *this* repo in, not all of it at once.

Total first pass: about three hours. Do not try to understand every line.

## 0. Run it before reading it (10 min)

```bash
uv sync
uv run python -m sa_credit_scorecard.fetch_data
uv run sa-credit-scorecard
```

Read the output, not the code. You should see a metrics table, score bands, and
three declined applicants with reasons. Everything in the repo exists to produce
that output. Keep it on screen while you read.

## 1. `data.py` — what goes in (30 min)

Start here. It is the simplest file and the most important decisions are in it.

Questions to answer as you read:
- Which columns are dropped, and why? (the docstring answers it — `loan_grade`
  and `loan_int_rate` both encode the lender's own decision)
- What does `load_credit_risk` return, and why a dataclass instead of a bare
  DataFrame?
- Where does the clipping of `person_age` happen, and what would break without it?

Skip: the `from __future__ import annotations` line, the typing on the dataclass.
Type hints are there for the editor and mypy; they are not the algorithm.

## 2. `binning.py` — the heart of a scorecard (60 min)

This is the hardest file and the one that makes this a scorecard rather than a
classifier. Read the functions in this order:

1. `_woe_iv` — the two formulas. Everything else is bookkeeping around them.
2. `woe_bins` — quantile cuts, then `_merge_thin`, then `_monotonic_merge`.
3. `_monotonic_merge` — why merging is needed: a bank cannot deploy a variable
   whose risk ordering is not monotone.
4. `woe_categories` — the same idea for text columns.

Check yourself: pick one bin from the points table in
`reports/scorecard_points.csv` and verify its WOE by hand from its `bad_rate`.

## 3. `scorecard.py` — from log-odds to points (45 min)

Read `ScoreScale` first (five lines of algebra), then `WoeEncoder.fit` and
`transform`, then `fit_scorecard`. `points_table()` is what a bank actually
publishes: every bin, its WOE, its points.

Check yourself: with `base_score=600`, `base_odds=20`, `pdo=20`, what score
corresponds to 40:1 odds? Work it out, then check against the test.

## 4. `metrics.py` — Gini, KS, PSI (30 min)

Three small functions. Note the negative sign in `gini()`: the score falls as
risk rises, so AUC uses `-score`. Getting that wrong produces a negative Gini on
a working model — that is why there is a test for it.

## 5. `reasons.py` — the NCA requirement (20 min)

Read `adverse_reasons`. The interesting decision is comparing each applicant's
points to the *population average* rather than ranking raw points.

## 6. `cli.py` — the glue (20 min, optional on first pass)

Read it last. It parses arguments, calls the functions above, and prints tables.
Skip `_print_*` helpers; they are formatting.

## 7. The tests are documentation (30 min)

`tests/test_scorecard.py` and `tests/test_binning_regression.py` state, in code,
what must be true. The regression file is worth reading closely: both tests
describe bugs found by running on real data — an empty bin inflating IV, and
ratio features labelled `[0, 0)`.

## Then what

- Change `n_bins` from 8 to 12 and re-run. Look at the points table: what
  happened to the bins?
- Add a feature (e.g. `person_age` grouped into bands). Re-run. Did Gini move?
- Look up any concept you are still guessing at in the official pandas and
  scikit-learn user guides, then come back to the code.

## What to ignore on a first pass

- The `from __future__` imports and typing syntax.
- pandas idioms like `.loc`, `astype`, and chained indexing — look them up when
  they block you, not before.
- `pyproject.toml` beyond the dependencies list.
