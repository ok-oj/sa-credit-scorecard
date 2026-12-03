# sa-credit-scorecard

An **application scorecard for retail credit**, built the way a bank's credit
model development team builds one: weight-of-evidence binning, a logistic
scorecard scaled to points, Gini/KS validation, PSI monitoring, and
adverse-action reason codes for declined applicants.

Not a "predict loan default with XGBoost" notebook. The point is the framework
around the model — the parts that get a scorecard through model risk, credit
committee, and a regulator.

[![ci](https://github.com/ok-oj/sa-credit-scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/ok-oj/sa-credit-scorecard/actions/workflows/ci.yml)

## Results (holdout, 9,506 applications)

| metric | development | holdout |
|---|---|---|
| AUC | 0.818 | 0.818 |
| **Gini** | 0.636 | 0.636 |
| **KS** | 0.477 | 0.480 |
| PR AUC | 0.651 | 0.653 |
| Brier | 0.118 | 0.118 |

Score bands, holdout — the table a credit committee actually reads:

| band | applicants | bad rate |
|---|---|---|
| [419, 531) | 1,887 | 60.6% |
| [531, 558) | 1,842 | 21.9% |
| [558, 579) | 1,891 | 12.7% |
| [579, 601) | 1,960 | 9.3% |
| [601, inf) | 1,926 | 4.0% |

At a 560 cut-off: 58.6% approved, with a 40.1% bad rate inside the declined
group — the score separates a 21.5% default population into 4% and 60% bands.

```
uv run sa-credit-scorecard
```

## What makes this a scorecard and not a classifier

**WOE binning with monotonicity.** Each numeric variable is quantile-binned,
then adjacent bins are merged until the weight of evidence is monotone in the
variable. A bank cannot deploy a scorecard where a higher debt-to-income ratio
somehow scores better in one band; the merge is what prevents it, and
`binning.py` implements it from scratch rather than importing toad/optbinning.

**Points, not probabilities.** The model is a logistic regression on WOE
values, converted to a points scale:

```
factor = PDO / ln(2)
offset = base_score - factor * ln(base_odds)
score  = offset + factor * ln(odds_good)
```

Defaults: 600 at 20:1 good:bad odds, 20 points to double the odds. The test
suite asserts that doubling the odds adds exactly one PDO and that points sum
back to the total score.

**Gini and KS, not just AUC.** AUC of 0.818 is Gini 0.636 and KS 0.480. Model
validation reports quote the latter two, and a sign error in Gini (treating
"high score" as "high risk") is a classic way to ship a backwards scorecard —
so it has a dedicated test.

**Adverse-action reason codes.** For a declined applicant the scorecard names
the three characteristics that cost the most points, in language a call centre
can read out:

```
loan_percent_income = [0.30, inf) (14 pts)
cb_person_default_on_file = Y (36 pts)
person_home_ownership = RENT (49 pts)
```

Under South Africa's National Credit Act a lender must give a declined
applicant reasons, so this is not a nice-to-have — it is the deliverable.

**Leakage removed on purpose.** `loan_grade` (the lender's own risk grade) and
`loan_int_rate` (priced *from* the risk assessment) are dropped. Keeping them
would push AUC well past 0.9 and produce a model that only works on applicants
who have already been decided on.

## Quick start

```bash
uv sync
uv run python -m sa_credit_scorecard.fetch_data     # needs ~/.kaggle/kaggle.json
uv run sa-credit-scorecard                          # validate + print scorecard
uv run sa-credit-scorecard --json
uv run sa-credit-scorecard --cutoff 580 --write-points reports/points.csv
```

Information value, holdout:

| feature | IV |
|---|---|
| loan_percent_income | 0.869 |
| person_income | 0.462 |
| person_home_ownership | 0.376 |
| cb_person_default_on_file | 0.172 |
| loan_intent | 0.097 |

## Layout

```
src/sa_credit_scorecard/
  data.py       load + clean, leakage columns dropped, implausible ages clipped
  binning.py    quantile bins, thin-bin merge, monotonic WOE merge, IV
  scorecard.py  WoeEncoder, Scorecard, points scaling, points table
  metrics.py    Gini, KS, PSI, score bands
  reasons.py    adverse-action reason codes
  cli.py        fit / validate / print, --json, --write-points
tests/          52 tests; synthetic book, no dataset required
```

## Limitations (read before quoting any number)

1. **The dataset is US consumer loans, not a South African book.** No SA bank's
   application data is public. What transfers is the method — WOE, monotonic
   binning, points scaling, Gini/KS, PSI, reason codes. The *numbers* do not
   transfer.
2. **No out-of-time sample.** The dataset is a single cross-section, so PSI here
   compares development against a random holdout and reads 0.001. That is a
   sanity check, not a stability test. A real PSI needs last quarter's
   applications scored with today's scorecard.
3. **IV of 0.87 for loan_percent_income is unusually high.** In a real book,
   that would trigger a leakage review: check the variable's definition, its
   capture date versus the decision date, and whether it embeds repayment
   behaviour.
4. **No reject inference.** The model is built on approved loans only, which is
   the population a bank actually sees, but it means the scorecard has never
   been tested on the applicants who were declined.
5. **No bureau, affordability, or NCA assessment.** A production SA scorecard
   sits inside an affordability calculation (income, expenses, existing
   obligations) and a bureau pull; those inputs are absent here.

## Development

```bash
uv run pytest                              # 52 tests
uv run ruff check . && uv run mypy src     # lint + strict types
```

The suite runs without the dataset: `tests/conftest.py` generates an
application book where default risk rises with `loan_percent_income`, plus the
dirt the real file contains (age 144, employment length 123, missing income).
`tests/test_binning_regression.py` pins two bugs found by running on real data:
a quantile cut at the feature minimum creating an empty bin with a spurious IV,
and ratio features labelling every bin `[0, 0)`.
