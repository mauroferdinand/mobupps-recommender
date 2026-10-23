# MobUpps — Recommendation Modeling and Experimentation

**Senior Data Scientist take-home assignment**  
**Approach:** Confidence-weighted item–item collaborative filtering for implicit app engagement.

## Overview

Given a `user_id`, the recommender returns a ranked list of `N` apps the user is likely to engage with next. This submission prioritizes explicit modeling assumptions, reproducible offline evaluation, and defensible decisions over hyperparameter tuning.

The solution uses confirmed engagement signals from event logs, confidence-weighted item similarities, co-occurrence shrinkage, and a popularity fallback for users without positive training history. Recommendations are limited to active apps compatible with the user's known platform. Previously engaged apps remain eligible because the task includes repeat engagement.

**Main finding:** On our held-out positive-engagement evaluation, a simple popularity baseline outperforms the personalized model on Recall@10 and NDCG@10. The personalized model has substantially broader catalog coverage. We do **not** interpret these offline results as evidence for production rollout. See [ANALYSIS.md](ANALYSIS.md) for the required five-part reasoning.

## Repository structure

```text
.
├── data/                       # Reviewer-provided CSVs (not committed)
│   ├── users.csv
│   ├── apps.csv
│   └── interactions.csv
├── scripts/
│   ├── __init__.py
│   ├── eda.py                  # Read-only data audit and figures
│   ├── build_signals.py        # Training signals and held-out positives
│   ├── run_model.py            # Train model and print recommendations
│   ├── evaluate_models.py      # Baseline and model evaluation
│   └── run_pipeline.py         # End-to-end workflow entry point
├── src/
│   ├── __init__.py
│   └── recommender.py          # ItemItemRecommender
├── sql/
│   ├── 01_training_events.sql
│   └── 02_positive_user_app.sql
├── tests/
│   └── test_recommender.py     # Synthetic-data model tests
├── reports/                    # Generated outputs (not required in Git)
├── ANALYSIS.md
├── requirements.txt
└── README.md
```

## Requirements and data

### Reference environment

The project was developed and run locally with these versions (reported from the author's environment):

| Component | Version |
| --- | --- |
| Python | **3.14.2** |
| NumPy | **2.4.1** |
| Pandas | **3.0.0** |
| SciPy | **1.17.0** |
| Matplotlib | **3.10.8** |
| pytest | **9.1.1** |

The supplied `requirements.txt` pins these five direct dependencies. Python **3.14.2** is the reference interpreter; compatibility with other Python versions is not claimed or tested here. From the repository root, create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux alternative: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The repository includes `requirements.txt` for NumPy, Pandas, SciPy, Matplotlib, and pytest. Install from that file rather than separately installing libraries. Validate the active environment with:

```bash
python --version
python -m pip check
python -m pip show numpy pandas scipy matplotlib pytest
```

For Windows users, use PowerShell or Command Prompt with the same `python -m` commands. If PowerShell blocks activation, run `.venv\Scripts\python.exe -m pip install -r requirements.txt` and use that interpreter for subsequent commands instead of changing system-wide execution policies.

Place the three **unmodified** MobUpps CSV files under `data/`. These files are intentionally excluded from version control. Commands below assume they are run from the **repository root**, not from `scripts/`.

## One-command end-to-end pipeline (recommended)

From the **repository root**, run:

```bash
python -m scripts.run_pipeline --data-dir data --output-dir reports
```

The orchestrator (`scripts/run_pipeline.py`) runs these existing modules in sequence:

1. **EDA** — `scripts.eda`: validates and summarizes the source tables and exports plots and audit files.
2. **Signals** — `scripts.build_signals`: constructs train-only positive user–app aggregates and held-out positives for inspection.
3. **Sample inference** — `scripts.run_model`: fits `ItemItemRecommender` on the saved positive aggregates and prints a ranked recommendation list.
4. **Evaluation** — `scripts.evaluate_models`: independently builds its evaluation splits, trains the recommender and popularity baseline under the same protocol, and exports metrics.

**Important:** The evaluation does not reuse the exported training pairs as its test labels; it rebuilds the train/test sets from the input events. No model is deployed or served. The orchestrator stops on a failed stage (`subprocess.run(..., check=True)`).

Optional arguments:

```bash
# Skip the EDA stage
python -m scripts.run_pipeline --data-dir data --output-dir reports --skip-eda

# Skip evaluation (useful for checking data preparation and inference)
python -m scripts.run_pipeline --data-dir data --output-dir reports --skip-evaluation

# Produce five recommendations for a particular user
python -m scripts.run_pipeline --data-dir data --output-dir reports --user-id u_000000 --n 5
```

The pipeline requires all five Python modules under `scripts/`, **including `scripts/build_signals.py`**, plus `src/recommender.py`. No dataset is bundled in the repository. Verify that the local `build_signals.py` exports `EVENT_WEIGHTS`, `prepare_positive_interactions`, and `split_per_user`, as required by `evaluate_models.py`.

### Expected output folders

```text
reports/
├── eda/           # figures, diagnostic tables, summary.json
├── signals/       # positive_user_app.csv, test_positive_pairs.csv, summary.json
└── evaluation/    # metrics.json and per-user metrics
```

These files are generated artifacts and need not be committed. **Reproducibility check:** run the command on a clean environment with reviewer-supplied data before submission. Syntax validation of the orchestration script alone does not guarantee the complete workflow runs in your checkout.

## Run each stage independently (optional)

### 1. Audit the data and generate EDA charts

```bash
python -m scripts.eda --data-dir data --output-dir reports/eda
```

Generated outputs include `reports/eda/figures/`, `reports/eda/tables/`, and `reports/eda/summary.json`. The source CSVs are not overwritten.

### 2. Build positive user–app training signals

```bash
python -m scripts.build_signals --data-dir data --output-dir reports/signals
```

Outputs:

- `reports/signals/positive_user_app.csv`: one positive training row per user–app pair, with a confidence score.
- `reports/signals/test_positive_pairs.csv`: held-out positive user–app pairs for inspection.
- `reports/signals/summary.json`: record counts and preparation assumptions.

### 3. Fit the recommender and request 10 apps

```bash
python -m scripts.run_model --data-dir data --signals reports/signals/positive_user_app.csv --user-id u_000000 --n 10
```

`run_model.py` loads the generated training signals and user/app metadata, fits `ItemItemRecommender`, and prints ranked app IDs. Replace `u_000000` with an existing user ID, or omit `--user-id` to use the first user in the supplied catalog.

### 4. Run the offline evaluation

```bash
python -m scripts.evaluate_models --data-dir data --output-dir reports/evaluation
```

This script independently reconstructs the split and signals for each evaluation setting; it does **not** require the Step 2/3 output files. It evaluates both models under matching candidate eligibility and relevance definitions, then writes `reports/evaluation/metrics.json` and per-user metric CSV files.

## Modeling and signal definition

The binary positive label is defined by at least one of:

| Event | Training weight |
| --- | ---: |
| `af_install` | 3 |
| `af_open` | 2 |
| `af_complete_registration` | 4 |
| `af_level_achieved` | 4 |
| `af_purchase` | 5 |

`af_view` and `af_click` alone are not confirmed positives; absence of engagement is **unlabeled**, not a proven negative. Within training data, event weights are summed per user–app pair, and confidence is calculated as:

```text
confidence = 1 + log(1 + sum(event_weights))
```

The model uses weighted cosine item similarity with support-based shrinkage and retains each item's strongest neighbors. Parameters in the reported evaluation: `shrinkage=20` and `top_k_neighbors=50`; these were not tuned against the test set.

The model exposes the required interface:

```python
from src.recommender import ItemItemRecommender

model = ItemItemRecommender(users_df=users_df, apps_df=apps_df)
model.fit(train_df)
recommendations: list[str] = model.recommend(user_id="u_000000", n=10)
```

Here `train_df` can be the generated positive-signals DataFrame. Unknown users are handled through a popularity fallback rather than an exception.

## Model behavior and edge cases

| Situation | Actual behavior |
| --- | --- |
| Known user with positive history | Ranks apps using confidence-weighted item-item similarity; zero-score candidates are backfilled with a popularity-based score. |
| Unknown user / no positive training history | Returns popularity-ranked eligible apps, **not personalized** recommendations. |
| New or unobserved app | Without co-engagement, the item has no useful collaborative signal; it may appear only through fallback, depending on catalog and ranking. |
| Paused or blocked app | Excluded when the catalog contains a `status` field marking it non-active. |
| Known user platform | Restricts results by app `platform` where available. Unknown user IDs cannot receive platform-specific filtering. |
| Previously engaged app | Remains eligible; re-engagement is part of the target. |
| Unknown user–app pair | Treated as unobserved feedback, not a verified rejection. |
| Ranking | Stable for unchanged inputs/model; app ID breaks score ties. |
| `n <= 0` | Returns an empty list. If fewer eligible apps exist than `n`, returns fewer. |
| Recommendation before `fit()` | Raises a `RuntimeError` with guidance to fit first. |

The `fit(train_df)` method accepts either training interaction events (`user_id`, `app_id`, `event_name`) or pre-aggregated positive signals (`user_id`, `app_id`, `confidence`). It does **not** infer an explicit negative label. Catalog and user metadata are optional to the class but necessary to apply the corresponding eligibility rules.

## Automated tests

The synthetic-data test suite verifies interface compatibility, cold-start behavior, filtering, uniqueness, repeatability, input validation, and edge cases. The source datasets are **not** needed for unit tests.

```bash
python -m pytest tests/test_recommender.py -v
# Or run all available tests:
python -m pytest -q
```

The test suite passed **14 tests** during development against the locally available model implementation. Test counts and results should be reconfirmed after any code change. Passing unit tests does not establish correct ranking quality or guarantee that the full pipeline works with newly mounted data. Run the full pipeline and compare the generated metrics before submission.

## Evaluation protocol and results

The evaluation compares the item-based recommender against a popularity baseline based on the number of distinct positively engaged training users per app. Both use the **same** split, positive-label definition, candidate eligibility constraints, and macro-averaged user metrics. Only active, platform-compatible apps count as eligible candidates; repeat positive engagements are retained.

| Split / metric | Popularity baseline | Item–item CF |
| --- | ---: | ---: |
| Per-user chronological Recall@10 | **0.1859** | 0.1603 |
| Per-user chronological NDCG@10 | **0.1273** | 0.1111 |
| Per-user catalog coverage@10 | 5.28% | **82.32%** |
| Per-user distinct recommended apps | 20 | **312** |
| Global chronological Recall@10 | **0.1884** | 0.1605 |
| Global chronological NDCG@10 | **0.1287** | 0.1104 |

The per-user evaluation includes 6,270 users with at least one eligible positive test pair. Exact machine-readable results and methodology are written to `reports/evaluation/metrics.json` when the evaluation is run.

### What these results do—and do not—show

- **Popularity wins on offline relevance metrics**, while item-based CF provides broader catalog coverage. Coverage alone does not establish user or business lift.
- The per-user chronological split can use later events from other users to predict earlier test periods; the global cutoff is a temporal robustness check.
- The evaluation measures **held-out confirmed-positive user–app pairs**, not every logged view/click. It intentionally differs from the original MobUpps evaluation harness; results from the two protocols must not be compared as if they measure the same labels.
- Exposure bias, repeated interactions, and historical app availability can affect offline validity. Offline Recall@10/NDCG@10 do not measure incremental installs, user retention, or revenue.
- The present recommendation is **no production rollout based solely on these numbers**. The proposed online A/B test is conditional and has not been run.

## Data quality

The EDA documents exact duplicate events, orphan user/app references, platform inconsistencies, questionable durations, and temporal anomalies. In the modeling pipeline, exact duplicate rows and events without valid references/timestamps are excluded; other anomalies are flagged or treated conservatively rather than blindly removed. Mixed-precision timestamps are parsed using Pandas `format="mixed"`.

See the generated EDA figures and summary for counts and diagnostic plots. Raw CSVs remain unchanged.

## SQL reference

`sql/01_training_events.sql` illustrates referential validation, deduplication, and a per-user chronological training split. `sql/02_positive_user_app.sql` illustrates warehouse-side event weighting and confidence aggregation. Queries use **PostgreSQL** syntax and assume appropriately typed warehouse tables. They are reference SQL and were **not executed** against a PostgreSQL instance; the reported evaluation comes from Python over the supplied CSVs.

## Written analysis

[ANALYSIS.md](ANALYSIS.md) answers the five required questions in the requested order: target/signals, chosen and rejected model, critique of evaluation, two predictive hyperparameter arguments, and a conditional online A/B-test design.

## Repository hygiene and delivery

The assignment requires a **private GitHub or GitLab repository** shared with `shlomit@mobupps.com`. Keep raw source data and generated user-level outputs outside version control. A suitable `.gitignore` is:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.vscode/
data/*.csv
reports/
```

Optionally create `data/.gitkeep` to preserve the empty directory when cloning. Do not commit real user interactions or any generated per-user evaluation CSV files. The reviewer should mount the three original datasets under `data/` as explained above. Keep only the source code, SQL, tests, dependency file, and Markdown documentation in Git.

## Reproducibility and scope

- No paid APIs, HTTP service, Docker image, or frontend is required or provided.
- No raw dataset should be committed to the private Git repository.
- Run the commands from the project root using a single Python environment. The end-to-end pipeline is a convenience entry point; the stage-level commands remain available for debugging.
- The model and evaluator are runnable scripts; notebooks are not required.
- The project documents observed limitations rather than claiming an unmeasured production benefit.

**Submission:** private GitHub repository with reviewer access as specified in the assignment brief.

## Pre-submission checklist

- [ ] `scripts/build_signals.py` exists and exposes the functions imported by the evaluator.
- [ ] `python -m pytest tests/test_recommender.py -v` passes in the final environment.
- [ ] `python -m scripts.run_pipeline --data-dir data --output-dir reports` finishes without errors.
- [ ] `reports/evaluation/metrics.json` agrees with the numbers in this README and [ANALYSIS.md](ANALYSIS.md), or the documents are updated.
- [ ] `python --version` reports the documented reference Python interpreter or any deviation is disclosed.
- [ ] `python -m pip check` reports no dependency conflicts.
- [ ] Source CSVs and derived user-level data are not committed.
- [ ] `sql/` contains both reference queries, and reviewer access to the private repository is granted.
