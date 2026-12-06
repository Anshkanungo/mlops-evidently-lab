# Evidently Lab: Drift Monitoring for Pantry Path's Diet Rules

A modified version of [Data Labs / Data Monitoring / Evidently AI Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI) from the MLOps course (IE 7374, Northeastern University). The original lab splits the "adult" census dataset in two by education level and shows Evidently's data drift report in Evidently Cloud. This version monitors **Pantry Path's diet rules**: the champion rules from the MLflow lab, run on **28,223 real grocery products** from Open Food Facts. Older products are compared with newer ones, and a gate decides whether the rules are still safe to serve.

## Scenario
Pantry Path checks every product it suggests against the user's diet (vegan, vegetarian, ...). The MLflow lab picked rules **v3** as the champion, scored on one fixed snapshot. But the product data keeps changing: Open Food Facts gets edited every day, and new products arrive. This lab answers three questions:

1. **Has the data changed?** Products last edited in 2025–2026 (*current*) compared with products last edited before 2025 (*reference*).
2. **Did the rules get worse on it?** Quality on each batch's held-out test rows, especially the error that hurts users: meat served to a vegetarian.
3. **Should Pantry Path keep serving v3?** A gate with an exit code, so a pipeline can act on the answer.

## What I changed from the original lab
| Original lab | This version |
|---|---|
| sklearn "adult" census data | 28,223 Open Food Facts products, the same labelled set as the MLflow lab (checked row for row) |
| Artificial split (education level) | **Real split by time**: last edited before 2025 (15,793) vs 2025–2026 (12,430) |
| `DataDriftPreset` only | `DataDriftPreset` + `DataSummaryPreset`, `ClassificationPreset` for model quality, and drift tests run per column |
| Evidently Cloud, with an API token hard-coded in the notebook | Local only: HTML reports + JSON. No account and no token |
| Look at the report | **Gate**: Evidently's drift tests plus safety checks. Exit code 1 blocks; runs in CI |
| No sanity check | **Control**: the reference batch split into random halves must show no drift (it shows 0 of 11 columns) |
| No explanation of *why* the data drifted | **Within-diet drift**: compare meat with meat and vegan with vegan, to tell "the products changed" apart from "the mix changed" |
| Evidently 0.7.0 | Evidently 0.7.23 (same API line). It needs pandas < 3 (see Lessons) |

## The data
- **Products:** the MLflow lab's eval set, built by its own script (`scripts/build_eval_set.py`, copied byte for byte) from Pantry Path's OFF snapshot (410,009 products, md5 `b80c6224…`, from the public DVC bucket). Expected diets come from OFF fields the rules never read: the vegan label, and meat/fish, milk or egg categories.
- **Time:** each product's `last_modified_t` from the snapshot. Edits before 2025-01-01 go to the reference batch, later ones to current.
- **Rules:** `src/rules/v3.py` is a byte-for-byte copy of the MLflow lab's champion. A test checks its md5 against the registry tag (`rules_file_md5 = 4533839c…` on `pantry-diet-rules` version 3, alias `champion`).
- **Columns Evidently compares** (11):

| Group | Columns | Why |
|---|---|---|
| Evidence | `ingredients_chars`, `ingredients_count`, `n_allergens`, `n_traces`, `has_allergen_tags` | What the rules read, as numbers. If these move, the rules see different inputs |
| Record metadata | `completeness`, `scans` | Context only. Both rise when a product is edited, and the batches are split by edit date, so their drift is partly built in. Left out of the gate |
| Labels | `expected_diet`, `label_source` | The mix of products |
| Outputs | `predicted_diet`, `rule` (which rule fired) | What Pantry Path would serve, and why |

## Results
### 1. The data drifted: 9 of 11 columns
![Evidently data drift report](assets/drift.png)

| Column | Drift score | Drifted? |
|---|---|---|
| `scans` | 4.83 | yes (metadata) |
| `completeness` | 1.60 | yes (metadata) |
| `label_source` | 0.39 | yes |
| `expected_diet` | 0.31 | yes |
| `rule` | 0.29 | yes |
| `predicted_diet` | 0.29 | yes |
| `n_traces` | 0.28 | yes |
| `n_allergens` | 0.19 | yes |
| `ingredients_count` | 0.13 | yes |
| `ingredients_chars` | 0.09 | no |
| `has_allergen_tags` | 0.07 | no |

Scores are Wasserstein distance (numbers, normalised by the reference's spread) and Jensen-Shannon distance (categories). Evidently's threshold is 0.1, so a column has to move a real amount, not just be "statistically different".

**Control:** the reference split into two random halves: **0 of 11** columns drifted, and the largest score was 0.03. So these tests aren't jumpy at this sample size, and the 9 drifted columns are real.

### 2. Mostly a different *mix* of products, not different products
The biggest change is what got edited. Reference is **76% meat/fish**; current is **53% vegan**:

| Diet | Reference | Current |
|---|---|---|
| non-vegetarian | 76.4% | 39.3% |
| vegan | 12.7% | 53.1% |
| vegetarian | 11.0% | 7.6% |

Comparing products **within one diet**, most evidence drift disappears:

| Compared within | Rows (ref / cur) | Evidence columns drifted |
|---|---|---|
| vegan | 1,998 / 6,598 | 1 of 5 (`ingredients_chars`, 0.106, just over 0.1) |
| non-vegetarian | 12,065 / 4,888 | 1 of 5 (`n_traces`, 0.21) |
| vegetarian | 1,730 / 944 | 3 of 5, but that's a mix effect too: eggs (median 1 ingredient) went from 12% to 39% of vegetarian products. Within milks and within eggs, the median ingredient count is unchanged |

So the "drift" mostly means *the batch holds different kinds of products*. That matters (prediction drift is real), but it isn't a sign that the rules see unfamiliar inputs. The one real within-diet change is that meat products list more traces now.

### 3. The rules did not get worse
![Evidently classification quality report](assets/quality.png)

Test rows only (rules v3 was tuned on dev, so dev scores would flatter it):

| Metric | Reference (3,074) | Current (2,408) |
|---|---|---|
| Accuracy | 95.6% | 95.2% |
| **False-safe vegetarian** (meat called vegan/vegetarian) | **3.5%** | **2.7%** |
| False-safe vegan (non-vegan called vegan) | 2.8% | 2.1% |
| False-unsafe (vegan food hidden from a vegan) | 8.5% | 6.3% |
| Recall: vegan / vegetarian / meat | 91.5% / 94.8% / 96.5% | 93.7% / 96.1% / 97.3% |
| Precision: vegetarian | 87.6% | **73.7%** |

The one drop, vegetarian precision, is a **class-mix effect, not a worse rule**. Recall for every diet held or improved. But with 3× as many vegan products, the same small rate of "vegan called vegetarian" now makes up a bigger share of everything called vegetarian (59 products vs 29). Precision depends on the mix; recall doesn't.

### 4. Gate: PASS, with two warnings
```
$ python -m src.gate
[WARN   ] warn  evidence_drift         3/5 evidence columns drifted: ingredients_count, n_allergens, n_traces
[WARN   ] warn  prediction_drift       predicted_diet mix, Jensen-Shannon distance
[PASS   ] block false_safe_vegetarian  reference 3.54% on 3074 rows, current on 2408 rows
[PASS   ] block false_safe_vegan       reference 2.77% on 3074 rows, current on 2408 rows
[PASS   ] block coverage               reference 100.00%
Gate: PASS (warnings: evidence_drift, prediction_drift)
```
- **warn** checks are drift (Evidently's tests). Drift is a reason to look, not proof of harm, so by default it doesn't fail the gate. `--fail-on-drift` makes it fail, for batches with no labels, where drift is the only signal.
- **block** checks are safety: on the test rows, false-safe rates may rise at most 1 percentage point above the reference, and coverage may drop at most 1 point.
- **Planted regression:** 27 of the 904 current test meat products (3%) changed to "vegetarian" → false-safe vegetarian 5.5% > limit 4.5% → **Gate: FAIL, exit 1**, even though the drift checks are unchanged. Drift monitoring alone would miss this.

## How the pieces fit
```
OFF snapshot (DVC) ─► scripts/build_eval_set.py ─► src/prepare.py ──► reference.parquet (edited < 2025)
                       (MLflow lab, unchanged)      + edit time        current.parquet   (edited ≥ 2025)
                                                    + features
                                                    + v3 verdicts
                                                              │
                     ┌────────────────────────────────────────┴───────────────────┐
                     ▼                                                            ▼
            src/reports.py (Evidently presets)                          src/gate.py (Evidently tests + safety)
   drift_report.html · quality_report.html ·                            PASS/FAIL, exit code, gate.json
   control_report.html · summary.json
```

## Project structure
```
evidently_lab1/
├── assets/                      # screenshots of the three HTML reports
├── data/
│   ├── golden_products.json     # 17 hand-checked products (needed to rebuild the eval set)
│   └── batches.json             # rows, dates and test metrics per batch; the parquet files are git-ignored
├── reports/
│   ├── summary.json             # drift per column (real, control, within-diet), quality, mixes
│   └── gate.json                # the gate's last result; the HTML reports are git-ignored (≈4 MB each)
├── scripts/
│   └── build_eval_set.py        # copied byte for byte from the MLflow lab
├── src/
│   ├── rules/v3.py              # champion rules, copied byte for byte (md5 checked by a test)
│   ├── predict.py               # run v3, which rule fired, metrics (MLflow lab definitions)
│   ├── prepare.py               # label, add edit time and features, predict, split by date
│   ├── monitor.py               # column roles, Evidently Dataset, drift tests -> per-column results
│   ├── reports.py               # the three HTML reports + summary.json
│   └── gate.py                  # drift warnings + safety checks -> exit code
└── tests/                       # 29 pytest tests
```

## How to run
Python 3.12 and [uv](https://docs.astral.sh/uv/).
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
# 1. the OFF snapshot from Pantry Path's public DVC bucket (31.6 MB, no key needed)
uvx --python 3.12 --from 'dvc[gs]==3.67.1' dvc get https://github.com/Anshkanungo/Pantry-Path \
    data-pipeline/data/processed/off_products.parquet --rev e1df6c4 -o data/off_products.parquet
python -m pytest -q            # 29 tests; none need the snapshot

# 2. build the batches, the reports and the gate (about 20 seconds)
python -m src.prepare          # -> data/reference.parquet, data/current.parquet, data/batches.json
python -m src.reports          # -> reports/*.html, reports/summary.json
python -m src.gate             # exit 0 = PASS; add --fail-on-drift to fail on drift too
open reports/drift_report.html # quality_report.html, control_report.html
```

## Verification (2026-12-06)
| Check | Result |
|---|---|
| Tests | 29/29 (Python 3.12.15, Evidently 0.7.23, pandas 2.3.3, pytest 9.2.0). The deprecation warnings pytest prints all come from inside Evidently and its dependencies (numpy, litestar) |
| Same products as the MLflow lab | The 28,223 rows equal `mlflow_lab1/data/off_eval.parquet` on barcode, split, name, label, source and ingredients (`DataFrame.equals` → True) |
| Same rules as the champion | `src/rules/v3.py` md5 `4533839c…` = registry tag `rules_file_md5` on `pantry-diet-rules@champion` (version 3) |
| Same scores as the MLflow lab | Test accuracy over both batches 95.5% = the MLflow lab's v3 test accuracy |
| Snapshot provenance | `dvc get` @ `e1df6c4` → md5 `b80c6224…` = the DVC pointer |
| Control has no drift | 0 of 11 columns; largest score 0.03 |
| Gate catches what it should | Synthetic tests: no change → PASS with no warnings; evidence drift → warning (FAIL with `--fail-on-drift`); 5% meat → vegetarian → FAIL; 6.7% unknown → FAIL on coverage; label mix shift only → prediction drift warning, PASS; no labels → safety skipped. Real data: planted 3% regression → FAIL, exit 1; `--fail-on-drift` on the real batch → exit 1 |
| Reports render | All three HTML files opened in headless Chrome (screenshots in `assets/`) |
| Fresh copy | Committed files only + new venv + snapshot from `dvc get` → same batches, same summary, same gate result, 29/29 tests |

## Lessons
- **Drift ≠ degradation.** 9 of 11 columns drifted, yet every safety metric improved. A gate that blocked on drift alone would have stopped good rules, and one that only watched drift would miss the planted regression (no input changed). You need both, and labels decide.
- **Check what the drift is made of.** Comparing within each diet showed the drift is mostly a change of mix, not new kinds of products. Without that step, "82% of columns drifted" sounds like an emergency.
- **Precision moves with the class mix; recall doesn't.** Vegetarian precision fell 14 points while every recall held. The rule didn't change; the share of vegan products tripled.
- **Leave out columns the split creates.** Splitting by edit date makes `completeness` and `scans` drift by construction (editing raises completeness). They stay in the report as context but don't count in the gate.
- **A control run is cheap and settles "is the test too jumpy?"** Random halves of the same batch: 0 drifted columns.
- **Evidently 0.7.23 breaks on pandas 3** (`ImportError: infer_dtype_from_object`). Pinned `pandas<3`, with the reason next to the pin in `requirements.in`.
- **Don't run notebooks with credentials in them.** The course notebook includes an Evidently Cloud token; local HTML needs no account.

## Limitations
- **Labels come from OFF categories and labels**, not hand checks (same as the MLflow lab). Errors in them count against the rules.
- **The batches are "last edited", not "created".** A product added in 2018 but edited in 2025 counts as current. The snapshot has no creation date.
- **Coverage is always 100% here:** the eval set keeps only products with English ingredient text, so the `coverage` check is only exercised by the synthetic test.
- **One snapshot.** Both batches come from the same snapshot. True production monitoring would compare each new snapshot with the last one, on a schedule (e.g. a GitHub Actions cron job running `src.gate`).
- **Safety needs labels.** New products without OFF labels can only be checked for drift (`--fail-on-drift`).
