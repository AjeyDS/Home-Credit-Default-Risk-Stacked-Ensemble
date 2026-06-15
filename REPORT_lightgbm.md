# Home Credit Default Risk — LightGBM Baseline Report

**Notebook:** `home_credit_baseline.ipynb`  ·  **Final model:** single LightGBM, 159 features
**Validated score:** 5-fold OOF ROC-AUC = **0.78877**  (from a 0.7586 application-only start)

---

## 1. Objective

Predict the probability that a loan applicant defaults (binary `TARGET`, scored by
ROC-AUC). This was built as a *learn-while-building* project, so the guiding rule was:
**derive every decision from our own EDA** and validate it with cross-validation. The point
was to learn to read the data and justify each choice from evidence, not to copy a recipe.

## 2. Data

Eight CSVs. One main table (`application_{train,test}`, one row per applicant) plus six
one-to-many child tables (`bureau`, `bureau_balance`, `previous_application`,
`POS_CASH_balance`, `installments_payments`, `credit_card_balance`), linked by
`SK_ID_CURR`. The target is imbalanced: **8.07% defaults**.

## 3. Methodology principles

- **EDA-first / anti-hindsight** — look at the data, let it dictate the choice.
- **Honest CV is the only judge** — 5-fold stratified out-of-fold (OOF) AUC. Not
  correlation, not training fit, not assumptions.
- **Thin but technically strong** — simplest approach that is still current best practice.
- **Verify on real data before committing code** — caught two real bugs (§8).

## 4. Validation strategy

5-fold **StratifiedKFold**. Each training row is predicted once by a model that never
trained on it → OOF predictions; AUC over those is the trusted number. Test predictions
are averaged across the 5 folds (a mini-ensemble). Early stopping on fold AUC auto-selects
the tree count.

- **Why AUC:** it's the competition metric; it scores *ranking* (threshold-free); and it's
  imbalance-proof — a "predict everyone repays" model gets 92% accuracy but 0.5 AUC.
- **Why stratified:** preserves the 8% rate in every fold, so the estimate is stable.

## 5. Pipeline — step by step (what · choice · why)

### Phase 1 — Load & clean
- **Stack train + test into one frame**, transform once, split back at the end.
  *Why:* guarantees identical preprocessing/encoding across train and test (no drift).
- **Fixed the `DAYS_EMPLOYED = 365243` sentinel** → NaN (kept a `DAYS_EMPLOYED_ANOM` flag).
  *Why:* EDA found this impossible "+1000 year" value in 55k rows, almost all **Pensioners** —
  a sentinel for "no employment date." Left in, it poisons every split on the column;
  fixed, the column became a top-5 feature.
- **Kept all columns, imputed nothing.** *Why:* EDA showed (a) missingness is predictive
  (missing `EXT_SOURCE_1` defaults 8.5% vs 7.5% present) and (b) mostly-missing features are
  strong (`EXT_SOURCE_1` |corr| 0.155 on present rows). LightGBM consumes NaN natively, so
  the Phase-1 PDF's "drop >40% missing" rule would have deleted a top-4 feature for nothing.

### Phase 2 — Encode categoricals
- **16 text columns → `category` dtype** (no one-hot). *Why:* LightGBM groups categories
  optimally in a single split; one-hot would shatter `ORGANIZATION_TYPE` (58 values) into 58
  sparse columns the tree must wade through. Confirmed: `ORGANIZATION_TYPE` became the #3
  feature. Encoding on the *combined* frame keeps train/test codes consistent.

### Phase 3 — Aggregate the one-to-many history tables
- A reusable `aggregate()` helper collapses each child table to one row per `SK_ID_CURR`
  and LEFT-merges it on. All five tables carry `SK_ID_CURR`, so each is one call.
  - real numerics → `mean/max/min/sum`; one-hot flags → `sum` (count) + `mean` (proportion).
    *Why match aggs to type:* min/max of a 0/1 flag is near-constant noise.
  - `<PREFIX>_COUNT` = depth of history.
  - `how='left'` keeps applicants with no history (NaN = signal).
  - **365243 sentinels neutralized** in 5 `previous_application` DAYS_ columns (same trick
    as `DAYS_EMPLOYED`; `DAYS_FIRST_DRAWING` had it in 934k rows).
  - A per-table `assert` guards against merge fan-out (row count must never change).

### Phase 4 — Domain ratio features
- Nine ratios encoding lending logic the tree would otherwise approximate with a staircase
  of splits: `CREDIT_TO_ANNUITY`, `ANNUITY_TO_INCOME`, `CREDIT_TO_INCOME`,
  `CREDIT_TO_GOODS`, `EMPLOYED_TO_BIRTH`, `INCOME_PER_PERSON`, and
  `EXT_SOURCES_{MEAN,STD,PROD}`. *Why:* a ratio captures a relationship in one split.
  - **Key lesson:** correlation is a *screen*, not the verdict. `CREDIT_TO_ANNUITY` had near-zero
    linear correlation (0.032) yet became a **top-6 feature by gain** — the tree exploits a
    threshold/interaction Pearson is blind to. So we added all nine and let CV decide.
  - `EXT_SOURCES_MEAN` (corr 0.222) became the **#1 feature**, beating all three raw sources —
    combination > parts.

### Phase 5 — Null-importance feature selection
- *Problem:* raw importance can be earned by luck; with 747 features many score on noise.
- *Method:* shuffle `TARGET` (kills any real signal), retrain 30×, record each feature's
  importance-by-chance (its **null distribution**). Keep a feature only if its real
  importance beats the 75th percentile of its own noise. Then **validate with CV**.
- *Result:* **747 → 159 features and OOF AUC went UP (0.7863 → 0.7867)** — ~590 features were
  actively adding noise. Smaller, faster, less overfit, slightly more accurate.

### Phase 6 — Finalize
- Locked the 159 features, lowered learning rate 0.05 → **0.02** (more, smaller trees).
- **OOF AUC 0.7867 → 0.78877.**
- Saved `selected_features.json`, `oof_lgb.npy`, `test_lgb.npy`, `submission.csv`,
  `model_data.parquet`.

## 6. Results — the journey

| Stage | Features | OOF AUC | Δ |
|---|---|---|---|
| application only | 121 | 0.7586 | — |
| + bureau | 216 | 0.7663 | +0.0077 |
| + previous_application | 579 | 0.7782 | +0.0119 |
| + POS / installments / credit_card | 738 | 0.7834 | +0.0052 |
| + domain ratios | 747 | 0.7863 | +0.0029 |
| null-importance selection | 159 | 0.7867 | +0.0004 |
| **finalize (lr 0.02)** | 159 | **0.78877** | +0.0021 |

**+0.030 AUC total, zero hyperparameter tuning** — all from features and selection.

## 7. What the model learned (top features)

`EXT_SOURCES_MEAN` (engineered) ≫ `ORGANIZATION_TYPE`, `EXT_SOURCES_PROD`, the three raw
`EXT_SOURCE`s, `CREDIT_TO_ANNUITY`, `CREDIT_TO_GOODS`, then behavioral signals:
`PREV_NAME_CONTRACT_STATUS_REFUSED_MEAN` (past Home-Credit rejection rate),
`POS_SK_DPD_DEF_MEAN` (past delinquency), `CC_CNT_DRAWINGS_ATM_CURRENT_MEAN` (cash advances),
`INST_AMT_PAYMENT_*`. The biggest jumps came from **behavioral history** and **smart
combinations**, not from raw aggregate volume.

## 8. Engineering issues hit & fixed

1. **`get_dummies` returns `bool` in modern pandas** → `min/max` on bool produced `object`
   columns that LightGBM rejects. Fix: `dtype='int8'` + type-matched aggregations.
2. **JSON-special chars in feature names** (`"Spouse, partner"`, `"Cash Street: high"`) →
   LightGBM rejects `,`/`:` in names. Fix: regex-sanitize generated names.

*Lesson:* the danger usually isn't your logic — it's the **values flowing through it**
(library defaults, category text). Validate dtypes and assert invariants.

## 9. Key lessons

- Score comes from **features, not the model** (no tuning needed to reach 0.789).
- **Missingness and sentinels are information** — read them, don't blindly drop/impute.
- **One-hot is wrong for trees, right for linear/NN models** — match encoding to the model.
- **Correlation screens; CV judges.** Low linear-corr features can be top tree features.
- **Most features are noise** — null-importance selection improved the model while cutting 79%.

## 10. Artifacts produced

| File | Contents |
|---|---|
| `home_credit_baseline.ipynb` | full pipeline |
| `selected_features.json` | the 159 chosen features |
| `oof_lgb.npy`, `test_lgb.npy` | LightGBM OOF + test preds (ensemble fuel) |
| `model_data.parquet` | model-ready frame (159 feats + meta) for the next notebook |
| `submission.csv` | Kaggle submission |

## 11. Next steps (separate notebook)

Model **diversity → stacking**: add XGBoost, CatBoost, and a PyTorch MLP on the same 159
features, then a Logistic-Regression meta-learner over their OOF predictions. Expectation:
each model ~0.785–0.789 solo, the **stack ~0.790–0.792** — the gain comes from combining
models that make uncorrelated errors.
