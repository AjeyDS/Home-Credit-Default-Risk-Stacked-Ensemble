# Home Credit Default Risk — Stacked Ensemble

Predicting loan-default risk on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
dataset (binary classification, scored by ROC-AUC), built end-to-end from raw multi-table
data to a stacked ensemble — with every modeling decision driven by EDA and validated by
cross-validation.

**Final validated score: 5-fold OOF ROC-AUC = `0.7916`** (single application-table LightGBM
baseline was `0.7586`).

---

## Results

| Stage | Model | OOF ROC-AUC |
|---|---|---|
| Baseline | LightGBM, application table only | 0.7586 |
| + feature engineering | 5 child tables aggregated + domain ratios | 0.7863 |
| + selection & finalize | null-importance (747→159 feats), lr 0.02 | 0.78877 |
| Best single model | CatBoost | 0.79037 |
| **Final** | **rank-stacked ensemble (LGBM + XGBoost + CatBoost + MLP)** | **0.79158** |

`+0.033 AUC` over the starting baseline, with **no hyperparameter tuning** — the gains come
from features, feature selection, and ensembling.

## Pipeline at a glance

```mermaid
flowchart TD
    APP["application_train / test"] --> CLEAN["Clean &amp; encode<br/>sentinels · category dtype · keep NaNs"]
    CHILD["bureau · previous_application<br/>POS · installments · credit_card"] --> AGG["aggregate() → one row / applicant<br/>mean · max · min · sum · counts"]
    CLEAN --> FE["+ domain ratios<br/>→ 747 features"]
    AGG --> FE
    FE --> SEL["Null-importance selection<br/>→ 159 features"]
    SEL --> BASE
    subgraph BASE["Base models · 5-fold out-of-fold"]
        direction LR
        LGB["LightGBM<br/>0.7888"]
        XGB["XGBoost<br/>0.7898"]
        CAT["CatBoost<br/>0.7904"]
        MLP["PyTorch MLP<br/>0.7726"]
    end
    BASE --> STACK["Rank-stacked<br/>LogReg meta-learner"]
    STACK --> OUT(["Final OOF ROC-AUC<br/>0.7916"])
```

## Approach

**Phase 1 — LightGBM baseline** ([`home_credit_baseline.ipynb`](home_credit_baseline.ipynb))
- **Cleaning from EDA:** detected and neutralized the `DAYS_EMPLOYED = 365243` sentinel
  (pensioners with no employment date); kept all columns and all NaNs after EDA showed
  missingness is itself predictive and high-missing features (e.g. `EXT_SOURCE_1`) are strong.
- **Encoding:** native `category` dtype for LightGBM (no one-hot, which would shatter
  high-cardinality columns into sparse features a tree can't use efficiently).
- **Multi-table feature engineering:** a reusable `aggregate()` helper collapses each of the
  5 one-to-many child tables (`bureau`, `previous_application`, `POS_CASH`, `installments`,
  `credit_card`) to one row per applicant (mean/max/min/sum + counts + category proportions).
- **Domain ratios:** payment-to-income, credit-to-goods, combined `EXT_SOURCE` mean/std/prod, etc.
- **Null-importance feature selection:** shuffle the target to measure each feature's
  importance-by-chance, keep only features that beat their own noise → **747 → 159 features
  with no loss in AUC.**

**Phase 2 — Diversity & stacking** ([`home_credit_ensemble.ipynb`](home_credit_ensemble.ipynb))
- Four diverse base models on the same 159 features via a generic `cv_oof()` runner:
  **LightGBM, XGBoost, CatBoost,** and a **PyTorch MLP** (with its own impute + rank-gauss +
  one-hot preprocessing branch, trained on Apple-Silicon MPS).
- A **logistic-regression meta-learner** stacks the out-of-fold predictions. Stacking on
  **ranks** (not raw probabilities) was necessary to align the meta-learner with the AUC
  metric — see the report for the full diagnosis.

## Repository structure

```
home_credit_baseline.ipynb   Phase 1 — cleaning, feature engineering, selection, finalize
home_credit_ensemble.ipynb   Phase 2 — XGBoost, CatBoost, PyTorch MLP, rank-stacking
REPORT_lightgbm.md           Phase 1 write-up: every choice and its rationale
REPORT_ensemble.md           Phase 2 write-up: diversity analysis + the stacking lesson
README.md
.gitignore
```

> Data files and generated artifacts (`*.csv`, `*.parquet`, `*.npy`) are **not** committed —
> download the dataset from Kaggle (see below).

## Key takeaways

- **Score comes from features, not models** — one LightGBM reached ~95% of the final result.
- **Read the data first** — sentinels and missingness carry signal that blind imputation destroys.
- **Correlation screens, cross-validation judges** — a near-zero-correlation feature
  (`CREDIT_TO_ANNUITY`) became a top-6 feature by gain.
- **Most engineered features are noise** — null-importance cut 79% of them with no AUC loss.
- **Match the meta-learner's objective to the metric** — a log-loss stacker on raw
  probabilities *lost* to a simple average; rank-stacking fixed it.
- **Diversity has limits** — a diverse-but-weaker neural net barely earned a place in the blend.

## Reproduce

```bash
# 1. install deps
pip install pandas numpy scikit-learn lightgbm xgboost catboost torch pyarrow

# 2. download the Kaggle data into the project root
#    https://www.kaggle.com/competitions/home-credit-default-risk/data
#    (application_train.csv, application_test.csv, bureau.csv, ... )

# 3. run the notebooks top-to-bottom, in order:
#    home_credit_baseline.ipynb   -> writes model_data.parquet, oof_lgb.npy, submission.csv
#    home_credit_ensemble.ipynb   -> writes submission_stack.csv (final)
```

## Tech stack

Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · CatBoost · PyTorch
