# Home Credit Default Risk — Ensemble & Stacking Report

**Notebook:** `home_credit_ensemble.ipynb`  ·  **Phase 2** (follows `REPORT_lightgbm.md`)
**Final model:** rank-stacked ensemble of 4 base models  ·  **OOF ROC-AUC = 0.79158**
**Final submission:** `submission_stack.csv`

---

## 1. Objective

Phase 1 produced a single LightGBM at 0.78877 (OOF). Phase 2 asks: can a **diverse set of
models, combined**, beat the best single one? Combining diverse models is a standard way to
squeeze the last bit of performance out of tabular problems. The goal here is the
*thin-but-strong* version — three more model families + one meta-learner — and, just as
importantly, the **reasoning** about when ensembling helps and when it doesn't.

## 2. Handoff from Phase 1

The baseline notebook saved a clean checkpoint so this notebook doesn't rebuild features:
`model_data.parquet` (159 selected features + meta), `selected_features.json`, and
LightGBM's `oof_lgb.npy` / `test_lgb.npy`. Every model here trains on the **same 159
features** and the **same `StratifiedKFold(seed=42)`**, so all OOF arrays are aligned
row-for-row — the precondition for stacking.

## 3. The `cv_oof()` abstraction

One generic runner executes any model through the identical 5-fold OOF loop and saves its
`oof_*` / `test_*` arrays. Each model supplies a `fit_predict(X_tr, y_tr, X_val, y_val,
X_test)` closure, so model-specific quirks (early stopping, categorical handling, scaling)
stay local while the CV plumbing is shared.

## 4. Base models

| Model | Solo OOF AUC | How it differs / handling notes |
|---|---|---|
| LightGBM | 0.78877 | (from Phase 1) native NaN + native `category` |
| XGBoost | 0.78976 | `tree_method='hist'`, `enable_categorical=True`; native NaN |
| **CatBoost** | **0.79037** | ordered boosting + own categorical encoding; **best single** |
| PyTorch MLP | 0.77256 | weakest; needs a full preprocessing branch (below) |

The three GBDTs land in a tight 0.7888–0.7904 band, as expected — same family, same features.

### The NN preprocessing branch

Everything the trees relied on breaks for a neural net, so the MLP gets its own pipeline,
**fit on the training fold only** (anti-leakage):
- numerics → median-impute → **rank-gauss** (`QuantileTransformer(output_distribution='normal')`)
  to tame this data's heavy outliers (a robust normalization choice for tabular neural nets);
- categoricals → **one-hot** (correct for NNs, unlike trees) → 258 input dims;
- small MLP (→256→128→1) with BatchNorm + Dropout, BCE loss, Adam, early stopping on val
  AUC with best-epoch restore, trained on the Apple MPS GPU.

## 5. Diversity analysis

Rank-correlation of the OOF predictions:

| | lgb | xgb | cat | nn |
|---|---|---|---|---|
| lgb | 1.00 | 0.98 | 0.97 | 0.90 |
| xgb | | 1.00 | 0.97 | 0.90 |
| cat | | | 1.00 | 0.90 |
| nn  | | | | 1.00 |

The trees are very similar (0.97–0.98); the NN is the genuinely different one (~0.90) — but
it's also ~0.018 weaker. That tension drives the result below.

## 6. Stacking — and the key lesson

A Logistic-Regression meta-learner over the base predictions. The first attempt **failed**,
and the failure was the most instructive moment of the project:

| Method | OOF AUC |
|---|---|
| best single (CatBoost) | 0.79037 |
| **LR on raw probabilities** (first attempt) | **0.78919** ❌ worse than CatBoost |
| equal rank-average (4 models) | 0.79057 |
| **LR on ranks** (final) | **0.79158** ✅ |
| AUC-optimal rank weights | 0.79180 (nn weight → 0) |

**Why raw-probability LR lost:** `LogisticRegression` minimizes **log-loss**, but the metric
is **AUC**, and the four models output probabilities on different calibration scales. The LR
handed the poorly-calibrated NN a large coefficient (2.7) to fix *calibration* — which
wrecked the *ranking*. **Fix:** feed it **ranks** (scale-invariant, and ranking is exactly
what AUC measures). That recovered 0.78919 → 0.79158, and the NN's weight fell to a sensible
0.37.

**More models ≠ better:** weights chosen to directly maximize AUC zero out the NN entirely
(`cat 0.52, xgb 0.38, lgb 0.11, nn 0.00`). The NN is diverse but too weak to earn a place in
the optimal blend — diversity only helps if it beats the weakness.

Honesty of the estimate: base OOF preds are leak-free (each made on a held-out row), and the
meta-learner is itself cross-validated (`cross_val_predict`). Test ranking is within-set,
which is fine because AUC depends only on order.

## 7. Final results

| Milestone | OOF AUC |
|---|---|
| Phase 1 — LightGBM, application table only | 0.7586 |
| Phase 1 — + features + selection + finalize | 0.78877 |
| Phase 2 — best single model (CatBoost) | 0.79037 |
| **Phase 2 — 4-model rank-stack (final)** | **0.79158** |

Full journey **+0.033 AUC**, no hyperparameter tuning. Stacking added a real but **modest**
+0.0012 over the best single model — the expected pattern of diminishing returns once strong
base models are already near the ceiling, where ensembling only fights for the last fraction.

## 8. Lessons

- **Diversity, not solo accuracy, is what a stack rewards** — but a model must be diverse
  *and* strong enough; the NN was diverse yet too weak to make the optimal blend.
- **Match the meta-learner's objective to the evaluation metric.** Log-loss-trained LR on raw
  probabilities lost to a dumb average; rank-stacking (AUC-aligned) won.
- **A failed result, diagnosed, teaches more than a clean success.**
- Ensembling is the *last*, smallest lever — features and selection did the heavy lifting.

## 9. Artifacts

| File | Contents |
|---|---|
| `home_credit_ensemble.ipynb` | full Phase-2 pipeline |
| `oof_{lgb,xgb,cat,nn}.npy`, `test_{...}.npy` | per-model OOF + test predictions |
| `submission_stack.csv` | final rank-stacked submission |

## 10. Possible extensions (not done)

- `bureau_balance` two-level (grandchild) aggregation — the one untouched table.
- Hyperparameter tuning per base model (Optuna) — we did none.
- A second-level / non-linear stacker, or seed-averaging each base model.
