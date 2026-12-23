# Liver Disease Detection (PRCP-1007)

End-to-end, **zero-leakage** machine learning capstone project for liver disease detection on the **Indian Liver Patient Dataset (ILPD)** using routine Liver Function Test (LFT) blood biochemistry markers and demographics.

---

## Key Improvement Highlight
Using strictly inside-pipeline preprocessing, **model-specific domain feature views**, and a **heterogeneous soft-voting ensemble (`HetVote: 2×ExtraTrees + KNN + LogisticRegression`)** evaluated across **50 stratified CV folds (`5×10`)** on `X_train_raw`:

| Stage | Best Model | CV ROC-AUC | Untouched Test ROC-AUC |
| :--- | :--- | ---: | ---: |
| Original honest baseline | `RBF SVM` (unleaked CV) | `0.7207 ± 0.0362` | `0.8193` |
| Single model + rich hepatology features | `Extra Trees (rich, entropy)` | `0.7496 ± 0.0438` | `0.8062` |
| **Final selected ensemble (Platt calibrated)** | **`HetVote (2×ET + KNN + LR)`** | **`0.7536 ± 0.0415` (`+0.0329`)** | **`0.8103` (95% CI: `0.7288–0.8814`)** |

- **Wilcoxon paired test vs. `RBF SVM (raw+log)` across 50 CV folds:** `diff = +0.0226, p < 0.0001`.
- **Previous pre-CV oversampling leakage bug fixed** (original `Gradient Boosting` grid search reported a leaked `0.9304`; true honest CV is `0.7207 ± 0.0441`).
- **Held-out test (`n = 114`) @ Train-OOF Youden's J (`0.785`):** `Balanced Acc = 0.7755`, `Macro F1 = 0.7084`, `Specificity = 0.9091`, `Precision = 0.9455`, `Sensitivity = 0.6420`, `PR-AUC = 0.9255`, `Brier = 0.1614`.

---

## Repository Structure
```text
├── Data/
│   └── Indian Liver Patient Dataset (ILPD).csv       # Raw headerless dataset (583 rows x 11 cols)
├── model_artifacts/
│   ├── liver_disease_best_pipeline.joblib            # Fitted calibrated HetVote pipeline
│   └── liver_disease_best_metadata.json              # Model metadata & OOF thresholds
├── outputs/                                          # All 7 generated PNG charts & graphs
│   ├── 01_target_gender_age_distributions.png
│   ├── 02_univariate_biochemical_distributions.png
│   ├── 03_bivariate_boxplots_by_diagnosis.png
│   ├── 04_pearson_spearman_correlation_heatmaps.png
│   ├── 05_calibration_and_thresholds.png
│   ├── 06_roc_pr_model_comparison.png
│   └── 07_confusion_matrix_permutation_importance.png
├── PRCP-1007-LiverPatientPred.ipynb                  # Complete executed single-notebook solution
├── OUTPUTS.md                                        # Full visual gallery & executed tables
├── README.md                                         # Project overview & run instructions
└── .gitignore
```

---

## PRCP-1007 Deliverables Covered
- **Task 1 — Complete EDA Report:** Schema, placeholders, duplicates (`13` exact pairs), domain audit (`3` impossible `Direct > Total Bilirubin` rows, `6` large `A/G` discrepancies, `Age == 90` top-coding), distributions of all `9` numeric features, `Chi-Square` test, `Mann-Whitney U` + rank-biserial `r` + `BH FDR`, `Pearson/Spearman`, `VIF`, and 20-seed `Mutual Information`.
- **Task 2 — Multi-Model Prediction:** `DummyClassifier`, `9` diverse classifiers, and `2` heterogeneous soft-voting ensembles, with `Sigmoid (Platt)` probability calibration, Train-OOF threshold optimization, `2,000`-resample bootstrap 95% CIs, subgroup audit, and strict schema/bound/biochemical input validator.
- **Task 3 — Basis of Model Design:** Empirically verified **model-specific feature views**:
  - `raw` (10 features + `log1p` + `StandardScaler`) for linear/kernel/NB models
  - `clinical4` (14 features + `Yeo-Johnson`) for `KNN`
  - `rich` (19 hepatology features including `Direct_Total_Ratio`, `Log_AST_ALT`, `Log_Enzyme_Load`, `Log_Cholestatic_Index`, and `Abnormal_LFT_Count`) for `Extra Trees` and `Random Forest`
- **Model Comparison Report & Challenges Faced:** Full leaderboard in [`OUTPUTS.md`](OUTPUTS.md) and documented challenges/mitigations inside Section 7 of the notebook.

---

## How to Run
```bash
pip install numpy pandas scipy statsmodels matplotlib seaborn scikit-learn joblib jupyter
jupyter notebook PRCP-1007-LiverPatientPred.ipynb
```

> **Disclaimer:** This project is a **research decision-support prototype**, not a clinically validated diagnostic tool. External multi-center validation, richer clinical covariates, and prospective calibration monitoring are required before any real-world healthcare deployment.
