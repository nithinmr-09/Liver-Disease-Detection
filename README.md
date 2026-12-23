# PRCP-1007: Indian Liver Patient Disease Prediction

End-to-end machine learning capstone project for predicting liver disease using routine Liver Function Test (LFT) blood biochemistry markers and patient demographics from the **Indian Liver Patient Dataset (ILPD)**.

---

## Problem Statement & Deliverables
- **Task 1:** Prepare a complete exploratory data analysis (EDA) report on the given dataset.
- **Task 2:** Build and evaluate predictive models using multiple classification algorithms.
- **Task 3:** Provide an analysis explaining the basis of model design, preprocessing, and feature engineering.
- **Model Comparison Report:** Compare multiple models and recommend the best candidate.
- **Report on Challenges Faced:** Document data quality and modeling challenges alongside applied techniques and reasoning.

---

## Repository Structure
```text
├── Data/
│   └── Indian Liver Patient Dataset (ILPD).csv   # Raw headerless dataset (583 rows x 11 cols)
├── outputs/                                       # Extracted PNG charts & graphs from notebook
│   ├── 01_target_gender_age_distributions.png
│   ├── 02_univariate_biochemical_distributions.png
│   ├── 03_bivariate_boxplots_by_diagnosis.png
│   ├── 04_pearson_spearman_correlation_heatmaps.png
│   ├── 05_roc_pr_model_comparison.png
│   └── 06_confusion_matrix_feature_importance.png
├── PRCP-1007-LiverPatientPred.ipynb               # Main single-notebook project submission
├── OUTPUTS.md                                     # Visual gallery + key executed tables
├── README.md                                      # Project overview & setup guide
└── .gitignore
```

---

## Dataset Summary (`ILPD`)
- **Records:** `583` raw rows (`570` unique after removing `13` exact duplicate rows)
- **Features:** `10` inputs (`Age`, `Gender`, `Total_Bilirubin`, `Direct_Bilirubin`, `Alkaline_Phosphotase`, `Alamine_Aminotransferase`, `Aspartate_Aminotransferase`, `Total_Proteins`, `Albumin`, `Albumin_and_Globulin_Ratio`)
- **Target:** `1` = Liver Disease (`416` raw / `406` deduplicated), `2` = No Liver Disease (`167` raw / `164` deduplicated)
- **Cohort:** North East Andhra Pradesh, India; ages `4–90` (`>89` top-coded as `90`); `441` Male / `142` Female (`430` / `140` deduplicated)
- **Notable data quality checks:** `4` missing `Albumin_and_Globulin_Ratio` values (`0.69%`), `13` exact duplicate rows, `3` rows where `Direct_Bilirubin > Total_Bilirubin`, and `6` rows where reported `A/G Ratio` differs from `Albumin / (Total_Proteins - Albumin)` by `> 0.5`.

---

## Modeling Pipeline & Key Results
1. **Deduplication:** `583 → 570` unique patients before splitting.
2. **Stratified Split:** 80% Train (`456`) / 20% Test (`114`).
3. **Preprocessing:** Training-set median imputation (`0.9650` for `A/G Ratio`), binary encoding, `4` engineered clinical ratios (`Indirect_Bilirubin`, `AST_ALT_Ratio`, `Globulin`, `Albumin_Protein_Ratio`), and `RobustScaler`.
4. **Class Imbalance:** `class_weight='balanced'` and minority upsampling inside the training set.
5. **Models Evaluated (`10` total):** Logistic Regression, KNN, RBF SVM, Decision Tree, Random Forest (baseline & tuned), Extra Trees, Gradient Boosting (baseline & tuned), and AdaBoost.

| Top Models | Test Accuracy | Recall | Specificity | F1-Score | Test ROC-AUC | CV ROC-AUC (Mean ± Std) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVM (RBF)** | 0.7456 | 0.6420 | 1.0000 | 0.7820 | **0.8193** | **0.7207 ± 0.0362** |
| **AdaBoost** | 0.6491 | 0.5432 | 0.9091 | 0.6875 | 0.8146 | 0.6945 ± 0.0375 |
| **Extra Trees** | 0.7368 | 0.7037 | 0.8182 | 0.7917 | 0.8092 | 0.7166 ± 0.0353 |
| **Logistic Regression** | 0.7368 | 0.6790 | 0.8788 | 0.7857 | 0.8036 | 0.7178 ± 0.0259 |
| **Random Forest (Tuned)** | 0.7368 | 0.7407 | 0.7273 | 0.8000 | 0.7759 | 0.7205 ± 0.0379 |

See [**`OUTPUTS.md`**](OUTPUTS.md) for all **6 visualizations**, full 10-model leaderboard, threshold trade-off table, classification report, and sample inference outputs.

---

## Methodological & Clinical Notes
- This project is a **research/capstone decision-support prototype**, not a clinically validated diagnostic tool.
- Key limitations in the current notebook include the small single-region dataset (`n = 570`), class and gender imbalance (`75.4%` male), pre-CV oversampling for `gb_grid` (inflating its grid-search CV score), running CV on pre-scaled features rather than inside a `Pipeline`, and test-set threshold inspection. Addressing these and performing external validation would be required before real-world use.

---

## How to Run
```bash
git clone <your-repo-url>
cd <repo-folder>
pip install numpy pandas scipy matplotlib seaborn scikit-learn jupyter
jupyter notebook PRCP-1007-LiverPatientPred.ipynb
```
Ensure `Data/Indian Liver Patient Dataset (ILPD).csv` stays in its relative path before executing all cells.
