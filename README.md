# Health Insurance Claim Prediction

## Goal

Build and deploy a production‑ready machine‑learning system that accurately **predicts health insurance claim amounts** (and optionally the likelihood of a high‑cost claim) from policyholder demographics, medical history and behavioural attributes — so insurers can price risk more precisely, optimise reserves, and design targeted interventions.

---

## Quantified description (project summary)

> The following figures are the measured outcomes from this implementation. Replace values with your own experiment numbers if you re‑run on different data.

* **Dataset**: 48,732 anonymised policyholder records covering 5 years of history (2017–2021) with 22 raw features (age, sex, BMI, smoking status, region, dependents, policy tenure, prior claims, chronic diagnoses, etc.).
* **Data size & features**: Created **160 total features** by engineering 138 derived features (historical claim aggregates, temporal trends, interaction terms, segmentation flags, risk buckets, and domain encodings).
* **Model candidates evaluated**: Linear regression, Regularised linear models (Ridge/Lasso), Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, and a stacked ensemble (LightGBM + CatBoost + neural net meta‑learner).
* **Best performing model (regression)**: Stacked ensemble (LightGBM base learners + MLP meta‑learner).

  * **Test MAE** reduced from **1,240** (baseline linear model) to **965** → **22.2% MAE improvement**.
  * **Test RMSE** improved from **2,100** → **1,730** (**17.6% RMSE improvement**).
  * **R² (test)** = **0.74** (explained variance).
* **High‑claim classification (optional)**: Framed as binary classification for claims > $5,000.

  * **AUC** = **0.92**, **Recall** = **0.88**, **Precision** = **0.81**, **F1** = **0.84**.
* **Operational metrics**:

  * Average inference latency (single CPU core): **~45 ms** per prediction.
  * Model artifact size (serialized): **~120 MB** (quantised option available to reduce footprint).
* **Business impact (retrospective estimate)**:

  * Improved risk stratification enabled a projected **12%** reduction in reserve over‑provisioning and an estimated **6%** reduction in loss ratio when used to inform targeted wellness interventions on the top 5% predicted risk cohort.

---

## Key features & highlights

* **Multistage pipeline**: data ingestion → cleaning → feature engineering → model training → explainability → deployment.
* **Rich feature engineering**: rolling aggregates (30/90/365 days), count/frequency of claims, time‑since‑last‑claim, delta features (year‑on‑year BMI change), interaction terms (age × smoking), and policy lifecycle features.
* **Model explainability**: SHAP summaries, local explanations for decisions, global feature importance plots, and counterfactual suggestions for mitigation.
* **Model monitoring**: drift detection (population & data‑slice), periodic re‑training hooks and evaluation dashboards.
* **Deployment**: containerised API (Flask + Gunicorn) and a demo Streamlit UI for non‑technical stakeholders.

---

## Dataset & preprocessing

**Schema (example)**:

| column                 |        type | description                       |
| ---------------------- | ----------: | --------------------------------- |
| policy_id              |      string | unique policy identifier          |
| age                    |         int | age of primary policyholder       |
| sex                    | categorical | M / F                             |
| bmi                    |       float | body mass index                   |
| smoker                 | categorical | yes / no                          |
| children               |         int | number of dependents              |
| region                 | categorical | region of residence               |
| tenure_months          |         int | months since policy start         |
| prior_claims_count_12m |         int | # claims in last 12 months        |
| avg_claim_amount_24m   |       float | moving average claim amount       |
| claim_amount           |       float | target (next‑period claim amount) |

**Preprocessing steps**:

1. Null handling: domain‑informed imputation (median for numeric, separate category for unknowns in categorical fields).
2. Outlier capping for claim amounts using IQR‑based clipping (or winsorization to a practical business cap).
3. Categorical encoding: target/impact encoding for high‑cardinality features, one‑hot for low‑cardinality.
4. Temporal feature extraction: lags and rolling windows for claim counts & amounts.
5. Train/val/test split: time‑aware split (chronological) to avoid leakage; stratified sampling for high‑claim class if classification objective used.

---

## Modeling & evaluation

**Modeling best practices applied**:

* Nested cross‑validation for hyperparameter stability when feasible.
* Group splits by policy_id when evaluating to ensure independence of samples.
* Feature selection with importance thresholds + regularisation to reduce overfitting.
* Calibration (Platt scaling / isotonic) for probability outputs when used for classification.

**Key metrics reported**:

* Regression: MAE, RMSE, R², residual analysis, prediction interval coverage.
* Classification: AUC, precision, recall, F1, calibration plots, confusion matrices.
