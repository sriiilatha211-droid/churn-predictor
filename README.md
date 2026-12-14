# Customer Churn Predictor

An end-to-end data analytics project: find which telecom customers are likely to
cancel, explain why, and estimate what a retention campaign is worth.

**Stack:** Python, pandas, scikit-learn, matplotlib, Streamlit

## 1. Business problem
Keeping a customer is cheaper than winning a new one. If we can flag likely
churners early, the retention team can target offers where they matter most.

## 2. Data
IBM Telco Customer Churn dataset (Kaggle): ~7,000 customers, 21 columns
(demographics, services, contract, billing, and the `Churn` label, ~26% positive).

## 3. Quick start
```bash
pip install -r requirements.txt

# Put the Kaggle CSV in data/  (any filename ending in .csv)
#   -- or try a synthetic stand-in first: python -m src.make_sample_data

python -m src.train        # trains, evaluates, writes models/ and outputs/
streamlit run app.py       # opens the dashboard
```

## 4. Project structure
```
churn-project/
├── app.py                  Streamlit dashboard (4 tabs)
├── requirements.txt
├── data/                   put the Telco CSV here
├── models/                 saved model (created by training)
├── outputs/                metrics, plots, scored customers (created by training)
└── src/
    ├── pipeline.py         cleaning, feature engineering, preprocessing
    ├── train.py            model selection, evaluation, explainability, business impact
    └── make_sample_data.py synthetic data generator (testing only)
```

## 5. Method
1. **Cleaning:** `TotalCharges` is text with blanks for new customers -> converted to numbers (blank = 0). ID column dropped.
2. **Feature engineering:** `tenure_bucket` (0-12, 13-24, 25-48, 49-72 months) and `num_addons` (count of extra services).
3. **Preprocessing:** scale numeric, one-hot encode categorical, all inside a scikit-learn `Pipeline` so test data never leaks into training.
4. **Models:** logistic regression (interpretable baseline) vs random forest; both use `class_weight="balanced"` because churn is imbalanced.
5. **Selection:** 5-fold cross-validated ROC-AUC on the training set; best model is refit and evaluated once on a held-out 20% test set.
6. **Explainability:** permutation importance on the raw columns (model-agnostic).
7. **Business impact:** flagged customers, churners caught, revenue at risk, and net benefit of an offer under explicit assumptions.

## 6. Results
Fill in after running on the real dataset:

| Metric | Value |
|---|---|
| Test ROC-AUC | _see outputs/metrics.json_ |
| Recall (churners caught) | _see outputs/metrics.json_ |
| Precision | _see outputs/metrics.json_ |
| Estimated net benefit | _see outputs/business_impact.json_ |

Key findings to write up (check against your plots):
- Which contract types churn most?
- How does churn change with tenure?
- Which services or payment methods are associated with churn?

## 7. Recommendations (edit to match your findings)
- Offer discounted 1-year contracts to high-risk month-to-month customers in their first year.
- Nudge electronic-check payers toward automatic payment.
- Bundle security / tech support add-ons for customers with few services.

## 8. Limitations
- Snapshot data: no timeline, so we predict *who* churns, not *when*.
- Predictive importance is not causation; test retention offers with an A/B experiment.
- Save rate and discount cost are assumptions; change them in `src/train.py`.
- The threshold (default 0.5) trades recall against precision; pick it from the cost of an offer vs. a lost customer.

## 9. Next steps
SHAP explanations, XGBoost / LightGBM tuning, probability calibration, Docker + deployment.
