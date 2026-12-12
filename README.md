# Customer Churn Prediction

Predicts which telecom customers are likely to leave (Telco Customer Churn dataset).

## Run

```bash
pip install pandas scikit-learn imbalanced-learn
python churn_fixed.py
```

## Method

- Removed customer ID; one-hot encoded categorical features
- Stratified 80/20 split
- Scaled numeric features and applied SMOTE using training data only

## Test results (churn class)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression | 65.0% | 57.2% | 0.61 |
| Logistic Regression + SMOTE | 49.8% | 77.5% | 0.61 |
| KNN + SMOTE | 46.3% | 74.6% | 0.57 |
| Random Forest + SMOTE | 59.0% | 59.4% | 0.59 |

SMOTE raised recall but lowered precision; F1 stayed about the same.

## Note

`churn_fixed.py` is the current version. `Model.ipynb` is an earlier exploration with different results.
