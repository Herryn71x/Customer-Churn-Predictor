"""Telco churn: leakage-safe comparison of classifiers, with and without SMOTE."""
import sys
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna().drop(columns="customerID")
y = (df.pop("Churn") == "Yes").astype(int)
X = pd.get_dummies(df, drop_first=True).astype(float)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
num = ["tenure", "MonthlyCharges", "TotalCharges"]

models = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
    "KNN (k=5)": lambda: KNeighborsClassifier(n_neighbors=5),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
}
print(f"rows={len(df)} features={X.shape[1]} train={len(X_tr)} test={len(X_te)}")
for smote in (False, True):
    for name, make in models.items():
        steps = [("scale", ColumnTransformer([("n", StandardScaler(), num)], remainder="passthrough"))]
        if smote:
            steps.append(("smote", SMOTE(random_state=42)))
        steps.append(("model", make()))
        pipe = Pipeline(steps).fit(X_tr, y_tr)
        p = pipe.predict(X_te)
        print(f"{'SMOTE' if smote else 'base '} {name:20s} acc={accuracy_score(y_te,p):.3f} "
              f"prec={precision_score(y_te,p):.3f} rec={recall_score(y_te,p):.3f} f1={f1_score(y_te,p):.3f}")
        if smote and name == "Logistic Regression":
            names = pipe[0].get_feature_names_out()
            coef = pd.Series(pipe[-1].coef_[0], index=names).sort_values()
            print(coef.head(5).round(2).to_string()); print(coef.tail(5).round(2).to_string())
