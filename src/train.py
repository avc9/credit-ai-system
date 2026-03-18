# src/train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
import joblib

# Load data
df = pd.read_csv("data/german_credit_data.csv")
df = df.dropna()

print(df.shape)

COLUMN_MAPPING = {
    "laufkont": "checking_account_status",
    "laufzeit": "loan_duration",
    "moral": "credit_history",
    "verw": "loan_purpose",
    "hoehe": "loan_amount",
    "sparkont": "savings_account",
    "beszeit": "employment_duration",
    "rate": "installment_rate",
    "famges": "personal_status",
    "buerge": "guarantor",
    "wohnzeit": "residence_duration",
    "verm": "property",
    "alter": "age",
    "weitkred": "other_installment_plans",
    "wohn": "housing",
    "bishkred": "existing_credits",
    "beruf": "job_type",
    "pers": "dependents",
    "telef": "telephone",
    "gastarb": "foreign_worker",
    "kredit": "credit_risk"
}
df = df.rename(columns=COLUMN_MAPPING)

# Encode
df = pd.get_dummies(df, drop_first=True)

X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = LGBMClassifier()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict_proba(X_test)[:, 1]
print("AUC:", roc_auc_score(y_test, y_pred))

# Save
joblib.dump(model, "models/model.pkl")