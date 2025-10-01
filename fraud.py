import os
import json
import pandas as pd
import numpy as np

# Optional plotting (kept off by default)
PLOT = False
if PLOT:
    import matplotlib.pyplot as plt
    import seaborn as sns

# =========================
# 1) Load dataset
# =========================
csv_path = "creditcard.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Dataset not found at: {csv_path}")  # [fix: explicit path check]

df = pd.read_csv(csv_path)
print("Shape:", df.shape)
print("Fraud Distribution:\n", df["Class"].value_counts())
fraud_ratio = df["Class"].mean() * 100
print(f"Fraud ratio: {fraud_ratio:.4f}%")

if PLOT:
    sns.countplot(data=df, x="Class")
    plt.title("Fraud vs Legit Transactions")
    plt.tight_layout()
    plt.show()
    plt.close()

# =========================
# 2) Preprocessing
# =========================
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = df.drop("Class", axis=1)
y = df["Class"]

# Scale Time and Amount if present
cols_to_scale = [c for c in ["Time", "Amount"] if c in X.columns]
scaler = None
if cols_to_scale:
    scaler = StandardScaler()
    X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])

# Persist feature order for API
with open("feature_names.json", "w") as f:
    json.dump(list(X.columns), f)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# =========================
# 3) SMOTE (safe k)
# =========================
from imblearn.over_sampling import SMOTE
from collections import Counter
import traceback

print("Before SMOTE:\n", y_train.value_counts(), flush=True)
try:
    minority_class = 1
    min_count = Counter(y_train).get(minority_class, 0)
    if min_count < 2:
        print("Warning: Not enough minority samples for SMOTE; proceeding without resampling.", flush=True)
        X_train_res, y_train_res = X_train, y_train
    else:
        k = min(5, max(1, min_count - 1))  # [fix: safe neighbor count]
        smote = SMOTE(random_state=42, k_neighbors=k)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        print("After SMOTE counts:", dict(pd.Series(y_train_res).value_counts()), flush=True)
        print("X_train_res shape:", X_train_res.shape, "y_train_res shape:", y_train_res.shape, flush=True)
except Exception as e:
    print("SMOTE failed:", repr(e), flush=True)
    traceback.print_exc()
    X_train_res, y_train_res = X_train, y_train
    print("Proceeding without SMOTE.", flush=True)

# =========================
# 4) Model
# =========================
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, average_precision_score
)

print("Starting training...", flush=True)
# [clarification: rely on SMOTE; no class_weight to avoid double-compensation]
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    n_jobs=-1,
    class_weight=None,
    random_state=42
)
model.fit(X_train_res, y_train_res)
print("Model trained successfully!", flush=True)

# =========================
# 5) Evaluation
# =========================
y_pred = model.predict(X_test)
y_proba = None
if hasattr(model, "predict_proba"):
    y_proba = model.predict_proba(X_test)[:, 1]
elif hasattr(model, "decision_function"):
    y_proba = model.decision_function(X_test)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, digits=4))

try:
    if y_proba is None:
        raise RuntimeError("No probability scores; skipping AUCs.")
    roc_auc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision (PR-AUC): {ap:.4f}")
    if PLOT:
        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        plt.figure(figsize=(7, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.4f})', color='darkorange', lw=2)
        plt.plot([0, 1], [0, 1], 'k--', lw=2)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC-AUC Curve')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.show()
        plt.close()
except Exception as e:
    print("AUC computation skipped:", e)

# =========================
# 6) Save artifacts
# =========================
try:
    import joblib
    joblib.dump(model, "rf_smote_model.joblib")
    # Save scaler only if used
    if scaler is not None:
        joblib.dump(scaler, "scaler.joblib")
    print("Artifacts saved.")
except Exception as e:
    print("Artifact saving skipped:", e)
