"""
train.py
Perbandingan Random Forest vs XGBoost untuk prediksi Customer Churn.
Jalankan: python train.py
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve, classification_report)
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Ukuran data awal:", df.shape)

# ------------------------------------------------------------------
# 2. PREPROCESSING
# ------------------------------------------------------------------
df = df.drop(columns=["customerID"])                       # identitas, tidak dipakai
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("TotalCharges kosong:", df["TotalCharges"].isna().sum(),
      "(semua pelanggan dengan tenure = 0)")
df["TotalCharges"] = df["TotalCharges"].fillna(0)          # pelanggan baru, belum ditagih
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

X = df.drop(columns=["Churn"])
y = df["Churn"]

num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat_cols = [c for c in X.columns if c not in num_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "| Test:", X_test.shape)

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])

# ------------------------------------------------------------------
# 3. MODEL + TUNING (GridSearchCV, scoring = F1 karena data tidak seimbang)
# ------------------------------------------------------------------
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
spw = neg / pos  # scale_pos_weight untuk XGBoost

models = {
    "Random Forest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        {"clf__n_estimators": [200, 400],
         "clf__max_depth": [8, 12, None],
         "clf__min_samples_leaf": [2, 5]},
    ),
    "XGBoost": (
        XGBClassifier(scale_pos_weight=spw, eval_metric="logloss",
                      random_state=RANDOM_STATE, n_jobs=-1),
        {"clf__n_estimators": [200, 400],
         "clf__max_depth": [3, 5],
         "clf__learning_rate": [0.03, 0.1]},
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results, fitted, probas = {}, {}, {}

for name, (clf, grid) in models.items():
    print(f"\n=== Training {name} ===")
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_

    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    results[name] = {
        "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
        "cv_f1": round(gs.best_score_, 4),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    fitted[name], probas[name] = best, proba
    print("Best params:", results[name]["best_params"])
    print(classification_report(y_test, pred, target_names=["Tidak Churn", "Churn"]))

# ------------------------------------------------------------------
# 4. SIMPAN MODEL & HASIL
# ------------------------------------------------------------------
best_name = max(results, key=lambda n: results[n]["f1"])
results["_best_model"] = best_name
print("\nModel terbaik (berdasarkan F1):", best_name)

joblib.dump(fitted["Random Forest"], "model/rf_model.pkl")
joblib.dump(fitted["XGBoost"], "model/xgb_model.pkl")
joblib.dump(fitted[best_name], "model/best_model.pkl")
with open("model/metrics.json", "w") as f:
    json.dump(results, f, indent=2)

# tabel perbandingan
tabel = pd.DataFrame({n: {k: results[n][k] for k in
        ["accuracy", "precision", "recall", "f1", "roc_auc"]}
        for n in ["Random Forest", "XGBoost"]}).T
tabel.to_csv("hasil/tabel_perbandingan.csv")
print("\n", tabel)

# ------------------------------------------------------------------
# 5. VISUALISASI UNTUK LAPORAN
# ------------------------------------------------------------------
sns.set_style("whitegrid")

# 5a. Distribusi target
plt.figure(figsize=(4.5, 3.5))
ax = sns.countplot(x=y.map({0: "Tidak Churn", 1: "Churn"}), palette=["#4C9F70", "#D1495B"])
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Distribusi Kelas Churn"); plt.xlabel(""); plt.tight_layout()
plt.savefig("hasil/distribusi_churn.png", dpi=200); plt.close()

# 5b. Confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, name in zip(axes, ["Random Forest", "XGBoost"]):
    sns.heatmap(results[name]["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                cbar=False, ax=ax, xticklabels=["Tidak", "Churn"], yticklabels=["Tidak", "Churn"])
    ax.set_title(name); ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
plt.tight_layout(); plt.savefig("hasil/confusion_matrix.png", dpi=200); plt.close()

# 5c. ROC curve
plt.figure(figsize=(5, 4))
for name in ["Random Forest", "XGBoost"]:
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {results[name]['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=.4)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("Kurva ROC"); plt.legend(); plt.tight_layout()
plt.savefig("hasil/roc_curve.png", dpi=200); plt.close()

# 5d. Perbandingan metrik
tabel.plot(kind="bar", figsize=(7, 4), rot=0, colormap="Set2")
plt.ylim(0, 1); plt.title("Perbandingan Metrik Evaluasi"); plt.legend(loc="lower right", ncol=3)
plt.tight_layout(); plt.savefig("hasil/perbandingan_metrik.png", dpi=200); plt.close()

# 5e. Feature importance (model terbaik)
best_pipe = fitted[best_name]
names = best_pipe.named_steps["pre"].get_feature_names_out()
names = [n.replace("cat__", "").replace("num__", "") for n in names]
imp = pd.Series(best_pipe.named_steps["clf"].feature_importances_, index=names)
imp.nlargest(10).sort_values().plot(kind="barh", figsize=(6.5, 4), color="#3A6EA5")
plt.title(f"10 Fitur Terpenting ({best_name})"); plt.tight_layout()
plt.savefig("hasil/feature_importance.png", dpi=200); plt.close()
imp.nlargest(10).to_csv("hasil/top10_fitur.csv", header=["importance"])

print("\nSelesai. Model di folder model/, gambar & tabel di folder hasil/")
