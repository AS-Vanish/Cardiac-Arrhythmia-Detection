"""Train the arrhythmia classifier and build the website.

Usage:  python src/train.py
Reads   data/arrhythmia.xlsx
Writes  model/model.joblib, model/model.json, model/metrics.json, index.html
"""
import base64
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
TARGET = "arrhythmia"
# The ten ECG / heart-rate-variability columns. The other ten (age, BMI, lab values ...)
# are on an unknown scale and showed no relation to the label.
ECG = ["heart_rate", "pr_interval", "qrs_duration", "qt_interval", "rr_variability",
       "st_elevation", "p_wave_amplitude", "t_wave_inversion", "lf_hf_ratio", "sdnn"]
# Kept after backward elimination (step 1 below)
FEATURES = ["qt_interval", "p_wave_amplitude", "t_wave_inversion", "lf_hf_ratio"]
N_NETS = 10

df = pd.read_excel(ROOT / "data" / "arrhythmia.xlsx")
all_features = [c for c in df.columns if c not in ("patient_id", TARGET)]
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
X_train, y_train = train_df[FEATURES].to_numpy(), train_df[TARGET].to_numpy()
X_test, y_test = test_df[FEATURES].to_numpy(), test_df[TARGET].to_numpy()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)


def mlp(**kw):
    params = dict(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=4000, random_state=SEED)
    params.update(kw)
    return make_pipeline(StandardScaler(), MLPClassifier(**params))


def ensemble(**kw):
    """Soft-voting average of N_NETS networks that differ only in their random seed."""
    return VotingClassifier([(f"net{i}", mlp(random_state=SEED + i, **kw)) for i in range(N_NETS)],
                            voting="soft", n_jobs=-1)


def cv_scores(model, cols):
    r = cross_validate(model, train_df[cols], y_train, cv=cv,
                       scoring=["accuracy", "roc_auc", "f1"], n_jobs=-1)
    return {k: float(r[f"test_{k}"].mean()) for k in ("accuracy", "roc_auc", "f1")}


def build_site(export, metrics):
    """Embed the model, metrics and font into one self-contained page."""
    html = (ROOT / "src" / "template.html").read_text(encoding="utf-8")
    html = html.replace("__MODEL__", json.dumps(export)).replace("__METRICS__", json.dumps(metrics))
    font = base64.b64encode((ROOT / "src" / "vazirmatn.woff2").read_bytes()).decode()
    (ROOT / "index.html").write_text(html.replace("__FONT__", font), encoding="utf-8")
    print("index.html written")


if "--site-only" in sys.argv:  # rebuild the page from the saved model, without retraining
    build_site(*(json.loads((ROOT / "model" / f).read_text()) for f in ("model.json", "metrics.json")))
    sys.exit()

# 1) Backward elimination: repeatedly drop the feature whose removal helps (or hurts least)
selector = mlp(alpha=1.0)
cols, elimination = list(ECG), []
while len(cols) >= 3:
    elimination.append({"n": len(cols), "features": list(cols), "roc_auc": cv_scores(selector, cols)["roc_auc"]})
    print(len(cols), round(elimination[-1]["roc_auc"], 4), cols)
    trials = {c: cv_scores(selector, [x for x in cols if x != c])["roc_auc"] for c in cols}
    cols.remove(max(trials, key=trials.get))
best_set = max(elimination, key=lambda e: e["roc_auc"])["features"]
assert sorted(best_set) == sorted(FEATURES), f"selection changed: {best_set}"
# same network and regularisation for all three, so the comparison is fair
feature_sets = {"selected": cv_scores(selector, FEATURES)["roc_auc"],
                "ecg10": cv_scores(selector, ECG)["roc_auc"],
                "all20": cv_scores(selector, all_features)["roc_auc"]}
print("feature sets (CV AUC):", feature_sets)

# 2) Tune the networks on the selected features
search = GridSearchCV(mlp(), {"mlpclassifier__hidden_layer_sizes": [(32, 16), (64, 32), (128, 64)],
                              "mlpclassifier__alpha": [0.01, 0.1, 0.3]},
                      cv=cv, scoring="roc_auc", n_jobs=-1)
search.fit(X_train, y_train)
best = {k.split("__")[1]: v for k, v in search.best_params_.items()}
print("best:", best, search.best_score_)
model = ensemble(**best)

# 3) Compare with other model families on the same features
candidates = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "Random Forest": RandomForestClassifier(400, min_samples_leaf=3, random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=SEED),
    "Single neural network": mlp(**best),
    f"Ensemble of {N_NETS} networks": model,
}
comparison = []
for name, m in candidates.items():
    comparison.append({"name": name, **cv_scores(m, FEATURES)})
    print(comparison[-1])
model.fit(X_train, y_train)

# 4) Final evaluation on the untouched test set
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
fpr, tpr, _ = roc_curve(y_test, prob)
keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
imp = permutation_importance(model, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=SEED)
metrics = {
    "n_total": len(df), "n_train": len(train_df), "n_test": len(test_df),
    "positive_rate": float(df[TARGET].mean()),
    "accuracy": float(accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "specificity": float(tn / (tn + fp)),
    "f1": float(f1_score(y_test, pred)),
    "roc_auc": float(roc_auc_score(y_test, prob)),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    "roc": [[float(fpr[i]), float(tpr[i])] for i in keep],
    "importance": {f: float(v) for f, v in zip(FEATURES, imp.importances_mean)},
    "comparison": comparison, "feature_sets": feature_sets,
    "elimination": [{"n": e["n"], "roc_auc": e["roc_auc"]} for e in elimination],
}
print({k: metrics[k] for k in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc")}, metrics["confusion"])

# 5) Export for the browser
scaler = model.estimators_[0][0]  # every member sees the same training data
nets = [m[-1] for m in model.estimators_]
examples = []
p_test = model.predict_proba(X_test)[:, 1]
for label, target in ((0, 0.08), (1, 0.92), (None, 0.5)):
    mask = np.ones(len(y_test), bool) if label is None else y_test == label
    i = np.where(mask)[0][np.argmin(np.abs(p_test[mask] - target))]
    examples.append({f: round(float(v), 4) for f, v in zip(FEATURES, X_test[i])})
export = {
    "features": FEATURES,
    "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
    "nets": [{"weights": [w.tolist() for w in n.coefs_], "biases": [b.tolist() for b in n.intercepts_]}
             for n in nets],
    "stats": {f: {"min": float(df[f].min()), "max": float(df[f].max()),
                  "median": float(train_df[f].median())} for f in FEATURES},
    "examples": examples,
    "layers": [len(FEATURES), *nets[0].hidden_layer_sizes, 1],
}
(ROOT / "model").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "model" / "model.joblib")
(ROOT / "model" / "model.json").write_text(json.dumps(export))
(ROOT / "model" / "metrics.json").write_text(json.dumps(metrics, indent=2))
build_site(export, metrics)
