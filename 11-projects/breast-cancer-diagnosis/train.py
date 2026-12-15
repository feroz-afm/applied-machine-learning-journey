"""End-to-end project: diagnose breast tumours (malignant vs benign) from cell measurements.

Data: Wisconsin Diagnostic Breast Cancer, bundled with scikit-learn (569 samples, 30 features).
Steps: stratified split -> pipeline (scale + model) -> CV model choice -> tuning -> threshold
for high recall -> one final test evaluation -> save the model.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def load_data():
    d = load_breast_cancer()
    y = (d.target == 0).astype(int)  # 1 = malignant, the class we must not miss
    return d.data, y, list(d.feature_names)


def candidates():
    return {
        "logistic": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000)),
        ]),
        "forest": Pipeline([
            ("scale", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=300, random_state=SEED)),
        ]),
    }


def choose_threshold(model, X, y, min_recall=0.97):
    """Highest threshold whose out-of-fold recall for malignant is still >= min_recall."""
    proba = cross_val_predict(model, X, y, cv=5, method="predict_proba")[:, 1]
    for t in np.arange(0.9, 0.04, -0.01):
        if recall_score(y, proba >= t) >= min_recall:
            return round(float(t), 2)
    return 0.05


def run(out_dir="outputs"):
    X, y, names = load_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv_scores = {name: cross_val_score(m, Xtr, ytr, cv=5, scoring="roc_auc").mean()
                 for name, m in candidates().items()}
    best_name = max(cv_scores, key=cv_scores.get)
    grids = {"logistic": {"model__C": [0.01, 0.1, 1, 10]},
             "forest": {"model__max_depth": [None, 5, 10], "model__min_samples_leaf": [1, 3]}}
    search = GridSearchCV(candidates()[best_name], grids[best_name], cv=5, scoring="roc_auc")
    search.fit(Xtr, ytr)
    threshold = choose_threshold(search.best_estimator_, Xtr, ytr)

    proba = search.predict_proba(Xte)[:, 1]
    pred = (proba >= threshold).astype(int)
    report = {
        "cv_roc_auc": {k: round(v, 4) for k, v in cv_scores.items()},
        "chosen_model": best_name,
        "best_params": search.best_params_,
        "threshold": threshold,
        "test_roc_auc": round(roc_auc_score(yte, proba), 4),
        "test_recall_malignant": round(recall_score(yte, pred), 4),
        "test_report": classification_report(yte, pred, target_names=["benign", "malignant"],
                                             output_dict=True),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": search.best_estimator_, "threshold": threshold, "features": names},
                out / "model.joblib")
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != "test_report"}, indent=2, default=str))
