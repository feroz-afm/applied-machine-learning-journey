"""Load the saved model and score new measurements."""
from pathlib import Path

import joblib
import numpy as np


def load_model(path="outputs/model.joblib"):
    return joblib.load(Path(path))


def predict(bundle, rows):
    proba = bundle["model"].predict_proba(np.asarray(rows, dtype=float))[:, 1]
    return [{"malignant_probability": round(float(p), 4),
             "label": "malignant" if p >= bundle["threshold"] else "benign"} for p in proba]


if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer

    bundle = load_model()
    print(predict(bundle, load_breast_cancer().data[:3]))
