"""Why a single split is noisy, and why the accuracy paradox matters."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def split_spread(X, y, seeds=range(20)):
    """Accuracy of the same model on 20 different random splits."""
    scores = []
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=s, stratify=y)
        scores.append(model().fit(Xtr, ytr).score(Xte, yte))
    return float(np.min(scores)), float(np.max(scores))


def kfold_score(X, y, k=5):
    scores = cross_val_score(model(), X, y, cv=StratifiedKFold(k, shuffle=True, random_state=0))
    return float(scores.mean()), float(scores.std())


def accuracy_paradox(n=1000, fraud_rate=0.01, seed=0):
    """Always predicting the majority class: high accuracy, zero recall."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.normal(size=(n, 3))
    pred = DummyClassifier(strategy="most_frequent").fit(X, y).predict(X)
    return accuracy_score(y, pred), recall_score(y, pred, zero_division=0)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    print("single split range:", split_spread(X, y))
    print("5-fold mean, std:  ", kfold_score(X, y))
    print("accuracy, recall:  ", accuracy_paradox())
