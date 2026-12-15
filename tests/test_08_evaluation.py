import numpy as np
import pytest
from sklearn import metrics


def test_metrics_match_sklearn(load):
    m = load("08-model-evaluation/metrics_scratch.py")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    scores = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    pred = (scores > 0.5).astype(int)
    p, r, f1 = m.precision_recall_f1(y, pred)
    assert p == pytest.approx(metrics.precision_score(y, pred))
    assert r == pytest.approx(metrics.recall_score(y, pred))
    assert f1 == pytest.approx(metrics.f1_score(y, pred))
    assert m.roc_auc(y, scores) == pytest.approx(metrics.roc_auc_score(y, scores))
    reg = m.regression_metrics([3, 5, 7], [2, 5, 9])
    assert reg["MAE"] == pytest.approx(1) and reg["RMSE"] == pytest.approx(np.sqrt(5 / 3))


def test_validation_strategies(load):
    m = load("08-model-evaluation/validation_strategies.py")
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    low, high = m.split_spread(X, y, seeds=range(8))
    assert high - low > 0.01
    mean, std = m.kfold_score(X, y)
    assert mean > 0.95 and std < 0.05
    acc, rec = m.accuracy_paradox()
    assert acc > 0.97 and rec == 0
