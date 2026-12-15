import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def test_linear_regression_methods_agree(load):
    m = load("06-supervised-learning/linear_regression_scratch.py")
    X, y = m.make_data()
    sk = LinearRegression().fit(X, y)
    expected = np.r_[sk.intercept_, sk.coef_]
    w_gd, history = m.gradient_descent(X, y)
    assert np.allclose(w_gd, expected, atol=1e-3)
    assert np.allclose(m.normal_equation(X, y), expected)
    assert history[-1] < history[0]
    assert m.r2_score(y, m.add_bias(X) @ w_gd) > 0.95
    ridge, _ = m.gradient_descent(X, y, l2=1.0)
    assert np.abs(ridge[1:]).sum() < np.abs(w_gd[1:]).sum()


def test_logistic_regression_matches_sklearn(load):
    m = load("06-supervised-learning/logistic_regression_scratch.py")
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    ours = m.LogisticRegressionGD().fit(sc.transform(Xtr), ytr)
    acc = (ours.predict(sc.transform(Xte)) == yte).mean()
    sk = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr).score(sc.transform(Xte), yte)
    assert acc > 0.95 and abs(acc - sk) < 0.03
    assert m.log_loss(np.array([1, 0]), np.array([0.9, 0.1])) == pytest.approx(0.1054, abs=1e-4)


def test_knn_matches_sklearn(load):
    m = load("06-supervised-learning/knn_scratch.py")
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
    ours = m.KNN(5).fit(Xtr, ytr).predict(Xte)
    theirs = KNeighborsClassifier(5).fit(Xtr, ytr).predict(Xte)
    assert (ours == theirs).mean() > 0.97


def test_model_comparison(load):
    m = load("06-supervised-learning/model_comparison.py")
    X, y = load_breast_cancer(return_X_y=True)
    small = {k: m.MODELS[k] for k in ("Logistic Regression", "Decision Tree")}
    rows = m.compare(X, y, small)
    assert rows[0][0] == "Logistic Regression" and rows[0][1] > 0.95
