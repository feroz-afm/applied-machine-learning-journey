import numpy as np
import pandas as pd


def test_transformations(load):
    m = load("05-feature-engineering/transformations.py")
    x = np.random.default_rng(0).lognormal(10, 1, 2000)
    assert abs(pd.Series(m.log_transform(x)).skew()) < abs(pd.Series(x).skew())
    assert m.log_transform([0])[0] == 0
    assert abs(m.yeo_johnson(x).mean()) < 1e-6
    assert sorted(set(m.age_bins(range(18, 70)))) == [0, 1, 2, 3]
    X, names = m.poly_features(np.array([[2, 3]]))
    assert X.tolist() == [[2, 3, 4, 6, 9]] and list(names) == ["x1", "x2", "x1^2", "x1 x2", "x2^2"]
    d = m.date_features(["2026-12-11", "2026-12-14"])
    assert d["is_weekend_bd"].tolist() == [True, False]


def test_feature_selection(load):
    m = load("05-feature-engineering/feature_selection.py")
    X, y, names = m.data()
    assert m.drop_constant(X).shape[1] == X.shape[1]
    mi = m.top_k_mutual_info(X, y, names)
    assert len(mi) == 5 and "worst perimeter" in mi
    assert len(m.forest_importance(X, y, names)) == 5
    assert m.cv_accuracy(X, y, k=10) > 0.93
