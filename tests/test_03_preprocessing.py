import numpy as np
import pandas as pd


def test_missing_and_outliers(load):
    m = load("03-data-preprocessing/missing_and_outliers.py")
    df = pd.DataFrame({"a": [1, None, None], "b": [1, 2, None]})
    report = m.missing_report(df)
    assert report.index[0] == "a" and report.loc["a", "percent"] == 66.7
    train = np.array([[1.0], [np.nan], [3.0], [100.0]])
    test = np.array([[np.nan]])
    tr, te, stats = m.impute_train_test(train, test)
    assert stats[0] == 3.0 and te[0, 0] == 3.0
    capped = m.cap_outliers(pd.Series([10, 11, 12, 13, 500]))
    assert capped.max() < 500


def test_preprocessor(load):
    m = load("03-data-preprocessing/encoding_and_scaling.py")
    pre = m.build_preprocessor()
    out = pre.fit_transform(m.example_frame())
    names = list(pre.get_feature_names_out())
    assert out.shape == (4, len(names)) and not np.isnan(out).any()
    assert "nom__city_Bogura" in names
    assert np.allclose(out[:, 0].mean(), 0)
    assert out[:, names.index("ord__education")].tolist() == [1, 3, 2, 0]
