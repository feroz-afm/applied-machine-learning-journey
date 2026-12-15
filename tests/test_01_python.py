import numpy as np


def test_numpy(load):
    m = load("01-python-for-data-science/numpy_basics.py")
    z = m.standardize([[1, 10], [2, 20], [3, 30]])
    assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)
    assert m.pairwise_distances([[0, 0], [3, 4]])[0, 1] == 5
    loop, vector = m.loop_vs_vector(1000)
    assert loop == vector


def test_pandas(load):
    m = load("01-python-for-data-science/pandas_basics.py")
    df = m.fill_cgpa_by_dept(m.students())
    assert df["cgpa"].isna().sum() == 0 and df.loc[2, "cgpa"] == 3.20
    summary = m.dept_summary(df)
    assert summary.loc["CSE", "students"] == 3
    assert m.with_city_info(df)["division"].tolist().count("Rajshahi") == 4
