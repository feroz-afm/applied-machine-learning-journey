import numpy as np
import pytest


def test_descriptive(load):
    m = load("02-statistics/descriptive_stats.py")
    xs = [2, 4, 4, 4, 5, 5, 7, 9]
    assert m.mean(xs) == 5 and m.median(xs) == 4.5 and m.mode(xs) == 4
    assert m.variance(xs, sample=False) == 4 and m.std(xs, sample=False) == 2
    assert m.variance(xs) == pytest.approx(np.var(xs, ddof=1))
    assert m.iqr_outliers([25, 27, 30, 31, 33, 35, 36, 120]) == [120]
    assert m.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1)


def test_distributions(load):
    m = load("02-statistics/distributions.py")
    assert m.normal_pdf(0) == pytest.approx(0.3989, abs=1e-4)
    within = m.empirical_rule(np.random.default_rng(0).normal(size=50_000))
    assert within == pytest.approx([0.683, 0.954, 0.997], abs=0.01)
    skewed = np.random.default_rng(0).exponential(2.0, size=20_000)
    means = m.sample_means(skewed, 100, 1000)
    assert means.mean() == pytest.approx(2.0, rel=0.05)
    assert means.std() == pytest.approx(2.0 / 10, rel=0.15)
    lo, hi = m.confidence_interval([10, 12, 11, 13, 9, 11])
    assert lo < 11 < hi


def test_hypothesis_tests(load):
    m = load("02-statistics/hypothesis_testing.py")
    rng = np.random.default_rng(3)
    same = m.two_sample_z_test(rng.normal(0, 1, 500), rng.normal(0, 1, 500))[1]
    diff = m.two_sample_z_test(rng.normal(0, 1, 500), rng.normal(0.5, 1, 500))[1]
    assert same > 0.01 and diff < 1e-6
    assert m.permutation_test([1, 2, 3, 4], [11, 12, 13, 14], 999) < 0.05
