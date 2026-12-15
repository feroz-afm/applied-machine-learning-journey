"""Common feature transformations with pandas and scikit-learn."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures, PowerTransformer


def log_transform(values):
    """log(1 + x) keeps zeros valid and pulls in a long right tail."""
    return np.log1p(np.asarray(values, dtype=float))


def yeo_johnson(values):
    return PowerTransformer(method="yeo-johnson").fit_transform(np.asarray(values).reshape(-1, 1))


def age_bins(ages, n_bins=4):
    binner = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile")
    return binner.fit_transform(np.asarray(ages, dtype=float).reshape(-1, 1)).ravel().astype(int)


def poly_features(X, degree=2):
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    return poly.fit_transform(X), poly.get_feature_names_out(["x1", "x2"])


def date_features(dates):
    d = pd.to_datetime(pd.Series(dates))
    return pd.DataFrame({
        "year": d.dt.year,
        "month": d.dt.month,
        "day_of_week": d.dt.dayofweek,
        "is_weekend_bd": d.dt.dayofweek.isin([4, 5]),  # Friday and Saturday in Bangladesh
    })


if __name__ == "__main__":
    incomes = np.random.default_rng(0).lognormal(10, 1, 1000)
    print(pd.Series(incomes).skew().round(2), pd.Series(log_transform(incomes)).skew().round(2))
    print(poly_features(np.array([[2, 3]]))[1])
    print(date_features(["2026-12-11", "2026-12-14"]))
