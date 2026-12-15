"""Imputation and outlier capping with pandas and scikit-learn."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


def missing_report(df):
    """Count and percentage of missing values per column, worst first."""
    count = df.isna().sum()
    report = pd.DataFrame({"missing": count, "percent": (100 * count / len(df)).round(1)})
    return report.sort_values("missing", ascending=False)


def impute_train_test(train, test, strategy="median"):
    """Fit on train only, then transform both: no information flows from test."""
    imputer = SimpleImputer(strategy=strategy)
    return imputer.fit_transform(train), imputer.transform(test), imputer.statistics_


def cap_outliers(series, k=1.5):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return series.clip(q1 - k * iqr, q3 + k * iqr)


if __name__ == "__main__":
    df = pd.DataFrame({"age": [22, np.nan, 35, 41, np.nan], "income": [20, 25, np.nan, 30, 400]})
    print(missing_report(df))
    print(cap_outliers(df["income"].dropna()))
