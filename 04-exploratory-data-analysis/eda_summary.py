"""A quick, reusable EDA summary for any DataFrame (tested on the Iris data)."""
import pandas as pd
from sklearn.datasets import load_iris


def overview(df):
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "numeric": df.select_dtypes("number").columns.tolist(),
        "categorical": df.select_dtypes(exclude="number").columns.tolist(),
        "missing": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


def strongest_correlations(df, n=3):
    corr = df.corr(numeric_only=True).abs()
    pairs = [
        (a, b, round(corr.loc[a, b], 3))
        for i, a in enumerate(corr.columns)
        for b in corr.columns[i + 1:]
    ]
    return sorted(pairs, key=lambda p: p[2], reverse=True)[:n]


def class_balance(series):
    return series.value_counts(normalize=True).round(3).to_dict()


def iris_frame():
    data = load_iris(as_frame=True)
    df = data.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(data.target_names)))
    return df.drop(columns="target")


if __name__ == "__main__":
    df = iris_frame()
    print(overview(df))
    print(strongest_correlations(df))
    print(class_balance(df["species"]))
    print(df.groupby("species").mean().round(2))
