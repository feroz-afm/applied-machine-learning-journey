"""A ColumnTransformer pipeline that imputes, encodes and scales mixed data."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUMERIC = ["age", "income"]
NOMINAL = ["city"]
ORDINAL = ["education"]
EDUCATION_ORDER = [["SSC", "HSC", "BSc", "MSc"]]


def build_preprocessor():
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ordinal = OrdinalEncoder(categories=EDUCATION_ORDER)
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("nom", nominal, NOMINAL),
        ("ord", ordinal, ORDINAL),
    ])


def example_frame():
    return pd.DataFrame({
        "age": [22, 35, None, 41],
        "income": [20_000, 45_000, 30_000, None],
        "city": ["Bogura", "Dhaka", "Bogura", None],
        "education": ["HSC", "MSc", "BSc", "SSC"],
    })


if __name__ == "__main__":
    pre = build_preprocessor()
    out = pre.fit_transform(example_frame())
    print(pre.get_feature_names_out())
    print(out.round(2))
