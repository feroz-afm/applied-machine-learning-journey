"""pandas examples from Days 4-8: filtering, groupby, merge and missing values."""
import pandas as pd


def students():
    return pd.DataFrame({
        "name": ["Feroz", "Naim", "Rahim", "Karim", "Sadia"],
        "dept": ["CSE", "CSE", "EEE", "EEE", "CSE"],
        "cgpa": [3.75, 3.60, None, 3.20, 3.90],
        "city": ["Bogura", "Rajshahi", "Bogura", "Dhaka", "Bogura"],
    })


def fill_cgpa_by_dept(df):
    """Fill missing CGPA with the median of the same department."""
    out = df.copy()
    out["cgpa"] = out["cgpa"].fillna(out.groupby("dept")["cgpa"].transform("median"))
    return out


def dept_summary(df):
    return df.groupby("dept").agg(students=("name", "size"), avg_cgpa=("cgpa", "mean")).round(2)


def with_city_info(df):
    cities = pd.DataFrame({
        "city": ["Bogura", "Rajshahi", "Dhaka"],
        "division": ["Rajshahi", "Rajshahi", "Dhaka"],
    })
    return df.merge(cities, on="city", how="left")


if __name__ == "__main__":
    df = fill_cgpa_by_dept(students())
    print(df[df["city"] == "Bogura"])
    print(dept_summary(df))
    print(with_city_info(df))
