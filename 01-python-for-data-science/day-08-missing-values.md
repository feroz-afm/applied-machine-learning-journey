# Day 8 · Handling Missing Values

```python
df.isna().sum()              # missing per column
df.dropna(subset=["target"]) # drop rows with no label
df["age"].fillna(df["age"].median())
```
Mean imputation is sensitive to outliers; median is safer for skewed data. Fit any imputer on the
training split only, then apply it to the test split.
