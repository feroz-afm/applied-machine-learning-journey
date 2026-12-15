# Day 6 · GroupBy and Aggregation

Split - apply - combine:
```python
df.groupby("department")["salary"].mean()
df.groupby(["city", "gender"]).agg(count=("id", "size"), avg=("salary", "mean"))
df.pivot_table(index="city", columns="year", values="sales", aggfunc="sum")
```
`value_counts()` is the quickest way to count categories.
