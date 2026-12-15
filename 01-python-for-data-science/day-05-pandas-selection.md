# Day 5 · Selecting and Filtering Data

| Task | Code |
| --- | --- |
| One column | `df["age"]` |
| Several columns | `df[["age", "salary"]]` |
| Rows by label | `df.loc[0:5, "age"]` |
| Rows by position | `df.iloc[0:5, 0]` |
| Filter | `df[(df.age > 25) & (df.city == "Bogura")]` |
| New column | `df["bmi"] = df.weight / df.height**2` |

Use `&`, `|`, `~` with brackets around each condition; `and`/`or` do not work on Series.
