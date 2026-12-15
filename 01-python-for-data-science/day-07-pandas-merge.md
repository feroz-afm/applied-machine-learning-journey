# Day 7 · Merging and Joining

| Function | Use |
| --- | --- |
| `pd.concat([a, b])` | stack tables with the same columns |
| `a.merge(b, on="id", how="left")` | SQL-style join |

`how` can be `inner`, `left`, `right`, `outer`. After a merge, check row counts: duplicate keys
multiply rows.
