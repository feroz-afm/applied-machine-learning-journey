# Day 4 · pandas Series and DataFrame

## Two core objects
- **Series**: one labelled column.
- **DataFrame**: a table of Series sharing one index.

```python
import pandas as pd
df = pd.read_csv("data.csv")
df.head(); df.info(); df.describe(); df.shape; df.dtypes
```
`info()` shows missing values and types; `describe()` gives count, mean, std and quartiles.
