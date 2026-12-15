# Day 9 · Matplotlib Basics

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, y, label="train"); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
fig.savefig("loss.png", dpi=150, bbox_inches="tight")
```
| Plot | Shows |
| --- | --- |
| `hist` | distribution of one variable |
| `scatter` | relation between two numbers |
| `bar` | values per category |
| `boxplot` | median, spread and outliers |
