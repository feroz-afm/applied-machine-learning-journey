# Day 1 · Python Refresher for Data Science

## Why Python for ML
Readable syntax, a huge ecosystem (NumPy, pandas, scikit-learn, PyTorch) and notebooks for experiments.

## Must-know pieces
| Concept | Example |
| --- | --- |
| List comprehension | `[x**2 for x in range(5)]` |
| Dictionary | `{"name": "Feroz", "cgpa": 3.75}` |
| Function | `def mean(xs): return sum(xs) / len(xs)` |
| Lambda | `sorted(rows, key=lambda r: r[1])` |
| f-string | `f"accuracy = {acc:.2%}"` |

## Environment
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
