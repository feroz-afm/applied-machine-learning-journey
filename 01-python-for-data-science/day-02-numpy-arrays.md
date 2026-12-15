# Day 2 · NumPy Arrays

## Why NumPy
A NumPy array stores numbers of one type in one block of memory, so maths on whole arrays runs in
C instead of Python loops, often 10-100x faster.

```python
import numpy as np
a = np.array([1, 2, 3])
b = np.zeros((2, 3)); c = np.ones(4); d = np.arange(0, 10, 2); e = np.linspace(0, 1, 5)
a.shape, a.ndim, a.dtype, a.size
```

| Attribute | Meaning |
| --- | --- |
| `shape` | size of each dimension |
| `ndim` | number of dimensions |
| `dtype` | element type, e.g. `int64`, `float64` |
