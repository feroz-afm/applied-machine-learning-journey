# Day 3 · NumPy Operations and Broadcasting

## Vectorised maths
`a + b`, `a * 2`, `np.sqrt(a)`, `a @ b` (matrix product) work element by element without loops.

## Broadcasting
Shapes are compared from the right; a dimension of size 1 stretches to match.
`(3, 1) + (1, 4) -> (3, 4)`.

## Aggregations
`a.sum()`, `a.mean(axis=0)` (per column), `a.max(axis=1)` (per row), `np.argmax(a)`.

## Indexing
`a[1:3]`, boolean masks `a[a > 0]`, fancy indexing `a[[0, 2]]`, `reshape`, `T` (transpose).
