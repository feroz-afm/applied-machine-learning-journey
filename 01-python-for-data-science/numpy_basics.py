"""NumPy examples from Days 2-3: creation, vectorised maths and broadcasting."""
import numpy as np


def standardize(x):
    """Column-wise z-score: (x - mean) / std, using broadcasting."""
    x = np.asarray(x, dtype=float)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def pairwise_distances(points):
    """Euclidean distances between all rows, without Python loops."""
    p = np.asarray(points, dtype=float)
    diff = p[:, None, :] - p[None, :, :]
    return np.sqrt((diff**2).sum(axis=-1))


def loop_vs_vector(n=100_000):
    """Same sum of squares with a loop and with NumPy."""
    data = np.arange(n)
    loop = sum(int(v) * int(v) for v in data)
    vector = int((data.astype(np.int64) ** 2).sum())
    return loop, vector


if __name__ == "__main__":
    print(standardize([[1, 10], [2, 20], [3, 30]]))
    print(pairwise_distances([[0, 0], [3, 4]]))
    print(loop_vs_vector(10))
