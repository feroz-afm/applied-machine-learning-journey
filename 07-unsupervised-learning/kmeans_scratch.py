"""k-means clustering from scratch (Lloyd's algorithm with k-means++ start)."""
import numpy as np


def kmeans_plus_plus(X, k, rng):
    centers = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        centers.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centers)


def kmeans(X, k, max_iter=100, seed=0, n_init=10):
    """Best of n_init runs: one run can get stuck with two centres in the same cluster."""
    rng = np.random.default_rng(seed)
    runs = [_lloyd(np.asarray(X, float), k, max_iter, rng) for _ in range(n_init)]
    return min(runs, key=lambda run: run[2])


def _lloyd(X, k, max_iter, rng):
    centers = kmeans_plus_plus(X, k, rng)
    for _ in range(max_iter):
        labels = np.argmin(((X[:, None] - centers[None]) ** 2).sum(-1), axis=1)
        new = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j]
                        for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    inertia = float(((X - centers[labels]) ** 2).sum())
    return labels, centers, inertia


def elbow(X, ks=range(1, 8)):
    return {k: round(kmeans(X, k)[2], 2) for k in ks}


if __name__ == "__main__":
    from sklearn.datasets import make_blobs

    X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=4)
    print(elbow(X))
