"""Principal Component Analysis with the eigen-decomposition of the covariance matrix."""
import numpy as np


def pca(X, n_components):
    X = np.asarray(X, float)
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = np.cov(Xc, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    components = vectors[:, :n_components]
    return Xc @ components, components, values / values.sum()


if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(load_iris().data)
    projected, _, ratio = pca(X, 2)
    print("explained variance:", ratio.round(3), "first two:", ratio[:2].sum().round(3))
