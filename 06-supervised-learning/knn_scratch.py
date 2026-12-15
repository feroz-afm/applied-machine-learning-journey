"""k-nearest neighbours from scratch (majority vote with Euclidean distance)."""
from collections import Counter

import numpy as np


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = np.asarray(X, float), np.asarray(y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        d = np.sqrt(((X[:, None, :] - self.X[None, :, :]) ** 2).sum(axis=-1))
        nearest = np.argsort(d, axis=1)[:, : self.k]
        return np.array([Counter(self.y[row]).most_common(1)[0][0] for row in nearest])


if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
    for k in (1, 3, 5, 15):
        print(k, (KNN(k).fit(Xtr, ytr).predict(Xte) == yte).mean().round(3))
