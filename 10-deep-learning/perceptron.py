"""Rosenblatt's perceptron: learns AND and OR, but not XOR (not linearly separable)."""
import numpy as np

X_LOGIC = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
TARGETS = {
    "AND": np.array([0, 0, 0, 1]),
    "OR": np.array([0, 1, 1, 1]),
    "XOR": np.array([0, 1, 1, 0]),
}


def train_perceptron(X, y, lr=0.1, epochs=50):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        for xi, target in zip(X, y, strict=True):
            error = target - int(xi @ w + b > 0)
            w += lr * error * xi
            b += lr * error
    return w, b


def accuracy(X, y, w, b):
    return float(np.mean((X @ w + b > 0).astype(int) == y))


if __name__ == "__main__":
    for gate, y in TARGETS.items():
        w, b = train_perceptron(X_LOGIC, y)
        print(gate, accuracy(X_LOGIC, y, w, b))
