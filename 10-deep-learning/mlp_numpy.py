"""A two-layer neural network with backpropagation written in NumPy; it solves XOR."""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class TwoLayerNet:
    """With 4 tanh units XOR usually trains in a few thousand steps. Some starting weights
    (seed 0 here) stall in a local minimum at loss ~0.35 and predict 0.5 for two inputs;
    that is a real property of small networks, so the default seed is 1."""

    def __init__(self, n_in, n_hidden, seed=1):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1, (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, 1, (n_hidden, 1))
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.h = np.tanh(X @ self.W1 + self.b1)
        return sigmoid(self.h @ self.W2 + self.b2).ravel()

    def train(self, X, y, lr=0.5, epochs=5000):
        losses = []
        for _ in range(epochs):
            p = self.forward(X)
            losses.append(float(-np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))))
            d_out = (p - y)[:, None] / len(y)  # d loss / d logit for sigmoid + cross-entropy
            dW2 = self.h.T @ d_out
            d_hidden = (d_out @ self.W2.T) * (1 - self.h**2)  # tanh derivative
            dW1 = X.T @ d_hidden
            self.W2 -= lr * dW2
            self.b2 -= lr * d_out.sum(axis=0)
            self.W1 -= lr * dW1
            self.b1 -= lr * d_hidden.sum(axis=0)
        return losses


def numerical_gradient_check(net, X, y, eps=1e-5):
    """Compare one backprop gradient with a finite difference."""
    def loss():
        p = net.forward(X)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    p = net.forward(X)
    d_out = (p - y)[:, None] / len(y)
    analytic = (net.h.T @ d_out)[0, 0]
    net.W2[0, 0] += eps
    up = loss()
    net.W2[0, 0] -= 2 * eps
    down = loss()
    net.W2[0, 0] += eps
    return analytic, (up - down) / (2 * eps)


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0], float)
    net = TwoLayerNet(2, 4)
    losses = net.train(X, y)
    print("loss", round(losses[0], 3), "->", round(losses[-1], 4), "pred", net.forward(X).round(3))
