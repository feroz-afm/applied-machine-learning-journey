"""Linear regression three ways: gradient descent, normal equation and scikit-learn."""
import numpy as np
from sklearn.linear_model import LinearRegression


def add_bias(X):
    return np.c_[np.ones(len(X)), X]


def normal_equation(X, y):
    Xb = add_bias(X)
    return np.linalg.pinv(Xb.T @ Xb) @ Xb.T @ y


def gradient_descent(X, y, lr=0.1, epochs=2000, l2=0.0):
    """Batch gradient descent on mean squared error, with optional ridge penalty."""
    Xb = add_bias(X)
    w = np.zeros(Xb.shape[1])
    history = []
    for _ in range(epochs):
        error = Xb @ w - y
        grad = 2 * Xb.T @ error / len(y)
        grad[1:] += 2 * l2 * w[1:]  # do not penalise the bias
        w -= lr * grad
        history.append(float(np.mean(error**2)))
    return w, history


def r2_score(y, pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2)


def make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 2))
    y = 4 + 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.5, n)
    return X, y


if __name__ == "__main__":
    X, y = make_data()
    w_gd, hist = gradient_descent(X, y)
    sk = LinearRegression().fit(X, y)
    print("gradient descent:", w_gd.round(3))
    print("normal equation: ", normal_equation(X, y).round(3))
    print("scikit-learn:    ", np.r_[sk.intercept_, sk.coef_].round(3))
    print("R^2:", round(r2_score(y, add_bias(X) @ w_gd), 4))
