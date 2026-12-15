import numpy as np
import pytest


def test_perceptron_limits(load):
    m = load("10-deep-learning/perceptron.py")
    for gate in ("AND", "OR"):
        w, b = m.train_perceptron(m.X_LOGIC, m.TARGETS[gate])
        assert m.accuracy(m.X_LOGIC, m.TARGETS[gate], w, b) == 1.0
    w, b = m.train_perceptron(m.X_LOGIC, m.TARGETS["XOR"])
    assert m.accuracy(m.X_LOGIC, m.TARGETS["XOR"], w, b) < 1.0


def test_mlp_learns_xor_and_gradients_are_right(load):
    m = load("10-deep-learning/mlp_numpy.py")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0], float)
    net = m.TwoLayerNet(2, 4)
    analytic, numeric = m.numerical_gradient_check(net, X, y)
    assert analytic == pytest.approx(numeric, rel=1e-4)
    losses = net.train(X, y)
    assert losses[-1] < 0.05 < losses[0]
    assert (net.forward(X).round() == y).all()


def test_some_starts_stall_in_a_local_minimum(load):
    m = load("10-deep-learning/mlp_numpy.py")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([0, 1, 1, 0], float)
    assert m.TwoLayerNet(2, 4, seed=0).train(X, y)[-1] > 0.3
