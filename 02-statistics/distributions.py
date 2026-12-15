"""Sampling, the normal distribution and the Central Limit Theorem with NumPy."""
import math

import numpy as np


def normal_pdf(x, mu=0.0, sigma=1.0):
    return math.exp(-((x - mu) ** 2) / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi))


def empirical_rule(samples):
    """Share of samples within 1, 2 and 3 standard deviations (about 68/95/99.7 % if normal)."""
    x = np.asarray(samples)
    mu, sd = x.mean(), x.std()
    return [float(np.mean(np.abs(x - mu) <= k * sd)) for k in (1, 2, 3)]


def sample_means(population, sample_size, n_samples, seed=0):
    """Central Limit Theorem: means of samples are close to normal even if the data is not."""
    rng = np.random.default_rng(seed)
    pop = np.asarray(population)
    return rng.choice(pop, size=(n_samples, sample_size)).mean(axis=1)


def confidence_interval(sample, z=1.96):
    """Approximate 95 % CI for the mean: x_bar +/- z * s / sqrt(n)."""
    x = np.asarray(sample, dtype=float)
    half = z * x.std(ddof=1) / math.sqrt(len(x))
    return x.mean() - half, x.mean() + half


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    print(empirical_rule(rng.normal(size=100_000)))
    skewed = rng.exponential(scale=2.0, size=50_000)
    means = sample_means(skewed, 50, 2000)
    print(round(skewed.mean(), 3), round(means.mean(), 3), round(means.std(), 3))
    print(confidence_interval(rng.normal(70, 10, size=200)))
