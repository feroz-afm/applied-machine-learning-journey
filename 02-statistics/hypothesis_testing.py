"""A two-sample z-test and a permutation test, written out step by step."""
import math

import numpy as np


def normal_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def two_sample_z_test(a, b):
    """Return (z, two-sided p-value) for H0: mean(a) == mean(b). Fine for large samples."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = (a.mean() - b.mean()) / se
    return z, 2 * (1 - normal_cdf(abs(z)))


def permutation_test(a, b, n_permutations=5000, seed=0):
    """p-value from shuffling group labels; makes no normality assumption."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    observed = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    hits = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        if abs(pooled[: len(a)].mean() - pooled[len(a):].mean()) >= observed:
            hits += 1
    return (hits + 1) / (n_permutations + 1)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    old_design, new_design = rng.normal(5.0, 1.0, 300), rng.normal(5.3, 1.0, 300)
    print(two_sample_z_test(old_design, new_design))
    print(permutation_test(old_design, new_design, 2000))
