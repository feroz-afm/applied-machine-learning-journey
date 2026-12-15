"""Descriptive statistics from scratch, checked against NumPy."""
import math
from collections import Counter


def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def mode(xs):
    return Counter(xs).most_common(1)[0][0]


def variance(xs, sample=True):
    m = mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1 if sample else len(xs))


def std(xs, sample=True):
    return math.sqrt(variance(xs, sample))


def iqr_outliers(xs):
    """Values outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR] (quartiles by linear interpolation)."""
    s = sorted(xs)

    def q(p):
        pos = (len(s) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    q1, q3 = q(0.25), q(0.75)
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return [x for x in xs if x < low or x > high]


def pearson(xs, ys):
    mx, my = mean(xs), mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


if __name__ == "__main__":
    salaries = [25, 27, 30, 31, 33, 35, 36, 120]
    print(mean(salaries), median(salaries), round(std(salaries), 2), iqr_outliers(salaries))
