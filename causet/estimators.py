import math

import numpy as np
from scipy.special import gammaln
from scipy.optimize import brentq


def mm_ordering_fraction(d):
    return np.exp(
        gammaln(d + 1)
        + gammaln(d / 2)
        - gammaln(1.5 * d)
    ) / 2


def mm_dimension(r):
    return brentq(
        lambda d:
            mm_ordering_fraction(d) - r,
        1.0,
        20.0,
    )


def kchain_fraction(d, k):
    log_chi = (
        -np.log(k)
        + (k - 1)
        * (gammaln(d + 1) - np.log(2))
        + gammaln(d / 2)
        + gammaln(d)
        - gammaln(k * d / 2)
        - gammaln((k + 1) * d / 2)
    )

    return np.exp(log_chi)


def falling_factorial(n, k):
    if k < 1 or k > n:
        raise ValueError(
            "k must satisfy 1 <= k <= n."
        )

    return math.prod(
        range(n - k + 1, n + 1)
    )


def kchain_dimension(c_k, n, k):
    if k < 2 or k > n:
        raise ValueError(
            "k must satisfy 2 <= k <= n."
        )

    if c_k <= 0:
        raise ValueError(
            "C_k must be positive."
        )

    observed = (
        c_k
        / falling_factorial(n, k)
    )

    return brentq(
        lambda d:
            kchain_fraction(d, k)
            - observed,
        1.0,
        20.0,
    )

# ---- 推定失敗を nan で返すラッパ・期待値側の逆関数 ----
def safe_mm_dimension(r):
    try:
        return mm_dimension(r)
    except (ValueError, RuntimeError):
        return np.nan


def safe_kchain_dimension(c_k, n, k):
    try:
        return kchain_dimension(c_k, n, k)
    except (ValueError, RuntimeError):
        return np.nan


def dimension_from_fraction(frac, k):
    try:
        return brentq(lambda d: kchain_fraction(d, k) - frac, 1.0, 20.0)
    except (ValueError, RuntimeError):
        return np.nan
