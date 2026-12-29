import numpy as np
from itertools import combinations

def precedes(p, q):
    dt = q[0] - p[0]
    dx = q[1:] - p[1:]

    return dt > 0 and dt**2 > np.dot(dx, dx)

def count_2chains(points):
    count = 0

    for p, q in combinations(points, 2):
        if precedes(p, q) or precedes(q, p):
            count += 1

    return count

def count_2chains_fast(points):
    points = np.asarray(points)

    t = points[:, 0]
    x = points[:, 1:]

    dt = t[None, :] - t[:, None]
    dx = x[:, None, :] - x[None, :, :]

    dx2 = np.sum(dx**2, axis=2)

    causal = (dt > 0) & (dt**2 > dx2)

    return np.count_nonzero(causal)

def causal_matrix(points):
    points = np.asarray(points)

    t = points[:, 0]
    x = points[:, 1:]

    dt = t[None, :] - t[:, None]
    dx = x[:, None, :] - x[None, :, :]
    dx2 = np.sum(dx**2, axis=2)

    causal = (dt > 0) & (dt**2 > dx2)

    return causal.astype(np.int64)

def count_kchains(points, k):
    C = causal_matrix(points)
    C_power = np.linalg.matrix_power(C, k - 1)

    return np.sum(C_power)

def count_kchains_fast(points, k):
    C = causal_matrix(points)

    counts = np.ones(len(points), dtype=np.int64)

    for _ in range(k - 1):
        counts = C @ counts

    return int(np.sum(counts))

# ---- 周期的な因果関係・C_k の一括計数 ----
def causal_matrix_periodic(points, L=np.inf):
    pts = np.asarray(points, dtype=float)
    t = pts[:, 0]
    dt = t[None, :] - t[:, None]
    dx2 = np.zeros_like(dt)
    for a in range(1, pts.shape[1]):
        dxa = pts[None, :, a] - pts[:, None, a]
        if a == 1 and np.isfinite(L):
            dxa = dxa - L * np.round(dxa / L)
        dx2 += dxa**2
    return ((dt > 0) & (dt**2 > dx2)).astype(np.int64)


def kchain_counts_from_matrix(C, ks=(2, 3, 4)):
    counts = np.ones(C.shape[0], dtype=np.int64)
    out = {1: int(C.shape[0])}
    for k in range(2, max(ks) + 1):
        counts = C @ counts
        out[k] = int(counts.sum())
    return {k: out[k] for k in ks}
