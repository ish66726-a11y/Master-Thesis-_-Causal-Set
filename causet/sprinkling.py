import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln

def sprinkle_diamond(n, d, seed=None):
    rng = np.random.default_rng(seed)

    points = []

    while len(points) < n:
        point = rng.uniform(-0.5, 0.5, size=d)

        t = point[0]
        x = point[1:]

        if np.linalg.norm(x) <= 0.5 - abs(t):
            points.append(point)

    return np.array(points)

# ---- 円柱時空対応・ダイヤの幾何 ----
def lam_to_L(lam):
    return np.inf if lam == 0 else 1.0 / lam


def sprinkle_diamond_fast(n, d, L=np.inf, seed=None):
    rng = np.random.default_rng(seed)
    half = np.full(d, 0.5)
    if np.isfinite(L):
        half[1] = min(0.5, L / 2.0)
    out = np.empty((0, d))
    while len(out) < n:
        m = 8 * (n - len(out)) + 1024
        cand = rng.uniform(-half, half, size=(m, d))
        keep = np.linalg.norm(cand[:, 1:], axis=1) <= 0.5 - np.abs(cand[:, 0])
        out = np.vstack([out, cand[keep]])
    return out[:n]


def in_diamond_periodic(points, L=np.inf):
    pts = np.asarray(points, dtype=float)
    x = pts[:, 1:].copy()
    if np.isfinite(L):
        x[:, 0] -= L * np.round(x[:, 0] / L)
    return np.linalg.norm(x, axis=1) < 0.5 - np.abs(pts[:, 0])


def diamond_volume(d, L=np.inf):
    omega = np.pi ** ((d - 2) / 2) / np.exp(gammaln(d / 2))
    half_L = L / 2.0 if np.isfinite(L) else np.inf

    def F(r):
        m = min(r, half_L)
        if m <= 0:
            return 0.0
        val, _ = quad(lambda x: max(r * r - x * x, 0.0) ** ((d - 2) / 2), -m, m)
        return omega * val

    pts = [half_L] if half_L < 0.5 else None
    V, _ = quad(F, 0.0, 0.5, points=pts)
    return 2.0 * V
