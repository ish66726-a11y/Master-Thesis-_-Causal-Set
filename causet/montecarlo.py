import numpy as np
import pandas as pd

from .estimators import (
    falling_factorial,
    safe_kchain_dimension,
    safe_mm_dimension,
)
from .relations import causal_matrix_periodic, kchain_counts_from_matrix
from .sprinkling import diamond_volume, lam_to_L, sprinkle_diamond_fast

BASE_SEED = 2026
KS = (2, 3, 4)
ESTIMATORS = {"MM": "d_MM", "k3": "d_k3", "k4": "d_k4"} 


def fractions_from_points(points, L=np.inf):
    N = len(points)
    cnt = kchain_counts_from_matrix(causal_matrix_periodic(points, L))
    return (
        cnt[2] / (N * (N - 1) / 2),
        cnt[3] / falling_factorial(N, 3),
        cnt[4] / falling_factorial(N, 4),
    )


def run_config(d, N, lam, trials, tag=0, base_seed=BASE_SEED):
    L = lam_to_L(lam)
    ff = {k: falling_factorial(N, k) for k in KS}
    seeds = np.random.SeedSequence(
        [base_seed, tag, d, N, int(round(1000 * lam))]
    ).spawn(trials)
    rec = []
    for ss in seeds:
        pts = sprinkle_diamond_fast(N, d, L=L, seed=ss)
        cnt = kchain_counts_from_matrix(causal_matrix_periodic(pts, L))
        r = cnt[2] / (N * (N - 1) / 2)
        rec.append({
            "r": r,
            "frac3": cnt[3] / ff[3],
            "frac4": cnt[4] / ff[4],
            "d_MM": safe_mm_dimension(r),
            "d_k2": safe_kchain_dimension(cnt[2], N, 2),
            "d_k3": safe_kchain_dimension(cnt[3], N, 3),
            "d_k4": safe_kchain_dimension(cnt[4], N, 4),
        })
    return pd.DataFrame(rec)


def summarize_estimators(df, N, d_ref, meta):
    rows = []
    for name, col in ESTIMATORS.items():
        x = df[col].to_numpy(dtype=float)
        ok = np.isfinite(x)
        n_ok = int(ok.sum())
        ref = float(d_ref[name])
        row = dict(meta, N=N, est=name, trials=len(x), n_ok=n_ok,
                   fail_rate=1.0 - n_ok / len(x), ref=ref)
        if n_ok >= 2:
            mean = x[ok].mean()
            sd = x[ok].std(ddof=1)
            se = sd / np.sqrt(n_ok)
            row.update(mean=mean, bias=mean - ref, sd=sd, se=se,
                       ci_lo=mean - 1.96 * se, ci_hi=mean + 1.96 * se,
                       sd_sqrtN=sd * np.sqrt(N),
                       rmse=float(np.sqrt(np.mean((x[ok] - ref) ** 2))))
        else:
            row.update(mean=np.nan, bias=np.nan, sd=np.nan, se=np.nan,
                       ci_lo=np.nan, ci_hi=np.nan, sd_sqrtN=np.nan, rmse=np.nan)
        rows.append(row)
    return rows


def scan_grid(d, lam_list, N_list, trials, ref=None, tag=0, base_seed=BASE_SEED):
    rows = []
    for lam in lam_list:
        L = lam_to_L(lam)
        V = diamond_volume(d, L)
        if ref is None:
            d_ref = {e: float(d) for e in ESTIMATORS}
        else:
            rr = ref[(ref["d"] == d) & (ref["lam"] == lam)].iloc[0]
            d_ref = {e: rr[f"deff_{e}"] for e in ESTIMATORS}
        for N in N_list:
            df = run_config(d, N, lam, trials, tag=tag, base_seed=base_seed)
            ell = (V / N) ** (1.0 / d)
            meta = dict(d=d, lam=lam, L=L, V=V, ell=ell, L_over_ell=L / ell)
            rows += summarize_estimators(df, N, d_ref, meta)
            print(f"  done d={d} lam={lam} N={N}", flush=True)
    return pd.DataFrame(rows)


def fit_sd_scaling(summary, group_cols):
    rows = []
    for key, g in summary.groupby(group_cols):
        g = g.dropna(subset=["sd"])
        g = g[g["sd"] > 0]
        if len(g) < 3:
            continue
        slope, _ = np.polyfit(np.log(g["N"]), np.log(g["sd"]), 1)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(group_cols, key)), "slope": slope, "n_points": len(g)})
    return pd.DataFrame(rows)
