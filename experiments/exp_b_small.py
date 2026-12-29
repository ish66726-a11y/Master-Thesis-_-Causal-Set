"""実験 B：小さい因果集合での次元推定（第6章、付録B）。

B1・B2  simulate(): 点数を固定 N または Poisson で与え、各試行の n, R, C3, C4, 孤立点数を記録
B3      analyze():  推定量 4 つ × 失敗の扱い 3 つの統計量
B4      extra():    d_ens の標準誤差と、孤立点を除いた後の内訳
B5      check():    素朴な実装による数え直しなどの確認（画面に出力するだけ）

推定量 E（比 p と比べる関数 f_E）
    MM     p = R / C(n,2)   f = f_MM    本論文の定義
    MM_AC  p = 2R / n^2     f = f_MM    Abajian–Carlip 式 (2.2) の C2/C1^2 = f0 と同じ
    k3     p = C3 / (n)_3   f = chi_3
    k4     p = C4 / (n)_4   f = chi_4

失敗の扱い
    drop        p=0 や n<k の試行を捨てる
    zero        それらを次元 0 として平均に入れる
    remove_iso  孤立点を除いて n を n - n_iso にしてから推定し、残りの失敗は捨てる
"""
import sys
from pathlib import Path

if __package__ in (None, ""):  # このファイルを直接実行したとき
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from causet.estimators import kchain_fraction, mm_ordering_fraction
from causet.relations import causal_matrix_periodic, kchain_counts_from_matrix
from causet.sprinkling import sprinkle_diamond_fast
from experiments.base import Experiment

D_LO, D_HI = 1.0, 20.0
EST = {
    "MM": {"k": 2, "f": mm_ordering_fraction},
    "MM_AC": {"k": 2, "f": mm_ordering_fraction},
    "k3": {"k": 3, "f": lambda d: kchain_fraction(d, 3)},
    "k4": {"k": 4, "f": lambda d: kchain_fraction(d, 4)},
}
TREATMENTS = ("drop", "zero", "remove_iso")


def falling(n, k):
    """(n)_k = n(n-1)...(n-k+1)。配列にも使える（n<k では 0）。"""
    n = np.asarray(n, dtype=float)
    out = np.ones_like(n)
    for j in range(k):
        out *= np.clip(n - j, 0, None)
    return out


class ExperimentB(Experiment):
    name = "B"
    subdir = "b_small"
    outputs = ("b2_summary", "b4_dens_se")
    DIMS = (2, 3, 4, 5)
    TAG = {"fixed": 500, "poisson": 510}  # 乱数の種の一部。変えると本文の数値と一致しなくなる
    N_CHECK = 200  # check() で数え直す試行数

    def __init__(self, env):
        super().__init__(env)
        if env.quick:
            self.trials = 500
            self.n_list = [2, 3, 5, 10, 20]
            self.nbar_list = [1, 3, 10, 20]
        else:
            self.trials = 20000
            self.n_list = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50]
            self.nbar_list = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
        self._cache = {}

    # ------------------------------------------------------------ 試行 (B1, B2)
    def seeds(self, setting, d, size):
        """条件ごとの点数と、試行ごとの種。"""
        key = int(round(1000 * size)) if setting == "poisson" else int(size)
        ss = np.random.SeedSequence([self.env.base_seed, self.TAG[setting], d, key, 0])
        count_ss, *pt_seeds = ss.spawn(self.trials + 1)
        if setting == "poisson":
            ns = np.random.default_rng(count_ss).poisson(size, size=self.trials)
        else:
            ns = np.full(self.trials, int(size))
        return ns, pt_seeds

    @staticmethod
    def count_one(n, d, seed):
        """n 点を生成し (R, C3, C4, n_iso) を返す。n<=1 は関係がないので全部 0。"""
        if n <= 1:
            return 0, 0, 0, n
        pts = sprinkle_diamond_fast(n, d, seed=seed)
        C = causal_matrix_periodic(pts)
        cnt = kchain_counts_from_matrix(C, ks=(2, 3, 4))
        related = (C.sum(axis=0) + C.sum(axis=1)) > 0
        return cnt[2], cnt[3], cnt[4], int(n - related.sum())

    def simulate_one(self, setting, d, size):
        # size: 固定 N の場合は N、Poisson の場合は平均点数
        ns, pt_seeds = self.seeds(setting, d, size)
        rows = [(setting, d, size, int(n), *self.count_one(int(n), d, s))
                for n, s in zip(ns, pt_seeds)]
        return pd.DataFrame(rows, columns=["setting", "d", "size", "n", "R", "C3", "C4", "n_iso"])

    def simulate(self):
        parts = []
        for d in self.DIMS:
            for N in self.n_list:
                parts.append(self.simulate_one("fixed", d, N))
                print(f"  fixed   d={d} N={N}", flush=True)
            for nbar in self.nbar_list:
                parts.append(self.simulate_one("poisson", d, nbar))
                print(f"  poisson d={d} nbar={nbar}", flush=True)
        raw = pd.concat(parts, ignore_index=True)
        out = self.path("b1_raw", "csv.gz")
        raw.to_csv(out, index=False)
        print(f"saved {out}  rows={len(raw)}")
        return raw

    def load_raw(self):
        return self.load("b1_raw", "csv.gz")

    # ------------------------------------------------------------ 集計 (B3)
    def inv(self, est, p):
        """f_E(d) = p を d∈[1,20] で解く。p>=f(1) は 1（全順序）、p<=f(20) は nan（失敗）。"""
        if not np.isfinite(p):
            return np.nan
        key = (est, float(p))
        if key not in self._cache:
            f = EST[est]["f"]
            if p >= f(D_LO):
                val = 1.0
            elif p <= f(D_HI):
                val = np.nan
            else:
                val = brentq(lambda d: f(d) - p, D_LO, D_HI)
            self._cache[key] = val
        return self._cache[key]

    @staticmethod
    def num_den(est, g, n):
        """推定量の分子と分母（点数 n を与えて）。"""
        if est == "MM":
            return 2.0 * g["R"].to_numpy(float), falling(n, 2)
        if est == "MM_AC":
            return 2.0 * g["R"].to_numpy(float), np.asarray(n, float) ** 2
        k = EST[est]["k"]
        return g[f"C{k}"].to_numpy(float), falling(n, k)

    def summarize(self, g, est, treatment):
        d = int(g["d"].iloc[0])
        n_all = g["n"].to_numpy()
        n_use = n_all - g["n_iso"].to_numpy() if treatment == "remove_iso" else n_all
        num, den = self.num_den(est, g, n_use)
        defined = den > 0
        p = np.where(defined, num / np.where(defined, den, 1.0), np.nan)
        dh = np.array([self.inv(est, x) if ok else np.nan for x, ok in zip(p, defined)])
        ok = np.isfinite(dh)
        M = len(g)

        # 期待値側（扱いによらず元の n で計算する）
        num0, den0 = self.num_den(est, g, n_all)
        def0 = den0 > 0
        p0 = np.where(def0, num0 / np.where(def0, den0, 1.0), np.nan)
        if est == "MM_AC":
            # Abajian–Carlip 式: <R>/<n>^2 = f0  →  2<R>/<n>^2 = f_MM
            p_ens = 2.0 * g["R"].mean() / g["n"].mean() ** 2
        else:
            p_ens = num0.mean() / den0.mean() if den0.mean() > 0 else np.nan
        p_exp = np.nanmean(p0) if def0.any() else np.nan

        row = dict(setting=g["setting"].iloc[0], d=d, size=g["size"].iloc[0], est=est,
                   treatment=treatment, trials=M, n_ok=int(ok.sum()), fail_rate=1 - ok.mean(),
                   d_expect=self.inv(est, p_exp), d_ens=self.inv(est, p_ens))
        if treatment == "zero":
            vals = np.where(ok, dh, 0.0)
            row.update(d_mean=vals.mean(), sd=vals.std(ddof=1),
                       se=vals.std(ddof=1) / math.sqrt(M), d_sel=np.nan)
        elif ok.sum() >= 2:
            row.update(d_mean=dh[ok].mean(), sd=dh[ok].std(ddof=1),
                       se=dh[ok].std(ddof=1) / math.sqrt(ok.sum()),
                       d_sel=self.inv(est, p[ok].mean()))
        else:
            row.update(d_mean=np.nan, sd=np.nan, se=np.nan, d_sel=np.nan)
        row["sel_effect"] = row["d_sel"] - d
        row["nonlin_effect"] = row["d_mean"] - row["d_sel"]
        return row

    def analyze(self):
        raw = self.load_raw()
        rows = []
        for _, g in raw.groupby(["setting", "d", "size"], sort=True):
            for est in EST:
                for treatment in TREATMENTS:
                    rows.append(self.summarize(g, est, treatment))
        out = pd.DataFrame(rows)
        path = self.path("b2_summary")
        out.to_csv(path, index=False)
        print(f"saved {path}  rows={len(out)}")
        show = out[(out["setting"] == "poisson") & (out["est"] == "MM_AC")]
        cols = ["d", "size", "treatment", "fail_rate", "d_ens", "d_sel", "d_mean"]
        print(show[cols].round(3).to_string(index=False))
        return out

    # ------------------------------------------------------------ 追加の量 (B4)
    @staticmethod
    def dens_with_se(g, est):
        """集団の比から作った次元 d_ens と、デルタ法による標準誤差。"""
        n = g["n"].to_numpy(float)
        M = len(g)
        if est == "MM":
            X, Y = 2.0 * g["R"].to_numpy(float), falling(n, 2)
        elif est == "MM_AC":
            X, Y = 2.0 * g["R"].to_numpy(float), n
        else:
            k = int(est[1])
            X, Y = g[f"C{k}"].to_numpy(float), falling(n, k)
        mx, my = X.mean(), Y.mean()
        if my == 0:
            return np.nan, np.nan
        if est == "MM_AC":
            p, grad = mx / my**2, np.array([1 / my**2, -2 * mx / my**3])
        else:
            p, grad = mx / my, np.array([1 / my, -mx / my**2])
        f = EST[est]["f"]
        if not (f(20.0) < p < f(1.0)):
            return np.nan, np.nan
        d_ens = brentq(lambda x: f(x) - p, 1.0, 20.0)
        cov = np.cov(np.vstack([X, Y])) / M
        se_p = float(np.sqrt(grad @ cov @ grad))
        h = 1e-5
        slope = (f(d_ens + h) - f(d_ens - h)) / (2 * h)
        return d_ens, se_p / abs(slope)

    def extra(self):
        raw = self.load_raw()

        rows = []
        for (setting, d, size), g in raw.groupby(["setting", "d", "size"], sort=True):
            for est in EST:
                d_ens, se = self.dens_with_se(g, est)
                rows.append(dict(setting=setting, d=d, size=size, est=est, d_ens=d_ens, se=se,
                                 z=(d_ens - d) / se if se and np.isfinite(se) and se > 0 else np.nan))
        dens = pd.DataFrame(rows)
        dens.to_csv(self.path("b4_dens_se"), index=False)

        P = raw[(raw.setting == "poisson") & (raw.R >= 1)].copy()
        P["m"] = P["n"] - P["n_iso"]
        comp = []
        for (d, size), g in P.groupby(["d", "size"], sort=True):
            m2 = (g.m == 2).mean()
            m3r2 = ((g.m == 3) & (g.R == 2)).mean()
            m3r3 = ((g.m == 3) & (g.R == 3)).mean()
            comp.append(dict(d=d, size=size, trials=len(g), has_iso=(g.n_iso > 0).mean(),
                             m2=m2, m3_R2=m3r2, m3_R3=m3r3, m4plus=1 - m2 - m3r2 - m3r3))
        comp = pd.DataFrame(comp)
        comp.to_csv(self.path("b4_composition"), index=False)

        for setting in ("poisson", "fixed"):
            for est in EST:
                q = dens[(dens.setting == setting) & (dens.est == est)].dropna(subset=["z"])
                if setting == "fixed" and est == "MM_AC":
                    continue
                print(f"{setting:7s} {est:5s} n={len(q):2d}  max|z|={q.z.abs().max():.2f}  "
                      f"|z|>2: {(q.z.abs() > 2).sum()}  |z|>3: {(q.z.abs() > 3).sum()}")
        return dens, comp

    # ------------------------------------------------------------ 実装の確認 (B5)
    @staticmethod
    def naive_counts(pts):
        """座標から直接、部分集合を総当たりして数える。"""
        n = len(pts)

        def precedes(p, q):
            dt = q[0] - p[0]
            dx = q[1:] - p[1:]
            return dt > 0 and dt * dt > float(np.dot(dx, dx))

        def rel(i, j):
            return precedes(pts[i], pts[j]) or precedes(pts[j], pts[i])

        def is_chain(S):
            return all(rel(i, j) for i, j in combinations(S, 2))

        R = sum(rel(i, j) for i, j in combinations(range(n), 2))
        C3 = sum(is_chain(S) for S in combinations(range(n), 3))
        C4 = sum(is_chain(S) for S in combinations(range(n), 4))
        n_iso = sum(not any(rel(i, j) for j in range(n) if j != i) for i in range(n))
        return R, C3, C4, n_iso

    def check_recount(self, raw):
        """(1) b1 と同じ種で点集合を作り直し、素朴な数え方と一致するか。"""
        checked = mismatch = 0
        for setting, sizes in (("fixed", (2, 3, 5, 8, 12)), ("poisson", (1, 3, 5, 10))):
            for d in self.DIMS:
                for size in sizes:
                    if size not in (self.nbar_list if setting == "poisson" else self.n_list):
                        continue
                    ns, pt_seeds = self.seeds(setting, d, size)
                    g = raw[(raw.setting == setting) & (raw.d == d) & (raw["size"] == size)]
                    g = g.reset_index(drop=True)
                    assert (g["n"].to_numpy() == ns).all()
                    for i in range(self.N_CHECK):
                        n = int(ns[i])
                        got = (0, 0, 0, n) if n <= 1 else self.naive_counts(
                            sprinkle_diamond_fast(n, d, seed=pt_seeds[i]))
                        want = tuple(int(g.loc[i, c]) for c in ("R", "C3", "C4", "n_iso"))
                        checked += 1
                        mismatch += got != want
        print(f"(1) naive recount: checked {checked} trials, mismatch {mismatch}")

    def check_n2(self, raw):
        """(2) N=2 の失敗率と理論値 1 - f_MM(d) の比較。"""
        print("(2) N=2 failure rate vs 1 - f_MM(d)")
        for d in self.DIMS:
            g = raw[(raw.setting == "fixed") & (raw.d == d) & (raw["size"] == 2)]
            obs = (g["R"] == 0).mean()
            th = 1 - mm_ordering_fraction(d)
            se = np.sqrt(th * (1 - th) / len(g))
            print(f"    d={d}: observed {obs:.4f}  theory {th:.4f}  z={(obs - th) / se:+.2f}")

    def check_bootstrap(self, raw):
        """(3) d_ens の SE: デルタ法とブートストラップ（1000 回）の比較。"""
        def d_ens(X, Y, est):
            p = X.mean() / Y.mean() ** 2 if est == "MM_AC" else X.mean() / Y.mean()
            f = EST[est]["f"]
            return brentq(lambda x: f(x) - p, 1.0, 20.0) if f(20.0) < p < f(1.0) else np.nan

        print("(3) SE of d_ens: delta method vs bootstrap (1000 resamples)")
        se = self.load("b4_dens_se")
        rng = np.random.default_rng(1)
        cases = [("poisson", 3, 1, "MM"), ("poisson", 4, 1, "MM_AC"), ("poisson", 4, 3, "MM_AC"),
                 ("poisson", 5, 10, "MM"), ("poisson", 3, 3, "k3"), ("poisson", 4, 10, "k4"),
                 ("poisson", 5, 30, "k4"), ("fixed", 4, 5, "k3")]
        for setting, d, size, est in cases:
            g = raw[(raw.setting == setting) & (raw.d == d) & (raw["size"] == size)]
            if g.empty:
                continue
            n = g["n"].to_numpy(float)
            if est in ("MM", "MM_AC"):
                X = 2.0 * g["R"].to_numpy(float)
                Y = falling(n, 2) if est == "MM" else n
            else:
                k = int(est[1])
                X, Y = g[f"C{k}"].to_numpy(float), falling(n, k)
            boot = []
            for _ in range(1000):
                idx = rng.integers(0, len(g), len(g))
                boot.append(d_ens(X[idx], Y[idx], est))
            q = se[(se.setting == setting) & (se.d == d) & (se["size"] == size)
                   & (se.est == est)].iloc[0]
            print(f"    {setting:7s} d={d} size={size:<3} {est:5s} delta {q.se:.4f}  "
                  f"bootstrap {np.nanstd(boot, ddof=1):.4f}")

    def check(self):
        raw = self.load_raw()
        self.check_recount(raw)
        self.check_n2(raw)
        self.check_bootstrap(raw)

    def run(self):
        self.simulate()
        self.analyze()
        self.extra()
        self.check()


if __name__ == "__main__":
    from main import make_env
    ExperimentB(make_env()).run()
