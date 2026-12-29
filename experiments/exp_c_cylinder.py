"""実験 C：円柱時空 R^{1,d-2} × S^1 の因果ダイヤモンドでの次元推定（第7章、付録C）。

C0  実装の検証（因果判定を被覆空間の像の総当たりと比較、λ<=1 で Minkowski と一致、体積）
C1  実効次元の基準 d_eff(λ) = f^{-1}(p(λ))（多数の試行で期待値を求める）
C2  固定 N で λ を走査し、C1 を基準にしたバイアス・SD・RMSE・失敗率を測る
C3  固定 λ で N を走査する
C4  遷移する λ の位置と RMSE を推定量どうしで比べる
C5  解釈に使う補助の計算（画面に出力するだけ）

λ = T/L（T=1 はダイヤモンドの高さ、L は円周の長さ）。λ=0 は Minkowski 時空。
"""
import sys
from pathlib import Path

if __package__ in (None, ""):  # このファイルを直接実行したとき
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from causet.estimators import (
    dimension_from_fraction,
    kchain_fraction,
    mm_ordering_fraction,
    safe_mm_dimension,
)
from causet.montecarlo import ESTIMATORS, fit_sd_scaling, run_config, scan_grid
from causet.relations import causal_matrix, causal_matrix_periodic, precedes
from causet.sprinkling import (
    diamond_volume,
    in_diamond_periodic,
    lam_to_L,
    sprinkle_diamond_fast,
)
from experiments.base import Experiment

# 推定量ごとの理論関数 f_E(d)
F = {"MM": mm_ordering_fraction,
     "k3": lambda d: kchain_fraction(d, 3),
     "k4": lambda d: kchain_fraction(d, 4)}


class ExperimentC(Experiment):
    name = "C"
    subdir = "c_cylinder"
    outputs = ("c1_reference_deff", "c2_lambda_scan", "c3_n_dependence",
               "c4_rmse_by_estimator")
    DIMS = (2, 3, 4)
    TAG_C1, TAG_C2, TAG_C3 = 100, 200, 300  # 乱数の種の一部。変えると本文の数値と一致しなくなる
    LAM_GRID = {
        2: [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16],
        3: [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12],
        4: [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8],
    }
    C3_LAMS = {2: [0.5, 2, 8], 3: [0.5, 2, 6], 4: [0.5, 2, 4]}  # LAM_GRID に含まれる値にする

    def __init__(self, env):
        super().__init__(env)
        if env.quick:
            self.trials, self.trials_ref, self.n_ref = 30, 200, 100
            self.n_scan = {2: 200, 3: 200, 4: 300}
            self.n_list_c3 = [50, 100, 200]
        else:
            self.trials, self.trials_ref, self.n_ref = 500, 3000, 300
            self.n_scan = {2: 1000, 3: 1000, 4: 1500}
            self.n_list_c3 = [100, 200, 400, 800, 1600]

    # ------------------------------------------------------------ C0
    @staticmethod
    def causal_matrix_bruteforce(points, L):
        """被覆空間の像を総当たりして因果行列を作る（遅いが定義そのまま）。
        i ≺ j ⇔ ある整数 m で precedes(p_i, p_j + m L e_1)。"""
        pts = np.asarray(points, dtype=float)
        n, d = pts.shape
        e1 = np.zeros(d)
        e1[1] = 1.0
        K = int(np.ceil(1.0 / L)) + 2
        C = np.zeros((n, n), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                if i != j:
                    C[i, j] = any(precedes(pts[i], pts[j] + m * L * e1)
                                  for m in range(-K, K + 1))
        return C

    @staticmethod
    def in_diamond_bruteforce(z, L):
        """z ∈ J^+(p) ∩ J^-(q) を定義どおり（像の存在）で判定。p=(-1/2,0), q=(1/2,0)。"""
        d = len(z)
        p = np.zeros(d)
        p[0] = -0.5
        q = np.zeros(d)
        q[0] = 0.5
        e1 = np.zeros(d)
        e1[1] = 1.0
        K = int(np.ceil(1.0 / L)) + 2
        in_future_of_p = any(precedes(p, z + m * L * e1) for m in range(-K, K + 1))
        in_past_of_q = any(precedes(z + m * L * e1, q) for m in range(-K, K + 1))
        return in_future_of_p and in_past_of_q

    def validate(self, seed=0):
        rng = np.random.default_rng(seed)

        # (a) 周期的最短距離による判定 vs 被覆空間の像の総当たり
        rows_a = []
        for d in (2, 3):
            for lam in (0.5, 1.5, 3.0, 8.0):
                L = 1.0 / lam
                pts = sprinkle_diamond_fast(40, d, L=L, seed=int(rng.integers(1 << 31)))
                Cf = causal_matrix_periodic(pts, L)
                Cb = self.causal_matrix_bruteforce(pts, L)
                rows_a.append(dict(d=d, lam=lam, n_relations=int(Cf.sum()),
                                   mismatch=int(np.count_nonzero(Cf != Cb))))

        # (b) λ<=1 で Minkowski と因果関係が一致するか（λ>1 は「一致しない」ことの対照）
        rows_b = []
        for d in (2, 3, 4):
            V_mink = diamond_volume(d, np.inf)
            for lam in (0.25, 0.5, 0.9, 1.0, 1.5, 2.0):
                L = 1.0 / lam
                pts = sprinkle_diamond_fast(300, d, L=L, seed=int(rng.integers(1 << 31)))
                Cm = causal_matrix(pts)
                Cc = causal_matrix_periodic(pts, L)
                rows_b.append(dict(d=d, lam=lam,
                                   V_ratio=diamond_volume(d, L) / V_mink,
                                   added=int(np.count_nonzero((Cc == 1) & (Cm == 0))),
                                   lost=int(np.count_nonzero((Cc == 0) & (Cm == 1)))))

        # (c) 基本領域の一様点で判定規則の一致 と モンテカルロ体積 vs 積分体積
        rows_c = []
        n_brute, n_mc = 600, 400_000
        for d in (2, 3, 4):
            for lam in (0.5, 1.0, 2.0, 4.0):
                L = 1.0 / lam
                half = np.full(d, 0.5)
                half[1] = L / 2.0
                boxvol = float(np.prod(2 * half))
                u = rng.uniform(-half, half, size=(n_mc, d))
                frac = in_diamond_periodic(u, L).mean()
                V_mc = boxvol * frac
                se = boxvol * np.sqrt(frac * (1 - frac) / n_mc)
                V_int = diamond_volume(d, L)
                sub = u[:n_brute]
                rule = in_diamond_periodic(sub, L)
                brute = np.array([self.in_diamond_bruteforce(z, L) for z in sub])
                row = dict(d=d, lam=lam, V_integral=V_int, V_MC=V_mc, se=se,
                           z=(V_mc - V_int) / se, membership_mismatch=int(np.sum(rule != brute)))
                if d == 2:
                    row["V_closed_form_d2"] = 0.5 if lam <= 1 else 1 / lam - 1 / (2 * lam**2)
                rows_c.append(row)

        a, b, c = pd.DataFrame(rows_a), pd.DataFrame(rows_b), pd.DataFrame(rows_c)
        print("(a) 周期最短距離判定 vs 像の総当たり（mismatch=0 が期待）")
        print(a.to_string(index=False))
        print("\n(b) λ<=1 で Minkowski と一致（added=lost=0, V_ratio=1 が期待。λ>1 は不一致が期待）")
        print(b.to_string(index=False))
        print("\n(c) 判定規則と体積（membership_mismatch=0, |z|<3 程度が期待）")
        print(c.to_string(index=False))
        a.to_csv(self.path("c0_periodic_vs_bruteforce"), index=False)
        b.to_csv(self.path("c0_lambda_le1_vs_minkowski"), index=False)
        c.to_csv(self.path("c0_membership_and_volume"), index=False)
        return a, b, c

    # ------------------------------------------------------------ C1
    def reference_one_dim(self, d):
        """次元 d の d_eff(λ) と ±1SE の帯。"""
        rows = []
        for lam in self.LAM_GRID[d]:
            df = run_config(d, self.n_ref, lam, self.trials_ref, tag=self.TAG_C1,
                            base_seed=self.env.base_seed)
            L = lam_to_L(lam)
            row = {"d": d, "lam": lam, "L": L, "V": diamond_volume(d, L)}
            n = len(df)
            for name, col, k in (("MM", "r", 2), ("k3", "frac3", 3), ("k4", "frac4", 4)):
                p = df[col].mean()
                se = df[col].std(ddof=1) / n**0.5
                if name == "MM":
                    inv = safe_mm_dimension
                else:
                    inv = (lambda x, k=k: dimension_from_fraction(x, k))
                row[f"p_{name}"] = p
                row[f"se_{name}"] = se
                row[f"deff_{name}"] = inv(p)
                row[f"deff_{name}_lo"] = inv(p + se)  # p が大きい ↔ d が小さい
                row[f"deff_{name}_hi"] = inv(p - se)
            rows.append(row)
            print(f"  ref done d={d} lam={lam}", flush=True)
        return pd.DataFrame(rows)

    def reference(self):
        ref = pd.concat([self.reference_one_dim(d) for d in self.DIMS], ignore_index=True)
        ref.to_csv(self.path("c1_reference_deff"), index=False)
        print(ref[["d", "lam", "V", "p_MM", "deff_MM", "deff_k3", "deff_k4"]].to_string(index=False))
        return ref

    # ------------------------------------------------------------ C2
    def lambda_scan(self):
        ref = self.load("c1_reference_deff")
        scans = [scan_grid(d, self.LAM_GRID[d], [self.n_scan[d]], self.trials, ref=ref,
                           tag=self.TAG_C2, base_seed=self.env.base_seed) for d in self.DIMS]
        scan2 = pd.concat(scans, ignore_index=True)
        scan2.to_csv(self.path("c2_lambda_scan"), index=False)
        print(scan2[["d", "lam", "L_over_ell", "N", "est", "fail_rate",
                     "mean", "bias", "sd", "se", "rmse"]].to_string(index=False))
        return scan2

    # ------------------------------------------------------------ C3
    def n_dependence(self):
        ref = self.load("c1_reference_deff")
        parts = [scan_grid(d, self.C3_LAMS[d], self.n_list_c3, self.trials, ref=ref,
                           tag=self.TAG_C3, base_seed=self.env.base_seed) for d in self.DIMS]
        scan3 = pd.concat(parts, ignore_index=True)
        slopes = fit_sd_scaling(scan3, ["d", "lam", "est"])
        scan3.to_csv(self.path("c3_n_dependence"), index=False)
        slopes.to_csv(self.path("c3_sd_slopes"), index=False)
        print(scan3[["d", "lam", "N", "L_over_ell", "est", "fail_rate",
                     "bias", "sd", "se", "sd_sqrtN"]].to_string(index=False))
        print(slopes.to_string(index=False))
        return scan3, slopes

    # ------------------------------------------------------------ C4
    @staticmethod
    def crossing(lams, deffs, level):
        """d_eff が level を横切る λ（log λ で線形補間）。なければ nan。"""
        lams = np.asarray(lams, dtype=float)
        deffs = np.asarray(deffs, dtype=float)
        for i in range(len(lams) - 1):
            a, b = deffs[i], deffs[i + 1]
            if np.isfinite(a) and np.isfinite(b) and a != b and (a - level) * (b - level) <= 0:
                w = (level - a) / (b - a)
                return float(np.exp(np.log(lams[i]) + w * (np.log(lams[i + 1]) - np.log(lams[i]))))
        return np.nan

    def transition_table(self, ref, d, levels=(0.25, 0.5, 0.75)):
        g = ref[(ref["d"] == d) & (ref["lam"] > 0)].sort_values("lam")
        rows = []
        for e in ESTIMATORS:
            row = {"d": d, "est": e}
            for lv in levels:
                row[f"lam@d-{lv}"] = self.crossing(
                    g["lam"].to_numpy(), g[f"deff_{e}"].to_numpy(), d - lv)
            row["deff@lam_max"] = g[f"deff_{e}"].iloc[-1]
            rows.append(row)
        return pd.DataFrame(rows)

    def compare(self):
        ref = self.load("c1_reference_deff")
        scan2 = self.load("c2_lambda_scan")
        trans = pd.concat([self.transition_table(ref, d) for d in self.DIMS], ignore_index=True)
        print(trans.to_string(index=False))
        trans.to_csv(self.path("c4_transitions"), index=False)
        rmse = scan2.pivot_table(index=["d", "lam"], columns="est", values="rmse")
        print(rmse.to_string())
        rmse.to_csv(self.path("c4_rmse_by_estimator"))
        return trans, rmse

    # ------------------------------------------------------------ C5
    def bias_estimate(self):
        """(1) バイアスの 2 次の見積もり -(1/2)(f''/f') SD^2 と C2 の観測値の比較。"""
        df = self.load("c2_lambda_scan")
        ratio = []
        pred_all = []
        for _, r in df.iterrows():
            f, x, h = F[r["est"]], r["ref"], 1e-3
            f1 = (f(x + h) - f(x - h)) / (2 * h)
            f2 = (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2
            pred = -0.5 * f2 / f1 * r["sd"] ** 2
            pred_all.append(pred)
            ratio.append(abs(r["bias"] - pred) / r["se"])
        ratio = np.array(ratio)
        print(f"(1) conditions {len(ratio)}, |bias - pred|/SE <= 2 in {(ratio <= 2).sum()}, "
              f"max {ratio.max():.2f}, max |pred| {np.max(np.abs(pred_all)):.4f}")

    @staticmethod
    def c12(d, lam, NA=2000, NB=40000, seed=1):
        """c1 = Var[q(X)]、c2 = P(1-P) の数値評価（MM）。"""
        L = 1 / lam
        A = sprinkle_diamond_fast(NA, d, L=L, seed=seed)
        B = sprinkle_diamond_fast(NB, d, L=L, seed=seed + 1)
        q = np.zeros(NA)
        for i in range(NA):
            dt = B[:, 0] - A[i, 0]
            dx = B[:, 1] - A[i, 1]
            dx = dx - L * np.round(dx / L)
            perp = ((B[:, 2:] - A[i, 2:]) ** 2).sum(1) if d > 2 else 0.0
            q[i] = np.mean(dt ** 2 > dx ** 2 + perp)
        P = q.mean()
        noise = np.mean(q * (1 - q)) / NB
        return q.var(ddof=1) - noise, P * (1 - P)

    def c1c2_table(self):
        print("(2) d, lambda, c2, c1/c2 (mean, sd), N* (mean, sd)")
        for d, lam in [(2, 0.5), (2, 2), (2, 8), (3, 2), (3, 6), (4, 2), (4, 4)]:
            r = np.array([self.c12(d, lam, seed=10 * s + 1) for s in range(5)])
            ratio = r[:, 0] / r[:, 1]
            Ns = r[:, 1] / (2 * r[:, 0])
            print(f"    {d} {lam:<4} c2={r[:, 1].mean():.3f}  c1/c2={ratio.mean():.4f} +- "
                  f"{ratio.std(ddof=1):.4f}  N*={Ns.mean():.1f} +- {Ns.std(ddof=1):.1f}")

    @staticmethod
    def sd_slopes_prediction():
        """(3) d=2, λ=8 の SD の傾きを c1/c2 から計算。"""
        Ns = [100, 200, 400, 800, 1600]
        print("(3) slopes of SD(r) for d=2, lambda=8")
        for rho in (0.0009, 0.0010, 0.0011):
            g = [(1 + 2 * (N - 2) * rho) / (N * (N - 1)) for N in Ns]
            sl = [0.5 * np.log2(g[i + 1] / g[i]) for i in range(len(Ns) - 1)]
            print(f"    c1/c2={rho}: {np.round(sl, 2)}")

    @staticmethod
    def volume_repeat():
        """(4) C0 (c) の d=2, λ=2 の体積の z を、種を変えて 300 回繰り返す。"""
        d, lam = 2, 2.0
        L = 1 / lam
        half = np.array([0.5, L / 2])
        boxvol = float(np.prod(2 * half))
        exact = 0.375
        zs = []
        for s in range(1, 301):
            rng = np.random.default_rng(5000 + s)
            u = rng.uniform(-half, half, size=(400_000, d))
            frac = in_diamond_periodic(u, L).mean()
            se = boxvol * np.sqrt(frac * (1 - frac) / 400000)
            zs.append((boxvol * frac - exact) / se)
        zs = np.abs(np.array(zs)), np.array(zs)
        print(f"(4) 300 repeats: z mean {zs[1].mean():.2f}, sd {zs[1].std(ddof=1):.2f}, "
              f"max|z| {zs[0].max():.2f}, |z|>=2: {(zs[0] >= 2).sum()}, "
              f"|z|>=2.9: {(zs[0] >= 2.9).sum()}")

    def interpretation_check(self):
        self.bias_estimate()
        self.sd_slopes_prediction()
        self.volume_repeat()
        self.c1c2_table()

    def run(self):
        self.validate()
        self.reference()
        self.lambda_scan()
        self.n_dependence()
        self.compare()
        self.interpretation_check()


if __name__ == "__main__":
    from main import make_env
    ExperimentC(make_env()).run()
