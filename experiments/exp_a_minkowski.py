"""実験 A：Minkowski 時空の因果ダイヤモンドでの次元推定（第5章、付録A）。

A0  実装の健全性チェック
    (1) 同じ点集合で、素朴な実装とベクトル化した実装の因果行列・C_k が一致するか
    (2) r, C_3/N^(3), C_4/N^(4) の平均が理論値に一致するか（z 値）
    (3) k=2 の k-chain 推定が MM と同じか／同じ種で二つの生成法が同じ点集合を作るか
    (4) 逆関数の探索範囲 [1,20] の端点での挙動
A1  d=2,3,4 × N ごとの平均・バイアス・SD・SE・失敗率・RMSE と、log SD – log N の傾き
A2  A1 の結果を推定量ごとに整理した RMSE と失敗率の表
"""
import sys
from pathlib import Path

if __package__ in (None, ""):  # このファイルを直接実行したとき
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from causet.estimators import (
    kchain_fraction,
    mm_ordering_fraction,
    safe_kchain_dimension,
    safe_mm_dimension,
)
from causet.montecarlo import fit_sd_scaling, fractions_from_points, run_config, scan_grid
from causet.relations import (
    causal_matrix,
    causal_matrix_periodic,
    count_2chains_fast,
    count_kchains_fast,
    kchain_counts_from_matrix,
)
from causet.sprinkling import sprinkle_diamond, sprinkle_diamond_fast
from experiments.base import Experiment


class ExperimentA(Experiment):
    name = "A"
    subdir = "a_minkowski"
    outputs = ("a1_minkowski_scaling", "a1_sd_slopes", "a2_rmse", "a2_fail_rate")
    DIMS = (2, 3, 4)
    TAG_A0, TAG_A0_EQUIV, TAG_A1 = 0, 900, 10

    def __init__(self, env):
        super().__init__(env)
        if env.quick:
            self.trials, self.a0_n, self.n_list = 30, 100, [50, 100, 200]
        else:
            self.trials, self.a0_n, self.n_list = 500, 300, [50, 100, 200, 400, 800, 1600]

    # ------------------------------------------------------------ A0
    def sanity_check(self):
        N, trials, seed0 = self.a0_n, self.trials, self.env.base_seed
        rows = []
        equiv = []
        for d in self.DIMS:
            # (1) 同じ点集合で、二つの実装の因果行列・C_k が完全一致するか
            pts = sprinkle_diamond(N, d, seed=1)
            C_old = causal_matrix(pts)
            C_new = causal_matrix_periodic(pts, np.inf)
            assert np.array_equal(C_old, C_new), "causal matrix mismatch"
            cnt = kchain_counts_from_matrix(C_new)
            assert cnt[2] == count_2chains_fast(pts)
            for k in (3, 4):
                assert cnt[k] == count_kchains_fast(pts, k)

            # (2) 各比の平均が理論値に一致するか（固定 N の一様 sprinkling では不偏）
            theory = (mm_ordering_fraction(d), kchain_fraction(d, 3), kchain_fraction(d, 4))
            seeds = np.random.SeedSequence([seed0, self.TAG_A0, d, N]).spawn(trials)
            for name, sprinkler in (("sprinkle_diamond", sprinkle_diamond),
                                    ("sprinkle_diamond_fast", sprinkle_diamond_fast)):
                arr = np.array([fractions_from_points(sprinkler(N, d, seed=s)) for s in seeds])
                mean = arr.mean(axis=0)
                se = arr.std(axis=0, ddof=1) / np.sqrt(trials)
                for q, th, m, s in zip(("r (MM)", "C3/N^(3)", "C4/N^(4)"), theory, mean, se):
                    rows.append(dict(d=d, sprinkler=name, quantity=q, theory=th,
                                     mean=m, se=s, z=(m - th) / s))

            # (3) k=2 の k-chain 推定は MM と同じか／同じ種で二つの生成法が同じ点集合か
            df = run_config(d, N, 0.0, min(trials, 100), tag=self.TAG_A0_EQUIV, base_seed=seed0)
            equiv.append(dict(
                d=d,
                max_abs_diff_MM_vs_k2=float(np.nanmax(np.abs(df["d_MM"] - df["d_k2"]))),
                same_points_old_vs_fast=bool(np.array_equal(
                    sprinkle_diamond(N, d, seed=1), sprinkle_diamond_fast(N, d, seed=1))),
            ))
        table, equiv = pd.DataFrame(rows), pd.DataFrame(equiv)
        print(table.to_string(index=False))
        print(equiv.to_string(index=False))
        self.check_inversion_edges()
        table.to_csv(self.path("a0_sanity_check"), index=False)
        return table, equiv

    def check_inversion_edges(self):
        """(4) 逆関数の探索範囲 [1,20] の端点での挙動。"""
        print("r(d=1) - 1       =", mm_ordering_fraction(1.0) - 1.0)
        print("r(d=20)          =", mm_ordering_fraction(20.0))
        print("MM(r=1.0)        =", safe_mm_dimension(1.0))
        print("MM(r=0.9999)     =", safe_mm_dimension(0.9999))
        print("MM(r=0.0)        =", safe_mm_dimension(0.0))
        print("MM(r=1e-12)      =", safe_mm_dimension(1e-12))
        print("k3(C3=0)         =", safe_kchain_dimension(0, 100, 3))
        print("chi_3(d=1)-1/6   =", kchain_fraction(1.0, 3) - 1 / 6)
        N = 100  # 全順序集合（d=1 の極限）では C_3 = C(N,3)
        print("k3(totally ordered, N=100) =",
              safe_kchain_dimension(N * (N - 1) * (N - 2) // 6, N, 3))

    # ------------------------------------------------------------ A1, A2
    def scaling(self):
        parts = [scan_grid(d, [0.0], self.n_list, self.trials, ref=None, tag=self.TAG_A1,
                           base_seed=self.env.base_seed) for d in self.DIMS]
        summary = pd.concat(parts, ignore_index=True)
        slopes = fit_sd_scaling(summary, ["d", "est"])
        summary.to_csv(self.path("a1_minkowski_scaling"), index=False)
        slopes.to_csv(self.path("a1_sd_slopes"), index=False)
        print(summary[["d", "N", "est", "fail_rate", "mean", "bias", "sd", "se",
                       "sd_sqrtN", "rmse"]].to_string(index=False))
        print(slopes.to_string(index=False))

        rmse, fail = self.compare_estimators(summary)
        print("\n--- A2: RMSE ---")
        print(rmse.to_string())
        print("\n--- A2: failure rate ---")
        print(fail.to_string())
        rmse.to_csv(self.path("a2_rmse"))
        fail.to_csv(self.path("a2_fail_rate"))
        return summary, slopes

    @staticmethod
    def compare_estimators(summary):
        """A2: RMSE と失敗率の推定量比較表。"""
        rmse = summary.pivot_table(index=["d", "N"], columns="est", values="rmse")
        fail = summary.pivot_table(index=["d", "N"], columns="est", values="fail_rate")
        return rmse, fail

    def run(self):
        self.sanity_check()
        self.scaling()


if __name__ == "__main__":
    from main import make_env
    ExperimentA(make_env()).run()
