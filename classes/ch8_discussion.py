"""第8章「考察と今後の課題」の図。"""
import matplotlib.pyplot as plt

from experiments import ExperimentB, ExperimentC

from .base import Chapter


class Chapter8Discussion(Chapter):
    number = 8
    title = "考察と今後の課題"

    def two_scales(self, d=4):
        """尺度による次元の見え方（実験 B と C の MM を並べる） → images/two_scales.png

        保存済みの結果を並べるだけで、新しい計算はしない。"""
        small = ExperimentB(self.env).load("b2_summary")
        ref = ExperimentC(self.env).load("c1_reference_deff")
        scan = ExperimentC(self.env).load("c2_lambda_scan")
        with self.style({"mathtext.fontset": "cm", "font.size": 11}):
            fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

            # 左：実験 B（点の数を変える）
            g = small[(small["setting"] == "poisson") & (small["d"] == d) & (small["est"] == "MM")
                      & (small["treatment"] == "drop")].sort_values("size")
            left.errorbar(g["size"], g["d_mean"], yerr=g["sd"], fmt="o-", color="#f47230", ms=5,
                          capsize=2, lw=1.5, label="mean ± SD (failed sets dropped)")
            left.plot(g["size"], g["d_ens"], "s", color="0.3", ms=5, mfc="white",
                      label=r"ensemble ratio $d_{\mathrm{ens}}$")
            left.set_xscale("log")
            ticks = [t for t in (1, 2, 5, 10, 20, 30) if t <= g["size"].max()]
            left.set_xticks(ticks)
            left.set_xticklabels([str(t) for t in ticks])
            left.set_xlabel(r"mean number of points $\mu$")
            left.set_ylabel("dimension (MM)")
            left.set_title("B: small causal sets in Minkowski", fontsize=11)

            # 右：実験 C（ダイヤモンドと円周の比を変える）
            q = ref[(ref["d"] == d) & (ref["lam"] > 0)].sort_values("lam")
            right.plot(q["lam"], q["deff_MM"], "-", color="#00b894", lw=2,
                       label=r"effective dimension $d_{\mathrm{eff}}(\lambda)$")
            p = scan[(scan["d"] == d) & (scan["est"] == "MM") & (scan["lam"] > 0)].sort_values("lam")
            right.errorbar(p["lam"], p["mean"], yerr=p["sd"], fmt="o", color="#257de0", ms=5,
                           capsize=2, label="mean ± SD")
            right.set_xscale("log")
            right.set_xticks([0.5, 1, 2, 4, 8])
            right.set_xticklabels(["0.5", "1", "2", "4", "8"])
            right.set_xlabel(r"$\lambda=T/L$")
            right.set_title("C: cylinder with many points", fontsize=11)

            for ax in (left, right):
                ax.minorticks_off()
                ax.axhline(d, color="0.5", ls=":", lw=1.2)
                ax.axhline(d - 1, color="0.5", ls=":", lw=1.2)
                ax.set_ylim(0.5, 5.6)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                ax.legend(loc="lower right", fontsize=9, frameon=False)
            right.text(8.8, d + 0.07, f"{d}", color="0.4")
            fig.tight_layout()
            return self.save(fig, f"two_scales{self.env.suffix}.png", dpi=150)

    def figures(self):
        return [self.two_scales()]
