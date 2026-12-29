"""第7章「実験C：円柱時空」の図。"""
import matplotlib.pyplot as plt

from experiments import ExperimentC

from .base import Chapter


class Chapter7ExperimentC(Chapter):
    number = 7
    title = "実験C：円柱時空"

    def __init__(self, env):
        super().__init__(env)
        self.experiment = ExperimentC(env)

    # ------------------------------------------------------------ 実験結果の図
    def deff(self, d):
        """実効次元の λ 依存性（次元 d） → images/c4_deff_d{d}.png"""
        ref = self.experiment.load("c1_reference_deff")
        scan = self.experiment.load("c2_lambda_scan")
        with self.style():
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            g = ref[(ref["d"] == d) & (ref["lam"] > 0)].sort_values("lam")
            for e, c in (("MM", "C0"), ("k3", "C1"), ("k4", "C2")):
                ax.plot(g["lam"], g[f"deff_{e}"], "-", color=c, label=f"{e}: reference")
                ax.fill_between(g["lam"], g[f"deff_{e}_lo"], g[f"deff_{e}_hi"], color=c, alpha=0.2)
                s = scan[(scan["d"] == d) & (scan["est"] == e) & (scan["lam"] > 0)].sort_values("lam")
                ax.errorbar(s["lam"], s["mean"], yerr=s["sd"], fmt="o", color=c, ms=4,
                            capsize=2, label=f"{e}: mean±SD (finite N)")
            ax.axhline(d, color="gray", ls=":")
            ax.axhline(d - 1, color="gray", ls=":")
            ax.set_xscale("log")
            ax.set_xlabel(r"$\lambda = T/L$")
            ax.set_ylabel(r"$d_{\rm eff}$")
            ax.set_title(f"d={d}")
            ax.legend(fontsize=7)
            fig.tight_layout()
            return self.save(fig, f"c4_deff_d{d}{self.env.suffix}.png", dpi=150)

    def figures(self):
        return [self.deff(2), self.deff(3), self.deff(4)]
