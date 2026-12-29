"""第5章「実験A：Minkowski 時空」の図。"""
import matplotlib.pyplot as plt

from experiments import ExperimentA

from .base import Chapter


class Chapter5ExperimentA(Chapter):
    number = 5
    title = "実験A：Minkowski 時空"

    def __init__(self, env):
        super().__init__(env)
        self.experiment = ExperimentA(env)

    def sd_scaling(self):
        """SD の N 依存性（両対数） → images/a1_sd_scaling.png"""
        summary = self.experiment.load("a1_minkowski_scaling")
        with self.style():
            ds = sorted(summary["d"].unique())
            fig, axes = plt.subplots(1, len(ds), figsize=(5 * len(ds), 4), squeeze=False)
            for ax, d in zip(axes[0], ds):
                g = summary[summary["d"] == d]
                for est, ge in g.groupby("est"):
                    ge = ge.sort_values("N")
                    ax.loglog(ge["N"], ge["sd"], "o-", label=est)
                    if est == "MM":
                        N0, s0 = ge["N"].iloc[0], ge["sd"].iloc[0]
                        Ns = ge["N"].to_numpy(dtype=float)
                        ax.loglog(Ns, s0 * (Ns / N0) ** -0.5, "k--", label=r"$N^{-1/2}$")
                ax.set_title(f"Minkowski d={d}")
                ax.set_xlabel("N")
                ax.set_ylabel(r"SD of $\hat d$")
                ax.legend()
            fig.tight_layout()
            return self.save(fig, f"a1_sd_scaling{self.env.suffix}.png", dpi=150)

    def figures(self):
        return [self.sd_scaling()]
