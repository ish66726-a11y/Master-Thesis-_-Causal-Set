"""第1章「序章」の図。"""
import matplotlib.pyplot as plt

from experiments import ExperimentA, ExperimentB, ExperimentC

from .base import Chapter


class Chapter1Introduction(Chapter):
    number = 1
    title = "序章"

    def experiment_map(self):
        """三つの実験で調べる範囲（点の数と λ=T/L） → images/experiment_map.pdf

        条件は実験のクラスから読むので、条件を変えれば図も変わる。"""
        A, B, C = ExperimentA(self.env), ExperimentB(self.env), ExperimentC(self.env)
        with self.style({"mathtext.fontset": "cm", "font.size": 11}):
            fig, ax = plt.subplots(figsize=(6.8, 4.2))
            ax.plot(A.n_list, [0.0] * len(A.n_list), "s", color="#257de0", ms=8,
                    label="A: many points, Minkowski", zorder=3)
            ax.plot(B.n_list, [0.0] * len(B.n_list), "o", color="#f47230", ms=5,
                    label="B: few points, Minkowski", zorder=4)
            for i, d in enumerate(C.DIMS):
                lams = C.LAM_GRID[d]
                ax.plot([C.n_scan[d]] * len(lams), lams, "^", color="#00b894", ms=6, zorder=5,
                        label="C: many points, cylinder" if i == 0 else None)
            ax.axhline(1.0, color="0.6", lw=1, ls=":")
            ax.text(1.8, 1.08, r"$\lambda=1$ ($T=L$)", fontsize=10, color="0.4")
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=1.0, linscale=0.8)
            ax.set_yticks([0, 0.5, 1, 2, 4, 8, 16])
            ax.set_yticklabels(["0", "0.5", "1", "2", "4", "8", "16"])
            ax.set_xticks([2, 5, 10, 50, 100, 500, 1500])
            ax.set_xticklabels(["2", "5", "10", "50", "100", "500", "1500"])
            ax.minorticks_off()
            ax.set_xlim(1.6, 2600)
            ax.set_ylim(-0.2, 24)
            ax.set_xlabel("number of points in the causal diamond")
            ax.set_ylabel(r"$\lambda=T/L$")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.legend(loc="upper left", fontsize=10, frameon=False)
            fig.tight_layout()
            return self.save(fig, f"experiment_map{self.env.suffix}.pdf", bbox_inches="tight")

    def figures(self):
        return [self.experiment_map()]
