"""第6章「実験B：小さい因果集合」の図。"""
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from experiments import ExperimentB

from .base import Chapter

DIMS = (2, 3, 4, 5)
INK, GRID, AXIS = "#1f1f1f", "#e7e7e7", "#c2c2c2"
COL = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARK = ["o", "s", "^", "D"]
LS = ["-", "--", ":", "-."]
TRT_LABEL = {"drop": "drop failed sets", "zero": "failed sets = 0",
             "remove_iso": "remove isolated points"}
XLAB = {"fixed": "N (fixed)", "poisson": "mean number of points (Poisson)"}


class Chapter6ExperimentB(Chapter):
    number = 6
    title = "実験B：小さい因果集合"

    def __init__(self, env):
        super().__init__(env)
        self.experiment = ExperimentB(env)

    # ------------------------------------------------------------ 実験結果の図
    @staticmethod
    def _style_axis(ax, d, setting):
        ax.axhline(d, color=AXIS, lw=1)
        ax.axhline(2, color=GRID, lw=1, ls="--")
        ax.set_xscale("log")
        ticks = [2, 3, 5, 10, 20, 50] if setting == "fixed" else [1, 2, 5, 10, 20]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0, 5.6)
        ax.grid(True, color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.set_title(f"d = {d}", color=INK)
        ax.set_xlabel(XLAB[setting], color=INK)

    @staticmethod
    def _line(ax, g, y, i, label):
        g = g.sort_values("size")
        ax.plot(g["size"], g[y], color=COL[i], marker=MARK[i], ls=LS[i], lw=2, ms=5,
                markeredgecolor="white", markeredgewidth=1, label=label)

    def by_estimator(self, est):
        """推定量 est の、失敗の扱い 3 通りと d_ens → images/b3_{est}.png"""
        s = self.experiment.load("b2_summary")
        with self.style():
            fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
            for r, setting in enumerate(("fixed", "poisson")):
                for c, d in enumerate(DIMS):
                    ax = axes[r, c]
                    g = s[(s.setting == setting) & (s.d == d) & (s.est == est)]
                    for i, trt in enumerate(("drop", "zero", "remove_iso")):
                        self._line(ax, g[g.treatment == trt], "d_mean", i, TRT_LABEL[trt])
                    self._line(ax, g[g.treatment == "drop"], "d_ens", 3,
                               "ensemble ratio  f^-1(<num>/<den>)")
                    self._style_axis(ax, d, setting)
                    if c == 0:
                        ax.set_ylabel(f"dimension ({est})", color=INK)
            h, lab = axes[0, 0].get_legend_handles_labels()
            fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
            fig.tight_layout(rect=(0, 0.06, 1, 1))
            return self.save(fig, f"b3_{est}{self.env.suffix}.png", dpi=150)

    def compare(self, treatment="drop"):
        """失敗の扱いを固定して推定量 4 つを比べる（Poisson） → images/b3_compare_{treatment}.png"""
        s = self.experiment.load("b2_summary")
        with self.style():
            fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
            for c, d in enumerate(DIMS):
                ax = axes[c]
                g = s[(s.setting == "poisson") & (s.d == d) & (s.treatment == treatment)]
                for i, est in enumerate(("MM", "MM_AC", "k3", "k4")):
                    self._line(ax, g[g.est == est], "d_mean", i, est)
                self._style_axis(ax, d, "poisson")
                if c == 0:
                    ax.set_ylabel(f"dimension ({TRT_LABEL[treatment]})", color=INK)
            h, lab = axes[0].get_legend_handles_labels()
            fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
            fig.tight_layout(rect=(0, 0.1, 1, 1))
            return self.save(fig, f"b3_compare_{treatment}{self.env.suffix}.png", dpi=150)

    def figures(self):
        return ([self.by_estimator(e) for e in ("MM", "MM_AC", "k3", "k4")]
                + [self.compare("drop")])
