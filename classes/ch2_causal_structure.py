"""第2章「連続時空の因果構造」の図。"""
import matplotlib.pyplot as plt
import numpy as np

from .base import Chapter

CM12 = {"mathtext.fontset": "cm", "font.size": 12}


class Chapter2CausalStructure(Chapter):
    number = 2
    title = "連続時空の因果構造"

    def causal_cone(self):
        """光円錐 → images/causal_cone.pdf"""
        with self.style(CM12):
            fig, ax = plt.subplots(figsize=(6, 6))

            # 表示範囲
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(-1.6, 1.6)
            ax.set_aspect("equal")

            # --------------------------------
            # 外枠・目盛りをすべて消す
            # --------------------------------

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_xticks([])
            ax.set_yticks([])

            # --------------------------------
            # x軸・t軸
            # 原点からではなく、軸全体として矢印を描く
            # --------------------------------

            # x軸
            ax.annotate(
                "",
                xy=(1.57, 0),
                xytext=(-1.57, 0),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=0.9,
                    color="black"
                ),
                zorder=6
            )

            # t軸
            ax.annotate(
                "",
                xy=(0, 1.57),
                xytext=(0, -1.57),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=0.9,
                    color="black"
                ),
                zorder=6
            )

            # 軸ラベル
            ax.text(
                1.53,
                -0.11,
                r"$x$",
                fontsize=17,
                ha="center",
                va="top"
            )

            ax.text(
                0.08,
                1.52,
                r"$t$",
                fontsize=17,
                ha="left",
                va="center"
            )

            # --------------------------------
            # 光円錐
            # --------------------------------

            x = np.linspace(-1.5, 1.5, 400)

            ax.plot(
                x,
                x,
                linewidth=0.8,
                color="black",
                zorder=3
            )

            ax.plot(
                x,
                -x,
                linewidth=0.8,
                color="black",
                zorder=3
            )

            # --------------------------------
            # timelike領域
            # --------------------------------

            t = np.linspace(0, 1.5, 300)

            # 未来
            ax.fill_betweenx(
                t,
                -t,
                t,
                alpha=0.15,
                zorder=1
            )

            # 過去
            ax.fill_betweenx(
                -t,
                -t,
                t,
                alpha=0.15,
                zorder=1
            )

            # --------------------------------
            # timelike ベクトル
            # --------------------------------

            ax.annotate(
                "",
                xy=(0.30, 1.15),
                xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=2.2,
                    color="tab:blue"
                ),
                zorder=7
            )

            ax.text(
                0.36,
                0.84,
                "timelike",
                fontsize=13,
                color="tab:blue"
            )

            # --------------------------------
            # null ベクトル
            # --------------------------------

            ax.annotate(
                "",
                xy=(1.00, 1.00),
                xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=2.2,
                    color="black"
                ),
                zorder=7
            )

            ax.text(
                1.06,
                0.88,
                "null",
                fontsize=13,
                color="black"
            )

            # --------------------------------
            # spacelike ベクトル
            # --------------------------------

            ax.annotate(
                "",
                xy=(1.25, 0.40),
                xytext=(0, 0),
                arrowprops=dict(
                    arrowstyle="->",
                    linewidth=2.2,
                    color="tab:orange"
                ),
                zorder=7
            )

            ax.text(
                0.97,
                0.20,
                "spacelike",
                fontsize=13,
                color="tab:orange"
            )

            # --------------------------------
            # future / past
            # --------------------------------

            ax.text(
                0.08,
                1.38,
                "future",
                fontsize=13
            )

            ax.text(
                0.08,
                -1.46,
                "past",
                fontsize=13
            )

            # 原点
            ax.scatter(
                [0],
                [0],
                s=20,
                color="black",
                zorder=8
            )

            # --------------------------------
            # 保存
            # --------------------------------

            plt.tight_layout()

            saved = self.save(plt.gcf(), "causal_cone.pdf", bbox_inches="tight")
        return saved

    def chronological_and_causal_future(self):
        """I^±, J^± → images/I_pm.pdf"""
        with self.style(CM12):
            fig, ax = plt.subplots(figsize=(5, 6))

            # ---- 軸の設定 ----
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(-1.6, 1.6)
            ax.set_aspect("equal")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

            ax.annotate("", xy=(1.57, 0), xytext=(-1.57, 0),
                        arrowprops=dict(arrowstyle="->", linewidth=0.9, color="black"), zorder=6)
            ax.annotate("", xy=(0, 1.57), xytext=(0, -1.57),
                        arrowprops=dict(arrowstyle="->", linewidth=0.9, color="black"), zorder=6)
            ax.text(1.50, -0.10, r"$x$", fontsize=17, ha="center", va="top")
            ax.text(0.08, 1.50, r"$t$", fontsize=17, ha="left", va="center")

            # ---- I^+(p), I^-(p) ----
            t = np.linspace(0, 1.5, 300)

            ax.fill_betweenx(t, -t, t, alpha=0.18, color="tab:blue", zorder=1)     # 時間的未来
            ax.fill_betweenx(-t, -t, t, alpha=0.18, color="tab:orange", zorder=1)  # 時間的過去

            # 光円錐の境界は I^± に含まれないので破線
            for xs, ys in [(t, t), (-t, t), (t, -t), (-t, -t)]:
                ax.plot(xs, ys, linestyle="--", linewidth=0.9, color="black")

            # p 自身も含まれないので白抜き
            ax.scatter([0], [0], s=45, facecolors="white", edgecolors="black",
                       linewidth=1.2, zorder=8)
            ax.text(-0.10, 0.0, r"$p$", fontsize=16, ha="right", va="bottom")

            ax.text(0, 0.85, r"$I^{+}(p)$", fontsize=22, color="tab:blue", ha="center")
            ax.text(0, -0.95, r"$I^{-}(p)$", fontsize=22, color="tab:orange", ha="center")

            plt.tight_layout()
            saved = self.save(plt.gcf(), "I_pm.pdf", bbox_inches="tight")
        return saved

    def causal_diamond(self):
        """因果ダイヤモンド → images/causal_diamond.pdf"""
        with self.style(CM12):
            fig, ax = plt.subplots(figsize=(5, 5.5))
            ax.set_xlim(-1.6, 1.6)
            ax.set_ylim(-1.6, 1.6)
            ax.set_aspect("equal")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])

            # 軸
            ax.annotate("", xy=(1.57, 0), xytext=(-1.57, 0),
                        arrowprops=dict(arrowstyle="->", linewidth=0.9, color="black"), zorder=6)
            ax.annotate("", xy=(0, 1.57), xytext=(0, -1.57),
                        arrowprops=dict(arrowstyle="->", linewidth=0.9, color="black"), zorder=6)
            ax.text(1.50, -0.10, r"$x$", fontsize=17, ha="center", va="top")
            ax.text(0.08, 1.50, r"$t$", fontsize=17, ha="left", va="center")

            # 因果ダイヤモンド（開集合なので境界は点線）
            p_t, q_t = -1.0, 1.0
            ax.fill([0, 1, 0, -1], [-1, 0, 1, 0], color="tab:blue", alpha=0.18,
                    linewidth=0, zorder=1)
            ax.plot([0, 1, 0, -1, 0], [-1, 0, 1, 0, -1],
                    color="black", linewidth=1.0, linestyle=(0, (4, 3)), zorder=3)

            # 端点 p, q（境界は含まれないので白抜きの点）
            ax.scatter([0, 0], [p_t, q_t], s=40, facecolors="white",
                       edgecolors="black", linewidths=1.0, zorder=8)
            ax.text(-0.08, p_t + 0.06, r"$p$", fontsize=16, ha="right", va="bottom")
            ax.text(-0.08, q_t - 0.06, r"$q$", fontsize=16, ha="right", va="top")

            # ラベル（軸線と重ならないよう白背景を付ける）
            box = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85)
            ax.text(0, 0.10, r"$A[p,q]$", fontsize=22, color="tab:blue",
                    ha="center", zorder=7, bbox=box)
            ax.text(0, -0.28, r"$I^{+}(p)\cap I^{-}(q)$", fontsize=16, color="tab:blue",
                    ha="center", zorder=7, bbox=box)

            plt.tight_layout()
            saved = self.save(plt.gcf(), "causal_diamond.pdf", bbox_inches="tight")
        return saved

    def figures(self):
        return [self.causal_cone(), self.chronological_and_causal_future(), self.causal_diamond()]
