"""第4章「因果集合の次元」の図。理論の説明図は、この章のものをすべてここに置く。"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.special import gammaln

from .base import Chapter

SERIF11 = {"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11}
CM = {"mathtext.fontset": "cm"}
CM11 = {"mathtext.fontset": "cm", "font.size": 11}


class Chapter4Dimension(Chapter):
    number = 4
    title = "因果集合の次元"

    @staticmethod
    def f0(d):
        """関係の割合の期待値 f0(d) = <R>/<n>^2。"""
        return np.exp(gammaln(d + 1) + gammaln(d / 2) - np.log(4) - gammaln(3 * d / 2))

    def mm_dimension_curve(self):
        """f0(d) のグラフ → images/mm_dimension_curve.pdf"""
        with self.style(SERIF11):
            f0 = self.f0

            d = np.linspace(2, 10, 500)
            d_int = np.arange(2, 11)

            fig, ax = plt.subplots(figsize=(7, 5))

            ax.plot(d, f0(d), linewidth=2)
            ax.scatter(d_int, f0(d_int), zorder=3)

            for di in d_int[:5]:
                ax.annotate(
                    rf"$d={di}$",
                    (di, f0(di)),
                    xytext=(5, 7),
                    textcoords="offset points",
                    fontsize=9
                )

            ax.set_xlabel(r"spacetime dimension $d$", fontsize=12)
            ax.set_ylabel(r"$f_0(d)$", fontsize=12)
            ax.set_xlim(1.8, 10.2)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25)

            plt.tight_layout()
            saved = self.save(plt.gcf(), "mm_dimension_curve.pdf", bbox_inches="tight")
        return saved

    def mm_d2_diamond(self):
        """2次元ダイヤモンドでの MM 推定 → images/mm_d2_diamond.pdf"""
        with self.style(CM):
            T = 2.0

            p = np.array([0.0, -T / 2])
            q = np.array([0.0,  T / 2])

            left = np.array([-T / 2, 0.0])
            right = np.array([T / 2, 0.0])

            # 一般の点であることを示すため、中心軸から少しずらす
            x1 = np.array([0.28, -0.18])

            def null_coordinates(point):
                x, t = point
                u = t - x
                v = t + x
                return u, v

            def from_null(u, v):
                t = (u + v) / 2
                x = (v - u) / 2
                return np.array([x, t])

            u1, v1 = null_coordinates(x1)
            uq, vq = null_coordinates(q)

            side1 = from_null(u1, vq)
            side2 = from_null(uq, v1)

            full_diamond = np.array([p, left, q, right, p])
            small_diamond = np.array([x1, side1, q, side2, x1])

            fig, ax = plt.subplots(figsize=(6, 7))

            # A_2[p,q]（開集合なので境界は点線）
            ax.fill(full_diamond[:, 0], full_diamond[:, 1],
                    color="tab:blue", alpha=0.08, linewidth=0)
            ax.plot(full_diamond[:, 0], full_diamond[:, 1],
                    color="tab:blue", linestyle=(0, (4, 3)), linewidth=1.5)

            # A_2[x_1,q]（共有する辺で色が交互に見えるよう、点線の位相をずらす）
            ax.fill(small_diamond[:, 0], small_diamond[:, 1],
                    color="tab:orange", alpha=0.18, linewidth=0)
            ax.plot(small_diamond[:, 0], small_diamond[:, 1],
                    color="tab:orange", linestyle=(3.5, (4, 3)), linewidth=1.5)

            # 点：p, q は領域に含まれないので白抜き。x_1 は A_2[p,q] の点なので塗りつぶし。
            ax.scatter(*p, s=45, facecolors="white", edgecolors="black",
                       linewidths=1.0, zorder=5)
            ax.scatter(*q, s=45, facecolors="white", edgecolors="black",
                       linewidths=1.0, zorder=5)
            ax.scatter(*x1, s=45, color="black", zorder=5)

            ax.text(p[0] - 0.07, p[1] - 0.13, r"$p$", fontsize=13)
            ax.text(q[0] - 0.07, q[1] + 0.07, r"$q$", fontsize=13)
            ax.text(x1[0] + 0.05, x1[1] - 0.05, r"$x_1$", fontsize=13)

            ax.text(-0.72, -0.08, r"$A_2[p,q]$", fontsize=12)
            ax.text(0.12, 0.47, r"$A_2[x_1,q]$", fontsize=12)

            # p-q 間の固有時 T
            ax.annotate("", xy=(-0.08, T / 2), xytext=(-0.08, -T / 2),
                        arrowprops=dict(arrowstyle="<->"))
            ax.text(-0.19, 0.0, r"$T$", fontsize=12)

            ax.set_xlabel(r"$x$", fontsize=12)
            ax.set_ylabel(r"$t$", fontsize=12)

            ax.set_aspect("equal")
            ax.set_xlim(-1.18, 1.18)
            ax.set_ylim(-1.2, 1.2)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            plt.tight_layout()
            saved = self.save(plt.gcf(), "mm_d2_diamond.pdf", bbox_inches="tight")
        return saved

    # ------------------------------------------------------------ 小さい因果集合（実験 B の理論）
    def fig_small_causets(self):
        """要素数 2・3 の因果集合 → images/small_causets.pdf"""
        with self.style(SERIF11):
            # =====================================================================
            # 要素数 2・3 の因果集合の Hasse 図（第4章 図 fig:small-causets）
            # =====================================================================

            # 各因果集合： (ラベル, 点の座標 {名前: (x, y)}, 直接の関係 link [(過去, 未来), ...])
            # y が大きいほど未来。link だけを描き、推移的に従う関係は描かない（Hasse 図）。
            SMALL_CAUSETS = [
                ("(a)", {"x": (-0.4, 0.0), "y": (0.4, 0.0)}, []),
                ("(b)", {"x": (0.0, 0.0), "y": (0.0, 1.0)}, [("x", "y")]),
                ("(c)", {"x": (-0.6, 0.0), "y": (0.0, 0.0), "z": (0.6, 0.0)}, []),
                ("(d)", {"x": (-0.3, 0.0), "y": (-0.3, 1.0), "z": (0.45, 0.5)}, [("x", "y")]),
                ("(e)", {"x": (0.0, 0.0), "y": (-0.5, 1.0), "z": (0.5, 1.0)}, [("x", "y"), ("x", "z")]),
                ("(f)", {"x": (-0.5, 0.0), "y": (0.5, 0.0), "z": (0.0, 1.0)}, [("x", "z"), ("y", "z")]),
                ("(g)", {"x": (0.0, 0.0), "y": (0.0, 1.0), "z": (0.0, 2.0)}, [("x", "y"), ("y", "z")]),
            ]

            # 表 tab:small-causets の (n, R, n_iso) と一致するかを確認する
            EXPECTED = {"(a)": (2, 0, 2), "(b)": (2, 1, 0), "(c)": (3, 0, 3), "(d)": (3, 1, 1),
                        "(e)": (3, 2, 0), "(f)": (3, 2, 0), "(g)": (3, 3, 0)}

            def relations(points, links):
                """link の推移閉包として、関係 (過去, 未来) の集合を返す。"""
                rel = set(links)
                changed = True
                while changed:
                    changed = False
                    for (a, b) in list(rel):
                        for (c, e) in list(rel):
                            if b == c and (a, e) not in rel:
                                rel.add((a, e))
                                changed = True
                return rel

            for label, pts, links in SMALL_CAUSETS:
                rel = relations(pts, links)
                related = {a for a, _ in rel} | {b for _, b in rel}
                got = (len(pts), len(rel), len(pts) - len(related))
                assert got == EXPECTED[label], (label, got, EXPECTED[label])
                for (a, b) in links:
                    assert pts[a][1] < pts[b][1], f"{label}: link {a}->{b} が未来向きでない"
            print("all checks passed")

            # =====================================================================
            # 描画
            # =====================================================================
            with plt.rc_context({"font.family": "serif",
                                 "font.serif": ["Times New Roman", "DejaVu Serif"],
                                 "mathtext.fontset": "stix"}):
                fig, axes = plt.subplots(1, len(SMALL_CAUSETS), figsize=(10.0, 2.3))

                for ax, (label, pts, links) in zip(axes, SMALL_CAUSETS):
                    for a, b in links:
                        (xa, ya), (xb, yb) = pts[a], pts[b]
                        ax.plot([xa, xb], [ya, yb], color="0.55", lw=1.2, zorder=1)
                    rel = relations(pts, links)
                    related = {a for a, _ in rel} | {b for _, b in rel}
                    for name, (x, y) in pts.items():
                        # 孤立した要素は白抜きで描く
                        if name in related:
                            ax.scatter(x, y, s=36, color="0.2", zorder=2)
                        else:
                            ax.scatter(x, y, s=36, facecolor="white", edgecolor="0.2",
                                       linewidth=1.2, zorder=2)
                    ax.set_xlim(-1.0, 1.0)
                    ax.set_ylim(-0.4, 2.3)
                    ax.set_aspect("equal")
                    ax.axis("off")
                    ax.text(0.02, 0.98, label, transform=ax.transAxes,
                            va="top", ha="left", fontweight="bold")

                # 右端に時間の向き（future）の矢印
                fig.tight_layout(w_pad=1.0, rect=(0, 0, 0.965, 1))
                fig.patches.append(plt.matplotlib.patches.FancyArrowPatch(
                    (0.982, 0.18), (0.982, 0.85), transform=fig.transFigure,
                    arrowstyle="-|>", mutation_scale=10, color="0.3", lw=0.8))
                fig.text(0.992, 0.52, "future", rotation=90, va="center", ha="left",
                         fontsize=8, color="0.3")

                # =================================================================
                # 保存
                # =================================================================
                saved = self.save(plt.gcf(), "small_causets.pdf", bbox_inches="tight")
        return saved

    # ------------------------------------------------------------ 円柱時空（実験 C の理論）
    def fig_causal(self):
        """円柱時空での因果関係 → images/cylinder_causal.pdf"""
        with self.style(CM11):
            L = 1.0                      # 円周（基本領域は -L/2 <= x <= L/2）
            t_max = 1.0

            p = np.array([0.25, 0.10])   # (x, t)
            y = np.array([-0.35, 0.60])  # 巻き付いた経路でのみ p と因果的に結ばれる点

            def future_cone(apex, height):
                """apex を頂点とする未来光円錐（時刻 height まで）の三角形"""
                x0, t0 = apex
                r = height - t0
                return np.array([[x0, t0], [x0 - r, height], [x0 + r, height]])

            fig, ax = plt.subplots(figsize=(6, 6))

            # 基本領域（描画をこの長方形で切り取る）
            strip = Rectangle((-L / 2, 0.0), L, t_max, transform=ax.transData)

            # 被覆空間での像 p ± L e_1 の未来（＝円柱を一周して届く領域）
            for n in (-1, 1):
                tri = future_cone(p + np.array([n * L, 0.0]), t_max)
                patch = ax.fill(tri[:, 0], tri[:, 1], color="#fbe3cc", linewidth=0, zorder=1)[0]
                patch.set_clip_path(strip)
                line = ax.plot(tri[[1, 0, 2], 0], tri[[1, 0, 2], 1], color="tab:orange",
                               linestyle=(0, (4, 3)), linewidth=1.5, zorder=3)[0]
                line.set_clip_path(strip)

            # 巻き付かずに届く領域（通常の未来光円錐）
            tri = future_cone(p, t_max)
            patch = ax.fill(tri[:, 0], tri[:, 1], color="#dce8f5", linewidth=0, zorder=2)[0]
            patch.set_clip_path(strip)
            line = ax.plot(tri[[1, 0, 2], 0], tri[[1, 0, 2], 1], color="tab:blue",
                           linestyle=(0, (4, 3)), linewidth=1.5, zorder=3)[0]
            line.set_clip_path(strip)

            # 同一視される境界 x = ±L/2（同じ向きの矢印で同一視を表す）
            for xb in (-L / 2, L / 2):
                ax.plot([xb, xb], [0.0, t_max], color="black", linewidth=1.2, zorder=4)
                ax.plot(xb, 0.5 * t_max, marker="^", color="black", markersize=7, zorder=5)

            # 点
            ax.scatter(*p, s=45, color="black", zorder=6)
            ax.scatter(*y, s=45, color="black", zorder=6)
            ax.text(p[0] + 0.03, p[1] - 0.05, r"$p$", fontsize=13)
            ax.text(y[0] - 0.02, y[1] + 0.03, r"$y$", fontsize=13)

            # 空間距離の比較（y の時刻の少し下に描く）
            h = y[1] - 0.06
            ax.plot([p[0], p[0]], [p[1], h], color="gray", linestyle=":", linewidth=1.0, zorder=4)
            ax.plot([y[0], y[0]], [h, y[1]], color="gray", linestyle=":", linewidth=1.0, zorder=4)

            # 直接の距離 |Δx|
            ax.annotate("", xy=(p[0], h), xytext=(y[0], h),
                        arrowprops=dict(arrowstyle="<->", color="gray"), zorder=5)
            ax.text(-0.10, h - 0.055, r"$|\Delta x|$", fontsize=12, color="gray")

            # 巻き付いた距離 L - |Δx|（左端から出て右端から入る）
            h2 = h - 0.14
            ax.plot([y[0], y[0]], [h2, h], color="gray", linestyle=":", linewidth=1.0, zorder=4)
            ax.annotate("", xy=(-L / 2, h2), xytext=(y[0], h2),
                        arrowprops=dict(arrowstyle="->", color="black"), zorder=5)
            ax.annotate("", xy=(p[0], h2), xytext=(L / 2, h2),
                        arrowprops=dict(arrowstyle="->", color="black"), zorder=5)
            ax.text(0.27, h2 - 0.055, r"$L-|\Delta x|$", fontsize=12)

            ax.text(-0.08, 0.90, r"$J^+(p)$", fontsize=12)

            ax.set_xticks([-L / 2, 0.0, L / 2])
            ax.set_xticklabels([r"$-L/2$", r"$0$", r"$L/2$"], fontsize=12)
            ax.set_yticks([])
            ax.set_xlabel(r"$x$", fontsize=12)
            ax.set_ylabel(r"$t$", fontsize=12)

            ax.set_aspect("equal")
            ax.set_xlim(-0.62, 0.62)
            ax.set_ylim(0.0, t_max)

            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)

            plt.tight_layout()
            saved = self.save(plt.gcf(), "cylinder_causal.pdf", bbox_inches="tight")
        return saved

    def fig_diamond_lambda(self):
        """円柱ダイヤと λ = T/L → images/cylinder_diamond_lambda.pdf"""
        with self.style(CM):
            T = 1.0
            lams = [0.5, 1.0, 2.0]       # λ = T/L

            p = np.array([0.0, -T / 2])  # (x, t)
            q = np.array([0.0,  T / 2])

            def cylinder_diamond(T, L):
                """円柱ダイヤ D(p,q) の頂点列（基本領域 |x| <= L/2 の代表点で表す）。
                条件は |x| < T/2 - |t| かつ |x| <= L/2。L >= T なら Minkowski ダイヤと同じ。"""
                m = min(T / 2, L / 2)
                return np.array([
                    [0.0, -T / 2],
                    [-m, -(T / 2 - m)], [-m, T / 2 - m],
                    [0.0, T / 2],
                    [m, T / 2 - m], [m, -(T / 2 - m)],
                    [0.0, -T / 2],
                ])

            minkowski = np.array([p, [-T / 2, 0.0], q, [T / 2, 0.0], p])

            fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)

            for ax, lam in zip(axes, lams):
                L = T / lam

                # 基本領域 -L/2 <= x <= L/2 と、同一視される境界
                ax.axvspan(-L / 2, L / 2, color="0.94", linewidth=0, zorder=0)
                for xb in (-L / 2, L / 2):
                    ax.axvline(xb, color="black", linewidth=1.2, zorder=3)

                # 比較用：Minkowski 時空のダイヤ（点線）
                ax.plot(minkowski[:, 0], minkowski[:, 1], color="tab:blue",
                        linestyle=(0, (4, 3)), linewidth=1.5, zorder=2)

                # 円柱ダイヤ
                poly = cylinder_diamond(T, L)
                ax.fill(poly[:, 0], poly[:, 1], color="tab:orange", alpha=0.25,
                        linewidth=0, zorder=1)

                ax.scatter(*p, s=40, facecolors="white", edgecolors="black",
                           linewidths=1.0, zorder=5)
                ax.scatter(*q, s=40, facecolors="white", edgecolors="black",
                           linewidths=1.0, zorder=5)
                ax.text(p[0] + 0.05, p[1] - 0.09, r"$p$", fontsize=13)
                ax.text(q[0] + 0.05, q[1] + 0.03, r"$q$", fontsize=13)

                # 円周 L
                ax.annotate("", xy=(L / 2, -0.78), xytext=(-L / 2, -0.78),
                            arrowprops=dict(arrowstyle="<->"))
                ax.text(0.0, -0.74, r"$L$", fontsize=12, ha="center", va="bottom")

                ax.set_title(rf"$\lambda = T/L = {lam:g}$", fontsize=13)
                ax.set_xlabel(r"$x$", fontsize=12)
                ax.set_aspect("equal")
                ax.set_xlim(-1.1, 1.1)
                ax.set_ylim(-0.85, 0.7)
                ax.set_xticks([])
                ax.set_yticks([])
                for side in ("top", "right", "left"):
                    ax.spines[side].set_visible(False)

            axes[0].set_ylabel(r"$t$", fontsize=12)

            # p-q 間の固有時 T（左のパネルにだけ描く）
            axes[0].annotate("", xy=(-0.07, T / 2), xytext=(-0.07, -T / 2),
                             arrowprops=dict(arrowstyle="<->"))
            axes[0].text(-0.2, 0.0, r"$T$", fontsize=12)

            plt.tight_layout()
            saved = self.save(plt.gcf(), "cylinder_diamond_lambda.pdf", bbox_inches="tight")
        return saved

    def figures(self):
        return [self.mm_dimension_curve(), self.mm_d2_diamond(), self.fig_small_causets(),
                self.fig_causal(), self.fig_diamond_lambda()]
