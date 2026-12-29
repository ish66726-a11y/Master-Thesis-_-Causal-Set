"""第3章「因果集合の定義」の図。"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from .base import Chapter

CM12 = {"mathtext.fontset": "cm", "font.size": 12}
SERIF10 = {"font.family": "serif", "mathtext.fontset": "stix", "font.size": 10}
SERIF11 = {"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11}


class Chapter3Causet(Chapter):
    number = 3
    title = "因果集合の定義"

    def hasse_example(self):
        """Hasse 図の例 → images/hasse_example.pdf"""
        with self.style(CM12):
            # --- 頂点の座標（下＝過去, 上＝未来）---
            pos = {
                "a": (0.0, 0.0),
                "b": (-1.0, 1.0),
                "c": (1.0, 1.0),
                "d": (0.0, 2.0),
            }

            # --- 被覆関係（Hasse図に描く辺）: (下, 上) ---
            covers = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]

            fig, ax = plt.subplots(figsize=(3.2, 3.6))

            # 辺：未来向き（上向き）の矢印。shrinkで頂点マーカーに重ならないようにする
            for lo, hi in covers:
                ax.annotate(
                    "", xy=pos[hi], xytext=pos[lo],
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4,
                                    shrinkA=11, shrinkB=11),
                )

            # 頂点：白丸＋中に文字
            for name, (x, y) in pos.items():
                ax.plot(x, y, "o", color="white", markersize=18,
                        markeredgecolor="black", markeredgewidth=1.4, zorder=3)
                ax.text(x, y, name, ha="center", va="center",
                        fontsize=14, zorder=4)

            ax.set_xlim(-1.7, 1.7)
            ax.set_ylim(-0.5, 2.5)
            ax.set_aspect("equal")
            ax.axis("off")

            fig.tight_layout()
            saved = self.save(fig, "hasse_example.pdf", bbox_inches="tight")
        return saved

    def sprinkling_hasse(self):
        """点の集合と Hasse 図 → images/sprinkling_hasse.pdf

        図2.2: Alexandrov 区間内の点集合と、そこから得られる因果集合の Hasse 図（模式図）

        各点の役割
            a    : 最下部。全要素の過去
            b, c : 互いに空間的な対（比較できない対）
            e    : 強調する点。b, c 両方の未来
            d    : e と比較できない点（e の光円錐の外）
            g    : e と link で結ばれる点
            j    : e の未来だが g を経由する（e ≺ j は link ではない）
        """
        with self.style(SERIF10):
            # ============================================================
            # 設定
            # ============================================================

            T = 3.0          # Alexandrov 区間 A(p,q): p=(0,-T), q=(0,T)
            MARGIN = 0.25    # 光円錐境界からの最小距離（| |Δx| - |Δt| | の下限）
            CLEARANCE = 0.25 # 線分と無関係な点との最小距離

            # (x, t)
            points = {
                "a": ( 0.10, -2.30),
                "b": (-0.60, -1.20),
                "c": ( 0.90, -1.10),
                "d": (-1.40,  0.10),
                "e": ( 0.20, -0.10),
                "g": ( 0.00,  1.20),
                "j": ( 0.20,  2.30),
            }

            focus = "e"

            # Hasse 図の横位置（縦位置は rank で自動決定）
            # (a) と左右の並びをそろえるため、時空図の x 座標をそのまま使う
            hasse_x = {n: x for n, (x, t) in points.items()}

            # ============================================================
            # 因果関係・link・rank
            # ============================================================

            def causal(u, v):
                """u ≺ v ⇔ Δt > 0 かつ |Δx| < Δt（1+1 次元 Minkowski）"""
                xu, tu = points[u]
                xv, tv = points[v]
                return (tv - tu) > 0 and abs(xv - xu) < (tv - tu)

            names = list(points)
            relations = {(u, v) for u in names for v in names if u != v and causal(u, v)}

            links = {
                (u, v) for (u, v) in relations
                if not any((u, w) in relations and (w, v) in relations for w in names)
            }

            future_of_focus = {v for v in names if (focus, v) in relations}

            rank = {}
            for v in sorted(names, key=lambda n: points[n][1]):  # t 順は位相順序
                preds = [u for (u, w) in links if w == v]
                rank[v] = 0 if not preds else 1 + max(rank[u] for u in preds)

            # 縦位置: rank を (a) と同じ長さの単位に換算する
            # （最下段を最も早い点の t に、最上段を最も遅い点の t に合わせる）
            t_min = min(t for x, t in points.values())
            t_max = max(t for x, t in points.values())
            rank_step = (t_max - t_min) / max(rank.values())
            hasse_pos = {n: (hasse_x[n], t_min + rank_step * rank[n]) for n in names}

            # ============================================================
            # 検算
            # ============================================================

            def seg_point_dist(p, a, b):
                p, a, b = map(np.asarray, (p, a, b))
                ab = b - a
                s = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
                return np.linalg.norm(p - (a + s * ab))

            def segments_cross(p1, p2, p3, p4):
                """端点を共有しない 2 線分が交差するか"""
                def orient(a, b, c):
                    return np.sign((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
                return (orient(p1, p2, p3) * orient(p1, p2, p4) < 0 and
                        orient(p3, p4, p1) * orient(p3, p4, p2) < 0)

            def check():
                # 1. 全点が A(p,q) の内部（境界から十分離れている）
                for n, (x, t) in points.items():
                    assert abs(x) + abs(t) < T - MARGIN, f"{n} が A(p,q) の境界に近い"

                # 2. どの対も光円錐境界から十分離れている（時間的/空間的が目で明らか）
                for u, v in itertools.combinations(names, 2):
                    dx = abs(points[u][0] - points[v][0])
                    dt = abs(points[u][1] - points[v][1])
                    assert abs(dx - dt) >= MARGIN, f"{u},{v} が光円錐境界に近い (|dx|-|dt|={dx-dt:.2f})"

                # 3. link の推移閉包が元の因果関係と一致する
                closure = set(links)
                while True:
                    new = {(u, w) for (u, v) in closure for (v2, w) in closure if v == v2}
                    if new <= closure:
                        break
                    closure |= new
                assert closure == relations, "link の推移閉包が因果関係と一致しない"

                # 4. link は rank を上げる向きに張られている
                for u, v in links:
                    assert rank[u] < rank[v]

                # 5. 線分が無関係な点の近くを通らない（(a) と (b) の両方）
                for pos, label in [(points, "(a)"), (hasse_pos, "(b)")]:
                    for u, v in links:
                        for w in names:
                            if w in (u, v):
                                continue
                            d = seg_point_dist(pos[w], pos[u], pos[v])
                            assert d > CLEARANCE, f"{label}: link {u}-{v} が {w} に近い (d={d:.2f})"

                # 6. Hasse 図に辺の交差がない
                for (u1, v1), (u2, v2) in itertools.combinations(links, 2):
                    if {u1, v1} & {u2, v2}:
                        continue
                    assert not segments_cross(hasse_pos[u1], hasse_pos[v1],
                                              hasse_pos[u2], hasse_pos[v2]), \
                        f"Hasse 図で {u1}-{v1} と {u2}-{v2} が交差"

                # 7. 各点が意図した役割を満たす
                incomparable = lambda u, v: (u, v) not in relations and (v, u) not in relations
                assert incomparable("b", "c"), "b, c が比較可能"
                assert incomparable("d", "e"), "d, e が比較可能"
                assert ("e", "g") in links, "e-g が link でない"
                assert ("e", "j") in relations and ("e", "j") not in links, "e ≺ j が推移的関係になっていない"

                print("all checks passed")
                print("relations:", sorted(relations))
                print("links    :", sorted(links))
                print("future of", focus, "=", sorted(future_of_focus))
                print("rank     :", rank)

            check()

            # ============================================================
            # 描画設定
            # ============================================================

            neutral_color = "0.25"
            edge_color = "0.55"
            accent_color = "tab:blue"
            boundary_color = "0.15"

            def draw_vertex(ax, name, x, y):
                if name == focus:
                    ax.scatter(x, y, s=54, facecolor="white", edgecolor=accent_color,
                               linewidth=1.7, zorder=4)
                elif name in future_of_focus:
                    ax.scatter(x, y, s=40, color=accent_color, zorder=3)
                else:
                    ax.scatter(x, y, s=30, color=neutral_color, zorder=3)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.1))

            # ============================================================
            # (a) 時空図
            # ============================================================

            diamond = np.array([[0, -T], [-T, 0], [0, T], [T, 0], [0, -T]])
            ax1.plot(diamond[:, 0], diamond[:, 1], color=boundary_color, lw=1.2, ls=(0, (4, 3)))

            ax1.axhline(0, color="0.8", lw=0.7, ls=":", zorder=0)
            ax1.axvline(0, color="0.8", lw=0.7, ls=":", zorder=0)

            # e の未来光円錐 ∩ A(p,q)
            xe, te = points[focus]
            tt = np.linspace(te, T, 600)
            cone_l = xe - (tt - te)
            cone_r = xe + (tt - te)
            half = T - np.abs(tt)
            left = np.maximum(cone_l, -half)
            right = np.minimum(cone_r, half)
            mask = left <= right
            ax1.fill_betweenx(tt[mask], left[mask], right[mask],
                              color=accent_color, alpha=0.10, zorder=0)

            for cone in (cone_l, cone_r):
                inside = (cone >= -half) & (cone <= half)
                ax1.plot(cone[inside], tt[inside], color=accent_color,
                         lw=0.8, ls="--", alpha=0.6)

            for u, v in links:
                (x1, t1), (x2, t2) = points[u], points[v]
                ax1.plot([x1, x2], [t1, t2], color=edge_color, lw=0.9, zorder=1)

            for n, (x, t) in points.items():
                draw_vertex(ax1, n, x, t)

            label_offsets_a = {
                "a": (6, -3),
                "b": (-12, -3),
                "c": (6, -3),
                "d": (-12, 3),
                "e": (7, -6),
                "g": (-12, 2),
                "j": (7, -2),
            }
            for n, (x, t) in points.items():
                ax1.annotate(n, (x, t), xytext=label_offsets_a[n], textcoords="offset points")

            # p, q は sprinkle 点ではないので ×
            ax1.scatter([0, 0], [-T, T], marker="x", s=42, color="black",
                        linewidths=1.1, zorder=5)
            ax1.annotate(r"$p$", (0, -T), xytext=(-14, -3), textcoords="offset points")
            ax1.annotate(r"$q$", (0, T), xytext=(6, -1), textcoords="offset points")
            ax1.text(1.75, 1.75, r"$A[p,q]$")

            ax1.set_xlim(-3.35, 3.35)
            ax1.set_ylim(-3.35, 3.35)
            ax1.set_aspect("equal")
            ax1.set_xlabel(r"$x$")
            ax1.set_ylabel(r"$t$", rotation=0, labelpad=10)
            # 目盛りは p, q の位置を ±1 とする単位で表示する（点の座標は内部では ±T のまま）
            ticks = [-T, 0, T]
            tick_labels = ["\u22121", "0", "1"]
            ax1.set_xticks(ticks)
            ax1.set_yticks(ticks)
            ax1.set_xticklabels(tick_labels)
            ax1.set_yticklabels(tick_labels)
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.text(0.02, 0.98, "(a)", transform=ax1.transAxes,
                     va="top", ha="left", fontweight="bold")

            # ============================================================
            # (b) Hasse 図
            # ============================================================

            for u, v in links:
                (x1, y1), (x2, y2) = hasse_pos[u], hasse_pos[v]
                ax2.plot([x1, x2], [y1, y2], color=edge_color, lw=1.0, zorder=1)

            for n, (x, y) in hasse_pos.items():
                draw_vertex(ax2, n, x, y)
                ax2.annotate(n, (x, y), xytext=(6, 2), textcoords="offset points")

            # (a) と同じ表示範囲・縦横比にして、横方向の縮尺をそろえる
            ax2.annotate("", xy=(2.6, t_max + 0.4), xytext=(2.6, t_min - 0.4),
                         arrowprops=dict(arrowstyle="->", lw=0.9, color="0.35"))
            ax2.text(2.75, 0.5 * (t_min + t_max), "future", rotation=90, va="center",
                     fontsize=9, color="0.35")

            ax2.set_xlim(ax1.get_xlim())
            ax2.set_ylim(ax1.get_ylim())
            ax2.set_aspect("equal")
            ax2.axis("off")
            ax2.text(0.02, 0.98, "(b)", transform=ax2.transAxes,
                     va="top", ha="left", fontweight="bold")

            # ============================================================
            # 保存
            # ============================================================

            fig.tight_layout(w_pad=2.0)
            saved = self.save(plt.gcf(), "sprinkling_hasse.pdf", bbox_inches="tight")
        return saved

    def lattice_vs_poisson(self):
        """格子と Poisson の boost 比較 → images/lattice_vs_poisson_boost.pdf

        図2.3: 規則格子と Poisson sprinkling の Lorentz boost に対する振る舞い

        伝えたいこと
            boost 後の規則格子には、点を 1 つも含まない大きな Alexandrov 区間が現れる
            （N ~ ρV が壊れる）。Poisson sprinkling では同じ区間にも ρV 程度の点が入る。

        作り方
            1. 表示窓 W より十分広い領域に、同じ密度 ρ で格子点と Poisson 点を置く
            2. 両方を同じ速度で boost する
            3. boost 前・後とも同じ表示窓 W で切り出して描く
               （boost 後に点が窓からはみ出して疎に見える、ということが起きない）
        """
        with self.style(SERIF11):
            # ============================================================
            # 設定
            # ============================================================

            A = 1.0 / 3.0        # 格子間隔
            RHO = 1.0 / A**2     # 密度（格子と Poisson で共通）
            VEL = 0.70           # boost の速度 (c = 1)
            WH = 4 * A            # 表示窓 W = [-WH, WH]^2（格子点が窓の縁に乗らない値）
            MARGIN = 0.12        # 区間を窓の縁から離す距離
            SEED = 8

            GAMMA = 1.0 / np.sqrt(1.0 - VEL**2)
            # 窓 W の逆 boost 像を覆うのに十分な生成領域の半幅
            R_GEN = GAMMA * (1.0 + VEL) * WH + 2 * A

            # ============================================================
            # 基本関数
            # ============================================================

            def boost(p, v=VEL):
                """p[:, 0] = x, p[:, 1] = t"""
                g = 1.0 / np.sqrt(1.0 - v**2)
                x, t = p[:, 0], p[:, 1]
                return np.column_stack([g * (x - v * t), g * (t - v * x)])

            def crop(p, h=WH):
                m = (np.abs(p[:, 0]) <= h) & (np.abs(p[:, 1]) <= h)
                return p[m]

            def to_null(p):
                """(x, t) -> (u, w) = (t + x, t - x)"""
                return np.column_stack([p[:, 1] + p[:, 0], p[:, 1] - p[:, 0]])

            def from_null(q):
                u, w = q[:, 0], q[:, 1]
                return np.column_stack([(u - w) / 2, (u + w) / 2])

            # ============================================================
            # 点の生成
            # ============================================================

            # 規則格子（軸と重ならないよう半格子分ずらす）
            k = np.arange(-np.ceil(R_GEN / A), np.ceil(R_GEN / A) + 1)
            gx, gt = np.meshgrid((k + 0.5) * A, (k + 0.5) * A)
            lattice = np.column_stack([gx.ravel(), gt.ravel()])

            # Poisson sprinkling（同じ密度）
            rng = np.random.default_rng(SEED)
            area_gen = (2 * R_GEN) ** 2
            n_gen = rng.poisson(RHO * area_gen)
            poisson = rng.uniform(-R_GEN, R_GEN, size=(n_gen, 2))

            lattice_b = boost(lattice)
            poisson_b = boost(poisson)

            # ============================================================
            # boost 後の格子に現れる「空の Alexandrov 区間」を探す
            #
            # 1+1 次元の Alexandrov 区間は null 座標 (u, w) で見ると
            # 辺が null 方向の長方形になる。boost 後の格子点は、一方の null 座標が
            # 間隔の広い値しか取らないので、その隙間に細長い長方形が入る。
            # ============================================================

            def find_empty_interval(pts_b):
                q = to_null(crop(pts_b, WH + A))
                best = None
                for axis in (0, 1):
                    vals = np.unique(np.round(q[:, axis], 9))
                    gaps = np.diff(vals)
                    mids = 0.5 * (vals[1:] + vals[:-1])
                    i = np.argmin(np.abs(mids))          # 原点に最も近い隙間
                    if best is None or gaps[i] > best[1]:
                        best = (axis, gaps[i], vals[i], vals[i + 1])
                axis, gap, lo, hi = best
                eps = 0.08 * gap
                lo, hi = lo + eps, hi - eps               # 境界上の点を避ける

                # もう一方の null 座標の範囲：区間全体が窓に収まる最大幅
                # |x|, |t| <= WH - MARGIN ⇔ |u|, |w| のうち … を満たす範囲
                lim = 2 * (WH - MARGIN) - max(abs(lo), abs(hi))
                rect = [(lo, -lim), (hi, -lim), (hi, lim), (lo, lim)]
                if axis == 1:
                    rect = [(b, a) for (a, b) in rect]
                corners = from_null(np.array(rect))
                area = (hi - lo) * (2 * lim) / 2.0        # 体積 = Δu Δw / 2
                return corners, area, (axis, lo, hi, lim)

            def count_inside(pts, info):
                axis, lo, hi, lim = info
                q = to_null(pts)
                a, b = q[:, axis], q[:, 1 - axis]
                return int(np.sum((a > lo) & (a < hi) & (np.abs(b) < lim)))

            corners, vol, info = find_empty_interval(lattice_b)
            n_lattice = count_inside(lattice_b, info)
            n_poisson = count_inside(poisson_b, info)

            # ============================================================
            # 検算
            # ============================================================

            def check():
                # 1. boost は Lorentz 間隔と面積を保つ
                s0 = lattice[:, 1] ** 2 - lattice[:, 0] ** 2
                s1 = lattice_b[:, 1] ** 2 - lattice_b[:, 0] ** 2
                assert np.allclose(s0, s1), "boost が間隔を保っていない"
                J = np.array([[GAMMA, -GAMMA * VEL], [-GAMMA * VEL, GAMMA]])
                assert np.isclose(np.linalg.det(J), 1.0)

                # 2. 生成領域が十分広い：窓 W の逆 boost 像が生成領域に含まれる
                win = np.array([[s1 * WH, s2 * WH] for s1 in (-1, 1) for s2 in (-1, 1)])
                pre = boost(win, -VEL)
                assert np.all(np.abs(pre) < R_GEN - A), "生成領域が狭い"

                # 3. 窓内の点数が boost 前後とも ρ|W| 程度（Poisson は 3σ 以内）
                exp_w = RHO * (2 * WH) ** 2
                for name, p in [("lattice", lattice), ("lattice boosted", lattice_b)]:
                    n = len(crop(p))
                    assert abs(n - exp_w) < 0.1 * exp_w, f"{name}: {n} vs {exp_w:.0f}"
                for name, p in [("poisson", poisson), ("poisson boosted", poisson_b)]:
                    n = len(crop(p))
                    assert abs(n - exp_w) < 3 * np.sqrt(exp_w), f"{name}: {n} vs {exp_w:.0f}"

                # 4. 区間は窓の内側にあり、格子点を 1 つも含まない
                assert np.all(np.abs(corners) <= WH - MARGIN + 1e-9)
                assert n_lattice == 0, "区間に格子点が入っている"

                # 5. 区間の体積に対して ρV が十分大きい（「大きいのに空」と言える）
                assert RHO * vol > 5, f"ρV = {RHO * vol:.1f} が小さすぎる"

                print("all checks passed")
                print(f"gamma = {GAMMA:.3f},  window count expected = {exp_w:.0f}")
                print(f"lattice in W: before {len(crop(lattice))}, after {len(crop(lattice_b))}")
                print(f"poisson in W: before {len(crop(poisson))}, after {len(crop(poisson_b))}")
                print(f"interval volume V = {vol:.3f},  rho V = {RHO * vol:.1f}")
                print(f"points in interval: lattice {n_lattice}, poisson {n_poisson}")

            check()

            # ============================================================
            # 描画
            # ============================================================

            LAT_COLOR = "tab:blue"
            POI_COLOR = "tab:orange"
            INT_COLOR = "0.2"

            fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.6))

            def setup_axes(ax):
                lim = WH + 0.25
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)
                ax.set_aspect("equal")
                for s in ax.spines.values():
                    s.set_visible(False)
                ax.set_xticks([])
                ax.set_yticks([])
                # 表示窓
                ax.plot([-WH, WH, WH, -WH, -WH], [-WH, -WH, WH, WH, -WH],
                        color="0.75", lw=0.7)
                arrow = dict(arrowstyle="->", lw=0.8, color="black")
                ax.annotate("", xy=(lim - 0.05, 0), xytext=(-lim + 0.05, 0), arrowprops=arrow)
                ax.annotate("", xy=(0, lim - 0.05), xytext=(0, -lim + 0.05), arrowprops=arrow)
                ax.text(lim - 0.12, -0.2, r"$x$")
                ax.text(0.07, lim - 0.18, r"$t$")

            def draw_interval(ax, n_in):
                ax.add_patch(Polygon(corners, closed=True, facecolor="0.85",
                                     edgecolor=INT_COLOR, lw=1.0, alpha=0.6, zorder=2))
                ax.add_patch(Polygon(corners, closed=True, fill=False,
                                     edgecolor=INT_COLOR, lw=1.0, zorder=5))
                # 注記は区間の上端付近に
                top = corners[np.argmax(corners[:, 1])]
                ax.annotate(
                    rf"$N = {n_in}$" + "\n" + rf"$\rho V \approx {RHO * vol:.0f}$",
                    xy=(top[0], top[1]), xytext=(top[0] + 0.25, top[1] + 0.02),
                    fontsize=10, va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.6),
                    zorder=6,
                )

            panels = [
                (axes[0, 0], crop(lattice),   LAT_COLOR, "Regular lattice",     None),
                (axes[0, 1], crop(lattice_b), LAT_COLOR, "After Lorentz boost", n_lattice),
                (axes[1, 0], crop(poisson),   POI_COLOR, "Poisson sprinkling",  None),
                (axes[1, 1], crop(poisson_b), POI_COLOR, "After Lorentz boost", n_poisson),
            ]

            for ax, p, color, label, n_in in panels:
                setup_axes(ax)
                ax.scatter(p[:, 0], p[:, 1], s=9, color=color, zorder=4, linewidths=0)
                if n_in is not None:
                    draw_interval(ax, n_in)
                ax.text(0, -WH - 0.38, label, ha="center", fontsize=11)

            fig.tight_layout(h_pad=2.2, w_pad=3.0)

            # boost の矢印（パネル間の中央に配置）
            for row in (0, 1):
                b0 = axes[row, 0].get_position()
                b1 = axes[row, 1].get_position()
                xc = 0.5 * (b0.x1 + b1.x0)
                yc = 0.5 * (b0.y0 + b0.y1)
                fig.text(xc, yc, r"$\Longrightarrow$", fontsize=22, ha="center", va="center")
                fig.text(xc, yc + 0.035, rf"boost $v={VEL}$", fontsize=9, ha="center")

            saved = self.save(plt.gcf(), "lattice_vs_poisson_boost.pdf", bbox_inches="tight")
        return saved

    def figures(self):
        return [self.hasse_example(), self.sprinkling_hasse(), self.lattice_vs_poisson()]
