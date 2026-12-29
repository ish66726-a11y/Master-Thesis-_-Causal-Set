"""付録 A・B・C の「実験の結果（全条件）」の表を、results/ の CSV から作る。

出力先は chapter/tables/*.tex（付録の .tex から \\input する）。
数値は結果ファイルの値を丸めて書くだけで、新しい計算はしない。
"""
import numpy as np
import pandas as pd

TABLES = {}   # 表の名前 → LaTeX の中身
EST_LABEL = {"MM": "MM", "MM_AC": "AC", "k3": "k3", "k4": "k4"}


def num(x, p=3):
    if pd.isna(x):
        return "---"
    return f"${x:.{p}f}$"


def signed(x, p=4):
    if pd.isna(x):
        return "---"
    s = f"{x:+.{p}f}"
    return f"${s}$"


def sci(x, p=3):
    if pd.isna(x):
        return "---"
    if x == 0:
        return "$0$"
    m, e = f"{x:.{p}e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def lam_str(x):
    return f"{x:g}"


def longtable(name, caption, label, colspec, header, rows, size="footnotesize", breaks=None):
    """header: 見出し行（文字列のリスト）、rows: 本体の行。breaks: \\hline を入れる行番号。"""
    breaks = set(breaks or [])
    head = "\n".join(f"    {h} \\\\" for h in header)
    body = []
    for i, r in enumerate(rows):
        if i in breaks:
            body.append("    \\hline")
        body.append(f"    {r} \\\\")
    n_col = sum(c in "lcr" for c in colspec)
    tex = (
        "% このファイルは classes/appendix_tables.py が生成する。直接編集しない。\n"
        f"\\begingroup\n\\{size}\n\\renewcommand{{\\arraystretch}}{{0.95}}\n"
        f"\\begin{{longtable}}{{{colspec}}}\n"
        f"  \\caption{{{caption}}}\n  \\label{{{label}}}\\\\\n"
        f"    \\hline\n{head}\n    \\hline\n  \\endfirsthead\n"
        f"  \\multicolumn{{{n_col}}}{{l}}{{表~\\thetable の続き}}\\\\\n"
        f"    \\hline\n{head}\n    \\hline\n  \\endhead\n"
        "    \\hline\n  \\endfoot\n"
        + "\n".join(body) + "\n"
        "\\end{longtable}\n\\endgroup\n"
    )
    TABLES[name] = tex


def group_breaks(keys):
    """keys（行ごとのグループ名）が変わる位置。"""
    return [i for i in range(1, len(keys)) if keys[i] != keys[i - 1]]


# ---------------------------------------------------------------- 実験 A
def tables_a(result_path):
    s = pd.read_csv(result_path("a_minkowski", "a1_minkowski_scaling"))
    for est in ("MM", "k3", "k4"):
        g = s[s.est == est].sort_values(["d", "N"])
        rows = [f"{r.d} & {r.N} & {num(r.fail_rate)} & {num(r['mean'], 4)} & {signed(r.bias)} & "
                f"{num(r.sd, 4)} & {num(r.se, 4)} & {num(r.rmse, 4)}" for _, r in g.iterrows()]
        longtable(f"appA_a1_{est}",
                  f"実験 A1：{est} の全条件（$M=500$）。失敗率以外は成功した試行だけの値である。",
                  f"tab:app-A1-{est}", "cr|c|ccccc",
                  ["$d$ & $N$ & 失敗率 & 平均 & バイアス & SD & SE & RMSE"],
                  rows, breaks=group_breaks(list(g.d)))

    sl = pd.read_csv(result_path("a_minkowski", "a1_sd_slopes"))
    rows = []
    for d, g in sl.groupby("d"):
        v = g.set_index("est").slope
        rows.append(f"{d} & {num(v['MM'])} & {num(v['k3'])} & {num(v['k4'])}")
    longtable("appA_slopes", "実験 A1：$\\log\\mathrm{SD}$ の $\\log N$ に対する傾き（6 点の最小二乗近似）。",
              "tab:app-A-slopes", "c|ccc", ["$d$ & MM & k3 & k4"], rows)

    rm = pd.read_csv(result_path("a_minkowski", "a2_rmse"))
    fl = pd.read_csv(result_path("a_minkowski", "a2_fail_rate"))
    m = rm.merge(fl, on=["d", "N"], suffixes=("_r", "_f"))
    rows = [f"{int(r.d)} & {int(r.N)} & {num(r.MM_r, 4)} & {num(r.k3_r, 4)} & {num(r.k4_r, 4)} & "
            f"{num(r.MM_f)} & {num(r.k3_f)} & {num(r.k4_f)}" for _, r in m.iterrows()]
    longtable("appA_a2", "実験 A2：RMSE と失敗率の推定量による比較。", "tab:app-A2", "cr|ccc|ccc",
              ["& & \\multicolumn{3}{c|}{RMSE} & \\multicolumn{3}{c}{失敗率}",
               "$d$ & $N$ & MM & k3 & k4 & MM & k3 & k4"],
              rows, breaks=group_breaks(list(m.d)))


# ---------------------------------------------------------------- 実験 B
def tables_b(result_path):
    s = pd.read_csv(result_path("b_small", "b2_summary"))
    se = pd.read_csv(result_path("b_small", "b4_dens_se"))
    ests = ("MM", "MM_AC", "k3", "k4")

    def ens_cell(setting, d, size, e):
        q = se[(se.setting == setting) & (se.d == d) & (se["size"] == size) & (se.est == e)].iloc[0]
        if pd.isna(q.d_ens):
            return "---"
        return f"${q.d_ens:.3f}\\,({q.se:.3f})$"

    for setting, name, label, var, caption in (
        ("poisson", "appB_ens", "tab:appB-ens", "$\\mu$",
         "実験 B2：集団の比から作った次元 $d_{\\mathrm{ens}}$ の全条件（Poisson、$M=20000$。表~\\ref{tab:B-ens} の詳細）。"
         "括弧内はデルタ法による SE（第\\ref{subsec:appB-dens-se}節）。"
         "「---」は、全試行で $C_k=0$ のため比が $0$ になり、$d_{\\mathrm{ens}}$ が定まらない条件である。"),
        ("fixed", "appB_ens_fixed", "tab:appB-ens-fixed", "$N$",
         "実験 B1：集団の比から作った次元 $d_{\\mathrm{ens}}$ の全条件（点数固定、$M=20000$）。"
         "括弧内はデルタ法による SE。AC は $d$ ではなく命題~\\ref{prop:ens-exact} (2) の値に対応する。"),
    ):
        g = s[(s.setting == setting) & (s.est == "MM") & (s.treatment == "drop")].sort_values(["d", "size"])
        rows = [f"{r.d} & {lam_str(r['size'])} & " + " & ".join(ens_cell(setting, r.d, r["size"], e) for e in ests)
                for _, r in g.iterrows()]
        longtable(name, caption, label, "rr|cccc", [f"$d$ & {var} & MM & AC & k3 & k4"],
                  rows, breaks=group_breaks(list(g.d)))

    def mean_cell(q):
        if pd.isna(q.d_mean):
            return "---"
        return f"${q.d_mean:.3f}\\,({q.sd:.2f})$"

    for setting, prefix, var, exp in (("poisson", "appB_pois", "$\\mu$", "B2"),
                                      ("fixed", "appB_fix", "$N$", "B1")):
        for e in ests:
            base = s[(s.setting == setting) & (s.est == e)]
            idx = {t: base[base.treatment == t].set_index(["d", "size"]) for t in ("drop", "zero", "remove_iso")}
            keys = sorted(idx["drop"].index)
            rows = []
            for d, size in keys:
                a, b, c = (idx[t].loc[(d, size)] for t in ("drop", "zero", "remove_iso"))
                assert np.isclose(a.fail_rate, c.fail_rate), (setting, e, d, size)
                rows.append(f"{d} & {lam_str(size)} & {num(a.fail_rate, 4)} & "
                            f"{mean_cell(a)} & {mean_cell(b)} & {mean_cell(c)}")
            longtable(f"{prefix}_{EST_LABEL[e]}",
                      f"実験 {exp}：{EST_LABEL[e]} の推定値の平均 $d_{{\\mathrm{{mean}}}}$ の全条件（$M=20000$）。"
                      "括弧内は SD。失敗率は drop と remove\\_iso で共通である。"
                      "zero の値は失敗した試行を $0$ として含めた平均、他は成功した試行だけの平均である。"
                      "「---」は成功した試行が 1 回以下の条件である。",
                      "tab:appB-ac" if (setting, e) == ("poisson", "MM_AC") else f"tab:app-{exp}-{EST_LABEL[e]}",
                      "rr|c|ccc",
                      [f"$d$ & {var} & 失敗率 & drop & zero & remove\\_iso"],
                      rows, breaks=group_breaks([k[0] for k in keys]))

    # 三つの平均と差の分解（AC、Poisson、d=3,4,5 の全 μ）
    g = s[(s.setting == "poisson") & (s.est == "MM_AC") & s.d.isin([3, 4, 5])
          & s.treatment.isin(["drop", "remove_iso"])].sort_values(["treatment", "d", "size"])
    rows = [f"{r.treatment.replace('_', chr(92) + '_')} & {r.d} & {lam_str(r['size'])} & {num(r.d_mean)} & {num(r.d_sel)} & "
            f"{num(r.d_ens)} & {signed(r.d_mean - r.d_sel, 3)} & {signed(r.d_sel - r.d_ens, 3)}"
            for _, r in g.iterrows()]
    longtable("appB_decomp",
              "実験 B3：AC 推定量の三つの平均と、その差の全条件（Poisson、$d=3,4,5$。表~\\ref{tab:B-decomp} の詳細）。"
              "「非線形性」は $d_{\\mathrm{mean}}-d_{\\mathrm{sel}}$、「比の作り方」は $d_{\\mathrm{sel}}-d_{\\mathrm{ens}}$ である。",
              "tab:appB-decomp", "lrr|ccc|cc",
              ["扱い & $d$ & $\\mu$ & $d_{\\mathrm{mean}}$ & $d_{\\mathrm{sel}}$ & $d_{\\mathrm{ens}}$ & 非線形性 & 比の作り方"],
              rows, breaks=group_breaks(list(zip(g.treatment, g.d))))


# ---------------------------------------------------------------- 実験 C
def tables_c(result_path):
    ref = pd.read_csv(result_path("c_cylinder", "c1_reference_deff")).sort_values(["d", "lam"])
    rows = [f"{int(r.d)} & {lam_str(r.lam)} & {num(r.V, 4)} & {sci(r.p_MM)} & {sci(r.p_k3)} & {sci(r.p_k4)} & "
            f"{num(r.deff_MM)} & {num(r.deff_k3)} & {num(r.deff_k4)}" for _, r in ref.iterrows()]
    longtable("appC_c1",
              "実験 C1：全条件の体積 $V_d(1,L)$、$\\bar p_E$、$d^{(E)}_{\\rm eff}=f_E^{-1}(\\bar p_E)$"
              "（$N=300$、$M=3000$）。",
              "tab:app-C1", "cr|c|ccc|ccc",
              ["& & & \\multicolumn{3}{c|}{$\\bar p_E$} & \\multicolumn{3}{c}{$d^{(E)}_{\\rm eff}$}",
               "$d$ & $\\lambda$ & $V_d$ & MM & k3 & k4 & MM & k3 & k4"],
              rows, breaks=group_breaks(list(ref.d)))

    s2 = pd.read_csv(result_path("c_cylinder", "c2_lambda_scan"))
    for est in ("MM", "k3", "k4"):
        g = s2[s2.est == est].sort_values(["d", "lam"])
        rows = [f"{r.d} & {lam_str(r.lam)} & {r.N} & {num(r.ref, 4)} & {num(r['mean'], 4)} & {signed(r.bias)} & "
                f"{num(r.sd, 4)} & {num(r.se, 5)} & {num(r.rmse, 4)}" for _, r in g.iterrows()]
        longtable(f"appC_c2_{est}",
                  f"実験 C2：{est} の全条件（$M=500$。失敗率はすべて $0$）。"
                  "「基準」は実験 C1 の $d^{(E)}_{\\rm eff}$ である。",
                  f"tab:app-C2-{est}", "crr|cccccc",
                  ["$d$ & $\\lambda$ & $N$ & 基準 & 平均 & バイアス & SD & SE & RMSE"],
                  rows, breaks=group_breaks(list(g.d)))

    s3 = pd.read_csv(result_path("c_cylinder", "c3_n_dependence"))
    for est in ("MM", "k3", "k4"):
        g = s3[s3.est == est].sort_values(["d", "lam", "N"])
        rows = [f"{r.d} & {lam_str(r.lam)} & {r.N} & {num(r.L_over_ell, 1)} & {num(r.fail_rate)} & "
                f"{num(r['mean'], 4)} & {signed(r.bias)} & {num(r.sd, 4)} & {num(r.rmse, 4)}"
                for _, r in g.iterrows()]
        longtable(f"appC_c3_{est}",
                  f"実験 C3：{est} の全条件（$M=500$）。平均などは成功した試行だけの値である。"
                  "基準の値は表~\\ref{tab:app-C1} の $d^{(E)}_{\\rm eff}$ である。",
                  f"tab:app-C3-{est}", "crr|cc|cccc",
                  ["$d$ & $\\lambda$ & $N$ & $L/\\ell$ & 失敗率 & 平均 & バイアス & SD & RMSE"],
                  rows, breaks=group_breaks(list(zip(g.d, g.lam))))

    rm = pd.read_csv(result_path("c_cylinder", "c4_rmse_by_estimator"))
    rows = [f"{int(r.d)} & {lam_str(r.lam)} & {num(r.MM, 4)} & {num(r.k3, 4)} & {num(r.k4, 4)}"
            for _, r in rm.iterrows()]
    longtable("appC_rmse", "実験 C4：実験 C2 の RMSE の推定量による比較。", "tab:app-C4-rmse", "cr|ccc",
              ["$d$ & $\\lambda$ & MM & k3 & k4"], rows, breaks=group_breaks(list(rm.d)))


class AppendixTables:
    """付録の表をまとめて書き出す。"""

    def __init__(self, env):
        self.env = env

    def write(self):
        TABLES.clear()
        for make in (tables_a, tables_b, tables_c):
            make(self.env.result_path)
        for name, tex in TABLES.items():
            (self.env.tables_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        print(f"saved {len(TABLES)} tables to {self.env.tables_dir}")
        return sorted(TABLES)
