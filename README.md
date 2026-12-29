# 修士論文：量子重力理論への直感的なアプローチ

因果集合の次元推定。論文（LaTeX）、実験のプログラム（Python）、結果、ノートブックを 1 つのフォルダにまとめたもの。

## 始め方

1. zip は**先に全部展開**し、「因果集合の次元推定_実験 - コピー」と**同じ場所**に置く（そこの `.venv` を使う設定になっている）。
2. `修士論文.code-workspace` を VS Code で開く。
3. 右下に出る推奨拡張機能（LaTeX Workshop、Python、Jupyter など）を入れる。
4. ノートブックを開いたら、右上のカーネルで `.venv` を選ぶ。

## 構成

```
main.py             環境設定（フォルダ、乱数の種、QUICK）。ここから全部を呼び出す
classes/            章ごとのクラス（図を作る）
experiments/        実験ごとのクラス（計算して results/ に保存する）
causet/             どの章・実験からも使う部品
notebooks/          theory_figures.ipynb（論文中の説明の図）
                    experiment_results.ipynb（実験の表と図）
main.tex            論文の入口
preamble.tex        LaTeX の環境設定
chapter/            章ごとの .tex、付録、参考文献、tables/（付録の数値表）
images/             論文で使う図
results/            実験の結果（CSV）
main.pdf
```

## 章とファイルの対応

| 章 | 本文 | 図を作るクラス（`classes/`） | 計算するクラス（`experiments/`） |
|---|---|---|---|
| 1 序章 | `ch1_introduction.tex` | `ch1_introduction.py` | なし |
| 2 連続時空の因果構造 | `ch2_causal_structure.tex` | `ch2_causal_structure.py` | なし |
| 3 因果集合の定義 | `ch3_causet.tex` | `ch3_causet.py` | なし |
| 4 因果集合の次元（**理論はすべてここ**） | `ch4_dimension.tex` | `ch4_dimension.py` | なし |
| 5 実験A：Minkowski 時空 | `ch5_exp_minkowski.tex` | `ch5_exp_a.py` | `exp_a_minkowski.py` |
| 6 実験B：小さい因果集合 | `ch6_exp_small.tex` | `ch6_exp_b.py` | `exp_b_small.py` |
| 7 実験C：円柱時空 | `ch7_exp_cylinder.tex` | `ch7_exp_c.py` | `exp_c_cylinder.py` |
| 8 考察と今後の課題 | `ch8_discussion.tex` | `ch8_discussion.py` | なし（B と C の結果を使う） |
| 付録 A〜C | `appendixA〜C.tex` | `appendix_tables.py`（数値表） | 上の A〜C |

## 前の版（12/26、GitHub の main）からの変更

- 実験の順番を A（点が多い）→ B（小さい因果集合）→ C（円柱時空）にした。**前の版の B と C が入れ替わっている。**

  | 前の版 | この版 |
  |---|---|
  | 第6章 実験B：円柱時空（B0〜B4） | 第7章 実験C：円柱時空（C0〜C4） |
  | 第7章 実験C：小さい因果集合（C1〜C3） | 第6章 実験B：小さい因果集合（B1〜B3） |
  | `results/b_cylinder/b0〜b4_*.csv` | `results/c_cylinder/c0〜c4_*.csv` |
  | `results/c_small/c1〜c4_*` | `results/b_small/b1〜b4_*` |
  | `images/b4_deff_*.png`、`c3_*.png` | `images/c4_deff_*.png`、`b3_*.png` |
  | 付録B＝円柱、付録C＝小さい | 付録B＝小さい、付録C＝円柱 |

- 理論（旧 第5章の命題、旧 第6章「理論の準備」、旧 第7章の先行研究と理論）を第4章にまとめた。
- 平均点数 $\rho_cV$ の記号を $\lambda$ から $\mu$ に変えた。$\lambda$ は円柱時空の $T/L$ だけに使う。
- 数値はすべて前の版と同じ（計算はやり直していない。乱数の種も同じ）。

## 使い方

VS Code のターミナルで、このフォルダから実行する。

```
python main.py              保存済みの結果から、図と付録の表を作り直す（数秒）
python main.py theory       論文中の説明の図だけ
python main.py A            実験 A を計算し直す（B、C も同じ）
python main.py all          実験を全部計算し直す（20 分前後。PC の速さによる）
python main.py all --quick  小さい条件で試す（1 分前後）
```

`--quick` の結果と図は名前に `_quick` が付き、本文で使うファイルは変わらない。
`experiments/exp_*.py` を単独で実行すると、その実験の計算だけを行う。

ノートブックは保存済みの結果を読むだけなので、実行しても実験はやり直さない。

### 論文の組版

`main.tex` を開き、LaTeX Workshop の「Build LaTeX project」（Ctrl+Alt+B）。LuaLaTeX を 3 回実行する。

## 本文の数値を更新するとき

- 付録の表（`chapter/tables/`）は `python main.py` で自動的に書き直される。
- **第5〜8章の本文中の表と、本文に書いた数値は手入力**なので、実験の条件を変えたときは直接直す。
- `images/small_causets.pdf` などは Times New Roman を使う。このフォントがない環境で作り直すと書体が変わる。

## 乱数と再現性

- 乱数の種の元は `main.py` の `BASE_SEED = 2026`。
- 試行ごとの種：`SeedSequence([BASE_SEED, tag, d, N, round(1000·λ)])`（A・C）。B は付録 B の式のとおり。
  tag は A0 = 0（互換性の確認は 900）、A1 = 10、B は点数固定 500・Poisson 510、C1 = 100、C2 = 200、C3 = 300。
  tag の値は前の版のまま変えていない（変えると本文の数値と一致しなくなる）。
- 同じ設定で実行すれば同じ数値になる。
- 確認した環境：Python 3.14.2、numpy 2.5.3、scipy 1.18.1、pandas 3.1、matplotlib 3.11.2（`requirements.txt`）。

## 約束ごと

- 因果ダイヤモンドの固有時間は $T=1$。円周は $L=1/\lambda$（$\lambda=T/L$）。$\lambda=0$ は $L=\infty$（Minkowski 時空）。
- 実験 B の CSV の `size` は、点数固定では $N$、Poisson では平均点数 $\mu=\rho_cV$。推定量 `MM_AC` は本文の AC。
- 推定に失敗した試行は `nan`。平均・SD などは成功した試行だけの値なので、失敗率（`fail_rate`）と一緒に読む。
- 逆関数を探す範囲は $d\in[1,20]$。

## CSV の主な列（A1・C2・C3）

| 列 | 意味 |
|---|---|
| `d`, `lam`, `L`, `N` | 次元、$\lambda$、円周、点の数 |
| `est` | 推定量（MM / k3 / k4） |
| `trials`, `n_ok`, `fail_rate` | 試行数、成功数、失敗率 |
| `ref` | 基準の次元（A は整数 $d$、C は実効次元の基準値） |
| `mean`, `bias`, `sd`, `se`, `rmse` | 平均、`mean-ref`、標準偏差、標準誤差、平均二乗誤差の平方根 |
