"""修士論文の入口。

環境設定はこのファイルにまとめ、章ごとのクラス（classes/）と実験のクラス（experiments/）を
読み込んで使う。

使い方（VS Code のターミナル）
    python main.py              保存済みの結果から、図と付録の表を作り直す
    python main.py theory       理論の説明の図だけ作る
    python main.py A            実験 A（点が多い Minkowski 時空）を計算し直し、図と付録の表も作り直す
    python main.py B            実験 B（小さい因果集合。同上）
    python main.py C            実験 C（円柱時空。同上）
    python main.py all          実験 A・B・C をすべて計算し直す
    python main.py A --quick    小さい条件で試す（結果と図は *_quick に保存し、本文は変わらない）
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib

from causet.environment import Environment
from classes import (
    AppendixTables,
    Chapter1Introduction,
    Chapter2CausalStructure,
    Chapter3Causet,
    Chapter4Dimension,
    Chapter5ExperimentA,
    Chapter6ExperimentB,
    Chapter7ExperimentC,
    Chapter8Discussion,
)
from experiments import ExperimentA, ExperimentB, ExperimentC

# =====================================================================
# 環境設定
# =====================================================================
ROOT = Path(__file__).resolve().parent  # このフォルダ
BASE_SEED = 2026                        # 乱数の種。変えると本文の数値と一致しなくなる
QUICK = False                           # True にすると、いつも小さい条件で実行する

CHAPTERS = (
    Chapter1Introduction,
    Chapter2CausalStructure,
    Chapter3Causet,
    Chapter4Dimension,
    Chapter5ExperimentA,
    Chapter6ExperimentB,
    Chapter7ExperimentC,
    Chapter8Discussion,
)
EXPERIMENTS = {"A": ExperimentA, "B": ExperimentB, "C": ExperimentC}


def make_env(quick=QUICK):
    """ノートブックや実験ファイルからも、同じ設定を使うための関数。"""
    return Environment(root=ROOT, base_seed=BASE_SEED, quick=quick)


def make_theory_figures(env):
    for chapter in (Chapter1Introduction(env), Chapter2CausalStructure(env),
                    Chapter3Causet(env), Chapter4Dimension(env)):
        print(chapter.figures())


def make_all_figures_and_tables(env):
    for chapter_class in CHAPTERS:
        print(chapter_class(env).figures())
    if env.quick:
        print("quick のときは付録の表を書き換えません。")
    else:
        AppendixTables(env).write()


def main(argv=None):
    parser = argparse.ArgumentParser(description="修士論文の図・表・実験")
    parser.add_argument("target", nargs="?", default="figures",
                        choices=["figures", "theory", "A", "B", "C", "all"])
    parser.add_argument("--quick", action="store_true", help="小さい条件で試す")
    args = parser.parse_args(argv)

    matplotlib.use("Agg")                   # 作図ウィンドウを出さない
    sys.stdout.reconfigure(errors="replace")  # Windows の端末で表示できない文字は置き換える
    env = make_env(quick=args.quick or QUICK)
    start = time.time()

    if args.target == "theory":
        make_theory_figures(env)
    elif args.target == "figures":
        make_all_figures_and_tables(env)
    else:
        names = list(EXPERIMENTS) if args.target == "all" else [args.target]
        for name in names:
            EXPERIMENTS[name](env).run()
        if args.target == "all":
            make_all_figures_and_tables(env)
        else:
            chapter = {"A": Chapter5ExperimentA, "B": Chapter6ExperimentB,
                       "C": Chapter7ExperimentC}[args.target]
            print(chapter(env).figures())
            missing = [c for c in EXPERIMENTS
                       if not EXPERIMENTS[c](env).has_results()]
            if not env.quick and not missing:
                AppendixTables(env).write()
    print(f"done ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
