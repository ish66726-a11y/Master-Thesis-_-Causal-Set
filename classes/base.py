"""章クラスの共通部分。図の保存と、ノートブックでの表示を受けもつ。"""
import io
from contextlib import contextmanager

import matplotlib.pyplot as plt


class SavedFigure:
    """保存した図。ノートブックでは画像として表示される。"""

    def __init__(self, path, png):
        self.path = path
        self._png = png

    def _repr_png_(self):
        return self._png

    def __repr__(self):
        return f"<図 images/{self.path.name}>"


class Chapter:
    number = 0
    title = ""

    def __init__(self, env):
        self.env = env

    @contextmanager
    def style(self, rc=None):
        """matplotlib の初期設定に rc を足した状態で描く。
        他の図の設定が残らないので、どの順に実行しても同じ図になる。"""
        base = {"font.family": ["sans-serif"]}  # matplotlib の標準（環境ごとの違いをなくす）
        with plt.style.context(["default", base, rc or {}]):
            yield

    def save(self, fig, name, **kwargs):
        """images/<name> に保存して図を閉じる。"""
        path = self.env.image_path(name)
        fig.savefig(path, **kwargs)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", **{**kwargs, "dpi": 100})
        plt.close(fig)
        return SavedFigure(path, buf.getvalue())

    def figures(self):
        """この章で使う図をすべて作る。"""
        return []
