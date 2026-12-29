"""環境設定の入れ物。値は main.py で決める。"""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Environment:
    root: Path              # このプロジェクトのフォルダ
    base_seed: int = 2026   # 乱数の種。変えると本文の数値と一致しなくなる
    quick: bool = False     # True: 試し用の小さい条件（結果は *_quick に保存）

    @property
    def suffix(self):
        return "_quick" if self.quick else ""

    def result_path(self, subdir, stem, ext="csv"):
        """results/<subdir>/<stem>[_quick].<ext>（フォルダは自動で作る）"""
        folder = self.root / "results" / subdir
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{stem}{self.suffix}.{ext}"

    def image_path(self, name):
        """images/<name>（LaTeX が読む図の置き場所）"""
        folder = self.root / "images"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / name

    @property
    def tables_dir(self):
        folder = self.root / "chapter" / "tables"
        folder.mkdir(parents=True, exist_ok=True)
        return folder
