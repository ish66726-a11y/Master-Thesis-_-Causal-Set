"""実験クラスの共通部分。"""
import pandas as pd


class Experiment:
    name = ""     # "A" など
    subdir = ""   # results/ の下のフォルダ名
    outputs = ()  # 付録の表を作るのに必要な結果ファイル

    def __init__(self, env):
        self.env = env

    def path(self, stem, ext="csv"):
        return self.env.result_path(self.subdir, stem, ext)

    def load(self, stem, ext="csv"):
        """保存済みの結果を読む。"""
        path = self.path(stem, ext)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} がありません。先に python main.py {self.name} を実行してください。")
        return pd.read_csv(path)

    def has_results(self):
        return all(self.path(stem).exists() for stem in self.outputs)

    def run(self):
        raise NotImplementedError
