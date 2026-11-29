"""各ステージ。**互いを import しない**（`analysis`/`engines`/`prep` へ下向きのみ）。

- `md.py` … MD の実行本体。1 ジョブ 1 プロセスで走る側
- `analyze.py` … 軌道から出力までの共通尾部
"""
