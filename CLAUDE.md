# kagigata

kagigata は、タンパク質–リガンド結合において**どの相互作用が重要か**を MD から判定し、
リガンド側が満たすべきファーマコフォアの**種類と三次元座標**を出力する。座標は入力 PDB の
座標系で出るので、そのまま設計制約（ファーマコフォアクエリ）として使える。
低分子（ドッキング → 上位ポーズ → MD）と PPI（複合体 → MD）の2経路があり、
MD 以降のステージを共有する。パッケージ: `src/kagigata/`。

名前は「鍵型」。取った型で SMILES ライブラリを探すのが対になるツール
[kagiana](https://github.com/ytworks/kagiana)（鍵穴）で、`kagigata report --query` の
出力はそちらの `pharm3d --pharmacophore` がそのまま読める形式にしてある。

## セッションの開始時

**必ず `PROGRESS.md` を最初に読む。** これが製品の記憶であり、現在の状態・直近の変更・
未処理の項目が書いてある。そのあと、作業が属する `docs/plans/` の計画を読む。

## 設計の前提（変えるときは計画から）

- **CLI は AI エージェントが駆動する。** 標準出力は1回の起動につき JSON オブジェクト
  厳密に1個（`jsonio.emit` が唯一の出口）。ログ・進捗・エラーは標準エラー出力。
  対話的な問い返しを一切しない。終了コードは `errors.ExitCode` で安定。
- **GPU の同一性は UUID。** コンテナを `--gpus '"device=6,7"'` で起動すると中では 0,1 に
  見える。インデックスはホストとコンテナで別の意味を持つので、マニフェストやジョブ記録に
  書くのは常に UUID。
- **GPU プールに既定値を置かない。** この箱では GPU 0〜5 を別ジョブ（cuFEP）が使っている。
  もっともらしい既定は衝突する。`--gpu-ids` の明示を強制し、他ジョブが載った GPU は
  相手の PID を名指しして拒否する。
- **重要度は物理量ではない。** スコアは「シミュレーション中でその接触がどれだけ持続的・
  再現的か」の順位であり、結合自由エネルギーへの寄与の測定ではない。MM-GBSA は
  スコープ外。全ての入力指標を列として出し、式をバージョン付け、自由エネルギー的な
  意味を一切示唆しない（`docs/protocol.md`）。
- **参照座標系の復元が本プロダクトの中核で、最大のリスク。** 明らかに壊れるのではなく
  数 Å ずれる形で失敗する。`frame/` に触るときは `docs/plans/` の該当節を読むこと。

## 実行: Docker 内のみ

開発コマンドは公式イメージの中で走らせる。前に `scripts/in_docker.sh` を付ける。
cuFEP と同じ規約で、理由は「科学スタックの版が結果を左右するので、手元の環境差を
持ち込まない」こと。

## テスト方針

1. 現在の挙動を具体的な退行から守るテストだけを残す。必要十分であって最大ではない。
   コードが設定を読むときに既に行っている検査を、テストで言い直さない。
2. 観測できる結果を検査する。参照座標系への往復（0.1 Å 以内）、何も書かずに終わる拒否、
   どの入口から来ても同じディレクトリ状態、各書き込み点での中断と再開。
3. `pytest`（既定の選択 = `tests/unit`）は **GPU の無い CPU のみのマシンで通る**こと。
   それが CI の `unit` ジョブが回すもの。`tests/gpu`（印 `gpu`, `multigpu`）は GPU の
   あるマシンで回し、CI では回さない。`physical` は長時間の物理検証。
4. 判定はテスト対象のコードだけに依存する。実時間・速度比・ランナーの負荷に依存させない。
   固定シードを使う。時間は `timing.json` に診断として記録し、何も判定しない。
5. バグの退行テストは、修正前のコードで落ちること。一度確かめる。
6. 解析の数値は固定する（`tests/unit/data/*_golden.json`）。数値が変わる変更には
   `ANALYSIS_VERSION` / `RANKING_VERSION` の更新と新しいゴールデンが要る。
7. 機能を削除するときは、そのテストと補助も一緒に削除する。ファイルの移動は網羅ではない。

## どこに何があるか

- パッケージ `src/kagigata/`:
  - `cli.py`（`kagigata` コマンド）, `errors.py`（終了コードとエラー語彙）,
    `jsonio.py`（標準出力への唯一の出口）, `files.py`（アトミック書き込み）,
    `schemas.py`（`schema` が出す契約）, `gpu.py`（GPU の発見とプール解決）,
    `envcheck.py` と `_cuda_probe.py`（`doctor`）
  - `config/`（設定の schema と既定値）, `io/`（parquet と出力 CSV のスキーマ）,
    `inputs/`（2つの入力 CSV と検証）, `prep/`（受容体・配位子・系の準備）,
    `frame/`（**入力座標系への復元。中核**）, `engines/`（Vina と OpenMM、Protocol 越し）,
    `stages/`（各ステージ）, `runner/`（DAG・マニフェスト・スケジューラ・スーパーバイザ）,
    `pharm/`（フィーチャ同一性と点の幾何）, `stats/`（ブートストラップ・寿命・クラスタ）,
    `exports/`（CSV・PyMOL・kagiana クエリ）
  - **`stages/*` は互いを import しない**（`analysis`/`engines`/`prep` へ下向きのみ）。
    1モジュール約 600 行を上限とし、`harness` ジョブが検査する。隣の cuFEP で
    `workflow.py` が 4,700 行に達した実例があるため。
- 仕様: `docs/protocol.md`（手法・スコアが主張できることとできないこと）、
  `docs/configuration.md`（全設定とその根拠。既定値ブロックをコードと byte 一致させる
  単体テスト付き）、`docs/LICENSING.md`、`docs/validation.md`（検証系の結果）
- 計画: `docs/plans/YYYY-MM-DD-<topic>.md`
- 例: `examples/<name>/`
- テスト: `tests/unit/`（CPU）, `tests/gpu/`（GPU）; フィクスチャ: `tests/data/`
- 公式イメージ: `docker/Dockerfile`, `docker/environment.yml`,
  `docker/conda-linux-64.lock`, `docker/entrypoint.sh`; ラッパ: `scripts/in_docker.sh`
- 調査用スクリプト: `spikes/`（出力は `spikes/out/`、追跡しない）;
  run ディレクトリ: `runs/`（追跡しない）

## 開発コマンド

- Lint: `scripts/lint.sh`（ruff。規則は `pyproject.toml`）。`--fix` で安全な修正を当てる。
- CPU: `scripts/in_docker.sh python -m pytest -q`（CI の `unit` と同じ選択）、
  `scripts/in_docker.sh python scripts/check_readme_pair.py`
- GPU: `scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q`、
  `scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda`
- **GPU は空いているものだけを使う。** `kagigata doctor` が空きを一覧する。この箱では
  0〜5 を cuFEP が使っているので 6,7。他人の GPU に載せない。
- コミットの前に上のコマンドを走らせ、**コマンド自身の終了コードを読む**。
  パイプ（`pytest | tail`）は最後の段の状態を報告し、失敗を隠す。
- 小さく刻んでコミットし、都度 push する。レビューの単位は pull request。
- **GitHub は `gh` が使える**（`/usr/bin/gh`、ytworks で認証済み）。PR の作成・更新は
  これで行う。`gh pr edit --title` が効かないことがあるので、題を変えるときは
  `gh api -X PATCH repos/ytworks/kagigata/pulls/<n> -f title=...` を使う。
