# kagigata への貢献

[English](CONTRIBUTING.md) | **日本語**

見てくれてありがとう。**小さく刻んでコミットし、都度 push する。レビューの単位は pull
request。** 以下は好みの問題ではない。どれも「無かったせいで実際に起きたこと」があり、
ほとんどは CI が強制している。

設計文書（`docs/`・`PROGRESS.md`・`CLAUDE.md`）は日本語で書いてある。
**まず `PROGRESS.md` を読むこと。** これが製品の記憶であり、現在の状態・直近の変更・
未処理の項目が書いてある。

## 実行は公式イメージの中だけ

一度ビルドして、コマンドの前に `scripts/in_docker.sh` を付ける:

```bash
docker build -t kagigata:dev -f docker/Dockerfile .
scripts/in_docker.sh python -m pytest -q
```

理由は手軽さではない。**科学スタックの版がこのツールの出す数値を左右する**ので、手元の環境差は
黙って結果を変える。ラッパは作業ツリーを `/work` に載せ、イメージに焼かれたコピーより先に
置く。だから「いま編集したコード」が検査されるコードになる。

共用機では**空いている GPU だけを使う**。空きは `kagigata doctor` が一覧する。`--gpus` に
渡すのはホストの番号、`--gpu-ids` に渡すのはコンテナ内で振り直された番号である。

## push する前に

```bash
scripts/in_docker.sh python -m pytest -q                        # tests/unit。CPU のみ、MD なし
scripts/lint.sh                                                 # ruff の検査と整形
scripts/in_docker.sh python scripts/check_readme_pair.py        # README.md ←→ README.ja.md
scripts/in_docker.sh python scripts/check_config_docs.py        # 既定値 ←→ docs/configuration.md
scripts/in_docker.sh python scripts/check_module_size.py        # 600 行の上限
scripts/in_docker.sh python scripts/check_layering.py           # import の向き
```

**コマンド自身の終了コードを読む。** `pytest | tail` のようなパイプは最後の段の状態を報告し、
失敗を隠す。また `scripts/lint.sh` が見るのは `src tests scripts` だが、CI はこれに加えて
`spikes` と `docker` にも ruff を当てる。手元の lint が通っても `harness` が落ちることがある。

GPU のテストは GPU のある機だけで走らせる。CI では回さない:

```bash
scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q
scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda
```

## CI が見るもの

- **`harness`** — ruff の検査と整形、モジュールの行数上限、層の規約、README の EN/JA 対応。
  依存を入れないので約1分。
- **`unit`** — コミットしたロックから環境を作り、`--no-deps` で入れて `tests/unit` を流し、
  そのあと `doctor` と `schema` が壊れていない報告を出せること、既定値が
  `docs/configuration.md` と byte 一致することを見る。
- **`image`** — 公式イメージが `--build-arg WITH_CUPOTENTIAL=0` でビルドでき、その中で
  `doctor` が動くこと。レジストリには push しない。cuPotential のバイナリは NVIDIA 独自
  なので CI では取らない。

GitHub のランナーに GPU は無いので、`doctor --require-cuda` と `tests/gpu` は手で回す。

## 構造の規約

- **1 モジュール 600 行が上限**（`scripts/check_module_size.py`）。当たったら免除ではなく
  **分ける**。隣のプロジェクトで 1 ファイルが 4,700 行に達した実例があるので、上限は
  機械的に置いてある。
- **`stages/*` は互いを import しない。** 依存は下向きだけ（`analysis`・`engines`・`prep`・
  `frame`・`pharm`・`stats`・`io`・`config`）。下の層が `runner/*` や `cli` を import する
  のも禁止。
- **標準出力の出口は `jsonio.emit` ただ1つ。** 1回の起動につき JSON オブジェクト1個。ログ・
  進捗・エラーは標準エラー出力へ出し、対話的な問い返しは一切しない。ruff の `T20` が
  そのモジュール以外での `print` を禁じている。**この例外が1箇所に閉じていること自体が
  仕組み**なので、広げない。
- **終了コードは `errors.ExitCode`** から出て、公開された契約の一部である。出力 CSV の列の
  並びも同じで、`tests/unit/test_output_schema.py` が名前の列挙で凍結している。

## テスト

- 現在の挙動を**具体的な退行**から守るテストだけを残す。必要十分であって最大ではない。
  コードが設定を読むときに既に行っている検査を、テストで言い直さない。
- **観測できる結果**を検査する。参照座標系への往復（0.1 Å 以内）、何も書かずに終わる拒否、
  どの入口から来ても同じディレクトリ状態、各書き込み点での中断と再開。
- `pytest`（既定の選択は `tests/unit`）は **GPU の無い CPU のみのマシンで通る**こと。
  それが CI の回すものである。`tests/gpu` には `gpu`・`multigpu` の印が付き、`physical` は
  長時間の物理検証を指す。
- 判定はテスト対象のコードだけに依存する。実時間・速度比・ランナーの負荷に依存させない。
  固定シードを使う。時間は診断として記録し、何も判定しない。
- **バグの退行テストは、修正前のコードで落ちること。** 直す前に一度確かめる。
- 解析の数値は固定する。数値が動く変更には `ANALYSIS_VERSION` か `RANKING_VERSION` の更新
  （`src/kagigata/io/versions.py`）と、作り直した固定値が要る。
- 機能を削除するときは、そのテストと補助も一緒に削除する。ファイルの移動は網羅ではない。

## 文書

- **`README.md` と `README.ja.md` は同じコミットで直す。** CI が見出しのレベル・表の行・
  箇条書きの数・コードブロックを比べ、ドリフトしたら落とす。これが捕まえる失敗は実在する:
  片方の言語の読者だけが黙って古い情報を読むことになる。`CONTRIBUTING.md` と
  `CONTRIBUTING.ja.md` は**機械的に検査されない**ので、手で揃える。
- `docs/configuration.md` は既定値ブロックをコードと byte 一致で持っている。片方を直したら
  もう片方も直す。
- `docs/protocol.md` が「スコアが主張できること・できないこと」を定義している。意図して
  保守的に書いてある: 順位付けはシミュレーション中の持続性と再現性の話であって、結合自由
  エネルギーの話ではない。**そう示唆する表現を足さないこと。**

## 知っておく価値のある鋭い角 2 件

- **ProLIF は相互作用をリガンド側の視点で命名する。** `HBDonor` はリガンドがドナーという
  意味で、返るのはリガンド側の原子 2 つ（ドナー重原子とその水素）である。したがって
  ファーマコフォアの点は重原子でなければならない — 重心を取ると水素側へ 0.3 Å 超ずれる。
  `tests/unit/test_prolif_conventions.py` がこの 2 つを ProLIF の版に対して固定している。
- **GPU の空き判定は `nvidia-smi` だけでは決まらない。** 使用率は kernel の合間に 0% に
  見え、Xid のあとは 100% に張り付く。コンテナ内では他の PID 名前空間のプロセスが見えない。
  残した信号は「見えている他ジョブ」と「空き VRAM」で、見えないものは **GPU ごとの
  ロックファイル**が捕まえる。ガードが 2 重になっているのはこのためである。
