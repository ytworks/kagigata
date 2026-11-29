# PROGRESS

製品の記憶。セッションの最初にこれを読む。古い項目は `docs/progress/archive/` へ移す。

## 現在の状態

**M0（環境・イメージ・doctor）が通った。** 製品コードの本体（入力検証以降）は未着手。

計画: `docs/plans/2026-11-29-pharmacophore-workflow.md`

| マイルストーン | 状態 |
|---|---|
| M0 環境・イメージ・doctor | **済**（下記「M0 の結果」） |
| M1 CLI 契約・入力検証・run ディレクトリ | 未着手 |
| M2 共通尾部をフィクスチャ上で完成（MD 無し） | 未着手（ゲート2件は先に決着済み） |
| M3 GPU プール・MD スーパーバイザ | 未着手 |
| M4 両ユースケース端から端まで | 未着手 |
| M5 検証と公開 | 未着手 |

## M0 の結果

できたもの:

- `src/kagigata/` の中核: `cli.py`（click、`standalone_mode=False` で例外→終了コードを自前で持つ）、
  `errors.py`（終了コードとエラー語彙）、`jsonio.py`（標準出力への唯一の出口）、
  `files.py`（アトミック書き込み）、`schemas.py`（`schema` が出す契約）、
  `gpu.py`（GPU の発見と UUID 中心のプール解決）、`envcheck.py` + `_cuda_probe.py`（`doctor`）
- `docker/environment.yml` と `docker/conda-linux-64.lock`（326 パッケージ）
- 単体テスト 74 件（`tests/unit`）。GPU 無しで通る。
- `kagigata doctor --require-cuda --gpu-ids 6,7` が GPU 6,7 で **exit 0 / n_failed 0**。

### 判明したこと（重要）

**1. `cuda-version` はドライバの上限に合わせる。** cuFEP の `environment.yml` から
`cuda-version=13.4` を写したところ、`cuda-nvrtc 13.4` が入り、OpenMM のコンテキスト作成が
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)` で落ちた。この箱の driver 595.99.02 は
**CUDA 13.2 まで**（`nvidia-smi` の CUDA Version 欄）。`13.2` に下げて解決。

- `import openmm` は成功していた。**import 検査では絶対に気付けない。**
  だから `doctor` は実際にコンテキストを作って 10 ステップ積分する。この検査が
  M0 の存在理由そのもので、設計判断が実地で裏付けられた。
- cuFEP で 13.4 が成立しているのは Dockerfile 側が CUDA ベースイメージの版を build arg で
  固定し、NVIDIA のチャネルからプラグインを足しているため。**env ファイル単体を別の箱に
  持っていくと再現しない。** 「cuFEP の pin は実証済み」は env ファイルについては言えない。
- ドライバを上げたら `docker/environment.yml` の `cuda-version` も上げる。

**2. M2 のゲート2件を先に決着させた**（`tests/unit/test_prolif_conventions.py`）。
環境が温まっていたので前倒しした。計画で最大の科学的未知としていたもの。

- `HBDonor` = **リガンドがドナー**、`HBAcceptor` = **リガンドがアクセプタ**。
  アセトン（O に水素が無くドナーになり得ない）とメチルアミン（N-H）の対で確定。
  計画 §3.2 の対応表はそのまま正しい。ProLIF 2.2.3。
- `parent_indices["ligand"]` は**元の分子の原子番号**。`HBDonor` では
  **(ドナー重原子, その水素) の2原子**が返る。よって点は重原子の位置を使う。
  重心を取ると水素側へ 0.3 Å 超ずれる（テストでその差を固定している）。
- 単一残基では `indices` と `parent_indices` が一致するので区別が付かない。
  **PPI（リガンドが複数残基）では別途確かめる必要がある。** 実装は常に
  `parent_indices` を使う。

**3. Vina 1.2.7 の Python バインディングは計画の前提どおり。** conda-forge の py312 ビルドが
入り、`set_receptor` / `set_ligand_from_string` / `compute_vina_maps(center=, box_size=)` /
`dock(exhaustiveness=, n_poses=, min_rmsd=, max_evals=)` / `energies` / `poses` が揃う。
バイナリを叩く必要は無い。Meeko 0.8 の `mk_prepare_ligand.py` / `mk_prepare_receptor.py` も入る。

**4. 終了コードは ankyra の番号に合わせた。** 計画では入力検証を 3、部分成功を 5 としていたが、
ankyra が既に `PARTIAL=3` / `ENVIRONMENT=4` を使っている。同じ番号が兄弟ツールで別の意味を
持つのは、両方を叩く AI エージェントにとって最も困る。計画が重視した三者の区別
（入力エラー / 部分成功 / 全滅）は `USAGE=2` / `PARTIAL=3` / `FAILURE=1` で満たされるので、
番号を振り直さず 5 以降に追加した（`RESOURCE=5`, `CONFLICT=6`, `EMPTY=7`, `INTERRUPTED=130`）。
理由は `src/kagigata/errors.py` の docstring にも書いてある。

## 次にやること（M1）

1. `config/schema.py`: pydantic 設定モデル（config は `extra="forbid"`、結果は `extra="allow"`）
2. `io/schema.py`: `frames.parquet` と出力 CSV のスキーマ。**他の全モジュールがこれを対象に書かれる**ので先に決める
3. `inputs/`: 低分子 CSV（`ID,PDB,SMILES,X,Y,Z,DX,DY,DZ`）と PPI CSV（`ID,PDB,LIGAND_CHAINS`）の
   パースと検証。全不正行を1パスで行番号付き構造化エラーにし、**何も書かない**
4. `runner/rundir.py` + `manifest.py`: run ディレクトリ、ロック、`made_from` フィンガープリント
5. `--dry-run`: ジョブ計画と実時間・ディスク見積りを `plan.json` に出す

## 開けている項目

- `docs/protocol.md`・`docs/configuration.md`・`docs/LICENSING.md`・`README.ja.md` が未作成。
  `docs/configuration.md` は設定モデルと同時に作る（既定値ブロックの byte 一致テスト付き）。
- Docker イメージは未ビルド。`docker/Dockerfile` は書いたが、この箱で build を通していない。
- CI は未設定（`.github/workflows/`）。
- `conda-lock` は入れていない。ロックは `micromamba env export --explicit` で作った
  （326 行）。`micromamba create --file` で読める形式で、依存を増やさずに再現性が取れる。
