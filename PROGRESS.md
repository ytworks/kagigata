# PROGRESS

製品の記憶。セッションの最初にこれを読む。古い項目は `docs/progress/archive/` へ移す。

## 現在の状態

**M0 と M1 が通った。** 計算ステージ（ドッキング・MD・解析）は未着手。
`kagigata run` は `--dry-run` だけが動き、それ以外は `not_implemented` で拒否する。

Draft PR: https://github.com/ytworks/kagigata/pull/1（ブランチ `m0-environment-cli-doctor`）

| マイルストーン | 状態 |
|---|---|
| M0 環境・イメージ・doctor | **済**（下記「M0 の結果」） |
| M1 CLI 契約・入力検証・run ディレクトリ | **済**（下記「M1 の結果」） |
| M2 共通尾部をフィクスチャ上で完成（MD 無し） | 未着手（ゲート2件は先に決着済み） |
| M3 GPU プール・MD スーパーバイザ | 未着手 |
| M4 両ユースケース端から端まで | 未着手 |
| M5 検証と公開 | 未着手 |

テスト: `tests/unit` 209 件（CPU のみ、MD 無し）＋ `tests/gpu` 5 件（実機で通過）。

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

## M1 の結果

できたもの:

- `io/schema.py`: 出力 CSV の **94 列**（うち core 25）を唯一の定義として凍結。
  `schema output-csv` はここから生成し、テストが両者の一致を検査する。
- `config/schema.py`: 設定モデル（`extra="forbid"`）と既定値の根拠。`schema config` が
  pydantic から生成して根拠を運ぶ。`config/load.py` が pydantic のエラーを構造化エラーに翻訳。
- `inputs/`: 両モードの CSV を1パスで検証。`report` / `checks` / `checks_smallmol` /
  `checks_ppi` / `validate` に分かれる（行数ゲートに引っかかって分割した）。
- `runner/`: `dag.py`（ステージ定義と依存ブロック）、`manifest.py`（再開判定）、
  `rundir.py`（ロック）、`plan.py`（`--dry-run` の見積り）。
- CLI に `validate` と `run --dry-run` を繋いだ。
- `tests/data/make_fixtures.py` が小さな PDB 4 つを決定的に生成（コミット済み、CI では走らせない）。

### 判明したこと

**1. 実時間の見積りが計画の分析と一致した。** 低分子 10 行・2 GPU・既定（top_n=5,
replicas=3, 20 ns）で **150 ジョブ・75 波・約 5.3 日**。PPI 1 行なら約 2.5 時間。
`--dry-run` がこれを印字し、効く対策（top_n を 3 に下げると約 3.2 日、など）も添える。

**2. テストが本番コードの実バグを 1 件捕まえた。** run ディレクトリのロックファイルを
`"w"` で開いていたため、**flock を取る前にファイルを切り捨て**、先行プロセスが書いた
pid が消えて「誰が持っているか」を言えなくなっていた。`"a+"` で開き、ロックを取った
あとで中身を入れ替えるように直した。

**3. 行数ゲートが自分のモジュールを捕まえた**（`inputs/validate.py` が 857 行）。
CLAUDE.md の方針どおり無効化せず 5 モジュールに分割した。ゲートが機能している。

**4. 使用中の GPU の拒否が実機で確認できた。** `--gpu-ids 0,1` を要求すると、
実際に走っている cuFEP のプロセス（`nvidia-cuda-mps-server` ほか）の PID を名指しして
終了コード 5 で拒否する。

### 設計判断として固定したもの

- **`resources` と `retention` はどのステージの依存にも入らない。** 使う GPU を変えても
  結果は無効にならない。同じ計算を別のカードで走らせただけで全部やり直すのは馬鹿げている。
- **再開は `made_from` の内容比較**で、違いは `md.ns: 20.0 -> 50.0` の形で名指しする。
  無効化は**下流だけ**なので、MD を保ったまま順位付けだけ変えられる。
- **`--dry-run` は plan.json とロック以外を書かない。** 着手前の見積りが run の状態を
  作ってしまってはいけないので、`RunDir.create()` と `prepare()` を分けた。
- ジョブごとの種は `--seed` から決定的に導出し、全て記録する。

## 次にやること（M2: 共通尾部をフィクスチャ上で完成。MD 無し）

未証明の設計は全部ここにある。順序は依存順で、最初の2つが荷重を担う。

1. `frame/`（**中核・最大のリスク**）: PBC 修正、プール剛直コアの決定、フレームごとの
   局所重ね合わせ、`frame_verdict`。**§12 の 0.1 Å 往復テストを最初に書くテストにする**
   — 目で検証できない唯一の要所。
2. `pharm/`: `mapping.py`（相互作用 → 点・方向・ファーマコフォア種）と
   `features.py`（対称性畳み込みを含むフィーチャ同一性）。規約は
   `test_prolif_conventions.py` で既に固定済みなので、それに従って書く。
3. `stats/`: 移動ブロックブートストラップ、`n_eff` ゲート、フリッカーフィルタ付き
   Kaplan–Meier、サブサイトの分割。**MD 不要で完全にテストできる。**
4. `stages/rank.py` と `exports/`: ティア分け、CSV、PyMOL スクリプト、kagiana クエリ。
5. MD 済みフィクスチャ（部分集合トポロジ＋数フレームの XTC）を人間が GPU で一度だけ
   作ってコミットする。

## 開けている項目

- `docs/protocol.md`・`docs/configuration.md`・`docs/LICENSING.md`・`README.ja.md` が未作成。
  `docs/configuration.md` は設定モデルと同時に作る（既定値ブロックの byte 一致テスト付き）。
- Docker イメージは未ビルド。`docker/Dockerfile` は書いたが、この箱で build を通していない。
- CI は未設定（`.github/workflows/`）。
- `conda-lock` は入れていない。ロックは `micromamba env export --explicit` で作った
  （326 行）。`micromamba create --file` で読める形式で、依存を増やさずに再現性が取れる。
