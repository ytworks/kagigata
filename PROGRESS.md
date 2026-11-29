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

**1. CUDA は構成要素ごとに版を分ける。ここは三度診断して、一度は自分の修正を信じて
誤った構成をコミットした。経緯を全部残す。**

| 回 | 診断 | 根拠 | 評価 |
|---|---|---|---|
| 1 | driver 595.99.02 は CUDA 13.2 までなので 13.4 は使えない | PTX 222 で落ちた | **正しかった** |
| 2 | 構成要素の欠落だった。13.4 を cudart/nvrtc/nvjitlink/cufft まで揃えれば動く | 小さな系と水箱が通った | **誤り。2 回コミットした** |
| 3 | 1 回目が正しい。2 回目は**探針が小さすぎて検査になっていなかった** | 切り分け（下表） | 決着 |

2 回目で何を見落としたか。**OpenMM は箱と原子数が小さいと近傍リストの kernel を作らず、
NVRTC をほとんど通らない。** 実測で切り分けた:

    力を1つだけ残す（結合／角度／二面角／非結合／バロスタット、どれでも）   落ちる
    力も拘束も無い 12,000 原子の系                                        落ちる
    64 原子・箱 4 nm                                                      通る
    64 原子・箱 8 nm（原子数は同じ）                                      落ちる
    256 原子・箱 4 nm                                                     落ちる

つまり `doctor --require-cuda` は「コンテキストを作って積分する」ところまでやっていたのに、
**検査したいもの（NVRTC が使える PTX を吐くか）をそもそも試していなかった**。
通ったので環境は健全だと判断し、誤った pin を 2 回コミットした。

決着した構成（**版が違う構成要素を意図的に混ぜる**）:

    cuda-nvrtc   13.2 … ドライバに合わせる。OpenMM の kernel はこれで compile される
    libcufft     12.4 … cuPotential の FFT コールバックの要求
    libnvjitlink 13.4 … 同上（12.2 / 無しだと CUFFT_NVJITLINK_FAILURE）
    cuda-cudart  13.4 … 上記に引かれて入る。問題なし

どちらかに揃えると片方が壊れる: 全て 13.2 にすると cuPotential が入らず、全て 13.4 に
すると stock OpenMM が落ちる。プラグインは `cuda-nvrtc >=13.4,<13.5` を宣言するので
**`--no-deps` で入れ、nvrtc が戻っていないことを Dockerfile がビルド時に検査する**。

**対策（この種の失敗を繰り返さないために入れたもの）:**
- 探針を実 MD と同じ規模（3,000 原子・箱 8 nm）に拡大し、**見逃した構成で実際に落ちる
  ことを確認した**（13.4 で落ち、13.2 で通る。3.6 秒）。
- `tests/unit/test_cuda_probe.py` が探針の規模と力の構成を固定する。旧探針の大きさに
  戻すと落ちる（確認済み）。
- `_cuda_probe.py` と `docker/environment.yml` に上の切り分け表を残した。

**この構成で stock OpenMM も cuPotential も実タンパク質系（約 12,000 原子）で完走する。**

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

**5. スループットを実測した。推測は 3.7 倍悲観的で、cuPotential はさらに 2.9 倍速い。**

当初 1 GPU あたり 300 ns/day と推測していたが、実測（TIP3P 水箱、PME 1.0 nm、HBonds、
4 fs、混合精度、20,000 ステップ、GPU 1 枚）はこうだった:

| 系の大きさ | stock OpenMM | cuPotential |
|---|---|---|
| 24k 原子 | 1599 ns/day | — |
| **49k 原子** | **1139 ns/day** | **3300 ns/day** |
| 99k 原子 | 707 ns/day | — |

ポテンシャルエネルギーは stock -654455、cuPotential -654394 kJ/mol で **0.01% 以内に一致**
（独立な確率的軌道なので完全一致は期待しない。桁と値が合っていることが確認点）。

実時間の見積りが一桁変わった（2 GPU、既定の top_n=5 × replicas=3 × 20 ns）:

| | 低分子 1 行 | 低分子 10 行 | PPI 1 行 |
|---|---|---|---|
| 当初の推測 | 13 h | 5.3 日 | 3 h |
| stock 実測 | 3.5 h | 1.4 日 | 0.9 h |
| **cuPotential 実測** | **1.2 h** | **0.5 日** | **0.2 h** |

**対話的な反復を妨げる水準ではない。** 「5 日かかるので top_n を下げよ」という助言は
過剰だった。助言の仕組みは残すが、閾値（1 日超）に当たるのは stock で 10 行以上のとき
だけになる。`--dry-run` は見積りと併せて、仮定したバックエンド・原子数・ns/day も出す
ので利用者が検算できる。

**6. cuPotential のプラグイン 0.3.5 で踏んだ落とし穴を全部記録した。**
`NonbondedForce` が厳密に1つ、`PME`/`LJPME`、`ewaldErrorTolerance=5e-4` 厳密、
箱の各辺がカットオフの3倍以上、精度は mixed か single、そして CUDA 構成要素の範囲。
`libnvjitlink` が 13.5 に上がると `CUFFT_NVJITLINK_FAILURE` で落ちる。
配布物名に `sm_120` が入っており、プリコンパイル済みカーネルを同梱している。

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
5. **フィクスチャは合成する。実 MD は開発が全部終わってから一度流す**（オーナー判断）。
   妥協ではなく、尾部の単体テストには実 MD より適切 — 真値を仕込めるので、
   「占有率 50%」を検査対象のコードで測らずに検査できる（実 MD では循環する）。
   化学だけ本物にする（PDBFixer で水素、RDKit で配位子）。フレームは解析的に合成。

   合成で覆えないのは (a) 実溶媒化系の PBC、(b) MDAnalysis の結合認識、
   (c) 実タンパク質での ProLIF、(d) PPI での `parent_indices` の参照系。
   (d) は複数残基の合成リガンドで M2 中に確かめられる。(a)-(c) のために
   **M4 の後に「最初の実走」ゲート（M4.4）**を置き、そこで初めて実軌道を流す。

## 開けている項目

- `docs/protocol.md`・`docs/configuration.md`・`docs/LICENSING.md`・`README.ja.md` が未作成。
  `docs/configuration.md` は設定モデルと同時に作る（既定値ブロックの byte 一致テスト付き）。
- Docker イメージは未ビルド。`docker/Dockerfile` は書いたが、この箱で build を通していない。
- CI は未実行（`.github/workflows/` は書いた）。
- `conda-lock` は入れていない。ロックは `micromamba env export --explicit` で作った
  （329 パッケージ）。`micromamba create --file` で読める形式で、依存を増やさずに
  再現性が取れる。**cuPotential はチャネル外なのでロックに入れず、Dockerfile 側で
  版と SHA256 を固定して取る。**
- cuPotential の `Backend` Protocol（cuFEP の `backends/` を取り込む）は未実装。
  設定（`md.backend`）と `doctor` の検査と見積りは入っている。
- 膜の構築（cuFEP の `prep/membrane.py` と `prep/orient.py` を取り込む）は未実装。
  設定（`membrane` ブロック）は入っている。
