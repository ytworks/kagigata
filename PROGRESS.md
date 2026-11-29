# PROGRESS

製品の記憶。セッションの最初にこれを読む。古い項目は `docs/progress/archive/` へ移す。

## 現在の状態

**M0〜M5 が通った。両ユースケースと膜オプションが端から端まで動き、検証系を
5 系流した。** 残っているのは新しい既定（1 ポーズ・1 レプリカ・100 ns）での通し。

**配布形態が決まった（2026-11-30、オーナー判断）。「公式 Docker というのは
Dockerfile があれば十分」** — 成果物は `docker/Dockerfile` ＋
`docker/conda-linux-64.lock` で、**イメージはレジストリに置かない**。
利用者は自分でビルドする。これで M5 の残件だった GHCR への公開が消え、
cuPotential（NVIDIA 独自バイナリ）の再配布という論点も消える
（`docs/LICENSING.md`）。代わりに**ビルドが通ること自体が検査対象**になるので、
CI の `image` ジョブ（`WITH_CUPOTENTIAL=0`）がその番をする。

### 既定値をオーナーの判断で変えた（2026-11-30）

| 設定 | 旧 | 新 | 理由 |
|---|---|---|---|
| `docking.top_n` | 5 | **1** | 予算をポーズ数ではなく 1 本の長さに寄せる |
| `md.replicas` | 3 | **1** | 同上 |
| `md.ns` | 20 | **100** | 20 ns ではループ・側鎖の再配置を分解できない |

**1 レプリカで露出した硬い帰結。** `tier_of` は `core` と `supporting` の両方に
`n_runs_observed >= 2` を要求する（`analysis/rank.py`）。そのままだと
**どの相互作用も `marginal` にしかならず、主たる出力であるティアが無意味になる**。
1 本の軌道を時間ブロックに割って軸の代用にした（`analysis.reproducibility_blocks`、
既定 3、`analysis/rank.py` の `replicate_axis`）。

**保証は独立レプリカより弱いので、黙って同じ列に入れない。** 新しい列
`reproducibility_basis`（`runs` / `time_blocks`）で区別する。時間ブロックは
非定常性（遅いドリフト、終盤の 1 回の遷移）は検出できるが、初期条件依存性は
検出できない。`md.replicas` を 2 以上にすれば全部本来の意味に戻る。

**`sigma_between_run` はブロックで埋めないことにした（実測で決めた）。** 一度
ブロックで計算したら合成フィクスチャで **0.0011 Å** が出た。あの列は「別の軌道では
数 Å 違う場所に座る」量を意味するので、1/1000 Å は**空欄より悪い**。1 レプリカでは
位置の不確かさが推定できないのが事実なので、空のままにする。

副作用: 1 行あたりのジョブが 1 個になるので、**複数 GPU は行をまたいでしか効かない**。
ディスクは減る（1 行 260 MB → 約 85 MB）。計算量も減る（1 行 300 ns → 100 ns）。

Draft PR: https://github.com/ytworks/kagigata/pull/1（ブランチ `m0-environment-cli-doctor`）

| マイルストーン | 状態 |
|---|---|
| M0 環境・イメージ・doctor | **済**。イメージがビルドされ、中で `doctor --require-cuda` が exit 0 |
| M1 CLI 契約・入力検証・run ディレクトリ | **済** |
| M2 共通尾部をフィクスチャ上で完成 | **済** |
| M3 GPU プール・MD スーパーバイザ・cuPotential | **済**（MPS も実測） |
| M4 両ユースケース端から端まで | **済**（PPI と低分子） |
| M4.4 最初の実走ゲート | **済** |
| M4.5 膜オプション | **済**（グリコフォリン A で通し） |
| M5 検証と配布 | **済**。検証 5 系。配布は `docker/` のビルド定義（イメージは置かない） |

テスト: `tests/unit` 466 件（CPU のみ）＋ `tests/gpu` 5 件。
ゲート: ruff、行数 600、層の規約、README 対応、設定ドキュメントの byte 一致。

**動く CLI**: `doctor` / `validate` / `schema` / `version` / `status` /
`stage md-run` / `run`（`--mode ppi` と `--mode small-molecule`、`--dry-run`）。
未実装: `inspect` / `analyze` / `rank` / `report` / `gc` / `cancel`。

### 検証系（`docs/validation.md` に詳細）

| 系 | 結果 |
|---|---|
| トリプシン + ベンザミジン | **Asp189 の塩橋（`Cationic`/`PosIonizable`）が core**、占有率 0.998 / CI 下限 0.995 / 3-3 run |
| barnase–barstar | core 8 件が**既知のホットスポット**（Lys27/Arg59/Arg83/Tyr103 ↔ Asp35/Asp39） |
| MDM2–p53 | **Phe19（rank 2）と Trp23（rank 1）が core**、Trp23→Leu54 の `Donor` も core。**Leu26 は外した**（0.19） |
| グリコフォリン A（膜） | 1 位 ILE76↔ILE76、2 位 ILE76↔LEU75、5 位 ILE91↔ILE91（**既知の二量体界面**） |
| 結晶パッキング風（陰性対照） | **core 0 件**、最大占有率 0.163 |
| kagiana 連携 | `kagiana_query.csv` が `validate` と `pharm3d` をそのまま通った |

### 配布: イメージではなくビルド定義

オーナー判断で**イメージはレジストリに置かない**。成果物は
`docker/Dockerfile` ＋ `docker/conda-linux-64.lock`。

- CI の `image` ジョブが `WITH_CUPOTENTIAL=0` でビルドを検査する
  （cuPotential はチャネル外で取得に資格が要るため CI では外す）
- cuPotential 込みのビルドと `doctor --require-cuda` はこの箱で手動
- ライセンス上の論点は**配布しないことで消えた**（`docs/LICENSING.md`）。
  将来配布する判断をするなら、あの文書を読み直すこと

**記録として**: `gh` のトークンのスコープは `gist, read:org, repo, workflow` で
`write:packages` を含まないが、`docker login ghcr.io` 自体は通る。
以前「権限で push できない」と書いたのはスコープ一覧からの推測で、不正確だった。
いずれにせよ push はしない。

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

## M3 の結果

スーパーバイザ → `stage md-run` を公式イメージの中で実 GPU に流した
（`spikes/m3_supervisor_e2e.py`）。**合成では出ないバグが 6 件出た**ので、
実走を 1 回やる価値はここにあった。

### 実測（GPU 6,7、インスリン A+B 溶媒化 約 12,000 原子、cuPotential）

**バックエンドのエネルギー一致**（M3 の完了条件）: 同一の系で
cuPotential −90,465.2 / stock −90,456.5 kJ/mol、**相対差 9.6e-5**。
同じ系を両方で流せるのは、保存する系が stock の力だけを持つようにしたため。

**jobs_per_gpu**（仮定せず測った。各条件 3 回。`spikes/m3_mps_measure.sh`）:

    本番 1.0 ns × 4 ジョブ
      =1            133.3 / 141.4 / 139.0 秒   本番 2592 / 2444 / 2486 ns/day
      =2 時分割     138.1 / 143.9 秒           本番 2502 / 2401 ns/day   → 0.67 倍
      =2 MPS 有り    67.8 /  49.5 /  68.7 秒   本番 5100 / 6986 / 5031   → 2.05 倍
    本番 0.05 ns × 8 ジョブ
      =1 → 167.1 秒 / 172 jobs/h、=2 → 135.3 秒 / 213 jobs/h  → 1.23 倍

**時分割は 33% の損失**（計画の予測どおり）。短い run の 1.23 倍は起動と平衡化の
GPU 空き時間が埋まるだけで、20 ns には外挿できない。

**MPS 有りは 1.4〜2.2 倍**（この実行で 2.05 倍、別のセッションで 1.39 倍）。
MPS 側の壁時計は約 68 秒で安定していて、**基準側が揺れる** — jobs_per_gpu=1 は
2 波に分かれるので、各波の起動と平衡化（CPU 律速）が他テナントの CPU 負荷を拾う。
見積りには下端寄りの 1.5 を使う。

**測定の揺れについて: 単発の値は信用できない。** 同じ条件の基準値が 93 秒と
141 秒になった。各条件を複数回測ること。

**時分割は遅いだけでなく壊れた。** 同じ構成の 2 回目で cuPotential が 4 ジョブ
同時に `CUDA_ERROR_LAUNCH_FAILED (719)` で落ち、ドライバが **Xid 43** を記録した
（ECC は 0。ハードは健全）。したがって **「`mps=true` なのにデーモンに届かない」は
スーパーバイザが拒否する**。要求しただけでは MPS にならず、CUDA は黙って時分割に
落ちるので、設定の宣言ではなく実際に届くかを見る。

既定 `jobs_per_gpu: 1` の根拠はこれ。2 にするなら MPS デーモンが要る。

**中断と再開**:

    SIGINT → md_stopping → md_terminating → 両ジョブが 0.6 秒で exit 130
             state=interrupted, completed_ns=0.22/0.26（= 22/26 フレーム × 10 ps）
    再開   → 0.22 ns から 28 フレーム足して 0.50 ns（算術が一致）
             新しい番号付きセグメント traj.001.xtc（追記しない）、平衡化を飛ばす
    再々   → 同設定なら飛ばす / ns を変えると走らせる

**会計の恒等式**（これが「静かに誤った軌道」を塞ぐ）:
殺された run が残した 128 フレームを破棄し、再開後は
`ディスク上のフレーム数 × 保存間隔 == completed_ns` が厳密に成立する。

### 実走で見つかったバグ（全て修正済み、退行テスト付き）

1. **導出した種が OpenMM の範囲を超える。** `seed_for` は符号なし 32 ビットを
   返すが `setRandomNumberSeed` は符号付き。4 レプリカのうち 3 本が落ち、
   残り 1 本は偶然 2^31 未満。**run ごとに落ちる本数が変わる。**
2. **他ジョブ検出が自分のジョブを拒否する。** `jobs_per_gpu=2` の 2 本目が
   1 本目を他ジョブとして `GPU_BUSY` で拒否した。
3. **中断が子に届いていない。** 投入を止めるだけで SIGTERM を送っておらず、
   SIGINT の 42 秒後にジョブが完走した。20 ns なら Ctrl-C が 20 分待ち。
4. **cuPotential の力が直列化できない。** `NvMonteCarloBarostat` に
   `XmlSerializer` の proxy が無い。**保存する系は stock の力だけ**にし、
   バックエンド固有の変換は MD の直前に移した。
5. **走行中のハートビートが無い。** `updated_at` が起動時刻で止まるので、
   20 ns の run は 600 秒後に「見捨てられた」と判定され**二重に投入される**
   （同じディレクトリに 2 プロセスが書く）。
6. **`kill -9` が会計外のフレームを残す。** `completed_ns=0` のまま 128 フレーム
   入りの軌道が残り、解析が二重に数える。

**孤児についての訂正。** 「親を kill -9 すると子が孤児として GPU を掴み続ける」と
一度観察したが**誤りだった**。スパイクはコンテナ内で PID 1 で走っており、
**PID 1 は同一名前空間からの SIGKILL を無視する**。親は死んでいなかった。
やり直すと PID 1 の終了でコンテナが丸ごと落ちるので、documented な配置では
孤児は残らない。安全網として `PR_SET_PDEATHSIG`（SIGTERM）は入れた。

### M4.4（最初の実走ゲート）のうち前倒しで済んだもの

計画では M4 の後に置いていたが、M3 の実走で次が確かめられた:

- 実溶媒化系での PBC 処理と OpenMM → XTC 書き出し（部分集合 470/12,000 原子）
- cuPotential の要求（PME・ewald 5e-4 厳密・箱 ≥ 3×カットオフ・mixed 精度）が
  実系で満たされること
- 平衡化の段階的拘束解除が実系で通ること

**残るのは解析側**: 実軌道に対する MDAnalysis の結合認識と ProLIF の挙動、
PPI での `parent_indices`。これは M4 で実軌道を解析に流して確かめる。

## M4 の結果（PPI 経路）

`kagigata run --mode ppi` を公式イメージの中で実 GPU に流した
（`examples/insulin/input.csv`: インスリン A+B、鎖 B をリガンドと見る、0.1 ns × 2）。
**実軌道が初めて解析に流れた**（M4.4 のゲート）。

### 実走で見つけた最重要のバグ: ProLIF の原子帰属

`metadata["indices"]` は**残基ローカル**、`metadata["parent_indices"]` が
**分子レベル**だった。実装は前者をテンプレートの写像に食わせていたので、
**分子の先頭残基の原子を指していた**:

    GLN4.B の HBDonor:  indices=(0,1)  parent_indices=(52,53)
    indices 誤用 → PHE1.B の N,H   ← 別の残基
    parent_indices  → GLN4.B の N,H  ← 正しい

**最初の残基以外すべてで帰属が壊れていた。** 座標は「構造の中のもっともらしい点」に
見えるので目では気付けない。

これは計画が M2 のゲート 2 とした項目で、`test_prolif_conventions.py` の注記は
**事実を正しく記録していた**（「実装は常に `parent_indices` を使う」）のに、
コードは `indices` を使っていた。**単一残基のリガンドでは両者が一致するので、
既存のテスト 423 件は 1 つも落ちなかった。** 同じ注記が「PPI では別途確かめる
必要がある」と書いて未了にしていた検査が、まさにこれを捕まえるものだった。

修正の効果: 座標の無い行 1 → 0、出力点から入力 PDB の最近接原子まで
中央 1.90 → **0.89 Å**。

**座標が無い行が出たのは `point_from_atoms` の「重原子が無い」ガードが
バグを知らせたから**である。黙って誤った点を作らない設計が効いた。

### 出力の確認（実データ、30 行 94 列）

    coord_frame=input_pdb   全出力点が入力 PDB の原子から 4.9 Å 以内（中央 0.89 Å）
    frame_verdict=AMBER     fit 平均 1.51 Å
    tier: core 7 / supporting 14 / marginal 9
    1 位: CYS11.A ↔ GLN4.B の HBAcceptor、occupancy 0.95、CI 下限 0.90
    kagiana_query.csv が 4 点（feature_type,X,Y,Z）

**`sigma_between_run` が `sigma_within_run` より大きい**（例: 0.896 対 0.508 Å）。
計画の「run 内だけを報告すると 2–3 倍過小評価する」という主張を実データが裏付けた。

`flags` の例: `lifetime_mostly_censored;ambiguous_protonation`。
0.1 ns では寿命が分解できないことと、CYS が滴定可能であることを、スコアに
埋めずに列で明示している。ASN21.A（A 鎖の C 末端）には `terminal_residue` が付いた。

### 空のままの列（10/94）

`protein_icode`（挿入コード無し）、`interaction_subtype`（PiStacking 無し）、
`ligand_feature_env_smiles` と `ligand_atom_names`（低分子用）、`binding_mode_id`
（ポーズ 1 つ）は**この入力では正しく空**。未実装は `pocket_state_id` /
`n_pocket_states_observed` / `ligand_res_rel_burial` / `secondary_structure` /
`protein_sidechain_rmsf`。

## 形式電荷を化学ベースに直した（2026-11-30）

**きっかけ**: オーナーの指摘 — ASP189 OD2 に RDKit が暗黙の水素を足して中性の
カルボン酸にしている。PDBFixer が pH 7.4 で水素を付けているので、明示的な水素こそが真。
そこから「他のタンパク質・リガンドでも自動で適切に処理されるか」を**実測で**確かめた。

**非対称性が本質だった。** 陽イオンは RDKit が価から正しく +1 を推論する
（Arg・プロトン化 His・N 末端・Lys をすべて実測で確認）。陰イオンは価が不足するので
電荷ではなく暗黙の水素で埋められ、**脱プロトン化した酸がすべて中性に戻る**。
カルボキシラートだけの話ではなかった:

| 系 | 旧コードの出力 | 正解 |
|---|---|---|
| トリプシン ASP189 OD2 | 0（暗黙 H 1 個） | −1 |
| **1BNA（DNA 二重らせん）1 本鎖** | **0** | **−11** |
| チオラート Cys | 0 | −1 |

DNA は既定力場 `amber14-all.xml` にテンプレートがあるので**系の構築は通り、
解析まで到達する** — つまり黙って間違った答えが出る経路だった。

**直し方**: 残基名の表（ASP/GLU/OXT だけ）をやめ、化学で判定する。
「構造は `prep.ph` でプロトン化済みなので、RDKit が足した暗黙の水素は常に誤り」
という 1 つの規則で、カルボキシラート・核酸骨格・リン酸エステル・スルホン酸・
チオラート・フェノラートを覆う。

**規則が破れる場所も実測で見つけ、そこは推測せず拒むようにした。** RDKit に残基
テンプレートが無いと `proximityBonding` が全部を単結合にする。POPC 脂質は 1 残基
**133 本すべてが単結合**で、エステルのカルボニル酸素が各 −1 に帯電していた（正解 0）。
そこで「残基内に二重・芳香結合が 1 本も無い残基」は電荷を付けず名前を記録する。

| 残基 | 力場 | RDKit テンプレート | 扱い |
|---|---|---|---|
| 標準アミノ酸・標準核酸 | あり | あり | 電荷を付ける |
| `CYM`（チオラート Cys） | **あり** | **無い** | 拒んで記録（`CYS` + SG の H 無しなら付く） |
| `POP`（脂質） | 専用力場 | 無い | 拒んで記録（既定で出力から除外） |
| `PO4`/`ATP`/`HEM`/`SEP`/`TPO`/`PTR`/`TYM` | **無い** | 無い | `createSystem` が先に落ちる |

割り当てと「次数未知」の残基名は診断に入る（`stages/analyze.py` の `_charge_record`）。
これが無いと**「塩橋が無い」と「塩橋が検出できない」を区別できない**。

## 開発ループの欠陥を直した（2026-11-30）

**`scripts/in_docker.sh` が作業ツリーを検査していなかった。** `src/` レイアウトなので
`import kagigata` がイメージに焼かれた `/opt/env/.../site-packages` を拾い、
**イメージのビルド後に編集したコードが黙って無検査になる**。実測で踏んだ:
01:28 に書いた `charges.py` に対して 00:32 ビルドのコピーがテストされていた
（新しいテストが 7 件まとめて `KeyError` で落ちて気付いた）。

直し: `-e PYTHONPATH=/work/src` を追加。イメージが持つのは科学スタックの版であって
製品コードではない、というのが本来の意図。

## 次にやること

1. **新しい既定（1 ポーズ・1 レプリカ・100 ns）で検証系を通し直す。**
   既存の結果はすべて 2 ns × 3 レプリカで、`occupancy_ci95_lo` が空（`n_eff < 10`）で
   `core` に上がれない行が多い。MDM2–p53 の Leu26 を外したのも同じ理由の可能性がある。
   100 ns 1 本なら `n_eff` は増えるが、`reproducibility_basis` が `time_blocks` に
   なるので、**ティアの意味が変わったうえでの比較**になることに注意。
2. **全スイートが遅い**（479 件）。`test_md_job.py` の末尾付近（CPU で実 MD を
   走らせるテスト）で 9 分以上止まる。CI の `unit` ジョブがこれを回すので、
   所要時間そのものが直すべき対象。
3. `frame_verdict` の閾値。barnase–barstar の fit RMSD が 0.62 / 0.97 / 1.036 Å で
   **閾値 1.0 Å に重なっている**。剛直な複合体を複数測るまで動かさない。
4. 未実装のサブコマンド（`report` は `exports/` が揃っているので薄く書ける）。
5. 低分子の陰性対照（同じサイトにデコイリガンド）、CDK2、HIV-1 プロテアーゼ、
   Bcl-xL–Bak。

## 開けている項目

- **GPU の空き判定は `nvidia-smi` だけでは決まらない。** 実測で外し方が 3 通り:
  使用率は合間に 0% に見え、Xid のあと 100% に張り付く。コンテナ内では他の
  PID 名前空間のプロセスが見えない（ホストから 0 MiB の GPU が 636 MiB に見えた）。
  残した信号は「見えている他ジョブ」と「空き VRAM」で、見えないものは
  **GPU ごとのロックファイル**が捕まえる。計画がガードを 2 重にしている理由。
- **電荷知覚は結合次数に依存していて、そこが本当の天井である。** PDB には次数が
  無いので、RDKit に残基テンプレートが無い残基は手が出ない。`CYM` が「力場には
  あるのにテンプレートが無い」実例。拒んで記録するところまでしかやっていない。
  直すなら SMILES/CONECT で化学を外から与える経路が要る（低分子リガンドは
  既に SDF でそうしている）。
- `kagigata` の未実装サブコマンド: `inspect` / `analyze` / `rank` / `report` /
  `gc` / `cancel`。`report` は M2 の `exports/` が揃っているので薄く書ける。
- ロックは `micromamba env export --explicit` で作っている（337 パッケージ）。
  `conda-lock` は入れていない。**cuPotential はチャネル外なのでロックに入れず、
  Dockerfile が `@EXPLICIT` で solver を通さずに入れる**（この組み合わせは
  solver では解けない。`docker/environment.yml` に理由）。
