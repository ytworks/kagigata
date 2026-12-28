# 設定

全項目とその根拠。**既定値のブロックはコードから生成してあり、単体テスト
（`tests/unit/test_config.py`）が byte 一致を検査する。** 片方だけ直すと落ちる。

設定は `extra="forbid"`。綴りを間違えた項目は黙って無視されず、名指しで拒否される
（AI エージェントが駆動する前提では、黙って既定値に落ちるのが最悪である）。

優先順は `CLI フラグ > 環境変数 > 設定ファイル > 既定値`。

## 既定値

`resources.gpu_ids` の `6,7` は記入例。実行時には既定値がないので、
実行環境から見える空き GPU を選んで指定する。

<!-- GENERATED: scripts/check_config_docs.py が検査する。手で書き換えないこと -->
```yaml
analysis:
  bootstrap_resamples: 1000
  count_all_combinations: true
  flicker_frames: 1
  independent_block_ns: 10.0
  min_n_eff_for_ci: 10.0
  min_runs_for_between_run_ci: 5
  n_jobs: null
  reproducibility_blocks: 3
  stride: 1
  subsite_min_fraction: 0.2
  subsite_min_separation_a: 2.0
  vicinity_cutoff_a: 6.0
  water_bridge: false
docking:
  cpu_budget: null
  engine: vina
  exhaustiveness: 32
  max_box_volume_a3: 64000.0
  n_poses: 20
  pose_rmsd_cluster_a: 2.0
  scoring: vina
  threads_per_worker: 4
  top_n: 4
  workers: 16
frame:
  backbone_only: true
  pocket_state_min_fraction: 0.2
  pooled_core: true
  rigid_core_cutoff_a: 8.0
  verdict_amber_a: 2.0
  verdict_green_a: 1.0
md:
  backend: cupotential
  equilibration_ns: 1.1
  hmr_solute_only: true
  independent_equilibration: true
  ns: 100.0
  padding_a: 10.0
  replicas: 1
  salt_molar: 0.15
  save_interval_ps: 10.0
  temperature_k: 300.0
  timestep_fs: 4.0
membrane:
  enabled: false
  equilibration_ns: 10.0
  exclude_lipid_interactions: true
  lipid: POPC
  lipid_forcefield: amber19/lipid21.xml
  orientation: auto
  padding_nm: 1.5
output:
  kagiana_top_k: 4
  keep: analysis
  lignetwork: true
  lignetwork_min_occupancy: 0.1
  pymol_script: true
  viewer_html: true
prep:
  cap_breaks_within_a: 10.0
  chain_break_a: 2.0
  keep_waters: false
  ligand_forcefield: openff
  ph: 7.4
qc:
  box_margin_a: 5.0
  max_ligand_rmsd_a: 4.0
  max_zero_contact_fraction: 0.2
ranking:
  interaction_prior: {}
  profile: default
  tier_core_ci_lo: 0.5
  tier_supporting_occupancy: 0.2
  w_geometry: 0.1
  w_occupancy: 0.4
  w_persistence: 0.15
  w_precision: 0.1
  w_reproducibility: 0.25
resources:
  allow_busy_gpus: false
  gpu_ids: 6,7
  jobs_per_gpu: 1
  max_foreign_utilization_pct: 20.0
  min_free_vram_gb: 8.0
  mps: false
  numa_pin: true
retention:
  decimate_after_analysis: false
  max_project_gb: 20.0
  min_free_gb: 20.0
seed: 0
snapshot:
  burial_saturate_a2: 40.0
  coord_tolerance_a: 1.5
  profile: default
  w_burial: 0.35
  w_geometry: 0.45
  w_strict: 0.2
```

## なぜその値なのか

### `resources` — 計算資源

| 項目 | 既定 | 根拠 |
|---|---|---|
| `gpu_ids` | **無し（必須）** | もっともらしい既定（`0,1`）はこの箱で走っている別ジョブ（cuFEP）に正面衝突する。どの経路からも未設定なら `run` は usage エラーで拒否する |
| `jobs_per_gpu` | 1 | **実測。** 本番が支配する長さで、MPS 無しの 2 ジョブは 0.67 倍（33% の損失）。さらに cuPotential が Xid 43 で落ちた。MPS 有りなら 1.4〜2.2 倍 |
| `mps` | false | MPS は**マシン全体の共有状態**。明示的に有効にすること。`jobs_per_gpu > 1` には必須 |
| `numa_pin` | true | Linux の MD 子プロセスで、GPU に近い CPU と使用許可された CPU の共通部分に固定する。利用できない場合は進捗に理由を残す |
| `min_free_vram_gb` | 8 | 他テナントが本当に仕事をしていれば、ここが下限を割る。**使用率では判定しない**（合間に 0% に見え、Xid のあと 100% に張り付く） |

### `docking` — ドッキング（Vina 1.2.7、CPU のみ）

| 項目 | 既定 | 根拠 |
|---|---|---|
| `engine` | vina | Vina だけを受け付ける。`scoring` は vina または vinardo |
| `workers` | 16 | 低分子のドッキングを同時実行する行数の上限。実効値は計画に出す |
| `cpu_budget` | null | 自動なら利用可能 CPU の半分を目安に並列数とスレッド数を制限する。明示する場合は workers × threads_per_worker 以上が必要 |
| `top_n` | 4 | MD に回すポーズ数（上位 N）。**2.0 Å RMSD クラスタの代表**から採る（スコア上位をそのまま採ると近接重複で MD 予算の大半が同じポーズの再計算になる）。既定 4 はオーナーの判断。**この 4 本は別々の結合仮説であって、同じ仮説のレプリカではない** — 解析は `binding_mode_id` ごとに分け、異なるポーズをプールしない（混ぜるとどの軌道でも真でないキメラのファーマコフォアが出る）。したがってポーズを増やしても `reproducibility` は独立レプリカの意味にならない |
| `pose_rmsd_cluster_a` | 2.0 | スコア上位 N をそのまま流すと MD 予算の大半が同じポーズの再計算に消える。これが `reproducibility` を意味のある指標にする条件 |
| `threads_per_worker` | 4 | **`Vina(cpu=0)` は「全コアを使う」。** 既定のまま 16 ワーカーを立てると 128 コアに約 2,000 スレッドを張ってスラッシングする |
| `max_box_volume_a3` | 64000 | マップは RAM に載り体積に比例する。ワーカーを OOM させる前に `INVALID_BOX` で落とす |

### `md` — 分子動力学

| 項目 | 既定 | 根拠 |
|---|---|---|
| `backend` | cupotential | **実測で stock の約 2.4 倍**（実タンパク質系）。無い環境では stock に落ちる。**膜系でも使える**（膜バロスタットだけ stock。下記） |
| `ns` | 100.0 | 1 run の長さ。20 ns では**ループ・側鎖の再配置を分解できない**。実測スループット（cuPotential、49k 原子で 3300 ns/day）なら 1 GPU で約 45 分 |
| `replicas` | 1 | **1 ポーズあたりの**レプリカ数。既定 1 はオーナーの判断で、予算をレプリカ数ではなく 1 本の長さに寄せたもの。`top_n` で増えるのはポーズなので、ここが 1 だと**どの結合仮説も軌道が 1 本**になる。**`reproducibility` が独立な軌道間の一致ではなくなる**ので `analysis.reproducibility_blocks` が時間ブロックで代用し、`reproducibility_basis` 列に `time_blocks` と出る。`sigma_between_run` は**計算できない（空のまま）**。2 以上にすれば全部本来の意味に戻る |
| `equilibration_ns` | 1.1 | 平衡化の合計。`stages/md.py` の `EQUILIBRATION_STAGES`（拘束 10 → 2 → 0 kcal/mol/Å² を 0.1 / 0.4 / 0.6 ns）に比例配分される。既定はその段の合計そのもので、**設定を足す前と同じ挙動**（単体テストで縛っている）。膜があるときは代わりに `membrane.equilibration_ns` を使う。**設定にした理由**: 以前は固定値で抜け道が膜の経路だけだった。4 fs 刻みで 275,000 ステップ相当なので、短い本番だけ試したいテストが平衡化の全額を払っていた（実測で 1 件が単体スイートの 97% を占めた） |
| `independent_equilibration` | true | レプリカごとに独立に平衡化する。平衡化の共有は再現性を過大評価するため false は設定時に拒否する |
| `save_interval_ps` | 10.0 | 占有率の精度は独立サンプル数で決まるので 20 ps でも足りるが、**寿命とイベント数の分解能は保存間隔が床になる**。部分集合化で 10 ps でも 1 run 約 30 MB |
| `hmr_solute_only` | true | 水に HMR を適用しない。false では HMR を使わないため timestep_fs は 2 以下とする |

### `membrane` — 脂質二重膜（既定で無効）

| 項目 | 既定 | 根拠 |
|---|---|---|
| `enabled` | **false** | **自動判定しない。** 構造から推測して外すと「なぜか結果が変わる」という最悪の形で間違える |
| `orientation` | auto | auto は slab と transfer の合意を要求する。配向済みの構造には input を指定する。memembed は使用できない |
| `equilibration_ns` | 10.0 | 脂質の再配列は遅く、短いと膜の面積が落ち着かないまま本番に入る。水系の 1 ns では足りない |
| `exclude_lipid_interactions` | true | 脂質はリガンドの周りに大量にあり、設計の制約にならない接触で順位付けが埋まる。実測（グリコフォリン A、0.05 ns × 2）— `false` にすると 88 行のうち **75 行**が脂質になる。`false` のときは脂質を軌道に残し、相手側の鎖にも入れる（膜は受容体の鎖を決めたあとに組むので、明示的に足さないと相手にならない）。相手に使った鎖は `provenance.json` の `partner_chains` に出る |

**膜系でも `md.backend: cupotential` を使う。** 以前は組み合わせを拒否していたが、
落ちていたのは**プラグインの半等方バロスタット**で、非結合力ではなかった。
`make_membrane_barostat` が常に stock の `MonteCarloMembraneBarostat` を返すように
したところ、膜系がプラグインで完走する（グリコフォリン A の POPC 系で 1 レプリカ
25.7 秒）。隣の cuFEP も同じ方式で、基底クラスに「always the stock OpenMM class」と
書いてある。**膜そのものはプラグインが受け持たないが、系の大半（タンパク質・水・
脂質の非結合力）は受け持つ。**

### `prep` — 受容体・配位子の準備

| 項目 | 既定 | 根拠 |
|---|---|---|
| `ph` | 7.4 | PDBFixer のプロトン化 pH。**これは結果ではなく仮定である。** His の誤りやリガンドのタウトマーの誤りは Donor と Acceptor を反転させ、他のあらゆる誤差源を支配する。採用した値と滴定可能な結合サイト残基は provenance と出力列に出る |
| `keep_waters` | false | 結晶水を保持するか。軌道のディスクが約 10 倍になる |
| `ligand_forcefield` | openff | 配位子の力場。**既定を cuFEP と同じにしたのはオーナーの判断**（2026-12-10。2026-12-07〜12-09 の既定は gaff2）。`openff` は `openmmforcefields` の `SMIRNOFFTemplateGenerator` で OpenFF 2.2.1 — cuFEP の既定 `forcefield.ligand: openff-2.2.1` と**同じ生成器・同じ版の文字列**である。`gaff2` は `GAFFTemplateGenerator`。**どちらも版をコードで固定している**（`prep/ligandff.py` の `OPENFF_FORCEFIELD` / `GAFF2_FORCEFIELD`）。GAFF 側を固定しないと `INSTALLED_FORCEFIELDS` の末尾が使われるが、あの一覧は手書きのリテラルなので、`openmmforcefields` が末尾に足した日に**設定も記録も変えずに物理が動く** — provenance に残るのは版を持たない `gaff2` だけなので、系の再利用照合では原理的に捕まらない（比べる文字列が両方 `gaff2` になる）。**`gaff-2.11` のほうが新しいと読んでこの固定を「直さない」こと**: 一覧の並びは十進の大小と一致せず、各データファイルが名乗る日付は 2.1 = April 2016、**2.11 = May 2016**、**2.2.20 = March 2021**。決定的なのは **AmberTools 24 自身の `gaff2.dat` が `gaff-2.2.20.dat` とバイト一致する**こと（md5 `51ef91e0f806bbd735bb38f0278e3024`）。設定値の名前が `gaff2` なのだから、この固定は「AmberTools 24 が gaff2 と呼ぶもの」への固定である。**電荷はどちらも AM1-BCC**（AmberTools の `sqm`）で、ここで変わるのは結合項と Lennard-Jones の出所だけ。**電荷の出発配座だけは cuFEP と違う**: cuFEP は入力の配座から計算し、kagigata は配座を渡さずに計算する（入力が SMILES でポーズごとに配座が違うので「入力の配座」が 1 つに決まらない。渡さなければ 1 つの run の中で電荷が 1 組に決まる）。**指定した力場で作れなければ `SYSTEM_BUILD_FAILED` で落ちる — 黙ってもう一方に落ちない**（落ちたのに来歴が設定値のままだと、保存した系の照合が嘘の値で通り、**設定したつもりの力場で計算していない**ことになる）。PPI では使わない（来歴に「なし」が残り、照合を飛ばす） |
| `chain_break_a` | 2.0 | 連続残基の C(i)–N(i+1) 距離がこれを超えたら**鎖の切断**とみなし、鎖を分けて終端処理する。**この検査が無いと黙って間違う**: OpenMM の `createStandardBonds` は同じ鎖の連続残基を距離を見ずに繋ぐので、未観測のループを跨いでペプチド結合が張られる（在リポジトリのフィクスチャで 6.22 Å、初期 PE 6.39e+04 kJ/mol）。それでも `createSystem` は成功し、最小化で両断片が **1.34 Å** まで引き寄せられる — 折りたたみを縫い合わせた受容体で MD が走り、エラーは一度も出ない（検出して分割すれば同じ最小化のあとも 2.88 Å で開いたまま）。既定 2.0 Å の根拠は、実在のペプチド結合が 1.33 Å、実測した切断が 9.6–14.6 Å で、試した構造で誤検出 0 だったこと。**番号の飛びでは判定しない** — 7RBT の「411→501」は切断ではなくリガンドの残基番号で、番号で判定すると誤検出する |
| `cap_breaks_within_a` | 10.0 | 切断端がリガンド・結合部位からこの距離以内なら**中性キャップ**（ACE / NME）を置き、超えていれば荷電末端（OXT / NH3+）にする。**荷電末端を結合ポケットの隣に置くと偽の `Anionic` / `Cationic` が出る**ので距離で分ける（実測で GPCR の切断端はペプチドから 6.9 Å に来る一方、別の切断は 21–36 Å と遠い）。既定 10 Å の根拠は、ProLIF の最長カットオフが約 6 Å で、100 ns の側鎖・ループの動きに余裕を見ること。0 にすると常に荷電末端。**キャップの原子は入力 PDB に無い**ので参照座標には使えず、置いた場所は provenance の `prep.conditioning.caps_added` に出る。既存原子と 1.5 Å 以内で重なるときはキャップを置かず荷電末端に落ちる（`cap_fallback_clash`） |

### `analysis` — 相互作用の検出

| 項目 | 既定 | 根拠 |
|---|---|---|
| `count_all_combinations` | true | ProLIF の既定（`count=False`）は残基ペア×相互作用あたり最初の原子組み合わせのみ保持するため、**「別のリガンド基が同じ相互作用を満たしている」事実が静かに失われる** |
| `vicinity_cutoff_a` | 6.0 | ProLIF が近傍とみなす範囲 |
| `stride` | 1 | 全セグメントを通したフレーム 0 からの解析間隔。時間換算は save_interval_ps × stride。元のフレーム番号と実効間隔は frames_coverage.json の sampling に記録する |
| `n_jobs` | null | フレームを連続区間に分けて ProLIF を実行する。自動では 256 フレーム単位で最大 4 並列。1 で直列 |
| `water_bridge` | false | **false 以外を受け付けない（設定検証で拒否する）。** この版は水媒介を提供できない — 軌道に残すのはリガンドとポケット残基だけで水を保存しておらず、ProLIF に渡す水の選択も、水媒介接触の別出力も無い。`true` を黙って受け取ると、**100 ns の MD が終わってから「水媒介が 1 件も出ない」と気づく**ことになるので、設定を読んだ時点で落とす。提供するには水を保存する経路と検出器の配線が先に要る（水は保存間隔と水への HMR に敏感なので、どちらも既定の設計判断を変える） |
| `bootstrap_resamples` | 1000 | **移動ブロックブートストラップ。** 素朴な i.i.d. ブートストラップは CI を約 10 倍狭くし、しかもそれが見えない |
| `independent_block_ns` | 10.0 | **独立標本 1 個と見なす物理時間。** 自己相関が推定できない列（全フレーム成立など）で独立標本数をここから数える。**フレーム数で数えてはいけない** — 以前はそうしていたので、保存間隔を細かくするだけで信頼区間が狭くなった（実測: 全期間 ON の 10 ns 軌道を 10 ps 保存で n_eff=100、下限 0.970。物理は何も変わっていない）。既定 10 ns は側鎖の再配置がだいたい分解される長さ |
| `min_n_eff_for_ci` | 10.0 | **`n_eff` がこれを下回ると CI を印字しない。** 偽の精度を出さない。**run 内の時間ブロックに基づく区間にだけ当てる** — run 間の区間では標本数が run の数なので、この門を当てると「10 本以上のレプリカが要る」ことになってしまう |
| `min_runs_for_between_run_ci` | 5 | **「run 間のばらつきを含む区間」と称するのに要る独立 run の数。** これ未満では run 内の時間ブロックに基づく区間として出し、`ci_basis` 列でそう言う。独立 2 本では run 間の精度を評価できない（実測: 各 run が等確率で 90% か 10% を取るモデルで、全 4 通りのうち区間が真値 0.50 を含むのは 2 通り）。**区間自体を消さないのは、`core` ティアが区間の下限を要求するため** — 消すと「レプリカを増やした人だけ core が出ない」という逆転が起きる。run 間の情報は `occupancy_per_run` と `occupancy_between_run_sd` に出る |
| `flicker_frames` | 1 | **フリッカーフィルタ。** 硬いカットオフでの無加工のイベント計数は `n_events` を 10〜100 倍に膨らませ、測っているのはカットオフのちらつきになる |
| `reproducibility_blocks` | 3 | 1 レプリカのとき再現性だけを時間ブロックで代用する。1 で無効。実 run の占有率と run 間の標準偏差は時間ブロックで置き換えない |
| `subsite_min_separation_a` | 2.0 | **多峰の雲を平均すると、フィーチャが一度も存在しない座標を出す。** そこに基を設計すると衝突する |

### `frame` — 入力座標系への復元（**本プロダクトの中核**）

| 項目 | 既定 | 根拠 |
|---|---|---|
| `backbone_only` | true | **側鎖を入れてはいけない**（ポケットの動きが座標系を回す）。**リガンドを入れたら測定そのものが壊れる**。脂質も入れない（動くので） |
| `rigid_core_cutoff_a` | 8.0 | 結合サイト近傍に限る。全タンパク質主鎖でフィットするとポケットが 1〜1.5 Å 無警告で滑る |
| `pocket_state_min_fraction` | 0.2 | フィット残差の二峰性を判定するとき、各群に必要な最低割合 |
| `pooled_core` | true | 全 run に共通する参照原子から剛直コアを選ぶ。false は設定時に拒否する |
| `verdict_green_a` / `verdict_amber_a` | 1.0 / 2.0 | run ごとの fit RMSD の平均と 95 パーセンタイルの大きい方による判定（GREEN / AMBER / RED）。出力列 `frame_verdict` |

### `ranking` — 重要度

信頼区間の下限が有限で `tier_core_ci_lo`（既定 0.5）以上なら core。
残りは占有率が `tier_supporting_occupancy`（既定 0.2）以上なら supporting、未満なら marginal。
RED と離脱は診断に残し、ティアを変えない。

**複合スコアは利便性であり、列こそが成果物**（`docs/protocol.md`）。重みは
設定可能・バージョン付きで、使用値を全出力に記録する。

**相互作用種による事前重み付けは既定で行わない（全種 1.0）。** cuFEP の
`INTERACTION_WEIGHTS` を流用する案があったが、あれは Boresch 拘束のアンカー残基
選択用に調整されたもので、ファーマコフォア重要度の事前分布ではない。流用すると
疎水・芳香ファーマコフォアが系統的に沈み、**MDM2–p53 の正解（Phe19/Trp23/Leu26 —
まさに疎水・芳香）を自分で埋めてしまう**。

### `snapshot` — 投入構造 1 つの幾何スコア

**MD のスコアとは別の量で、別の版定数（`SNAPSHOT_SCORE_VERSION`）を持つ。**
`ranking` の重みと混ぜてはいけない — あちらは「シミュレーション中でその接触が
どれだけ持続的・再現的か」を測り、こちらは「投入した 1 つの構造でその接触の幾何が
**宣言した 2 つのカットオフの窓**のどこに入っているか」を測る。入力も式も違うので、
**2 つの `score` を同じ尺度で比べてはいけない**。

```
snapshot_score = w_geometry·Q_geom + w_strict·Q_strict + w_burial·Q_burial
```

| 項目 | 既定 | 根拠（**どれも判断である**） |
|---|---|---|
| `w_geometry` | 0.45 | `Q_geom` は presence と strict のカットオフの間で測った距離・角度の位置（0 = presence の端、1 = strict の中以上）。**接触自身の幾何から出る唯一の連続量**なので最大。1 構造が接触の質について測れるのはこれだけである。**新しい閾値を 1 つも発明しない** — 使うのは `config/cutoffs.py` の出荷済みの 2 セットだけ。**レビューで突かれる点**: 窓の中心度はドッキングの目的関数と部分的に同じものを見ているので、別の生成器が作ったポーズの優劣は判定できない |
| `w_strict` | 0.20 | `Q_strict` は strict のカットオフも満たした**原子対の割合**。`geom_quality` と `occupancy_strict` は**フレーム**を数えるので 1 構造では二値になるが、原子対を単位にすれば階調がある。`Q_geom` を閾値で切ったものなので**一部は二重計上**で、そのぶん重みを小さくしてある |
| `w_burial` | 0.35 | `Q_burial` は相手残基を覆った面積。**検出の幾何を言い換えていない唯一の項**なので、二重計上のある 2 項より大きい。埋没した接触は表面の接触より硬い設計制約である。**弱点**: SASA を計算する構造は水素を足しただけで側鎖を緩めていない |
| `burial_saturate_a2` | 40.0 | `Q_burial` が 1.0 になる ΔSASA（Å²）。**相対値ではなく絶対面積で測る。** 実測（クランビン ＋ ベンザミジン）で相対値は**順位を反転させた** — PHE13 は元の露出が 6.4 Å² しかなく、それを全部覆われて相対 1.0000 になる一方、**7 倍の 43.6 Å²** を覆われた ARG17 が 0.4265 になった。相対値が測っているのは**その残基の事前の埋没度**であって接触の広がりではない。既定 40 Å² はその実測の最大値に合わせた |
| `coord_tolerance_a` | 1.5 | 検索クエリと絵が使う許容半径。**測定ではなく宣言値**（点群が無いので `r68` が空）。共起の判定が使う既定値と同じにしてあり、2 か所で違う半径を使わない |

**合計を 1.0 にしてあるが検証しない**（`ranking` も検証していない。合計を変えれば
スコアの範囲も変わる、というだけである）。**相互作用種の事前重み付けは行わない** —
理由は `ranking` と同じで、疎水・芳香ファーマコフォアを自分で沈めてしまう。

### `retention` / `output` — ディスクと成果物

| 項目 | 既定 | 根拠 |
|---|---|---|
| `min_free_gb` | 20 | **各 MD ジョブの前に**検査する。4 ユーザ共有のファイルシステムでは書き込み中にディスクが消え得る |
| `max_project_gb` | 20 | 出力先の使用量と追加の見積もりを照合し、予算超過なら投入前に拒否する |
| `decimate_after_analysis` | false | 明示的に true とした新規 MD で、全行成功・keep=analysis・stride=1 の場合に限り保存済み軌道を 10 フレームごとに縮小する。記録と縮小版の検証後に原本を削除する。元の時間分解能で再解析するには MD の再実行が必要。再開や旧設定の読み出しでは新たに削除しない |
| `keep` | analysis | 明示時に完了行の保持レベルを適用する。all は全保存、analysis は再開用の全系状態を削除、results は軌道も削除する。CLI の --keep が優先 |
| `kagiana_top_k` | 4 | kagiana は**全点一致**を要求するので、クエリは上位 K 点のみ |
| `pymol_script` | true | 行数あたりの QC 価値が最も高い出力。座標系の取り違えを 10 秒で目視判定できる |
| `viewer_html` | true | 自己完結の 3D ビューア（1 枚の HTML）。**低分子のリガンドが映る唯一の出力** — 入力 PDB に低分子は存在しないので、PyMOL スクリプトには受容体しか出ない。構造も点も埋め込むので**ブラウザで開くだけ**（成果物を移しても動く）。3Dmol.js だけは表示時に CDN から読む |
| `lignetwork` | true | 低分子の 2D 相互作用図。**辺の太さが占有率**。PPI では出ない（LigNetwork はリガンドの分子を要求する）。**画像ではなく HTML** で、PNG はノートブックの `save_png()` セルからしか出ない（ProLIF のあの関数はブラウザにダウンロードさせる JavaScript で、CLI からは使えない） |
| `lignetwork_min_occupancy` | 0.1 | `n_runs_observed` の観測判定と同じ値で、「その run で見えた」と言える下限。下げると一過性の接触で図が埋まる。落とした行の数と理由は `report` の JSON 出力の `rows[].lignetwork[<ポーズ>].dropped` に残る。**閾値を上げて辺が 0 本になったら前回の図は消す**（古い条件の答えを `exports/` に残さない） |
