# kagigata

[![CI](https://github.com/ytworks/kagigata/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/kagigata/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

[English](README.md) | **日本語**

kagigata は、タンパク質–リガンド複合体で**どの相互作用が実際に効いているのか**を MD を流して
軌道から読み取り、その相互作用がリガンドに要求するファーマコフォアを報告する。種類と、
**入力 PDB の座標系での三次元位置**まで出る。出力は解釈の要る絵ではなく、そのまま使える
設計制約である。

名前は「鍵型」。結合サイトが欲しがっている鍵の型を取る、という意味。取った型で SMILES
ライブラリを探すのが対になるツール [kagiana](https://github.com/ytworks/kagiana)（鍵穴）で、
`kagigata report --query` が書く feature-point CSV はそちらの `pharm3d --pharmacophore` が
そのまま読む。

CLI は人間よりもプログラムが使うことを前提にしている。標準出力は1回の起動につき JSON
オブジェクト1個、それ以外はすべて標準エラー出力、終了コードは安定、対話的な問い返しは無く、
`schema` コマンドが契約そのものを出す。

> **検証状況。** 追加の対照 3 系は 100 ns の軌道 9 本を既定の 10 ps 間隔で保存した。
> 過去の PPI 5 系は 500 ps 保存で、うち 2 系の座標診断は RED だった。
> [検証の詳細](docs/validation.md)を参照。

## 何をするか

**低分子。** CSV の1行で受容体 PDB、リガンドの SMILES、ドッキングボックスを渡す。AutoDock
Vina でドッキングし、上位ポーズをクラスタリングして各 MD が本当に別の結合仮説を検証する
ようにし、それぞれ MD を流して、見えた相互作用を順位付けする。

**タンパク質間相互作用（PPI）。** CSV の1行で複合体 PDB と、どの鎖をリガンドとして見るかを
渡す。ポーズは1つなので MD から始まる。MD 以降はすべて共通である。

**スナップショット（MD なし）。** CSV の1行で複合体 —— あるいは受容体 ＋ 配置済みの配位子 ——
を渡し、シミュレーションは流さない。水素を足すだけで重原子は 1 原子も動かさず、その 1 構造を
1 フレームとして同じ尾部で読む。**GPU を使わず、1 行あたり数秒。** 大事なのは主張できない
ことで、占有率・信頼区間・寿命・再現性・ティア・`score` は**すべて空であり、空は
「測っていない」であって 0 ではない**。重要度は別の版定数を持つ幾何スコアから出し、
CSV のヘッダには別の但し書きが入る。

| モード | 必須列 | 任意列 |
|---|---|---|
| `--mode small-molecule` | `ID,PDB,SMILES,X,Y,Z,DX,DY,DZ` | `CHAIN,REF_LIGAND,COFACTOR,N_POSES,MD_NS,REPLICAS,NOTES` |
| `--mode ppi` | `ID,PDB,LIGAND_CHAINS` | `RECEPTOR_CHAINS,LIGAND_RESID_RANGE,COFACTOR,MD_NS,REPLICAS,NOTES` |
| `--mode snapshot` | `ID,PDB` ＋ `LIGAND_SDF` **か** `LIGAND_CHAINS` | `RECEPTOR_CHAINS,LIGAND_RESID_RANGE,COFACTOR,NOTES` |

`COFACTOR` の残基名は大文字・小文字を区別しない。鎖 ID は区別する。入力構造で指定した
金属は平衡化で位置拘束し、軌道に残す。溶媒化で加えた同名イオンは除く。
旧軌道から指定金属が抜けていても、調製済みの系に残っていれば元の `run` に
`--force-rerun md` を付けて再計算できる。低分子では対象ポーズの鎖指定も確認する。
調製済みの系に金属がない場合や、金属の単独鎖（例 `M`）が保存済みの
`docking.json` や `pose.json` の `receptor_chains` から抜けた場合は、
新しい出力先で調製からやり直す。

`--mode snapshot` は MD を流さないので MD 関係の列を 1 つも取らない —— `MD_NS` / `REPLICAS` /
`N_POSES` / `CHAIN` / `SMILES` は**無視せず拒否する**。`LIGAND_SDF`（入力 PDB の外にある配置済みの
配位子）と `LIGAND_CHAINS`（中にある鎖）の**ちょうど一方**が要る。

`X,Y,Z` はドッキングボックスの中心、`DX,DY,DZ` は辺の長さで、単位は Å。`--mode` は常に必須で、
**ヘッダから推測しない**。`kagigata validate` は CSV の問題を1回の走査で全部報告し、計算も
書き込みも一切しない。

## 導入

- Linux、NVIDIA GPU、ピンした CUDA ランタイムに足るドライバ
- [micromamba](https://mamba.readthedocs.io/) または Docker

```bash
micromamba create -y -n kagigata -f docker/conda-linux-64.lock
micromamba run -n kagigata python -m pip install --no-deps -e .
micromamba run -n kagigata kagigata doctor --require-cuda --gpu-ids 0,1
```

**`environment.yml` からではなく、コミットしたロックから作ること。** 解き直すと版が動くし、
ここでは CUDA の構成要素を**意図的に別々の版に**ピンしている — どちらかに揃えると stock
OpenMM と cuPotential プラグインのどちらかが壊れる（経緯は `docker/environment.yml`、
切り分けの表は `src/kagigata/_cuda_probe.py`）。**PyPI のパッケージは無い**: 科学スタック
（OpenMM, RDKit, ProLIF, MDAnalysis, AutoDock Vina, Meeko, OpenFF, AmberTools）は OpenMM に
CUDA 対応の wheel が無いため conda-forge から入り、pip でやるのはその環境の上に
`pip install --no-deps -e .` を当てることだけである。

```bash
docker build -t kagigata:dev -f docker/Dockerfile .
scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda --gpu-ids 0,1
```

`--gpus` に渡すのは**ホストの** GPU 番号で、`--gpus '"device=6,7"'` で起動したコンテナの中では
その2枚は 0 と 1 に振り直される。`--gpu-ids` に渡すのは後者である。番号が内と外で別の意味を
持つので、kagigata は GPU の同一性を常に UUID で記録する。**イメージは公開していない** —
自分でビルドする。

## クイックスタート

**CSV の1行がリガンド1個。** 普通はこれだけで、複数行はバッチ用。

```csv
ID,PDB,SMILES,X,Y,Z,DX,DY,DZ
tryp1,receptor.pdb,NC(=[NH2+])c1ccccc1,-1.76,14.46,16.92,20,20,20
```

```bash
# 着手前にコストを見る。書くのは plan.json だけ
scripts/in_docker.sh --gpus 6,7 kagigata run --mode small-molecule \
  --input my_input.csv --output runs/tryp --gpu-ids 0,1 --dry-run
#   → 4 ジョブ / 400 ns / 1.5 h / ディスク 0.22 GB
#      （既定は上位4ポーズ × 各1レプリカ × 100 ns。stock OpenMM なら 4.4 h）

# 流す
scripts/in_docker.sh --gpus 6,7 kagigata run --mode small-molecule \
  --input my_input.csv --output runs/tryp --gpu-ids 0,1

kagigata status --output runs/tryp     # 副作用なし。進捗と ETA
```

`resources.gpu_ids` には**既定値が無く**、指定せずに `run` すると拒否される。`0,1` のような
もっともらしい既定は、マシン上の他のジョブと衝突するからである。他ジョブが使っている GPU は
相手の PID を名指しして拒否する。`--allow-busy-gpus` で上書きできるが、上書きしたことは run の
マニフェストに残る。空いている GPU は `kagigata doctor` が一覧する。

`examples/` の CSV はほとんどが `MD_NS` と `REPLICAS` を上書きして検証を短く回すようにして
あるので、そのまま流すと既定より小さい計算になる — `--dry-run` の数字で確かめること。
埋まっている列と矛盾するフラグは、黙って解決せずに拒否する。

**SMILES は pH 7.4 のプロトン化形で渡すこと。** 上の例の `[NH2+]` を中性形にすると、Asp189 との
塩橋が塩橋ではなく水素結合として出る。プロトン化状態は結果ではなく仮定である
（[`docs/protocol.md`](docs/protocol.md)）。

## 出力

成果物は各入力行の `runs/tryp/rows/<ID>/exports/` に保存する。
`pharmacophores.csv` は接触・サブサイトごとに 1 行、全 120 列。MD では `rank` 順、
スナップショットでは `snapshot_rank` 順で、候補は主の行に続く。
`flags` は JSON 配列、`occupancy_per_run` は MD では JSON オブジェクトで、スナップショットでは空欄。

```text
# kagigata pharmacophores.csv
# analysis_version=46 ranking_version=4
# coord_frame=input_pdb
```

- タンパク質側の残基番号・残基の種類・関与する原子
- 相互作用の種類と、幾何が変わる場合はその下位種（face-to-face と edge-to-face の
  スタッキングは環の置き方が違う）
- **リガンドが提供すべきファーマコフォア** — `pharmacophore_type`。RDKit の feature family
  （`Donor`, `Acceptor`, `Aromatic`, `Hydrophobe`, `LumpedHydrophobe`, `PosIonizable`,
  `NegIonizable`, `ZnBinder`）なので、行がそのまま kagiana に渡る。環や脂肪鎖との疎水接触は
  `LumpedHydrophobe`（fdef が基全体に与える族）で出すので、点は基そのものの中心になり、
  そのフレームで偶然触れた原子の間を移動しない
- **どこにあるべきか** — 入力 PDB 座標系での `x, y, z`、許容半径 `r68`、ばらつき、定義できる
  場合は方向ベクトル（環の法線、水素結合のベクトル）、そしてその座標系をどれだけ復元できたかを
  示す `local_frame_rmsd` と `frame_verdict`
- **順位付けに使った全指標** — ブロックブートストラップの下限付き `occupancy`
  （`occupancy_ci95_lo`・`n_eff`）、ポーズ間とレプリカ間の `reproducibility`、Kaplan–Meier の
  寿命、幾何の品質、位置の収束度、スコアの5成分、そして近傍の His や Asp を仮定した場合に
  立つ `ambiguous_protonation_nearby`

併せて出るもの: `provenance.json`（版数・シード・全カットオフ・スコア式）、
`pharmacophores.pml`（入力 PDB にファーマコフォアを置く PyMOL スクリプト。座標がポケットに
落ちていることを確かめる最短の方法）、`pharmacophores.html`、`kagiana_query.csv` と
`query_map.csv`。`kagiana_query.csv` は `feature_type,X,Y,Z` の 4 列で、
対応表には元の接触と許容半径（Å）、測定できた方向を記録する。
`frames.parquet` は接触の記録であり、検出のやり直しには元の軌道を使う。

### 目で見る

**`pharmacophores.html` はダブルクリックで開く1枚のファイル。** 標的・リガンド・抽出した全
ファーマコフォアを 3D に重ねる。**低分子のリガンドが映る唯一の出力**でもある — ドッキングした
リガンドは入力 PDB に存在しないので、`.pml` には受容体しか出ない。構造も点も埋め込むので
`exports/` を移しても送っても動き、CDN から読むのは 3Dmol.js だけである。読むためではなく
操作するために作ってあり、結合モードを選び、ティアと族を切り替え、占有率の下限をつまみで
動かし、表を並べ替えて行をたどれる。`frame_verdict` は最上段の帯なので、RED の run は何を
読む前にそう言う。低分子では LigPlot 風の 2D 図（ProLIF の `LigNetwork`）も入り、残基・相互作用・表示するリガンド原子または環ごとに辺をまとめる。
MD の太さは実測または推定した占有率で決め、スナップショットでは一定とする。

どちらも `run` が書き、終わった run にも軌道を読み直さずに後から足せる:

```bash
kagigata report --output runs/tryp --viewer --lignetwork
```

### 順位付けが主張できること、できないこと

スコアが順位付けるのは、**シミュレーション中でその接触がどれだけ持続的・再現的か**である。
これは重要性の代理指標であって、結合自由エネルギーへの寄与の測定ではない。エネルギー項は
一切入っておらず、MM-GBSA はスコープ外である。埋没した荷電相互作用が占有率 60% でも、占有率
95% の疎水接触より重要なことは普通にある。固定電荷力場は π スタッキングとカチオン–π を
系統的に過小安定化し、塩橋を過大安定化するので、**種をまたいだ順位付けは科学的に支持
できない** — だから出力はティアと種内順位を主に置き、全ての入力指標を独立した列として出し、
式にバージョンを付けている。**列こそが成果物で、複合スコアは利便性である。**

## 検証

既定の 10 ps 保存で、陽性対照のトリプシンは pose_0 で Asp189 の塩橋が 1 位
（`core`、占有率 1.000、95% 信頼下限 0.741134）。検索点から Asp189 OD1 まで 2.89 Å。
中性のベンズアミドは 4 ポーズとも同じ塩橋が出なかった。PPI 陰性対照は主の 53 行で
`core` が 0 件だった。各ポーズ 100 ns × 1 本で測定した。[実測値と留意点](docs/validation.md#controls-10ps)を参照。

過去の PPI 5 系は各 100 ns・1 レプリカ・**500 ps 保存**（200 フレーム、既定の 50 倍の間隔）。
当時の判定は既知の接触を回収できたかを調べたもの。現行の判定では化学種と 3D 幾何も照合する。
当時の集計には GIPR の Gln19 の実測値がない。10 ps 間隔の追加対照は[検証手順](docs/validation.md)に記載した。

| 系 | 既知の正解 | 実測 | `frame_verdict` |
|---|---|---|---|
| barnase–barstar | Asp39 ↔ Arg83 | **rank 1 `core`**、`Anionic`、占有率 1.00 | AMBER（1.14 Å） |
| グリコフォリン A（膜） | Ile76 ↔ Ile76 | **rank 2 `core`**、`Hydrophobic`、0.80 | AMBER（1.24 Å） |
| 7JQD（PAC1R） | Phe7 / Trp35 / Arg8 | **rank 1 / 3 / 4 `core`**、1.00 / 1.00 / 0.93 | AMBER（1.72 Å） |
| GLP-1R ＋ チルゼパチド | Arg190 ↔ Glu3 | **rank 1 `core`**、占有率 1.00 | RED（3.33 Å） |
| GIPR ＋ チルゼパチド | Tyr145 ↔ Glu3、Tyr141 ↔ Phe6 | **rank 2 / 5 `core`**、0.995 / 0.98 | RED（2.35 Å） |

回収できなかったものもここに書く: グリコフォリン A の2番目の接触（Ile91 ↔ Ile91）は 100 ns では
続かず、7JQD の結晶由来の Asp12 水素結合は 10% しか成立せず `marginal` に落ちた。GPCR の 2 系が
RED なのは 100 ns の間にペプチドと受容体の相対配置が動くためで、占有率・寿命・再現性は MD 自身の
座標系で測るので**順位には影響しないが、書き出した座標はその分ずれている**。1 レプリカなので
`reproducibility` は時間ブロック代用になり、`sigma_between_run` は空である。スループットは
49k 原子で cuPotential が 3300 ns/day、stock OpenMM が 1139 ns/day、ポテンシャルエネルギーは
0.01% 以内で一致した。

## CLI

グローバルオプションは**サブコマンドの前**に置く。後ろに置くと click が exit 2 で拒否する。

```text
kagigata [--format json|text] [--progress none|jsonl|text] [--debug] [--no-color] <command>

  doctor     実行環境を検査する: UUID 付きの GPU 一覧、実物の OpenMM CUDA コンテキスト、モジュール、ディスク
  validate   入力 CSV を検査する。計算は一切せず、何も書かない
  run        ワークフローを走らせる        [--gpu-ids は必須で既定値が無い]
  status     run の現状を返す。何も書かず、ロックも取らないので走行中に叩いてよい
  inspect    出た結果の内訳（ティア・相互作用の種類・空の列）
  analyze    ディスクにある軌道から、MD をやり直さずに解析をやり直す
  rank       MD を再計算せずに順位を付け直す。--weights でスコアの5つの重みを上書きする
  report     副産物だけを書き直す: --pymol, --query, --viewer, --lignetwork
  gc         中間生成物を消す。出力 CSV と副産物には触らない
  cancel     走っている run に中断を要求する（SIGINT を送る）。何度呼んでもよい
  stage      1 ステージだけを走らせる（例: MD ジョブ1本。スーパーバイザが呼ぶのもこれ）
  schema     契約そのものを JSON Schema で出す。--list で何が出せるかを一覧する
  version    版を機械可読に出す
```

終了コード: `0` 成功、`1` 想定外または全滅、`2` 引数または入力の誤り（**何も計算せず何も
書いていない**）、`3` 部分成功（結果は書かれた。`n_failed` を読む）、`4` 実行環境の不足、
`5` 資源の拒否、`6` run ディレクトリの衝突、`7` 科学的に空、`130` 中断（再開可能）。
`kagigata schema errors` が各コードの意味を出す。**JSON の形は成功時と部分失敗時で同一**
なので、パーサは1つで足りる。

**強制再実行の中断から再開するには**、同じ入力・設定・対象行で
`--force-rerun md` と `--no-resume` を外して `run` を実行する。
退避待ちの行で再解析や掃除が終了コード 6 になった場合も、先に再開する。
本数を減らしたとき、対象外の旧レプリカは出力先直下の `previous.*/rows/` に残る。
旧版で未着手行に退避指示が記録されなかった場合は、`status` と実行記録を確認し、
未着手と確認できた行だけを `--rows ID --force-rerun md` で再計算する。

## 文書

**下記の文書は日本語で書かれている。** 英語の入口はこの README の英語版と `CONTRIBUTING.md`。

- [`docs/protocol.md`](docs/protocol.md) — 手法と、スコアが主張できること・できないこと
- [`docs/configuration.md`](docs/configuration.md) — 全設定とその根拠。既定値ブロックを
  コードと byte 一致させる単体テストが付いている
- [`docs/validation.md`](docs/validation.md) — 検証系、その期待値、そして各系が見つけた
  バグ
- [`docs/LICENSING.md`](docs/LICENSING.md) — 依存のライセンス
- `PROGRESS.md` — 何をどう変えたかの記録

## 開発

すべて公式イメージの中で走らせる。数値を決める版が、ピンしたものに揃うようにするため。
ハウスルール・テスト方針・CI が強制する構造の規約は
[`CONTRIBUTING.md`](CONTRIBUTING.md)（英語）と [`CONTRIBUTING.ja.md`](CONTRIBUTING.ja.md) にある。

```bash
scripts/in_docker.sh python -m pytest -q          # tests/unit。GPU 不要
scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q
scripts/lint.sh
```

## ライセンス

Apache-2.0。[LICENSE](LICENSE) を参照。
