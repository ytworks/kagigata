# kagigata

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
`schema` コマンドが契約そのものを出すのでこのファイルを読まずに使える。

> **状態: M0。** 環境・CLI の骨格・`doctor` は完成し、実機で検証済み。製品本体（入力検証・
> ドッキング・MD・フィンガープリント・順位付け・出力）はまだ書いていない。
> [検証状況](#検証状況) と `PROGRESS.md` を参照。

## 2つのユースケース

**低分子。** CSV で受容体 PDB、リガンドの SMILES、ドッキングボックスを渡す
（`ID,PDB,SMILES,X,Y,Z,DX,DY,DZ`）。AutoDock Vina でドッキングし、上位ポーズを
クラスタリングして各 MD が本当に別の結合仮説を検証するようにし、それぞれ MD を流して、
見えた相互作用を順位付けする。

**タンパク質間相互作用（PPI）。** CSV で複合体 PDB と、どの鎖をリガンドとして見るかを渡す
（`ID,PDB,LIGAND_CHAINS`）。ポーズは1つなので MD から始まる。MD 以降は低分子経路と共通。

**スナップショット（MD なし）。** CSV で複合体を渡し、シミュレーションは流さない。
投入した構造 1 つをそのまま解析する（複合体なら `ID,PDB,LIGAND_CHAINS`、受容体 ＋ 配置済みの
配位子なら `ID,PDB,LIGAND_SDF`）。水素を足すだけで重原子は 1 原子も動かさず、その 1 枚を
同じ尾部で読む。**GPU を使わず、1 行あたり数秒。** 大事なのはできないことで、占有率・
信頼区間・寿命・再現性・ティア・`score` は**すべて空になり、空は「測っていない」であって
0 ではない**。重要度は別の版定数を持つ幾何スコアから出し、出力 CSV のヘッダには別の
但し書きが入る。

## 1本流す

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
#     （既定は上位4ポーズ × 各1レプリカ × 100 ns。stock OpenMM なら 4.4 h）

# 流す
scripts/in_docker.sh --gpus 6,7 kagigata run --mode small-molecule \
  --input my_input.csv --output runs/tryp --gpu-ids 0,1

kagigata status --output runs/tryp     # 副作用なし。進捗と ETA
```

成果物は**行ごと**に `runs/tryp/rows/<ID>/exports/` へ出る:
`pharmacophores.csv`（相互作用1件＝1行）、`pharmacophores.pml`、`pharmacophores.html`、
`kagiana_query.csv`、`query_map.csv`（検索点から元の接触・残基・構成原子へ戻る対応表）。
**座標は入力 PDB の座標系**なので、`.pml` を入力 PDB に重ねれば10秒で目視確認できる。

`examples/` の CSV はほとんどが `MD_NS` と `REPLICAS` を上書きして短くしてある（検証を速く
回すため）。そのまま流すと既定より小さい計算になるので、`--dry-run` の数字で確かめること。
新しい 2 系（`glp1r_tirzepatide`・`gipr_tirzepatide`）は両列を空にしてあり既定
（100 ns）で走るので、短くするときは `--ns` を渡す。埋まっている列と矛盾するフラグは
黙って解決せずに拒否する。

**SMILES は pH 7.4 のプロトン化形で渡すこと。** 上の例の `[NH2+]` を中性形にすると、
Asp189 との塩橋が塩橋ではなく H 結合として出る（プロトン化状態は結果ではなく仮定である。
`docs/protocol.md`）。

## 出力

重要な相互作用1件につき1行。ティア順、次にスコア順:

- タンパク質側の残基番号・残基の種類・関与する原子
- 相互作用の種類と、幾何が変わる場合はその下位種（face-to-face と edge-to-face の
  スタッキングは環の置き方が違うので、潰すと設計指示が失われる）
- **リガンドが提供すべきファーマコフォア** — RDKit の feature family 名
  （`Donor`, `Acceptor`, `Aromatic`, `Hydrophobe`, `LumpedHydrophobe`, `PosIonizable`,
  `NegIonizable`, `ZnBinder`）で表すので、行がそのまま kagiana に渡る。環や脂肪鎖との
  疎水接触は、fdef が基全体に与える族 `LumpedHydrophobe` で出す — 点が基そのものの
  中心になり、そのフレームで偶然触れた原子の間を移動しない
- **どこにあるべきか**: 入力 PDB 座標系での `x, y, z`、許容半径、ばらつき、そして定義できる
  場合は方向ベクトル（環の法線、H 結合のベクトル）
- **順位付けに使った全指標**: ブロックブートストラップの信頼区間付き占有率、ポーズ間・
  レプリカ間の再現性、Kaplan–Meier の寿命、幾何の品質、位置の収束度、そして各 run の前半と
  後半を比べる収束チェック

併せて出るもの: `provenance.json`（版数・シード・全カットオフ・スコア式）、
`pharmacophores.pml`（入力 PDB にファーマコフォアを置く PyMOL スクリプト。座標がポケットに
落ちていることを確かめる最短の方法）、`kagiana_query.csv`、そして `frames.parquet`
（MD を流し直さずに全統計を再計算できる）。

### 目で見る

**`pharmacophores.html` はダブルクリックで開く 1 枚のファイル。** 標的・リガンド・
**抽出した全ファーマコフォア**を 3D に重ね、フィーチャの族で色分けする。
**低分子のリガンドが映る唯一の出力**でもある — ドッキングしたリガンドは入力 PDB に
存在しないので、`.pml` には受容体しか出ない。構造も点もページに埋め込むので、
`exports/` を**移しても送っても動く**（`reference_pdb` 列は相対パスで、作業
ディレクトリに依るためである）。入れるものは無い。3Dmol.js だけを表示時に CDN から
読み、それが読めなければ空の枠ではなくそう書く。

**読むためではなく操作するために作ってある。** 結合モードを選び、ティアと種を
切り替え、占有率の下限をつまみで動かし、別の座標定義や一度も成立しなかった候補を
出したり隠したりできる。下の表はどの列でも並べ替えられ、行を押すとその点に寄って
ラベルが付く。`frame_verdict` は最上段の帯なので、RED の run は何を読む前に
「座標を信用するな」と言う。3D には**「PNG で保存」のボタン**がある。

低分子では、同じページに LigPlot 風の 2D 相互作用図（ProLIF の `LigNetwork`）も入る。
**辺 1 本が出力 CSV の主の行 1 行で、太さが占有率**である。`lignetwork.pose_<n>.html`
としてページの隣にも書く。何であって何でないかに注意: `LigNetwork` が作るのは
**画像ではなく対話的な HTML** で、開くときに vis-network を CDN から読む。ProLIF の
`save_png()` はノートブックの中でしか効かないので、この図をファイルで欲しいときは
右クリックして保存する。残基ラベルは ProLIF に任せずこちらで組む。あちらの経路は
部分集合トポロジから読むので、**挿入コードが落ち、負の残基番号が 9999 になる**
ためである。

どちらも `run` が書き、既存の run にも後から足せる（軌道を読み直さない）:

```bash
kagigata report --output runs/tryp --viewer --lignetwork
```

### 順位付けが主張できること、できないこと

スコアが順位付けるのは、**シミュレーション中でその接触がどれだけ持続的・再現的か**である。
これは重要性の代理指標であって、結合自由エネルギーへの寄与の測定ではない。エネルギー項は
一切入っていない。埋没した荷電相互作用が占有率 60% でも、占有率 95% の疎水接触より重要な
ことは普通にある。固定電荷力場は π スタッキングとカチオン–π を系統的に過小安定化し、塩橋を
過大安定化するので、**種をまたいだ順位付けは科学的に支持できない**。だから出力はティアと
種内順位を主に置き、全ての入力指標を独立した列として出し、式にバージョンを付けている。
**列こそが成果物で、複合値は利便性**と考えること。

## 必要なもの

- Linux、NVIDIA GPU、ピンした CUDA ランタイムに足るドライバ
- [micromamba](https://mamba.readthedocs.io/) または Docker

科学スタック（OpenMM, RDKit, ProLIF, MDAnalysis, AutoDock Vina, Meeko, OpenFF）は
conda-forge から入る。OpenMM に CUDA 対応の wheel が無いため、PyPI だけでは入らない。

## 導入

```bash
micromamba create -y -n kagigata -f docker/conda-linux-64.lock
micromamba run -n kagigata python -m pip install --no-deps -e .
micromamba run -n kagigata kagigata doctor --require-cuda --gpu-ids 6,7
```

`environment.yml` からではなく**コミットしたロックから**作ること。解き直すと版が動き、
`cuda-version` がドライバのサポート上限を超えると実際に壊れる（[検証状況](#検証状況)）。

Docker:

```bash
docker build -t kagigata:dev -f docker/Dockerfile .
scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda --gpu-ids 0,1
```

`--gpus '"device=6,7"'` で起動したコンテナの中では、その2枚は 0 と 1 に番号が振り直される。
だから中で渡す `--gpu-ids` は外とは違う。この読み替えが要るので、kagigata は GPU の同一性を
常に UUID で記録し、インデックスでは記録しない。

## GPU の選び方

`resources.gpu_ids` には**既定値が無く**、指定せずに `run` すると拒否される。`0,1` のような
もっともらしい既定は、マシン上の他のジョブと衝突する。空いている GPU は `doctor` が示す:

```bash
kagigata doctor --format json | jq '.checks[] | select(.name=="gpus") | .detail.suggested_gpu_ids'
```

他ジョブが使っている GPU は既定で拒否され、エラーにその相手の PID が入る。
`--allow-busy-gpus` で上書きできるが、上書きしたことは run のマニフェストに記録される。

## CLI

```
kagigata [--format json|text] [--progress none|jsonl|text] [--debug] [--no-color]
  doctor    [--require-cuda] [--gpu-ids IDS]
  schema    list | cli | errors | doctor | ...
  version
```

`run` / `validate` / `status` / `analyze` / `rank` / `report` / `gc` は予定。`PROGRESS.md` 参照。

終了コード: `0` 成功、`1` 想定外または全滅、`2` 引数または入力の誤り（**何も計算せず何も
書いていない**）、`3` 部分成功（結果は書かれた。`n_failed` を読む）、`4` 実行環境の不足、
`5` 資源の拒否、`6` run ディレクトリの衝突、`7` 科学的に空、`130` 中断（再開可能）。
`kagigata schema errors` が各コードの意味付きで表を出す。

**JSON の形は成功時と部分失敗時で同一**なので、パーサは1つで足りる。

## 開発

すべて公式イメージの中で走らせる（`scripts/in_docker.sh`）。数値を決める版が、ピンしたものに
揃うようにするため。

```bash
scripts/in_docker.sh python -m pytest -q          # tests/unit。CPU のみ、MD を流さない
scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q
scripts/lint.sh
```

`tests/unit` は GPU の無いマシンで通り、MD を一切流さない。CI が回すのはこれ。
ハウスルールとテスト方針は `CLAUDE.md` にある。

## 検証状況

書いただけのものと、実際に走らせたものの区別:

| 対象 | 状態 |
|---|---|
| CLI の契約（標準出力の純度、終了コード、`schema`） | **検証済み。** `tests/unit` 482 件が CPU のみで 33 秒で通る |
| GPU プールの解決、`CUDA_VISIBLE_DEVICES` の意味論 | 合成したマシン構成に対して検査済み |
| CUDA 上の OpenMM（sm_120, driver 595.99.02） | **検証済み: 10 ステップ積分、エネルギー有限** |
| cuPotential バックエンド | **検証済み: stock の 2.9 倍、エネルギーは 0.01% 以内で一致** |
| MD のスループット | **実測: 3300 ns/day（cuPotential）/ 1139（stock）、49k 原子** |
| ProLIF のドナー／アクセプタ規約と原子番号体系 | **ProLIF 2.2.3 に対して検証済み** |
| Vina 1.2.7 の Python バインディング | **実走で検証済み**（受容体＋ボックス単位でマップ再利用） |
| Docker イメージ | **ビルドして全ての開発・検証をその中で走らせた。** 成果物は `docker/Dockerfile` ＋ `conda-linux-64.lock` で、イメージは配布しない（`docs/LICENSING.md`） |
| 膜オプション（脂質二重膜） | **実走で検証済み**（グリコフォリン A 二量体） |
| ドッキング・MD・フィンガープリント・順位付け・出力 | **両経路が端から端まで実走。** 検証系 5 件で既知の答えを復元（`docs/validation.md`） |

import 検査では現れない種類の発見が2件あり、繰り返す価値がある。

**健全性の検査は、本番と同じ規模でやらなければ検査になっていない。** `import openmm` は
成功するのにコンテキスト作成が `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` で落ちる、という
問題を三度診断した。`doctor` は最初から「実際にコンテキストを作って 10 ステップ積分する」
設計だったが、**その系が 64 原子・箱 4 nm で小さすぎた。** OpenMM は箱と原子数が小さいと
近傍リストの kernel を作らず、NVRTC をほとんど通らない（実測: 同じ 64 原子でも箱を 8 nm に
すると落ちる）。探針が通ったので環境は健全だと判断し、**誤った CUDA の pin を 2 回
コミットした。** 探針を実 MD と同じ規模（3,000 原子・箱 8 nm）に直し、見逃した構成で
実際に落ちることを確認してある。

結論として、**CUDA の構成要素は版を分けて入れる**: `cuda-nvrtc` はドライバに合わせて 13.2、
`libcufft` 12.4 と `libnvjitlink` 13.4 は cuPotential の要求。どちらかに揃えると片方が
壊れる（全て 13.2 で cuPotential が入らず、全て 13.4 で stock OpenMM が落ちる）。
経緯は `docker/environment.yml` に、切り分けの表は `src/kagigata/_cuda_probe.py` にある。

**cuPotential はこの箱で stock OpenMM の 2.9 倍だった。** 49k 原子系で 3300 対 1139 ns/day、
ポテンシャルエネルギーは 0.01% 以内で一致。MD の既定バックエンドにしており、プラグインが
無い環境では stock に落ちる。conda-forge には無く NVIDIA の GitHub リリースから入るので、
Dockerfile で版と SHA256 を固定している。

**ProLIF は相互作用をリガンド側の視点で命名する。** `HBDonor` はリガンドがドナーという意味。
`HBDonor` ではリガンド側の原子が2つ返る（ドナー重原子とその水素）ので、ファーマコフォアの点は
重原子でなければならない。重心を取ると水素側へ 0.3 Å 超ずれる。
`tests/unit/test_prolif_conventions.py` がこの2つを ProLIF の版に対して固定している。

## ライセンス

Apache-2.0。[LICENSE](LICENSE) を参照。

kagigata は社内利用で、**イメージは配布しない** — 成果物は `docker/` のビルド定義であり、
利用者が自分でビルドする。これで「配布」の論点が消える。

配布する判断をするときは、先に `docs/LICENSING.md` を読むこと。実測したライセンスは
思い込みと違っていた: ProLIF 2.2.3 は **Apache-2.0**、MDAnalysis 2.11 は **LGPL-3.0+** で、
どちらも GPL ではない。効くのは **cuPotential** で、`libcupo*.so` が NVIDIA 独自で
再配布できない。`--build-arg WITH_CUPOTENTIAL=0` でそれを含まないイメージが作れる。
