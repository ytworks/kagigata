# ライセンス

kagigata 自身は **Apache-2.0**（[LICENSE](../LICENSE)）。

**結論を先に書く: イメージは配布しない。成果物は `docker/` のビルド定義である。**
オーナーの判断で「公式 Docker というのは Dockerfile があれば十分」— 利用者は
`docker/Dockerfile` ＋ `conda-linux-64.lock` から自分でビルドする。レジストリに
イメージを置かない。

**これでライセンス上の論点が消える。** 配布しないので、LGPL も NVIDIA の
ライセンスも「配布」の要件を発動しない。下記は**将来公開する判断をするときに
読み直すため**に残す記録であって、いまの運用の制約ではない。
**公開を決定的に止めるのは NVIDIA のライセンスである**（再配布そのものが許されない）。
GPL は「止める」理由にはならないが、義務としては AmberTools に GPL-3.0-or-later が
あり、これは cuPotential を外しても残る。

## 計画の記述を訂正する（実測）

計画（`docs/plans/`）は「GPL の ProLIF/MDAnalysis」と書いていたが、**実測した
ライセンスは違った**:

| 依存 | 版 | ライセンス | 計画の記述 |
|---|---|---|---|
| ProLIF | 2.2.3 | **Apache-2.0** | 「GPL」→ **誤り** |
| MDAnalysis | 2.11.0 | **LGPL-3.0+** | 「GPL」→ **誤り**（LGPL は弱い） |
| mdtraj | 1.11.2 | LGPL-2.1+ | 言及なし |
| Meeko | 0.8.0 | LGPL-2.1 | 言及なし |
| gemmi | 0.7.5 | MPL-2.0 | 言及なし |
| **cuPotential**（nv-openmm-plugin） | 0.3.5 | **NVIDIA 独自（proprietary）** | 「NVIDIA Software License Agreement」→ 正しい |
| **AmberTools**（`antechamber` / `sqm` / `parmchk2`） | 24.8 | **GPL-3.0-or-later AND LGPL-3.0-or-later AND BSD-3-Clause AND MIT**（conda の申告） | 言及なし → **足した**。配位子の AM1-BCC 電荷を計算するのはこれで、**配位子の力場が OpenFF でも GAFF2 でも常用経路に入っている** |
| openmmforcefields（GAFF の ffxml を同梱） | 0.15.1 | MIT | 言及なし → **足した**。`gaff-2.2.20` のパラメータの出所 |
| openff-forcefields（OpenFF の offxml） | 2026.11.0 | **CC-BY-4.0** | 言及なし → **足した**。表示義務のある唯一の依存。既定の配位子力場 `openff-2.2.1` の出所 |
| RDKit / Vina / OpenMM / pdbfixer / openff-toolkit | — | BSD-3 / Apache-2.0 / MIT 系 | — |

**AmberTools の行が抜けていたのは、既定の力場とは無関係の見落ちである。** 電荷は
OpenFF 経路でも GAFF2 経路でも AmberTools の `sqm` が AM1-BCC で付ける（`openff-nagl`
は `am1bcc` を提供しない）。したがってこの依存は最初から常用経路にあった。
**どの構成物がどのライセンスに当たるかは、公開する判断をするときに確かめること** —
conda は混在を 1 つの文字列で申告するだけで、`sqm` と `antechamber` の別は言わない。

**結論は変わらないが、根拠が変わる。** LGPL は「改変して配布するならソースを出す」
「再リンクを許す」であって、未改変のライブラリを同梱するだけなら、ライセンス文と
ソースの入手方法を示せば足りる。公開を止める決定的な理由は**そちらではなく
cuPotential** である。

## cuPotential は再配布できない

イメージの `/licenses` にライセンス文を置いてある。要点:

```
Files: nv_openmm_plugin/lib/libcupo*.so* in the wheel and release-channel conda packages
These files are NVIDIA proprietary and are NOT covered by the Apache 2.0
license in LICENSE-apache.txt.
```

プラグインの一部（`libcupo*.so`）は **NVIDIA 独自で Apache-2.0 の対象外**。
したがって cuPotential を含むイメージを public に push することは、NVIDIA の
バイナリの再配布に当たる。**やらない。**

`--build-arg WITH_CUPOTENTIAL=0` で cuPotential を含まないイメージを作れる。
それでも LGPL（MDAnalysis / mdtraj / Meeko）の義務は残るので、公開するなら
ライセンス文の同梱と、対応するソースの入手方法の提示が要る。

**LGPL だけではない。** AmberTools 24.8 は **GPL-3.0-or-later を含む混在**を申告して
おり（上の表）、配位子の電荷付与がこれに依存している。GPL は LGPL より強い義務を課す
ので、`WITH_CUPOTENTIAL=0` のイメージを公開する判断をするなら、**どの構成物が GPL に
当たるかを先に確かめること**。配布しない以上いまは発動しないが、
「cuPotential を外せば LGPL の義務だけが残る」と読める記述だったので訂正する。

## いまの運用

| | 決定 |
|---|---|
| 配布形態 | **社内／自分用のみ**（オーナー確定事項） |
| イメージの配布 | **しない。** 成果物は `docker/Dockerfile` ＋ `docker/conda-linux-64.lock`（オーナー判断）。レジストリに push しない |
| イメージ内のライセンス文 | `/licenses`（cuPotential 同梱の `notices/` をコピーしている。GitHub から取らないのは、取得が失敗し得るうえ入れた版と文書がずれるため） |

**ビルド定義を成果物にしたぶん、ビルドが通ること自体が検査対象になる。**
CI の `image` ジョブが `WITH_CUPOTENTIAL=0` でビルドを確かめる（cuPotential は
チャネル外で取得に資格が要るため、CI では外す）。cuPotential 込みのビルドと
`doctor --require-cuda` はこの箱で手動。

イメージを配布する判断をするときは、この文書を読み直すこと。**とくに
cuPotential 入りのイメージは、private であっても置く先を選ぶこと。**

## 取り込んだコード

同一オーナーの兄弟プロダクトから取り込んだもの。**いずれも Apache-2.0 で、
kagigata と同一**なので取り込みに問題はない。帰属はモジュールの docstring に
残してある。

| 取り込み先 | 出所 | 何を取り込んだか |
|---|---|---|
| `src/kagigata/prep/orient.py` | cuFEP `src/cufep/prep/orient.py` | 膜の配向 2 手法（transfer energy / hydrophobic slab）と合意の判定。`memembed`（AmberTools の外部コマンド）は落とした |
| 環境の pin | cuFEP `docker/environment.yml` | この GPU・ドライバで実証済みの組み合わせを出発点にした（その後、CUDA の構成要素は実測で組み替えた。`docker/environment.yml` に経緯） |
| 規約 | ankyra（`SMILES` 列の綴り、エラーに対処法を付ける、部分失敗でも JSON の形は同一） | コードではなく規約として踏襲 |

## 第三者のライセンス文

イメージの `/licenses` に cuPotential のものが入る。他の依存は conda パッケージに
同梱されたライセンス文が `/opt/env` の各所に入っている（conda-forge の慣習）。
公開するなら、`THIRD_PARTY/` にまとめ直すこと。
