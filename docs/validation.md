# 検証

実際に流して確かめたこと。**数字は全て実測で、推定値は「推定」と書く。**

機械で回る検証は `tests/` にある。ここに書くのは**実 GPU・実構造で流した結果**で、
再現するコマンドを各節に付けた。

> **2026-12-01 の注意（既存の系の結果の読み方）。** 鎖の切断を跨いでペプチド結合が
> 捏造される欠陥（下記「新しい標的 3 系」の節）を直す前に出した結果が、下の
> 既存系のうち 2 件に含まれている:
>
> - **barnase–barstar** — リガンド鎖（barstar、鎖 D）の **THR63 と GLY66 の間に
>   4.84 Å の切断**があり、修造結合で縫い合わされていた。切断端はリガンド自身なので、
>   修正後は中性キャップ（ACE / NME）が付く
> - **CDK2 + スタウロスポリン** — 受容体に **9.20 Å と 16.27 Å の切断**が 2 件
>   （どちらも箱の中心から 10 Å 超なので、修正後は荷電末端）
>
> どちらもオーナー判断で**通し直す**。トリプシン・MDM2–p53・グリコフォリン A・
> 陰性対照には切断が無いので影響しない（全フィクスチャを走査して確認した）。
>
> **barnase の再走の結果（2 ns × 3 レプリカ、修正後）。** 切断は検出され、
> リガンド鎖の内部に中性キャップが置かれた（`D:NME90` / `D:ACE91`、最接近
> 3.15 Å）。**既知のホットスポットは保たれている**:
>
> | | 実測（修正後） |
> |---|---|
> | barstar Asp39 ↔ barnase Arg87 | rank 1、`Anionic`、占有率 **1.0** |
> | barstar Asp39 ↔ barnase Arg83 | rank 2、`Anionic`、占有率 **1.0** |
> | barstar Asp39 ↔ barnase Lys27 | rank 3、`Anionic`、占有率 **0.998** |
> | `frame_verdict` | AMBER（修正前と同じ。下の barnase の節に読み方） |
> | 切断端（THR63 / GLY66）の接触 | **0 行** — あの領域は界面に無い |
>
> `core` が 0 件なのは解析版が進んで CI の条件（`min_runs_for_between_run_ci` と
> `min_n_eff_for_ci`）が厳しくなったためで、2 ns × 3 レプリカでは満たせない。
> 旧記録の「core 8 件」は**その条件が入る前**の数字である。回収できているかは
> 占有率と順位で見る（上の表）。
>
> **グリコフォリン A（膜経路）も通し直した**（0.05 ns × 2、修正後）: 7 行・
> 検索点 4 点、1 位 LEU75↔ILE76（1.0）、3 位 ILE76↔LEU75（0.8）、
> 5 位 ILE76↔ILE76（0.5）。既知の二量体界面の残基対は同じ。

## 陽性対照 1: トリプシン + ベンザミジン（S1 の塩橋）

計画 §14 の「最初の受け入れ系」。**S1 ポケットの底の Asp189 とベンザミジンの
アミジニウムの塩橋**が出るかを見る。

```bash
scripts/in_docker.sh --gpus 6,7 kagigata --format json \
  run --mode small-molecule --input examples/trypsin/input.csv \
  --output runs/trypsin --gpu-ids 0,1
```

入力は 3PTB（ウシ β-トリプシン）の鎖 A、ボックスは結晶リガンド BEN の重心に
20 Å、SMILES は **pH 7.4 のプロトン化形** `NC(=[NH2+])c1ccccc1`、2 ns × 3 レプリカ。

### 結果（回収した）

| | |
|---|---|
| ドッキング | 14 ポーズ、最良 −6.07 kcal/mol。2.0 Å RMSD クラスタで 5 個を選択（束の大きさ [2,2,1,2,1] — **実際に重複を畳んだ**） |
| 出力 | 109 行、core 14 / supporting 17 / marginal 78、結合モード 4 |
| **塩橋** | **`Cationic` / `PosIonizable` が ASP189 に出た。** pose_3 で **core ティア**（占有率 0.997、CI 下限 0.992、r68 0.60 Å） |
| S1 の他の残基 | Gly219（0.97）、Ser190（0.87）、Cys220（0.90）、Gln192（0.83）がいずれも core。**すべて S1 ポケットの構成残基** |

直接の検出も確かめた（1 フレーム）: `Cationic` が ASP189 と **2.76 / 3.10 / 2.89 Å** で
3 件。教科書的な塩橋の距離である。

### この系が見つけた 3 つのバグ

**検証の価値はここにある。** 合成フィクスチャでは出ず、実構造で初めて出た。

1. **低分子の化学が解析で失われていた。** 解析は軌道のトポロジ（PDB）から RDKit に
   分子を作らせるが、`LIG` は残基テンプレートに無いので距離だけの単結合で組まれる。
   実測でベンザミジン（`NC(=[NH2+])c1ccccc1`）が **`NC(N)C1CCCCC1`** になった —
   **電荷も芳香性も二重結合も失われる**。その状態では `Cationic` / `Anionic` /
   `CationPi` / `PiStacking` と、対応する `PosIonizable` / `NegIonizable` /
   `Aromatic` が原理的に検出されない。系の組み立て時に SDF で化学を残し、解析が
   それを使うようにした（出力 60 → 149 行）。

2. **タンパク質側のカルボキシラートも中性だった。** PDB は形式電荷を持たないので、
   RDKit が価を満たすために暗黙の水素を足す（実測で `ASP189 OD2` に暗黙 H 1）。
   pH 7.4 でカルボキシラートであるべき側鎖が中性のカルボン酸になり、**塩橋が
   成立しない**。明示的な水素の数から形式電荷を付けるようにした
   （`analysis/charges.py`）。これで `Cationic` が出た。

3. **プロトン化は仮定である、を身をもって確かめた。** 最初に中性の SMILES
   （`NC(=N)c1ccccc1`）で流したら、Asp189 は `HBDonor` としてしか出なかった。
   **プロダクトは電荷を勝手に作らなかった** — 設計どおり（`docs/protocol.md`:
   「プロトン化状態は与えられた SMILES が決める」）。入力が間違っていたのであって
   コードは正しかった。この挙動は `ambiguous_protonation_nearby` 列の存在理由その
   ものである。

### 正直に書いておくこと

占有率 1.000 の行が `core` ではなく `supporting` に留まっている。`core` は
`occupancy_ci95_lo >= 0.5` を要求し、`n_eff < 10` では CI を出さないためである。
**完璧に成立していても有効サンプルが足りなければ格上げしない**、という設計が
効いている（偽の精度を出さない）。2 ns × 3 レプリカはそういう長さである。

## 陽性対照 2: グリコフォリン A の膜貫通二量体（膜経路）

```bash
scripts/in_docker.sh --gpus 6,7 kagigata --format json \
  run --mode ppi --input examples/membrane/input.csv \
  --config examples/membrane/config.yaml --output runs/membrane --gpu-ids 0,1
```

1AFO（NMR、model 1）の鎖 A/B、`membrane.enabled: true`、POPC。35,208 原子。

| | |
|---|---|
| 配向 | 2 手法（transfer energy / hydrophobic slab）が一致。厚み 2.4 nm |
| 配向の検算 | **膜の中の残基は 84% が疎水性、膜の外は 40%** — 膜貫通ヘリックスとして正しい |
| 膜 | POPC 108 残基、`spans_membrane: True`（疎水コアの上下に 1.28 / 2.17 nm 出ている） |
| 結果 | 順位 6 件、core 2。**1 位 ILE76.A ↔ ILE76.B、2 位 ILE76.A ↔ LEU75.B、5 位 ILE91.A ↔ ILE91.B** |

**ILE76 / LEU75 / ILE91 はグリコフォリン A の二量体界面として知られる疎水面**で、
上位がそこに来ている。全て `Hydrophobic` なのも、疎水的なヘリックス間界面として正しい。

### この系が見つけたバグ

**PBC 修正が未実装だった**（計画 §2 の項目 1）。OpenMM は分子ごとに箱へ畳むので、
共有結合で繋がっていない 2 本の鎖は別の周期イメージに置かれる。実測:

    トポロジ（第 1 フレーム）  A-B 最接近 2.18 Å、4.5 Å 以内に 993 ペア
    軌道のフレーム             A-B 最接近 61.05 Å、4.5 Å 以内に 0 ペア

ProLIF は箱を知らないので、**界面のある系が「相互作用 0」と報告された**。
書き出し時に分子を連結し、リガンドを受容体の隣のイメージへ移すようにした
（`frame/pbc.py`）。効果: A-B 最接近 61.05 → **2.01 Å**、順位 0 → 6 件。

**インスリンで露見しなかった理由も分かった。** あちらは A 鎖と B 鎖がジスルフィドで
繋がった 1 分子なので、畳まれるときも一緒に動いた。「たまたま通っていた」のであって
正しかったわけではない。直したらインスリンも改善した（CSV 30 → 33 行、
core 2 → 6、入力 PDB からの最大距離 4.87 → 2.97 Å）。

## 陽性対照 3: barnase–barstar（frame 層の対照）

```bash
scripts/in_docker.sh --gpus 6,7 kagigata --format json \
  run --mode ppi --input examples/barnase/input.csv \
  --output runs/barnase --gpu-ids 0,1
```

1BRS の鎖 A（barnase）と D（barstar）。界面 328 重原子ペア、最接近 2.50 Å。
**剛直で非常に強い複合体**（Kd ~10⁻¹⁴ M）なので、計画 §14 はこれを frame 層の
陽性対照に指定している。2 ns × 3 レプリカ。

### 界面は完全に正しい

core ティア 8 件が、**barnase–barstar の既知のホットスポットそのもの**:

    rank  type          barnase      barstar      occupancy  CI 下限
       1  Hydrophobic   TYR103.A  ↔  ASP39.D        1.00     0.995
       2  Hydrophobic   PHE56.A   ↔  ASP35.D        0.98     0.972
       3  HBAcceptor    LYS27.A   ↔  ASP39.D        0.99     0.978
       5  Hydrophobic   ARG59.A   ↔  LEU34.D        1.00     0.995
       6  HBAcceptor    ARG59.A   ↔  ASP35.D        0.99     0.982
       7  HBAcceptor    ARG83.A   ↔  GLY43.D        0.98     0.968

Lys27 / Arg59 / Arg83 / Tyr103（barnase）対 Asp35 / Asp39（barstar）は、この系の
ホットスポットとして教科書に載っているものである。`Anionic` と `PiCation` も
検出された（形式電荷を付けるようにした効果）。

### `frame_verdict` は GREEN ではなく AMBER だった — その読み方

run ごとの fit RMSD:

    rep_0  平均 1.0361 Å  最大 1.325 Å  → AMBER
    rep_1  平均 0.9743 Å  最大 1.2026 Å → GREEN
    rep_2  平均 0.6197 Å  最大 0.8378 Å → GREEN

**2 本が GREEN、1 本が 1.036 Å で閾値（1.0 Å）をわずかに超えた。** 出力の
`frame_verdict` は最悪の run を採るので AMBER になる。

計画は「ここが GREEN で出なければ frame 機構が壊れている」と書いていた。
**その基準を文字どおり適用すると「壊れている」になるが、独立な証拠は機構が
働いていることを示す**:

| 確かめたこと | 結果 |
|---|---|
| 出力点が入力 PDB の構造上にあるか | 中央 **1.19 Å** / 最大 4.00 Å（壊れていれば数十 Å ずれる） |
| core の点が界面にあるか | **8/8 が鎖 A・鎖 D の両方から 5 Å 以内** |
| 位置のばらつき | r68 中央 **0.53 Å**、`sigma_within_run` 0.44 Å、`sigma_between_run` **0.22 Å** |
| 検出された残基 | 既知のホットスポット（上記） |

したがって **AMBER の原因は復元の失敗ではなく、300 K での主鎖の熱運動**である。
剛直な界面でも主鎖の揺らぎは 0.5〜1.0 Å RMSD 程度あり、計画が先に決めた
1.0 Å という境界はそこに重なっている。

**閾値は変えない。** 1 系の測定で境界を動かすのは根拠が弱い。変えるとしたら、
剛直な複合体を複数（Bcl-xL–Bak、HIV-1 プロテアーゼの二量体など）測って、
「剛直な界面の fit RMSD の分布」を得てからにする。いまできるのは、
**run ごとの判定が `provenance.json` の `frame_diagnostics` に入っていて、
「2/3 が GREEN」が読める**ことを確かめておくことである（確かめた）。

## 陽性対照 4: MDM2–p53（**設計判断の根拠**）

```bash
scripts/in_docker.sh --gpus 6,7 kagigata --format json \
  run --mode ppi --input examples/mdm2/input.csv \
  --output runs/mdm2 --gpu-ids 0,1
```

1YCR の鎖 A（MDM2）と B（p53 の転写活性化ペプチド、残基 17–29）。界面 253 ペア。
2 ns × 3 レプリカ。

計画 §14 が**期待される正解を名指ししている**唯一の系である:
「Phe19・Trp23・Leu26 が MDM2 の溝に入る `Hydrophobe`／`Aromatic` サブサイトと、
Trp23 NH → Leu54 主鎖カルボニルの `Donor`」。

### 結果（2/3 のサブサイトと、名指しされた H 結合を回収した）

| 期待 | 結果 |
|---|---|
| Phe19 の疎水サブサイト | **rank 2、core、占有率 0.99**（core 5 行） |
| Trp23 の疎水サブサイト | **rank 1、core、占有率 0.99**（core 2 行） |
| **Trp23 → Leu54 主鎖の `Donor`** | **rank 3、core、`HBDonor`/`Donor`、占有率 0.97** |
| Leu26 の疎水サブサイト | **rank 13、marginal、占有率 0.19**（3/3 run で見えているが弱い） |

core 10 件の内訳:

    1 Hydrophobic  LEU57.A ↔ TRP23.B   0.99      6 Hydrophobic LYS51.A ↔ GLU28.B  0.88
    2 Hydrophobic  ILE61.A ↔ PHE19.B   0.99      7 HBAcceptor  TYR100.A ↔ ASN29.B 0.70
    3 HBDonor      LEU54.A ↔ TRP23.B   0.97      8 HBAcceptor  THR26.A ↔ ASN29.B  0.80
    4 Hydrophobic  TYR67.A ↔ PHE19.B   0.99      9 HBDonor     GLN72.A ↔ PHE19.B  0.67
    5 Hydrophobic  MET62.A ↔ PHE19.B   0.96     10 Hydrophobic GLN72.A ↔ PHE19.B  0.66

Leu57 / Ile61 / Tyr67 / Met62 は MDM2 の疎水溝を作る残基で、Leu54 は名指しされた
H 結合の相手である。**Leu26 は外した** — 0.19 は弱く、`marginal` に留まる。
3 本すべてで見えてはいるので検出の失敗ではなく、2 ns では持続性が足りていない。
3 つのサブサイトのうち MDM2 で最も浅いのが Leu26 のものだが、**それは説明であって
言い訳にはしない。回収できていない。**

### 「相互作用種の事前重みを既定で入れない」の根拠が実測で得られた

計画 §4.3 は、cuFEP の `INTERACTION_WEIGHTS` を流用すると「MDM2–p53 の正解を
自分で埋めてしまう」と書いていた。**それを数字で確かめた。**

cuFEP の表（`src/cufep/alchemy/interaction_anchors.py`）はこうなっている:

    Anionic 0.9, Cationic 0.9, CationPi 0.7, PiCation 0.7,
    HBDonor 0.6, HBAcceptor 0.6, XBDonor 0.4, XBAcceptor 0.4,
    EdgeToFace 0.1, FaceToFace 0.1
    （**`Hydrophobic` の項目が無い** = 重み 0）

一方この系の core 10 件のうち **6 件が `Hydrophobic`** で、**rank 1（Trp23）と
rank 2（Phe19）がどちらもそれ**である。つまりあの表を流用すると、

- 正解の疎水サブサイトが**重み 0 で消える**
- 代わりに H 結合（0.6）が上位に来る

計画の懸念は推測ではなく、この系で現実に起きることだった。既定を全種 1.0 に
している判断はこれで裏づけられた。

## 陰性対照: 結晶パッキング風の接触

```bash
scripts/in_docker.sh --gpus 6,7 kagigata --format json \
  run --mode ppi --input examples/negative/input.csv \
  --output runs/negative --gpu-ids 0,1
```

クランビン（1CRN）の 2 コピーを、界面が小さくなるように触れさせたもの
（重原子ペア 10 件、最接近 3.06 Å）。**実在の二量体ではない**ので、持続的・
再現的な相互作用が出てはいけない。`complex_apart.pdb`（40 Å 離した）では
「接触 0 件」が自明すぎるので、**触れているが生物学的でない**接触を作った。

### 結果（合格）

**core ティア 0 件。** 11 行すべて `marginal`。

    rank tier       残基         occ    ci_lo  repro  obs/qc    σ間
       1 marginal   THR39.A    0.163     0.01  0.667    2/3   0.5549
       2 marginal   THR39.A    0.090  0.01329  0.333    1/3   0.7928
       3 marginal   CYS40.A    0.080      0.0  0.333    1/3     -

占有率が低く（最大 0.163）、再現性も低い（0.667 以下）。**低い占有率で弾かれて
いる**のが要点で、ティアの規則（`occupancy_ci95_lo >= 0.5` かつ
`n_runs_observed >= 2`）の両方に届いていない。

### この系が見つけたバグ（run 等重みが成り立っていなかった）

最初に流したときは **1 位が占有率 0.870・再現性 1.0** と報告された。3 レプリカの
うち **1 本でしか見えていない**のに「完全に再現」である。原因は、束が
**観測があった run にだけ**項目を持つこと: 母数が「見えた run の数」になり、

- `occupancy` が見えた run の中だけの平均になる（**過大評価**）
- `reproducibility` が 1/1 = 1.0 になる
- `n_runs_analysed` が 1 と報告される（実際は 3 本解析している）
- `sigma_between_run` が空になる（run 間のばらつきが測れない）

`reproducibility` は `S_rep`（重み 0.25）に入るので、**1 本だけのまぐれが
スコアで満点をもらっていた**。観測されなかった run を「全フレーム不成立」で
埋めるようにした。

効果（同じ系、同じ軌道）:

| | 修正前 | 修正後 |
|---|---|---|
| 陰性対照の 1 位の占有率 | 0.870 | **0.163** |
| 同じ行の再現性 | 1.0 | **0.667** |
| 同じ行の `n_runs_analysed` | 1 | **3** |
| トリプシンの ASP189 `Cationic`（pose_3） | — | **占有率 0.998、CI 下限 0.995、3/3 run、core** |

**陽性対照は修正後も保った**（3 本すべてで見えているので母数を正しても落ちない）。
つまりこの修正で初めて、陽性と陰性が占有率で分かれるようになった。

## 新しい標的 3 系（2026-12-01）— 膜タンパク質・未観測の欠損・キャップ・非天然残基

**この 3 系を通そうとして、調製と平衡化に 4 つの欠陥が見つかった。** 既存 5 系が
一度も持っていなかった入力の表現（未観測の内部ループ、C 末端アミドキャップ、
非天然残基、配向が要る膜タンパク質、部分的にしかモデルされていない側鎖）が
含まれるため。

| 系 | 入力 | 受容体 / リガンド |
|---|---|---|
| PAC1R | 7JQD（X 線 2.70 Å） | 鎖 A = PAC1R ECD / 鎖 B = Peptide-43（38 残基、**C 末端アミド**） |
| GLP-1R | 7RGP（cryo-EM 2.9 Å、**OPM 配向版**） | 鎖 R = GLP-1R / 鎖 P = チルゼパチド（31 残基モデル） |
| GIPR | 7RBT（cryo-EM 3.08 Å、**OPM 配向版**） | 鎖 R = GIPR / 鎖 P = チルゼパチド（32 残基モデル） |

再現:

    python examples/make_example.py 7jqd glp1r_tirzepatide gipr_tirzepatide
    kagigata run --mode ppi --input examples/7jqd/input.csv --output runs/7jqd --gpu-ids 0
    kagigata run --mode ppi --input examples/glp1r_tirzepatide/input.csv \
        --config examples/glp1r_tirzepatide/config.yaml --output runs/glp1r --gpu-ids 0

### 見つけた欠陥 1（無言）— 未観測の欠損に力場がペプチド結合を捏造する

OpenMM の `createStandardBonds` は同じ鎖の連続残基を**距離を見ずに**繋ぐ。
在リポジトリのフィクスチャ（`tests/data/complex_touching.pdb` の鎖 B から
残基 10–13 を落としたもの）で測った:

| 測ったもの | 検出しない（修正前） | 検出して分割（修正後） |
|---|---|---|
| B9.C–B14.N の結合 | **張られる** | 無い |
| 初期ポテンシャル | 6.3856e+04 kJ/mol | 1.5418e+04 kJ/mol |
| 最小化後の B9.C–B14.N | **1.34 Å**（折りたたみが縫い合わされる） | **2.88 Å**（開いたまま） |
| `createSystem` | **成功する** | 成功する |

**エラーは一度も出ない。** QC も GREEN/AMBER のまま通る。実在の構造では
7RGP に 3 件（9.61 / 14.30 / 14.55 Å）、7RBT に 1 件（9.66 Å）あり、既存の
検証系にも 2 件あった（この文書の冒頭の注意）。

**番号の飛びで判定してはいけない。** 7RBT の「411→501」は切断ではなく
リガンド `41Y` の残基番号で、番号で判定すると誤検出する。判定は C–N 距離のみ
（`prep.chain_break_a`、既定 2.0 Å。試した構造で誤検出 0）。

### 見つけた欠陥 2（エラー）— キャップ残基が消えて力場に当たらない

pdbfixer の `proteinResidues` は標準 20 残基だけなので、`removeHeterogens` が
キャップ残基（`NH2` / `NHE` / `ACE` / `NME`）を非標準として消す。しかも削除は
`findMissingAtoms` の**後**なので、キャップがあった残基には OXT が付かない。
結果は `No template found for residue (GLY) ... Is the chain missing a terminal
capping group?` で、PPI 経路ではこれが `code="unexpected"` になっていた。

修正後はキャップが残り、ff14SB が**結合シグネチャ**で `NHE` テンプレートに
当てる（新しい力場 XML は要らない）。実測（7JQD、C 末端アミドを持つ 38 残基
ペプチド）: キャップを落とすと `createSystem` が上のエラーで落ち、残すと
1,901 原子の系が通る。キャップの N は鎖 A から **9.83 Å** で接触を作らないので、
この系では出力に影響しないが、**落とすとペプチドの電荷が 1 変わる**。
`tests/unit/test_conditioning.py` が在リポジトリのフィクスチャにキャップを
足して固定している。

### 見つけた欠陥 3（NaN）— 平衡化の拘束が最小化前の座標を参照していた

2.9 Å の cryo-EM は側鎖を部分的にしかモデルしていないので、PDBFixer が補った
原子が**同一残基内で 0.90 Å まで重なる**（7RGP、222,039 原子。単点ポテンシャル
1.0467e+07 kJ/mol、非結合の重原子対 < 1.5 Å が 7 組）。

| 測ったもの | 実測 |
|---|---|
| 最小化後のポテンシャル | −3.2343e+06 kJ/mol（最悪の重なり 0.90 → 2.28 Å） |
| 拘束を掛けずに 4 fs で 1,000 ステップ | 落ちない |
| 最小化で拘束対象が動いた量 | **中央 1.219 Å・最大 5.225 Å** |
| 最小化前を参照したときの拘束エネルギー | **3.1669e+05 kJ/mol** → `Particle coordinate is NaN` |
| 参照を最小化後に移したとき | 4 fs で **10,000 ステップ（40 ps）安定**（PE −2.55e+06） |

拘束の役目は「溶媒と脂質が緩和する間、溶質を動かさない」ことなので、参照は
**これから走らせる構造**でなければならない。動いた量と最も動いた残基は
`md_restraint_retargeted` に出る（実測で 5.0–8.6 Å）。

### 切断端の処置を距離で分ける根拠（実測）

| 系 | 切断 | リガンドからの距離 | 処置 |
|---|---|---|---|
| 7JQD | A42 / A53（A43–A52 が未観測、11.66 Å） | 18.7 Å | 荷電末端 |
| 7RGP | R56 / R61 | 21.3 Å | 荷電末端 |
| 7RGP | **R128 / R136** | **6.9 Å** | **中性キャップ（ACE / NME）** |
| 7RGP | R339 / R344 | 35.8 Å | 荷電末端 |
| 7RBT | R328 / R334 | 33.7 Å | 荷電末端 |

**荷電末端を結合ポケットの隣に置くと偽の `Anionic` / `Cationic` が出る**ので、
`prep.cap_breaks_within_a`（既定 10 Å）以内は中性キャップにする。キャップの原子は
入力 PDB に無いので検索クエリの点にはならず、その残基の行には
`chain_break_terminus` の印が付く。

### 検証計画: 系ごとの期待値と、その出所

**期待値は MD の前に、入力の構造から導いて固定した。** 文献のホットスポットでは
ない。導出は `scripts/interface_contacts.py` にあり、誰でも同じ数字を出せる:

    python scripts/interface_contacts.py examples/7jqd/complex.pdb A B
    python scripts/interface_contacts.py examples/glp1r_tirzepatide/complex.pdb R P
    python scripts/interface_contacts.py examples/gipr_tirzepatide/complex.pdb R P

出すのは (1) 残基対ごとの重原子接触の数（< 4.0 Å）、(2) リガンド側残基の埋没度
（接触原子対の数）、(3) 極性対（N/O–N/O が < 3.5 Å）を**両側の原子名つき**で。
判定の規則は「**リガンド側で最も埋没した上位 2 残基を必須**にし、両側を名指しする」
（片側だけの基準は別の残基でも当たる。barnase で Trp23 の条件が Lys8 で通った
実例がある）。基準は `scripts/compare_validation.py` にコードとして入っている。

**系ごとに条件の数も中身も違う。** 界面の作りが違うので同じ形にはならない。
違いが見えるように全部並べる:

| 系 | リガンド側の埋没度（上位） | 必須 | 注目 |
|---|---|---|---|
| 7JQD（PAC1R ECD） | Arg8 **23** / Phe7 **22** / Asp12 18 / Trp35 17 | ① Arg8 – Asp24 の側鎖カルボキシラート（OD1 または OD2）② Phe7 の疎水・芳香 | Asp12 – Ser23 OG の H 結合 / Trp35 – Phe110（残基対の接触数 1 位、14） |
| 7RGP（GLP-1R） | Glu3 **29** / Trp25 **17** / Gln19 14 / Tyr1 10 | ① Glu3 側鎖（OE1/OE2）– Arg190 ② Trp25 – His212 の疎水・芳香（残基対の接触数 1 位、16） | Glu3 – Tyr148 OH / Gln19 – Val30・Thr35 |
| 7RBT（GIPR） | Gln19 **22** / Phe6 15 / Glu3 15 / Tyr1 14 | ① Glu3 側鎖 – Tyr145 OH または Arg183 ② Gln19 側鎖（OE1/NE2）– Gln30・Thr31・Ala32 | Phe6 – Tyr141 の芳香接触 |

どの系も `frame_verdict` が GREEN か AMBER であることを条件に入れている
（RED だと検索クエリの点が全部落ちるので、座標の品質が条件になる）。

**同じペプチドが両受容体で保存された相手を掴む。** GLP-1R の Arg190 / Tyr148 に
対応するのが GIPR の Arg183 / Tyr145 で、どちらもチルゼパチドの Glu3 を受ける。
だから GIPR 側の必須①は「Tyr145 OH または Arg183」と**どちらかで足りる**形に
してある（番号が受容体で違うため）。片方だけに出る接触が受容体選択性の候補になる。

**この基準で測れないこと。** これは「観測済みの界面を MD と解析が保つか」の検査で
あって、新しい接触を当てる検査ではない。未観測の領域（下記）の接触は、そもそも
基準に入れられない。

### 結果: 7JQD（試走 2 ns × 1 レプリカ）

**全ての修正を入れたあとの値**（保存範囲はタンパク質とリガンド全部、
最小化は stock、像選びは KD 木）:

| | |
|---|---|
| 終了 | **exit 0**、146 秒、22,586 原子 |
| 出力 | 86 行、**検索点 4 点**、共起検証あり（40/200 フレームで 4 点同時成立） |
| ティア | core 0 — **2 ns では CI が出ない**（n_eff < 10）ので設計どおり |
| `frame_verdict` | AMBER（`local_frame_rmsd` 1.0346 Å） |
| 調製の記録 | 切断 1 件（荷電末端）、キャップ 1 個保持、**ジスルフィド 5 本**、置換 0、建てた未観測残基 0 |
| 書き出した鎖 | **22 + 63 + 39 残基の 3 本**（鎖 A が切断で 2 本に分かれている） |
| 切断端 | **9.15 Å → 14.31 Å** で開いたまま（修正前は最小化だけで 1.34 Å に縮んだ） |

固定した期待値 4 件は**すべて見つかった**（2 ns なので core ではなく supporting）:

| 期待（構造から固定） | 実測 |
|---|---|
| Phe7 の疎水・芳香（Tyr109 / Phe110 の箱） | rank 1、`Hydrophobic`、占有率 **1.0** |
| Trp35 – Phe110 の芳香接触 | rank 5、`Hydrophobic`、占有率 **1.0** |
| Arg8 – Asp24 側鎖のイオン性接触 | rank 34、`Cationic`、占有率 0.495 |
| Asp12 – Ser23 OG の H 結合 | rank 54、`HBAcceptor`、占有率 **0.075**（marginal） |

検索クエリ 4 点（`query_map.csv`）: Tyr109↔Phe7、Phe84↔Phe24、
**Asn60 O↔Arg8 NH2**（`HBDonor`）、Phe110↔Trp35。**キャップや補完原子は
1 点も入っていない**（構成原子が入力 PDB に実在することを要求しているため）。

**1 レプリカ 2 ns の個別占有率は当てにできない。** 同じ系・同じ種で、最小化を
プラグインから stock に替えただけで Asp12 – Ser23 の占有率が **1.0 → 0.075** に
動いた（rank 2 → 54）。最小化の到達点が違う（プラグインは 4.19 Å、stock は
7.30 Å 動かす）ので初期構造が変わり、2 ns では軌道が分かれる。**強い接触
（占有率 1.0 の 2 件）は両方で 1 位と 5 位のまま**で、動いたのは弱い接触である。
だから core には CI を要求し、本番は 100 ns で流す。

**kagiana がそのまま消費した**（同じ RDKit の `BaseFeatures.fdef` で）:

    kagiana validate --pharmacophore kagiana_query.csv --fdef BaseFeatures.fdef ...
      → "check": "pharmacophore/fdef", "ok": true, "errors": []
    kagiana pharm3d --pharmacophore kagiana_query.csv ... → exit 0

### 結果: GLP-1R / GIPR + チルゼパチド（試走 2 ns × 1 レプリカ、cuPotential）

**どちらも端から端まで通った**（exit 0、フォールバックなし、膜の平衡化は
スモーク用に 0.5 ns）。最小化は stock で、そのあとプラグインに渡している:

| | GLP-1R | GIPR |
|---|---|---|
| 終了 | exit 0、**414 秒** | exit 0、**370 秒** |
| 原子 | 222,614 | 231,438 |
| 最小化（stock） | −1.059e6 → **−3.227e6** kJ/mol | −2.273e6 → **−3.394e6** kJ/mol |
| 渡したあとのプラグインの値 | −3.22725e6（**13 ppm 一致**） | −3.39373e6（**12 ppm 一致**） |
| 最小化で動いた最大 | 6.50 Å | 7.43 Å |
| 出力 | 96 行、**検索点 4 点** | 118 行、**検索点 0 点** |
| `local_frame_rmsd` | **1.8965 Å**（AMBER） | **2.0441 Å**（RED） |
| 建てた原子 / 2 Å 未満の重なり | 139 / 28 | — |

固定した期待値の接触は**どちらの系でも見つかった**（抜粋）:

| 期待（構造から固定） | 実測 |
|---|---|
| GLP-1R Arg190 ↔ チルゼパチド Glu3 のイオン性 | **rank 1**、`Anionic`、占有率 **1.0** |
| GLP-1R His212 ↔ Trp25 の疎水・芳香 | rank 35、`Hydrophobic`、占有率 0.675 |
| GIPR Arg183 ↔ Glu3 の極性 | rank 4、`Anionic`、占有率 **1.0** |
| GIPR Tyr141 ↔ Phe6 の芳香 | rank 3、`Hydrophobic`、占有率 **1.0** |

**`core` が 0 件なのは 2 ns では設計どおり**（`analysis.independent_block_ns`
が 10 ns なので n_eff < 10 で CI が出ない）。したがって「必須が core に無い」は
スモークでは必ず起きる。**本番 100 ns で初めて判定できる。**

#### `frame_verdict` の閾値が 3 系をまたいで割れている（**オーナー判断が要る**）

| 系 | `local_frame_rmsd` | 判定 | 検索点 |
|---|---|---|---|
| 7JQD（水系、X 線 2.70 Å） | 1.2243 Å | AMBER | 4 |
| GLP-1R（膜、cryo-EM 2.9 Å） | **1.8965 Å** | AMBER | 4 |
| GIPR（膜、cryo-EM 3.08 Å） | **2.0441 Å** | **RED** | **0** |

既定の閾値は GREEN 1.0 Å / AMBER 2.0 Å で、GIPR は **0.044 Å 超えただけ**で
RED になり、**主たる成果物（検索クエリ）が空になる**（RED は全点を落とす規約）。
PROGRESS.md 2026-11-30 の項が「閾値は本番で初めて決められる」と書いたのと
同じ状況が、上の境界でも起きている。

**こちらでは閾値を動かさない。** 判断に必要な数字は本番 100 ns の
`local_frame_rmsd` なので、それを測ってから決める。いま言えるのは、
(a) 3 系が 1.2〜2.0 Å に並ぶこと、(b) 判定が全か無かなので境界の 0.04 Å が
出力の有無を決めること、の 2 つである。

### 残る限界（3 系について）

- **未観測の領域の接触は測れない。** 7JQD の A43–A52、7RGP の 3 箇所、
  7RBT の 1 箇所。「接触が無い」ではない
- **チルゼパチドは 2 箇所で Ala に置換されている**（Aib2 / Aib13。ff14SB に AIB の
  テンプレートが無く、pdbfixer の置換表が倒す）。Aib2 は TM コアの深部にあるので、
  その位置の疎水フィーチャは実物と違い得る。置換は provenance に出る
- **脂肪酸リンカーはモデルされていない**（チルゼパチドの結合構造はいずれも）。
  アシル鎖の寄与は対象外
- 7RGP の R128/R136 の切断端はペプチドから 6.9 Å。中性キャップにしたが、
  **キャップ自体は実在しない原子**であり `capped_terminus` で印が付く
- **G タンパク質と Nb35 を外した**ので、活性状態の受容体が G タンパク質なしで走る
- 7RBT の無関係な低分子 `41Y`（力場にテンプレートが無い）を落としたので、その
  受容体ポケットは空洞のまま始まる。落としたことは provenance に出る
- 座標は **OPM 配向版の座標系**で出る（RCSB の座標系ではない）。設計に使うときは
  同じ OPM ファイルを基準にすること

## 座標系の往復（本プロダクトの中核）

`tests/unit/test_input_frame.py` が実際の調製経路（PDBFixer → 溶媒化）を通して
検査する。**入力 PDB → 復元 → 0.1 Å 以内で一致**。

実測で**計画の前提を 1 つ訂正した**: 「`addSolvent` が溶質を箱中心へ移すので
数十 Å ずれる」は、`padding=` を使うこの経路では起きない（変位 0.0000 Å）。
生きている危険は**原子番号のずれ**で、PDBFixer が水素を重原子の間に挿入するため
（327 → 642 原子）、番号で対応させると**平均 13.5 Å / 最大 29.0 Å** ずれる。
対応は `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で取る。

出力座標が実際に入力 PDB の座標系にあることは、実データでも確かめた:

| 系 | 出力点から入力 PDB の最近接原子まで |
|---|---|
| インスリン（PPI） | 中央 1.02 Å / 最大 2.97 Å |
| トリプシン（低分子） | 中央 0.9 Å 程度 |

## kagiana との連携（出力が実際に消費できること）

`kagigata` が出す `kagiana_query.csv` を、対になるツール
[kagiana](https://github.com/ytworks/kagiana)（鍵穴）にそのまま食わせた。

```bash
# kagigata の出力をそのまま渡す
cp runs/trypsin/rows/tryp1/exports/kagiana_query.csv data/pharmacophore.csv

docker run --rm -v "$PWD:/work" kagiana:gpu validate \
  --library /work/data/library.csv --fdef /work/data/features.fdef \
  --pharmacophore /work/data/pharmacophore.csv --json
# → "every feature type is defined"

docker run --rm -v "$PWD:/work" kagiana:gpu pharm3d \
  --library /work/data/library.csv --pharmacophore /work/data/pharmacophore.csv \
  --fdef /work/data/features.fdef --out /work/results/pharm3d.csv
# → pharm3d: 10 molecules, 1 passed, 0 timed out, 1 unparsable in 1.4s
```

渡したクエリ（トリプシンの run の上位 4 点）:

```csv
feature_type,X,Y,Z
Donor,-2.897,14.523,14.141
Hydrophobe,-2.426,16.023,16.360
Donor,-3.308,18.279,16.150
Donor,-2.106,12.554,15.087
```

結果: 10 分子のうち **1 分子が全 4 点を満たした**（LIB-010 カテコールアミン、
50 ポーズ）。特徴を持たない分子は `no_feature`、壊れた SMILES は `parse_error` と
個別に報告された。**形式は合っており、変換も手直しも要らない。**

ライブラリは kagiana のテスト用 10 分子なのでヒットに生物学的な意味は無い。
ここで確かめたのは**形式の相互運用**である。

### fdef の語彙について注意がある

`feature_type` は**利用者が渡す fdef が定義する family 名**でなければならない
（kagiana は綴り違いを「ヒット 0 件」ではなく入力エラーにする）。実測:

- kagigata が出すのは RDKit の `BaseFeatures.fdef` の family 名
  （`Donor` / `Acceptor` / `Aromatic` / `Hydrophobe` / `LumpedHydrophobe` /
  `PosIonizable` / `NegIonizable` / `ZnBinder`）
- **疎水接触は `LumpedHydrophobe` で出す。** fdef は `Hydrophobe` を原子 1 個、
  環や脂肪鎖の全体を `LumpedHydrophobe` として定義している。点を基全体の
  重心にするには後者が要り、**kagiana は同じ族名のフィーチャを候補分子に
  探して点の距離で照合する**ので、座標と族名は揃っていなければならない
  （`Hydrophobe` と書いて環重心の座標を出すと、あちらが拾うのは原子 1 個に
  なり、距離の条件が最大 1.4 Å ずれる）
- 上の確認では **RDKit の `BaseFeatures.fdef` をそのまま渡した**ので通った
- kagiana のテスト用 fdef（`tests/data/test.fdef`）は `Hydrophobe` を定義して
  いないので、そちらを渡すと `Hydrophobe` の点が入力エラーになる

つまり**両ツールが同じ fdef を使うことが前提**である。kagigata 側で語彙を
RDKit の既定に合わせているのはそのためで、`output.kagiana_top_k` が既定 4 なのは
kagiana が**全点一致**を要求するためである（点を増やすとヒットが出なくなる）。

## スループット（実測）

2 GPU、約 12,000 原子（インスリン溶媒化）、cuPotential:

| 条件 | 壁時計（3 回） | 本番 ns/day |
|---|---|---|
| `jobs_per_gpu=1` | 133.3 / 141.4 / 139.0 s | 2592 / 2444 / 2486 |
| `jobs_per_gpu=2`（時分割） | 138.1 / 143.9 s | 2502 / 2401（**0.67 倍**） |
| `jobs_per_gpu=2`（**MPS**） | 67.8 / 49.5 / 68.7 s | 5100 / 6986 / 5031（**2.05 倍**） |

**単発の測定は信用できない。** 同じ条件の基準値が別のセッションで 93 秒と 141 秒に
なった（GPU は専有でも CPU は他テナントと共有なので、起動と平衡化が負荷を拾う）。
各条件を複数回測ること。

**時分割は遅いだけでなく壊れた。** cuPotential が 4 ジョブ同時に
`CUDA_ERROR_LAUNCH_FAILED (719)` で落ち、ドライバが **Xid 43** を記録した
（ECC は 0 なのでハードは健全）。そのため「`mps=true` なのにデーモンに届かない」は
スーパーバイザが拒否する。

バックエンドのエネルギー一致: 同一の系で cuPotential −90,465.2 /
stock −90,456.5 kJ/mol、**相対差 9.6×10⁻⁵**。

### フレーム書き出しが本番を 4 倍遅くしていた（2026-12-01）

**GPU ではなく Python が律速だった。** GLP-1R + チルゼパチドの膜系
（222,039 原子、stock OpenMM）で測った:

| 局面 | 実測 | GPU 使用率 |
|---|---|---|
| 平衡化（フレームを書かない） | **105 ns/day** | — |
| 本番（`save_interval_ps: 10`） | **25 ns/day** | **40 秒間ずっと 0%**（CPU 1 コアが 100%） |

`_PbcCorrectedXTCReporter` が毎フレーム `fix_frame` を呼び、そこが**全分子**を
結合グラフに沿って幅優先で連結し直していた。膜系では水 7 万分子・脂質数百分子で、
1 フレームあたり数秒の Python ループになる。**書き出すのは部分集合（約 4,500 原子）
だけ**なので、そこに入らない分子の座標は誰も読まない。連結の対象を
「書き出す分子＋保存外溶質の近傍を数える対象」に絞った。

**出力は変わらない**（全分子で連結した結果と絞った結果が、書き出す原子の座標で
完全一致することを `tests/unit/test_pbc.py` が固定している）。

残る律速は積分そのもので、222k 原子・stock OpenMM で **105 ns/day**。本番仕様
（膜の平衡化 10 ns ＋ 平衡化 1.1 ns ＋ 本番 100 ns = 111 ns）は **1 系 25 時間**。
膜系でも cuPotential が使えるようになったので（上記）、実際の本番はこれより速い。

### 書き出しの律速はもう 1 つあった — 像選びが O(N²)（2026-12-01）

**タンパク質を全部保存するようにしたことで、別の二乗が効くようになった。**
上の修正を入れたあとも、本番の GPU 使用率は 24 サンプル中 23 回で **0%**、
MD のプロセスは 1 コアを 107% で回していた。部品ごとに測ると:

| 部品 | 1 フレーム |
|---|---|
| `molecule_indices`（起動時 1 回） | 0.11 s |
| `bond_graph`（起動時 1 回） | 0.14 s |
| `make_whole`（上で直した部分） | **0.041 s** |
| `fix_frame` 全体 | **29.538 s** |

残りは `_place_by_closest_contact` の中の最接近距離だった。素朴な全対は
`(n_left, n_right, 3)` の一時配列を作る。成分がポケット周辺だけの頃は小さかったが、
タンパク質全部（6,723 原子）× 隣接 27 像 × Prim の反復で、1 回の呼び出しが
400 MB 超を作っていた。KD 木（`scipy.spatial.cKDTree`、厳密な最近傍）に替えた:

| 実装 | 1 フレーム | 座標 |
|---|---|---|
| 素朴な全対 | 29.398 s | — |
| KD 木 | **0.914 s（32 倍）** | **完全一致**（最大差 0.0） |

**速さではなく「同じ答えであること」をテストで固定した**（距離が変われば選ぶ像が
変わり、界面が壊れる）。`scipy` が無ければ素朴な計算に落ちる。

教訓は 4 件目の欠陥と同じで、**保存範囲を広げる変更が、別の場所の二乗を起こす**。
「書き出す原子を増やした」ことと「像選びが原子数の二乗」が別のファイルにあった。

**cuPotential は膜系でも使える（2026-12-01 に訂正）。** 以前は平衡化の最初の段で
`CUDA_ERROR_LAUNCH_FAILED` が出たので組み合わせを拒否していたが、落ちていたのは
**プラグインの半等方バロスタット**で、非結合力ではなかった。`make_membrane_barostat`
が常に stock の `MonteCarloMembraneBarostat` を返すようにしたところ、膜系が
プラグインで完走する。同一の系・同一の設定で測った（グリコフォリン A、POPC、
2 レプリカとも `done`）:

| バックエンド | 1 レプリカの壁時計 |
|---|---|
| cuPotential（膜バロスタットだけ stock） | **25.69 / 25.82 s** |
| stock OpenMM | 37.11 / 37.58 s |

この系では 1.45 倍。35,000 原子なので起動と拘束付き平衡化の比重が大きく、
非結合力が支配する大きな系では実タンパク質系で測った 2.4 倍に近づく。
隣の cuFEP も同じ方式で、基底クラスに「always the stock OpenMM class」と書いてある。

### 大きな膜系がプラグインで落ちていた本当の原因（2026-12-01）

グリコフォリン A（35,000 原子）はプラグインで完走するのに、**GPCR + 膜
（222,614 原子）は平衡化の 1 歩目でプロセスが落ちた**。

    [nv-plugin cupo] CUDA error ... CudaNonbondedKernels.cu:699: unspecified launch failure
    terminate called after throwing an instance of 'OpenMM::OpenMMException'
      what():  Error deleting array energyBuffer: CUDA_ERROR_LAUNCH_FAILED (719)

SIGABRT なので**子の Python では捕まえられない**（`returncode=-6`）。
切り分けを、保存された本物の系（`system.xml.gz`）に対して測った:

| 変えたもの | 結果 |
|---|---|
| `NonbondedForce` の第 2 引数に 1.3（箱の余裕。cuFEP が膜のとき渡す値） | **落ちる**（PME メッシュが 72,75,75 → 80,84,84 に変わるだけ） |
| プラグインの積分器 → stock の積分器 | **落ちる** |
| 膜バロスタットを外す（箱を固定） | **落ちる** |
| stock バックエンド（非結合力も stock） | **完走** |

つまり**箱でもバロスタットでも積分器でもなく、プラグインの非結合力**だった。
同じ座標で両者の力を比べると、**差の中央値は 0.47 kJ/mol/nm**で一致していて、
プラグインの力が違うわけではない。**両方に 1.9e8 kJ/mol/nm の力がある** —
調製した系に重なりがあった:

| 対 | 距離 |
|---|---|
| R:TRP110.CE2 — R:TRP120.O | **1.031 Å** |
| R:GLN112.NE2 — R:SER116.O | 1.075 Å |
| R:TYR101.O — R:ASP122.OD2 | 1.081 Å |

**重なっている側は全て入力に無い原子**（未観測の側鎖を PDBFixer が建てた）。
入力の同じ残基対は正常な距離で、**重なりは調製で生まれる**。この系では
139 原子を建て、2 Å 未満に入った対が 23 組（最小 0.95 Å）あった。

決定的な差はここに出た:

| 最小化したカーネル | ポテンシャル | 最大移動 | そのあと |
|---|---|---|---|
| stock | 1.583e6 → **−3.241e6 kJ/mol** | **8.107 Å** | 走る |
| プラグイン | 1.583e6 → **+1.021e6 kJ/mol** | **0.152 Å** | 1 歩目で abort |

**プラグインの最小化は重なりから抜け出せない**（5,000 回で 0.15 Å）。
そのまま dynamics に入ると最初のカーネルが死ぬ。stock が解いた座標を渡すと、
プラグインは**同じエネルギーを 6 ppm 以内で返し**（−3.241458e6 対
−3.241478e6 kJ/mol）、膜バロスタットが箱を動かしながら 3,000 歩走った。

修正は `engines/minimize.py`: **最小化だけを stock のカーネルでやり、座標を
バックエンドに渡す。** 最小化は 1 run に 1 回で本番 100 ns の時間に効かず、
系の複製は最大の系で 3.3 秒なので、速さは落ちない。重なりは
`prep.built_atom_clashes` に記録する（拒否はしない。最小化で解けるため）。

**箱の余裕は渡さない。** 1.3 を渡しても渡さなくても同じように走り
（この版のプラグインは既定が `AutoBoxSafety`）、渡すと PME メッシュが
無駄に増えるだけなので、要るという証拠が無い。

## まだやっていない検証

正直に並べる。

| 系 | 計画の節 | 状態 |
|---|---|---|
| Bcl-xL–Bak BH3 | §14 | **入力を用意済み**（`examples/bclxl`）。投入待ち |
| CDK2 + スタウロスポリン | §14 | **入力を用意済み**（`examples/cdk2`）。投入待ち |
| HIV-1 プロテアーゼ + ダルナビル | §14 | **入力を用意済み**（`examples/hivpr`）。投入待ち |
| 陰性対照（デコイリガンド: ベンズアミド） | §14 | **入力を用意済み**（`examples/decoy`）。投入待ち |
| kagiana `pharm3d` で `kagiana_query.csv` が実際に読めること | §17 の 11 | **実施済み**（`validate` と `pharm3d` を通った） |
| 本番条件での通し | — | **走行中**（下記） |
| 新しい 3 系の本番 100 ns | 2026-12-01 の節 | **走行中**（GPU 6 = GLP-1R、GPU 7 = GIPR、そのあと 7JQD） |
| `frame_verdict` の閾値 | — | **オーナー判断待ち**（スモークで 1.0346 / 1.8965 / **2.0441** Å。上の境界 2.0 Å をまたいでいる） |

### チェックポイント再開（2026-11-30、**予定外の中断で実地検証**）

計画がリスク #5 に挙げた項目 —「`completed_ns` からの継続は再スタートより脆く、
切り詰められた軌道・古いチェックポイント・セグメント数の不一致が**静かに誤った
軌道**を作る」。合成テストでは各書き込み点での中断を検査しているが、
**実 MD の最中に落ちたときに本当に続きから走るか**は確かめていなかった。

本番条件の通し直しの最中に、こちらがドライバを誤って止めた。結果:

    中断の瞬間   pose_0 done 100.0 ns   pose_1 done 100.0 ns
                 pose_2 interrupted 59.6 ns   pose_3 interrupted 57.1 ns

    同じコマンドで再開
                 pose_0 done 100.0 ns  attempts=1   ← **再実行されない**
                 pose_1 done 100.0 ns  attempts=1
                 pose_2 running 59.6 ns から  attempts=2
                 pose_3 running 57.1 ns から  attempts=2

    セグメント   traj.000.xtc（中断前）＋ traj.001.xtc（再開後）
                 → **追記していない**。切り詰められた XTC への追記は脆いので、
                   番号付きセグメントにするという判断（計画 §7）が効いている

**何も失われず、完了した分は再実行されなかった。** 中断の作法（投入を止め、
各ジョブが最終状態を書き、`interrupted` と `completed_ns` を残す）が、
合成テストではなく実 MD で働いたことを確認した。

### 本番条件での通し直し（2026-11-30、走行中）

**既存の結果はすべて 2 ns × 3 レプリカで、既定が変わった後の条件では
誰も見ていない。** そこで既存 4 系（トリプシン・MDM2–p53・barnase–barstar・
結晶パッキング陰性対照）を新しい既定で通し直している:

    上位 4 ポーズ × 各 1 レプリカ × 100 ns
    入力は examples/*/input.csv から MD_NS / REPLICAS 列を落としたもの（validation100/）

**突き合わせるときに注意すること。** 比較は同じ指標の比較にならない:

- `reproducibility` の意味が変わった。1 レプリカなので**時間ブロック**で代用し、
  出力の `reproducibility_basis` が `time_blocks` になる。旧結果（3 レプリカ）は
  `runs`。独立レプリカ間の一致と、1 本の軌道の非定常性は別の量である
- `sigma_between_run` は**空になる**（1 レプリカでは位置の不確かさが推定できない）
- `ANALYSIS_VERSION` 1 → 2（形式電荷を化学ベースにしたので、同じ軌道から出る
  `Anionic` / `Cationic` の件数が変わる）
- `RANKING_VERSION` 1 → 2（`reproducibility` の入力の意味が変わった）

したがって「core の件数が増えた／減った」をそのまま比べてはいけない。
見るべきは**既知の正解が core に入っているか**である（Asp189 の塩橋、
Phe19/Trp23、barnase–barstar のホットスポット、陰性対照で core が出ないこと）。

**まだ弱いところ。**

- **`frame_verdict` の閾値が実測で境界に重なっている**（barnase–barstar の節）。
  剛直な複合体を複数測るまでは動かさない。投入待ちの Bcl-xL–Bak と
  HIV-1 プロテアーゼ二量体がその材料になる。
- 本番条件での結果はまだ出ていない。出るまで、上の表の数値は
  **2 ns × 3 レプリカのもの**として読むこと。
