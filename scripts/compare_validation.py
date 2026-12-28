#!/usr/bin/env python3
"""検証系の出力を**先に書いた期待値**と照合する。

    python scripts/compare_validation.py runs/val100_trypsin runs/val100_mdm2 ...
    python scripts/compare_validation.py --list
    python scripts/compare_validation.py --auto      # runs/val100_* を全部

**なぜスクリプトなのか。** 突き合わせを目分量でやると、結果を見てから基準が
動く。「Leu26 は 0.19 だったが惜しいので当たりとする」のような読み方は、
検証を検証でなくする。期待値をコードに置いて、**結果を見る前に固定する**。

接触の条件と構造の照合範囲は docs/validation.md に記載する。
必須は core で接触と座標の両方を照合し、禁止は core にあれば失敗とする。
注目項目は合否に使わない。過去の実測値を読む場合は解析版と保存間隔を確認する。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Criterion:
    """1 つの照合条件。`core` に入っている行に対して当てる。

    どの列をどう見るかを明示する。残基番号は**タンパク質側とリガンド側で
    別の列**なので、`side` で指定する（PPI では期待値がリガンド側に来る）。
    """

    label: str
    #: "protein" か "ligand"。
    side: str = "protein"
    resseq: int | None = None
    #: 残基番号の**いずれか**（「Asp35 か Asp39」のような期待）。`resseq` と排他。
    resseqs: tuple[int, ...] = ()
    resname: str | None = None
    #: 鎖 ID。空なら問わない。
    chain: str | None = None
    #: この原子名の**いずれか**が `{side}_atoms` に出ていること。
    #:
    #: 「側鎖カルボキシラート」のように、どちらの酸素が報告されるか分からない
    #: ときに使う。**`atoms`（全部必要）では主鎖の偽陽性を止められるが、
    #: 側鎖の偽陰性を作る。**
    atoms_any: tuple[str, ...] = ()
    #: 相手側の原子名の**いずれか**。
    counterpart_atoms_any: tuple[str, ...] = ()
    #: この原子名が**全て** `{side}_atoms` に出ていること。
    #: 「Asp と塩橋」と「Asp の主鎖 N と水素結合」は別の設計指示なので、
    #: 原子名まで見ないと**どちらでも当たりになる**。
    atoms: tuple[str, ...] = ()
    #: 相手側（`side` の反対）の原子名が**全て**出ていること。
    #: 水素結合はドナーとアクセプタの組で意味が決まるので、片側だけでは足りない。
    counterpart_atoms: tuple[str, ...] = ()
    #: 相手側の残基番号。**両側を名指しするために要る。**
    #: レビュー指摘 [P2]: 「Trp23 NE1 → Leu54 O」を Leu54 側だけで照合して
    #: いたので、**Lys8 NZ → Leu54 O でも一致した**。界面には同じ相手に
    #: 供与する残基が複数あるので、片側では特定できない。
    counterpart_resseq: int | None = None
    #: 相手側の残基番号の**いずれか**。`counterpart_resseq` と排他。
    #: 「保存された相手（受容体によって番号が違う）のどちらか」のような期待に使う。
    counterpart_resseqs: tuple[int, ...] = ()
    counterpart_resname: str | None = None
    #: `interaction_type` のいずれか。空なら種を問わない。
    interactions: tuple[str, ...] = ()
    #: `pharmacophore_type` のいずれか。空なら問わない。
    pharmacophores: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.resseq is not None and self.resseqs:
            raise ValueError(f"{self.label}: resseq と resseqs は同時に指定できない")
        if self.counterpart_resseq is not None and self.counterpart_resseqs:
            raise ValueError(
                f"{self.label}: counterpart_resseq と counterpart_resseqs は同時に指定できない"
            )
        # **条件が空の基準を作らせない。** これが今回の退行そのもので、
        # 「Asp35 または Asp39 との接触」というラベルの基準が残基を 1 つも
        # 検査しておらず、**SER7/ASN8 の HBDonor 1 件で通っていた**
        # （レビュー指摘 [P2]）。ラベルは判定に効かないので、効く条件を要求する。
        if not any(
            (
                self.resseq is not None,
                self.resseqs,
                self.resname,
                self.atoms,
                self.atoms_any,
                self.counterpart_atoms,
                self.counterpart_atoms_any,
                self.counterpart_resseq is not None,
                self.counterpart_resseqs,
                self.counterpart_resname,
            )
        ):
            raise ValueError(
                f"{self.label}: 残基も原子名も指定していない。"
                "相互作用種だけの基準は「どこでもいいから何か 1 件」と同じで、"
                "検証にならない"
            )

    @staticmethod
    def _atom_names(value: str) -> set[str]:
        """原子名の列を集合にする。**区切りは `;`**（実データで確認）。

        `io/schema.py` の説明は「カンマ区切り」と読めるが、実際に書かれるのは
        `OD1;OD2` である。カンマだけで分けると `{"OD1;OD2"}` という 1 要素の
        集合になり、どの原子名とも一致しない — **条件が静かに成立しなくなる**
        ので両方で分ける。
        """
        text = str(value).replace(";", ",")
        return {name.strip().upper() for name in text.split(",") if name.strip()}

    def matches(self, row: dict[str, str]) -> bool:
        prefix = "protein" if self.side == "protein" else "ligand"
        other = "ligand" if self.side == "protein" else "protein"
        if self.resseq is not None and str(row.get(f"{prefix}_resseq", "")) != str(self.resseq):
            return False
        if self.resseqs and str(row.get(f"{prefix}_resseq", "")) not in {
            str(value) for value in self.resseqs
        }:
            return False
        if (
            self.resname is not None
            and str(row.get(f"{prefix}_resname", "")).upper() != self.resname.upper()
        ):
            return False
        if (
            self.chain is not None
            and str(row.get(f"{prefix}_chain", "")).upper() != self.chain.upper()
        ):
            return False
        # 原子名の列は側によって名前が違う（`protein_atoms` / `ligand_atom_names`）。
        if self.atoms and not {name.upper() for name in self.atoms} <= self._atom_names(
            row.get("protein_atoms" if prefix == "protein" else "ligand_atom_names", "")
        ):
            return False
        if self.atoms_any and not (
            {name.upper() for name in self.atoms_any}
            & self._atom_names(
                row.get("protein_atoms" if prefix == "protein" else "ligand_atom_names", "")
            )
        ):
            return False
        if self.counterpart_atoms_any and not (
            {name.upper() for name in self.counterpart_atoms_any}
            & self._atom_names(
                row.get("protein_atoms" if other == "protein" else "ligand_atom_names", "")
            )
        ):
            return False
        if self.counterpart_atoms and not {
            name.upper() for name in self.counterpart_atoms
        } <= self._atom_names(
            row.get("protein_atoms" if other == "protein" else "ligand_atom_names", "")
        ):
            return False
        if self.counterpart_resseq is not None and str(row.get(f"{other}_resseq", "")) != str(
            self.counterpart_resseq
        ):
            return False
        if self.counterpart_resseqs and str(row.get(f"{other}_resseq", "")) not in {
            str(value) for value in self.counterpart_resseqs
        }:
            return False
        if (
            self.counterpart_resname is not None
            and str(row.get(f"{other}_resname", "")).upper() != self.counterpart_resname.upper()
        ):
            return False
        if self.interactions and row.get("interaction_type", "") not in self.interactions:
            return False
        return not (
            self.pharmacophores and row.get("pharmacophore_type", "") not in self.pharmacophores
        )


@dataclass(frozen=True)
class Expectation:
    """1 つの検証系に対する期待値。"""

    run_name: str
    description: str
    must: tuple[Criterion, ...] = ()
    must_not: tuple[Criterion, ...] = ()
    watch: tuple[Criterion, ...] = ()
    #: 入力座標系での検証条件。MD の接触順位と tier はこの条件で変更しない。
    frame_verdicts: tuple[str, ...] = ("GREEN", "AMBER")
    #: core が 0 件であること（陰性対照）。
    expect_no_core: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


#: **結果を見る前に固定した期待値。** 出所は `docs/validation.md` と計画 §14。
EXPECTATIONS: dict[str, Expectation] = {
    "trypsin": Expectation(
        run_name="trypsin",
        description="トリプシン + ベンザミジン。S1 の Asp189 塩橋が陽性対照",
        must=(
            # **側鎖カルボキシラートの両方の酸素を要求する。** S1 の塩橋は
            # ベンザミジンのアミジンが Asp189 の OD1/OD2 を挟む形で、
            # 主鎖カルボニルとの水素結合とは別の設計指示である。
            # 実データ（runs/trypsin_w）で `protein_atoms = OD1;OD2`、
            # `pharmacophore_type = PosIonizable` を確認済み。
            Criterion(
                label="Asp189 側鎖カルボキシラートの塩橋（リガンド側 PosIonizable）",
                resseq=189,
                resname="ASP",
                atoms=("OD1", "OD2"),
                interactions=("Cationic",),
                pharmacophores=("PosIonizable",),
            ),
        ),
        watch=(
            Criterion(
                label="Ser190 OG / Gly219 主鎖 O との H 結合（S1 ポケット）",
                resseqs=(190, 219),
                interactions=("HBDonor", "HBAcceptor"),
                pharmacophores=("Donor", "Acceptor"),
            ),
        ),
        notes=("2 ns × 3 レプリカでは占有率 0.998 / CI 下限 0.995 だった",),
    ),
    "mdm2": Expectation(
        run_name="mdm2",
        description="MDM2 - p53 ペプチド。Phe19 / Trp23 / Leu26 が溝に入る",
        must=(
            # 族を明示する。**溝に入る疎水・芳香**が正解なので、同じ残基の
            # 主鎖水素結合で当たりにしてはいけない。
            Criterion(
                label="p53 Trp23 の疎水・芳香（溝に入る側鎖）",
                interactions=("Hydrophobic", "PiStacking", "FaceToFace", "EdgeToFace"),
                atoms_any=(
                    "CB",
                    "CG",
                    "CD1",
                    "CD2",
                    "CE1",
                    "CE2",
                    "CE3",
                    "CZ",
                    "CH2",
                    "CZ2",
                    "CZ3",
                ),
                counterpart_resseqs=(54, 57, 58, 61, 91, 93, 99, 103),
                side="ligand",
                resseq=23,
                resname="TRP",
                pharmacophores=("Hydrophobe", "LumpedHydrophobe", "Aromatic"),
            ),
            Criterion(
                label="p53 Phe19 の疎水・芳香（溝に入る側鎖）",
                interactions=("Hydrophobic", "PiStacking", "FaceToFace", "EdgeToFace"),
                atoms_any=(
                    "CB",
                    "CG",
                    "CD1",
                    "CD2",
                    "CE1",
                    "CE2",
                    "CE3",
                    "CZ",
                    "CH2",
                    "CZ2",
                    "CZ3",
                ),
                counterpart_resseqs=(58, 61, 62, 67, 72, 75, 93),
                side="ligand",
                resseq=19,
                resname="PHE",
                pharmacophores=("Hydrophobe", "LumpedHydrophobe", "Aromatic"),
            ),
        ),
        watch=(
            # **2 ns では外した（0.19）。100 ns で入るかが見どころ。**
            Criterion(
                label="p53 Leu26 の疎水（2 ns では core に届かなかった）",
                side="ligand",
                resseq=26,
                resname="LEU",
                pharmacophores=("Hydrophobe", "LumpedHydrophobe"),
            ),
            Criterion(
                # **両側を名指しする。** レビュー指摘 [P2]: タンパク質側だけを
                # 見ていたので、**Lys8 NZ → Leu54 O でも一致した**。期待して
                # いるのは p53 Trp23 のインドール NH（NE1）である。
                label="p53 Trp23 NE1 → MDM2 Leu54 主鎖カルボニル O の Donor",
                resseq=54,
                resname="LEU",
                atoms=("O",),
                counterpart_resseq=23,
                counterpart_resname="TRP",
                counterpart_atoms=("NE1",),
                interactions=("HBDonor",),
                pharmacophores=("Donor",),
            ),
        ),
        notes=(
            "2 ns では Trp23 が rank 1、Phe19 が rank 2、Leu26 は占有率 0.19 で外れた",
            "計画 §4.3 で相互作用種の事前重みを既定で入れないのは、この系の正解"
            "（疎水・芳香）を自分で沈めないため",
        ),
    ),
    "barnase": Expectation(
        run_name="barnase",
        description="barnase - barstar。剛直な界面なので frame 機構の陽性対照",
        must=(
            # **残基を名指しする。** 以前はラベルだけが Asp35/Asp39 で、条件は
            # 相互作用種しか見ていなかった。そのため **SER7/ASN8 の HBDonor
            # 1 件で通っていた**（レビュー指摘 [P2]）。barstar の Asp35 / Asp39 は
            # この界面の既知のホットスポットで、側鎖カルボキシラート
            # （OD1 / OD2）が barnase の触媒部位に入る。**側鎖の原子名まで見る** —
            # 主鎖カルボニルとの水素結合は別の設計指示である。
            Criterion(
                # **原子名を実際に検査する。** レビュー指摘 [P2]: ラベルに
                # OD1/OD2 と書いてあるのに条件に入れていなかったので、
                # **Asp39 の主鎖 O と Ser7 の HBAcceptor が陽性になった**。
                # 主鎖のカルボニルは側鎖カルボキシラートとは別の設計指示である
                # （側鎖は変異で消せるが主鎖は消せない）。
                #
                # どちらの酸素が報告されるかは相互作用の種によるので
                # `atoms_any` を使う（`atoms` だと側鎖の偽陰性を作る）。
                label="barstar Asp35 / Asp39 の側鎖カルボキシラート（OD1 または OD2）",
                counterpart_resseqs=(27, 59, 60, 83, 87, 102, 103),
                counterpart_atoms_any=("NZ", "NH1", "NH2", "NE", "NE2", "ND1", "N", "OH"),
                pharmacophores=("NegIonizable", "Acceptor"),
                side="ligand",
                resseqs=(35, 39),
                resname="ASP",
                atoms_any=("OD1", "OD2"),
                # **電荷の向きはリガンドを基準にする。** `Anionic` は
                # 「リガンドが陰イオン」の意味（`pharm/mapping.py` の `role`）。
                # barstar の Asp がリガンド側なので、塩橋はこちらで出る。
                interactions=("Anionic", "HBAcceptor"),
            ),
        ),
        watch=(
            Criterion(
                # **両側を名指しし、電荷の向きをリガンド基準にする。**
                # レビュー指摘 [P2]: `Cationic`（リガンドが陽イオン）を
                # 要求していたので、**barstar Asp39 と barnase Arg83 の塩橋が
                # 陰性になった**（リガンド側は陰イオンなので `Anionic`）。
                label="barstar Asp39 側鎖 ↔ barnase Arg83 の塩橋",
                resseq=83,
                resname="ARG",
                counterpart_resseq=39,
                counterpart_resname="ASP",
                counterpart_atoms_any=("OD1", "OD2"),
                interactions=("Anionic",),
            ),
            Criterion(
                label="barnase Lys27 / Arg59（既知のホットスポット）",
                resseqs=(27, 59),
                interactions=("Anionic", "HBAcceptor", "HBDonor"),
            ),
        ),
        notes=(
            "**frame_verdict が GREEN で出なければ frame 機構自体が壊れている**（計画 §14）",
            "2 ns のときの fit RMSD は 0.62 / 0.97 / 1.036 Å で閾値 1.0 Å に重なっていた。"
            "100 ns 1 本でどう出るかが閾値の判断材料",
        ),
    ),
    "gpa": Expectation(
        run_name="gpa",
        description="グリコフォリン A の膜貫通二量体（1AFO）。膜経路の陽性対照",
        must=(
            Criterion(
                # **両側を名指しする。** この界面は対称な疎水面なので、
                # 片側だけだと鎖 A の ILE76 が鎖 B のどの残基と組んでも通る。
                # 既知の二量体界面は ILE76 ↔ ILE76 の自己対称接触である
                # （`docs/validation.md` の陽性対照 2）。
                label="ILE76.A ↔ ILE76.B（既知の二量体界面の中心）",
                atoms_any=("CB", "CG1", "CG2", "CD1"),
                counterpart_atoms_any=("CB", "CG1", "CG2", "CD1"),
                pharmacophores=("Hydrophobe", "LumpedHydrophobe"),
                resseq=76,
                resname="ILE",
                counterpart_resseq=76,
                counterpart_resname="ILE",
                interactions=("Hydrophobic",),
            ),
        ),
        watch=(
            Criterion(
                label="LEU75 ↔ ILE76（界面の疎水面の隣）",
                resseqs=(75, 76),
                resname=None,
                counterpart_resseqs=(75, 76),
                interactions=("Hydrophobic",),
            ),
            Criterion(
                label="ILE91 ↔ ILE91（界面の下端）",
                resseq=91,
                resname="ILE",
                counterpart_resseq=91,
                counterpart_resname="ILE",
                interactions=("Hydrophobic",),
            ),
        ),
        notes=(
            "**膜経路の対照である。** 配向（膜法線が z・膜中心 z=0）と脂質力場が"
            "壊れると、ここの疎水面が最初に崩れる",
            "既知の界面は ILE76 / LEU75 / ILE91 の疎水面。全て `Hydrophobic` で"
            "出るのが正しい（ヘリックス間の疎水界面）",
            "GLU72 ↔ GLU72 の `Hydrophobic` が上位に出るのは**正当**。"
            "側鎖の CB / CG は脂肪族炭素で、ProLIF は無極性炭素を見る。"
            "同じ接触が 2 つのサブサイト（`subsite_index` 0 と 1）に分かれて"
            "2 行出ることもある（点の雲が二峰のとき）",
        ),
    ),
    "negative": Expectation(
        run_name="negative",
        description="結晶パッキング風の 2 鎖（陰性対照）",
        expect_no_core=True,
        notes=("2 ns × 3 レプリカでは core 0 件、最大占有率 0.163 だった",),
    ),
    "cdk2": Expectation(
        run_name="cdk2",
        description="CDK2 + スタウロスポリン。ATP 競合阻害剤",
        must=(
            Criterion(
                label="ヒンジ Leu83 の主鎖（N または O）との H 結合",
                atoms_any=("N", "O"),
                resseq=83,
                resname="LEU",
                interactions=("HBDonor", "HBAcceptor"),
                pharmacophores=("Donor", "Acceptor"),
            ),
        ),
        watch=(
            # **今日直した形式電荷の処理が効いているかが見える項目。**
            Criterion(
                label="Asp86 側鎖との イオン性接触（protonated アミン）",
                resseq=86,
                resname="ASP",
                atoms=("OD1", "OD2"),
                interactions=("Cationic",),
                pharmacophores=("PosIonizable",),
            ),
            # 背面ポケットを名指しする（CDK2 の gatekeeper 近傍）。
            # 「どこかの疎水接触」では何も検証していない。
            Criterion(
                label="背面ポケット Ile10 / Leu134 / Ala144 の疎水接触",
                resseqs=(10, 134, 144),
                interactions=("Hydrophobic",),
                pharmacophores=("Hydrophobe", "LumpedHydrophobe"),
            ),
        ),
    ),
    "decoy": Expectation(
        run_name="decoy",
        description="トリプシン S1 + ベンズアミド（Asp189 塩橋の陰性対照）",
        must_not=(
            Criterion(
                label="Asp189 の塩橋（**出てはいけない**）",
                resseq=189,
                resname="ASP",
                interactions=("Cationic",),
            ),
        ),
        watch=(
            Criterion(
                label="S1 の疎水・芳香の接触（骨格は同じなので出てよい）",
                resseqs=(189, 190, 192, 215, 219, 220, 226),
                interactions=("Hydrophobic", "PiStacking", "FaceToFace", "EdgeToFace"),
            ),
        ),
        notes=(
            "受容体の ATOM 行と箱は trypsin と同一。アミジニウムを中性のアミドに替えた",
            "塩橋が core に出たら、形式電荷の処理か ProLIF のイオン性判定が"
            "形だけで成立している疑いになる",
        ),
    ),
    "hivpr": Expectation(
        run_name="hivpr",
        description="HIV-1 プロテアーゼ二量体 + ダルナビル",
        must=(
            # 触媒 Asp の**側鎖カルボキシラート**のどちらかの酸素との水素結合が正解。
            # 主鎖との接触で当たりにしない。
            Criterion(
                label="Asp25 / Asp25' 側鎖カルボキシラートとの H 結合",
                resseq=25,
                resname="ASP",
                atoms_any=("OD1", "OD2"),
                interactions=("HBDonor", "HBAcceptor"),
                pharmacophores=("Donor", "Acceptor"),
            ),
        ),
        watch=(
            Criterion(
                label="Val82 の疎水接触",
                resseq=82,
                resname="VAL",
                interactions=("Hydrophobic",),
                pharmacophores=("Hydrophobe", "LumpedHydrophobe"),
            ),
            Criterion(
                label="Ile84 の疎水接触",
                resseq=84,
                resname="ILE",
                interactions=("Hydrophobic",),
                pharmacophores=("Hydrophobe", "LumpedHydrophobe"),
            ),
        ),
        notes=(
            "**触媒 Asp25/Asp25' は片方がプロトン化しているのが通説だが、PDBFixer は"
            "pH 7.4 で両方を脱プロトン化する。** ambiguous_protonation_nearby が"
            "立っているかを必ず見ること（仮定が結果を支配する例）",
        ),
    ),
    "bclxl": Expectation(
        run_name="bclxl",
        description="Bcl-xL - Bak BH3",
        must=(
            Criterion(
                # **残基を名指しする。** ラベルだけに書いて条件に入れないと
                # 「Bak のどこかの疎水接触」で通ってしまう（barnase と同じ退行）。
                label="Bak h1-h4 の疎水残基 Leu78 / Ile81 / Ile85",
                counterpart_resseqs=(97, 100, 101, 104, 105, 108, 126, 130, 142, 146),
                atoms_any=("CB", "CG", "CD1", "CD2", "CG1", "CG2"),
                side="ligand",
                resseqs=(578, 581, 585),  # 同梱 PDB の鎖 B では残基番号が +500
                interactions=("Hydrophobic",),
                pharmacophores=("Hydrophobe", "LumpedHydrophobe"),
            ),
        ),
        watch=(
            Criterion(
                label="Bak Asp83 - Bcl-xL Arg139 の塩橋",
                resseq=139,
                resname="ARG",
                interactions=("Cationic", "Anionic"),
            ),
        ),
        notes=("剛直な界面なので frame_verdict の閾値の判断材料になる",),
    ),
    # ------------------------------------------------------------------
    # 2026-12-01 に足した 3 系。**期待値は入力の構造から導いた**（文献の
    # ホットスポットではない）。MD を流す前に界面の重原子接触（< 4.0 Å）と
    # 極性対（< 3.5 Å）を数えて上位を固定してある（導出は
    # `docs/validation.md`）。結果を見てから動かさないために先に書く。
    # ------------------------------------------------------------------
    "7jqd": Expectation(
        run_name="7jqd",
        description="PAC1R ECD - ペプチド拮抗薬 Peptide-43。結晶の界面接触を回復するか",
        must=(
            Criterion(
                # 結晶で最も埋没しているリガンド残基（接触原子対 23）。
                # **両側を名指しする** — Asp24 の側鎖カルボキシラートと
                # Arg8 のグアニジニウムの対で、主鎖接触では当たりにしない。
                label="Peptide-43 Arg8 - PAC1R Asp24 の側鎖イオン性接触",
                interactions=("Cationic",),
                pharmacophores=("PosIonizable",),
                atoms_any=("NH1", "NH2", "NE"),
                side="ligand",
                resseq=8,
                resname="ARG",
                counterpart_resseq=24,
                counterpart_resname="ASP",
                counterpart_atoms_any=("OD1", "OD2"),
            ),
            Criterion(
                # 2 番目に埋没（22）。Phe110 / Tyr109 の芳香箱に入る。
                label="Peptide-43 Phe7 の疎水・芳香（Phe110 / Tyr109 の箱）",
                interactions=("Hydrophobic", "PiStacking", "FaceToFace", "EdgeToFace"),
                atoms_any=(
                    "CB",
                    "CG",
                    "CD1",
                    "CD2",
                    "CE1",
                    "CE2",
                    "CE3",
                    "CZ",
                    "CH2",
                    "CZ2",
                    "CZ3",
                ),
                counterpart_resseqs=(109, 110),
                side="ligand",
                resseq=7,
                resname="PHE",
                pharmacophores=("Hydrophobe", "LumpedHydrophobe", "Aromatic"),
            ),
        ),
        watch=(
            Criterion(
                label="Peptide-43 Asp12 - PAC1R Ser23 OG の H 結合",
                side="ligand",
                resseq=12,
                resname="ASP",
                counterpart_resseq=23,
                counterpart_resname="SER",
            ),
            Criterion(
                label="Peptide-43 Trp35 - PAC1R Phe110 の芳香接触（結晶の接触数 1 位）",
                side="ligand",
                resseq=35,
                resname="TRP",
                counterpart_resseq=110,
                counterpart_resname="PHE",
            ),
        ),
        notes=(
            "鎖 A の A43-A52 は未観測。**その領域の接触は「無い」ではなく「測れない」**",
            "C 末端アミドキャップ（B39 NH2）は鎖 A から 9.83 Å で接触を作らない",
        ),
    ),
    "glp1r_tirzepatide": Expectation(
        run_name="glp1r_tirzepatide",
        description="GLP-1R - チルゼパチド（膜系）。結晶の界面接触を回復するか",
        must=(
            Criterion(
                # 結晶で最も埋没（29）。Arg190（R2.60b）と Tyr148 / Tyr152 の
                # 極性ネットワークに入る。**両側を名指しする。**
                label="チルゼパチド Glu3 - GLP-1R Arg190 の側鎖イオン性接触",
                interactions=("Anionic",),
                pharmacophores=("NegIonizable",),
                counterpart_atoms_any=("NH1", "NH2", "NE"),
                side="ligand",
                resseq=3,
                resname="GLU",
                atoms_any=("OE1", "OE2"),
                counterpart_resseq=190,
                counterpart_resname="ARG",
            ),
            Criterion(
                # 2 番目に埋没（接触原子対 17）。His212 との対は結晶の接触数 1 位
                # （16 対）。**両側を名指しする** — 疎水・芳香の接触であって、
                # 主鎖の水素結合で当たりにしない。
                label="チルゼパチド Trp25 - GLP-1R His212 の疎水・芳香",
                interactions=("Hydrophobic", "PiStacking", "FaceToFace", "EdgeToFace"),
                atoms_any=(
                    "CB",
                    "CG",
                    "CD1",
                    "CD2",
                    "CE1",
                    "CE2",
                    "CE3",
                    "CZ",
                    "CH2",
                    "CZ2",
                    "CZ3",
                ),
                side="ligand",
                resseq=25,
                resname="TRP",
                counterpart_resseq=212,
                counterpart_resname="HIS",
                pharmacophores=("Hydrophobe", "LumpedHydrophobe", "Aromatic"),
            ),
        ),
        watch=(
            Criterion(
                label="チルゼパチド Glu3 - GLP-1R Tyr148 OH の H 結合",
                side="ligand",
                resseq=3,
                resname="GLU",
                counterpart_resseq=148,
                counterpart_resname="TYR",
            ),
            Criterion(
                label="チルゼパチド Trp25 - GLP-1R His212（結晶の接触数 1 位、16 対）",
                side="ligand",
                resseq=25,
                resname="TRP",
                counterpart_resseq=212,
                counterpart_resname="HIS",
            ),
            Criterion(
                label="チルゼパチド Gln19 の極性接触（ECD 側の Val30 / Thr35）",
                side="ligand",
                resseq=19,
                resname="GLN",
                counterpart_resseqs=(30, 35),
            ),
        ),
        notes=(
            "**Aib2 / Aib13 は Ala に置換されている**（ff14SB に AIB のテンプレートが"
            "無い）。その 2 箇所の疎水フィーチャは実物と違い得る",
            "脂肪酸リンカーはこの構造にモデルされていない",
            "R128/R136 の切断端はペプチドから 6.9 Å。中性キャップが付くので "
            "`chain_break_terminus` の印が付く行は人工物を含む",
            "G タンパク質と Nb35 を外してあるので、活性状態の受容体が単独で走る",
        ),
    ),
    "gipr_tirzepatide": Expectation(
        run_name="gipr_tirzepatide",
        description="GIPR - チルゼパチド（膜系）。GLP-1R 系と同じペプチドの対照",
        must=(
            Criterion(
                # GLP-1R の Arg190 / Tyr148 に対応するのが GIPR の
                # Arg183 / Tyr145。**同じペプチドの同じ残基が両受容体で
                # 保存された相手を掴む**という対照になる。
                label="チルゼパチド Glu3 - GIPR Tyr145 OH / Arg183 の極性接触",
                interactions=("Anionic", "HBAcceptor"),
                pharmacophores=("NegIonizable", "Acceptor"),
                counterpart_atoms_any=("OH", "NH1", "NH2", "NE"),
                side="ligand",
                resseq=3,
                resname="GLU",
                atoms_any=("OE1", "OE2"),
                counterpart_resseqs=(145, 183),
            ),
            Criterion(
                # **結晶で最も埋没したリガンド残基**（接触原子対 22）。側鎖アミドが
                # ECD 側の主鎖（Gln30 / Thr31 / Ala32）と極性接触を作る。
                # 7JQD と同じ規則（上位 2 残基を必須）に揃えてある。
                label="チルゼパチド Gln19 の側鎖極性接触（ECD 側、最も埋没）",
                interactions=("HBDonor", "HBAcceptor"),
                pharmacophores=("Donor", "Acceptor"),
                counterpart_atoms_any=("O", "N", "OG1", "OE1", "NE2"),
                side="ligand",
                resseq=19,
                resname="GLN",
                atoms_any=("OE1", "NE2"),
                counterpart_resseqs=(30, 31, 32),
            ),
        ),
        watch=(
            Criterion(
                label="チルゼパチド Phe6 - GIPR Tyr141 の芳香接触",
                side="ligand",
                resseq=6,
                resname="PHE",
                counterpart_resseq=141,
                counterpart_resname="TYR",
            ),
        ),
        notes=(
            "Aib2 / Aib13 は Ala に置換されている",
            "無関係の低分子 41Y は力場にテンプレートが無いので落ちている"
            "（ペプチドから 9.6 Å なので界面には効かない）",
            "**GLP-1R 系と共通する接触が受容体選択性の議論に使える** — "
            "片方だけに出る接触が選択性の候補",
        ),
    ),
}


def resolve_name(dir_name: str) -> str:
    """run ディレクトリの名前から期待値の鍵を引く。

    **接頭辞で引く。** 手で流した run は `trypsin_w` のような後置きが付いている
    ので、完全一致だと歴史的な run に当てられない。長い鍵を先に試す
    （`trypsin` より `trypsin_salt` のような鍵があれば、そちらを優先する）。
    """
    stem = dir_name.removeprefix("val100_")
    stem = {"neg1": "negative", "tryp1": "trypsin", "gpa1": "gpa", "bb1": "barnase"}.get(stem, stem)
    if stem in EXPECTATIONS:
        return stem
    for key in sorted(EXPECTATIONS, key=len, reverse=True):
        if stem.startswith(key + "_"):
            return key
    return stem


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


def versions_of(path: Path) -> str:
    """CSV の先頭コメントから解析・順位付けの版を読む。

    **どの版で出した表かを必ず出す。** `runs/` には修正前後の run が同名系統で
    並んでいて（`negative` は run 等重みのバグがあった頃の 0.870、`negative2` が
    修正後の 0.163）、**名前では区別できない**。実際にこちらが 3 回取り違えた。
    版を併記すれば、数字がどの実装から出たかが表の中で自己文書化される。

    **ただし版 1 の出力は版だけでは区別できない。** run 等重みの修正
    （最大占有率 0.870 → 0.163）が `ANALYSIS_VERSION` を上げずに入っていたので、
    版 1 はバグのある挙動と直した挙動の両方を指す。製品自身の規則
    （「数値が変わる変更なら版を上げる」`io/schema.py`）が守られていなかった
    実例であり、遡っては直せない。版 2 以降は上げている。
    """
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            if "analysis_version" in line:
                return line.lstrip("# ").strip()
    return "版の記録が無い（この仕組みより前の出力）"


def find_csvs(run_dir: Path) -> list[tuple[str, Path]]:
    found = []
    for csv_path in sorted(run_dir.glob("rows/*/exports/pharmacophores.csv")):
        found.append((csv_path.parents[1].name, csv_path))
    return found


def _describe(row: dict[str, str]) -> str:
    protein = f"{row.get('protein_resname', '')}{row.get('protein_resseq', '')}"
    ligand = f"{row.get('ligand_resname', '')}{row.get('ligand_resseq', '')}".strip()
    side = f" ↔ {ligand}" if ligand else ""
    site = " ".join(
        value for value in (row.get("binding_mode_id"), row.get("subsite_index")) if value
    )
    location = f" [{site}]" if site else ""
    return (
        f"rank {row.get('rank', '?'):>3} {row.get('tier', ''):<10} "
        f"{protein}{side} {row.get('interaction_type', '')}{location} "
        f"occ={row.get('occupancy', '')[:5]} ci_lo={row.get('occupancy_ci95_lo', '') or '空'}"
    )


@lru_cache
def _reference(name: str) -> tuple[dict, str, str]:
    """同梱した独立な入力 PDB の重原子だけを使う。出力が指す任意のパスは開かない。"""
    folder = ROOT / "examples" / ("membrane" if name == "gpa" else name)
    with (folder / "input.csv").open(encoding="utf-8") as handle:
        source = next(csv.DictReader(handle))
    atoms = {}
    for line in (ROOT / source["PDB"]).read_text().splitlines():
        if not line.startswith("ATOM") or line[16] not in " A" or line[76:78].strip() == "H":
            continue
        key = (line[21].strip(), line[22:26].strip(), line[26].strip(), line[17:20].strip())
        atoms.setdefault(key, {})[line[12:16].strip()] = tuple(
            float(line[i : i + 8]) for i in (30, 38, 46)
        )
    return atoms, source.get("RECEPTOR_CHAINS", ""), source.get("LIGAND_CHAINS", "")


def geometry_matches(expectation: Expectation, row: dict[str, str], criterion: Criterion) -> bool:
    """点と相手の向きを入力座標系で照合。低分子には受容体しかないので距離窓を使う。"""
    if row.get("frame_verdict") not in expectation.frame_verdicts:
        return False
    if row.get("coord_frame", "input_pdb") != "input_pdb":
        return False
    if any(str(row.get(k)).lower() != "true" for k in ("localized", "point_from_fdef")):
        return False
    kind = row.get("interaction_type")
    families = {
        "HBDonor": {"Donor"},
        "HBAcceptor": {"Acceptor"},
        "Anionic": {"NegIonizable"},
        "Cationic": {"PosIonizable"},
        "Hydrophobic": {"Hydrophobe", "LumpedHydrophobe", "Aromatic"},
        "FaceToFace": {"Aromatic"},
        "EdgeToFace": {"Aromatic"},
        "PiStacking": {"Aromatic"},
    }
    if row.get("pharmacophore_type") not in families.get(kind, set()):
        return False
    if expectation.run_name == "trypsin" and kind == "Cationic":
        # BaseFeatures.fdef の PosN はベンザミジニウムの正電荷を持つ N 1 原子。
        atom = row.get("point_atoms") or ""
        if (
            row.get("point_definition") != "PosN"
            or not atom.startswith("N")
            or atom not in Criterion._atom_names(row.get("ligand_atom_names", ""))
        ):
            return False
    try:
        xyz = tuple(float(row[k]) for k in "xyz")
        if not all(map(math.isfinite, xyz)) or not 0 <= float(row["r68"]) <= 1.5:
            return False
        atoms, receptor, ligand = _reference(expectation.run_name)

        def residue(side):
            return atoms[
                tuple(
                    str(row.get(f"{side}_{k}", "")).strip()
                    for k in ("chain", "resseq", "icode", "resname")
                )
            ]

        if receptor and row.get("protein_chain") != receptor:
            return False
        protein = residue("protein")
        contact_names = Criterion._atom_names(row["protein_atoms"])
        target = (
            (criterion.atoms or criterion.atoms_any)
            if criterion.side == "protein"
            else (criterion.counterpart_atoms or criterion.counterpart_atoms_any)
        )
        if target:
            contact_names.intersection_update(target)
        partners = [protein[n] for n in contact_names if n in protein]
        if not partners:
            return False
        reference_sites = []
        if ligand:
            if row.get("ligand_chain") != ligand:
                return False
            group = residue("ligand")
            expected = (
                (criterion.atoms or criterion.atoms_any)
                if criterion.side == "ligand"
                else (criterion.counterpart_atoms or criterion.counterpart_atoms_any)
            )
            # 「+」は同じ定義を作る原子、「|」は別の定義。別定義を平均しない。
            for definition in row["point_atoms"].split("|"):
                names = Criterion._atom_names(definition.replace("+", ";"))
                if not names or (expected and names.isdisjoint(expected)):
                    continue
                coords = [group[n] for n in sorted(names)]
                centre = tuple(sum(v) / len(coords) for v in zip(*coords, strict=True))
                if math.dist(centre, xyz) <= 1.5:
                    reference_sites.append(coords)
            if not reference_sites:
                return False
        elif not 1.8 <= min(math.dist(xyz, p) for p in partners) <= 4.5:
            return False
        if kind in {"HBDonor", "HBAcceptor", "FaceToFace", "EdgeToFace", "PiStacking"}:
            direction = tuple(float(row[f"direction_{k}"]) for k in "xyz")
            if not math.isclose(math.hypot(*direction), 1, abs_tol=0.01):
                return False

            def aligned(target, axial=False):
                length = math.hypot(*target)
                dot = sum(x * y for x, y in zip(target, direction, strict=True))
                return length > 1e-6 and (abs(dot) if axial else dot) >= 0.5 * length

            if kind in {"HBDonor", "HBAcceptor"}:
                return any(aligned(tuple(p[i] - xyz[i] for i in range(3))) for p in partners)
            for coords in reference_sites:
                if len(coords) < 3:
                    continue
                u, v = ([p[i] - coords[0][i] for i in range(3)] for p in coords[1:3])
                normal = [u[i - 2] * v[i - 1] - u[i - 1] * v[i - 2] for i in range(3)]
                if aligned(normal, axial=True):
                    return True
            return False
        return True
    except (KeyError, ValueError, TypeError, OSError, StopIteration):
        return False


def check(expectation: Expectation, rows: list[dict[str, str]]) -> tuple[bool, list[str]]:
    """期待値と照合する。(通ったか, 行ごとの報告)。"""
    lines: list[str] = []
    if not rows or any(row.get("tier") not in ("core", "supporting", "marginal") for row in rows):
        return False, ["  **失敗** MD の行または tier が無い"]
    try:
        if not all(0 <= float(row["occupancy"]) <= 1 for row in rows):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return False, ["  **失敗** 占有率が不正または欠測"]
    primary = [
        row
        for row in rows
        if not row.get("candidate_of")
        and "candidate_not_observed" not in str(row.get("flags", ""))
        and "alternative_point_definition" not in str(row.get("flags", ""))
    ]
    if not primary:
        return False, ["  **失敗** 主の行が無い"]
    core = [row for row in primary if row["tier"] == "core"]
    try:
        if any(not 0 <= float(row["occupancy_ci95_lo"]) <= float(row["occupancy"]) for row in core):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return False, ["  **失敗** core の信頼下限が不正または欠測"]
    ok = True

    basis = {row.get("reproducibility_basis", "(列が無い)") for row in rows}
    verdicts = {row.get("frame_verdict", "") for row in rows}
    rmsds = {row.get("local_frame_rmsd", "") for row in rows}
    ci_basis = {row.get("ci_basis", "") for row in rows}
    lines.append(
        f"  行 {len(rows)} 件、core {len(core)} 件、"
        f"reproducibility_basis {sorted(basis)}、frame_verdict {sorted(verdicts)}"
        f"（残差 {sorted(rmsds)} Å）"
    )
    lines.append(f"  ci_basis {sorted(ci_basis)}")
    if not verdicts.issubset(expectation.frame_verdicts):
        lines.append("  **失敗** 座標系の品質が検証条件外。接触の順位と座標の合否は別に報告する")
        ok = False

    if expectation.expect_no_core:
        if core:
            ok = False
            lines.append(f"  **失敗**: 陰性対照なのに core が {len(core)} 件ある")
            lines.extend(f"      {_describe(row)}" for row in core[:5])
        else:
            occupancies = [float(row.get("occupancy") or 0) for row in rows]
            top = max(occupancies) if occupancies else 0.0
            lines.append(f"  OK: core 0 件（最大占有率 {top:.3f}）")

    for criterion in expectation.must:
        hits = [row for row in core if criterion.matches(row)]
        if hits:
            lines.append(f"  OK   必須: {criterion.label}")
            matched = next((h for h in hits if geometry_matches(expectation, h, criterion)), None)
            lines.append(f"       {_describe(matched or hits[0])}")
            if matched is not None:
                lines.append("       3D 座標・方向の照合 OK")
            else:
                ok = False
                lines.append(
                    "       **失敗** 基準構造との距離・方向・局在性または座標系の品質が条件外"
                )
        else:
            ok = False
            near = [row for row in rows if criterion.matches(row)]
            lines.append(f"  **失敗** 必須が core に無い: {criterion.label}")
            if near:
                lines.append(f"       core 以外にはある: {_describe(near[0])}")
            else:
                lines.append("       そもそも 1 行も出ていない")

    for criterion in expectation.must_not:
        hits = [row for row in core if criterion.matches(row)]
        if hits:
            ok = False
            lines.append(f"  **失敗** 出てはいけないものが core にある: {criterion.label}")
            lines.extend(f"       {_describe(row)}" for row in hits[:3])
        else:
            near = [row for row in rows if criterion.matches(row)]
            suffix = f"（core 以外に {len(near)} 件: {_describe(near[0])}）" if near else ""
            lines.append(f"  OK   禁止: {criterion.label} は core に無い {suffix}")

    for criterion in expectation.watch:
        hits = [row for row in core if criterion.matches(row)]
        other = [row for row in rows if criterion.matches(row)]
        if hits:
            lines.append(f"  注目 core にある: {criterion.label} — {_describe(hits[0])}")
        elif other:
            lines.append(f"  注目 core に無い: {criterion.label} — {_describe(other[0])}")
        else:
            lines.append(f"  注目 出ていない: {criterion.label}")

    # **プロトン化の曖昧さは必ず表示する。** 仮定が結果を支配する項目なので、
    # 失敗にはしないが見逃させない。
    flagged = [
        row for row in rows if str(row.get("ambiguous_protonation_nearby", "")).lower() == "true"
    ]
    lines.append(f"  注目 ambiguous_protonation_nearby が立った行: {len(flagged)} / {len(rows)}")

    for note in expectation.notes:
        lines.append(f"  （覚書）{note}")
    return ok, lines


def default_control(name: str, rows: list[dict[str, str]]) -> bool:
    """既定条件の 3 系に対し、解析モード、座標系と core 判定を独立に照合する。"""
    if name not in ("trypsin", "decoy", "negative"):
        return True
    mode = "ppi" if name == "negative" else "small-molecule"
    for row in rows:
        if row.get("source_mode") != mode or row.get("coord_frame") != "input_pdb":
            return False
        if row.get("candidate_of"):
            continue
        try:
            lower = row.get("occupancy_ci95_lo")
            if lower not in (None, "") and not 0 <= float(lower) <= 1:
                return False
            is_core = lower not in (None, "") and float(lower) >= 0.5
        except (ValueError, TypeError):
            return False
        if (row.get("tier") == "core") != is_core:
            return False
    return True


def default_sampling(path: Path, rows: list[dict[str, str]]) -> bool:
    """各ポーズ 1 本、100 ns、元軌道の全 10,000 フレームを読んだ記録を照合する。"""
    try:
        data = json.loads((path.parent / "frames_coverage.json").read_text())
        runs = data["runs"]
        modes = data["runs_by_mode"]
        samples = data["sampling"]
        row_id = path.parents[1].name
        required_poses = {"trypsin": 4, "decoy": 4, "negative": 1}.get(resolve_name(row_id))
        # 接触がないポーズは CSV に現れないことがある。総数を全行と照合し、
        # それぞれのポーズに属する元軌道を確認する。
        if (
            not rows
            or not modes
            or (required_poses is not None and len(modes) != required_poses)
            or any(
                row["ID"] != row_id
                or row["binding_mode_id"] not in modes
                or int(row["n_poses"]) != len(modes)
                or int(row["n_replicas"]) != 1
                or int(row["n_frames_analyzed"]) != 10000
                or float(row["md_ns_per_run"]) != 100
                for row in rows
            )
        ):
            return False
        expected = {f"{row_id}/pose_{i}/rep_0": 10000 for i in range(len(modes))}
        if runs != expected or set(samples) != set(expected):
            return False
        indices = list(range(10000))
        for i, run_id in enumerate(expected):
            sample = samples[run_id]
            if (
                modes[f"pose_{i}"] != {run_id: 10000}
                or sample["source_count"] != 10000
                or sample["source_indices"] != indices
                or sample["stride"] != 1
                or sample["source_interval_ps"] != 10
                or sample["effective_interval_ps"] != 10
            ):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="*", type=Path, help="run ディレクトリ。")
    parser.add_argument("--list", action="store_true", help="期待値を一覧する。")
    parser.add_argument("--auto", action="store_true", help="runs/val100_* を全部見る。")
    parser.add_argument(
        "--require-default-sampling",
        action="store_true",
        help="100 ns・10 ps・1 レプリカの網羅性も必須にする",
    )
    arguments = parser.parse_args()

    if arguments.list:
        for name, expectation in EXPECTATIONS.items():
            print(f"{name:<9} {expectation.description}")
            for criterion in expectation.must:
                print(f"    必須 {criterion.label}")
            for criterion in expectation.must_not:
                print(f"    禁止 {criterion.label}")
            if expectation.expect_no_core:
                print("    必須 core が 0 件であること")
        return 0

    run_dirs = list(arguments.run_dirs)
    if arguments.auto:
        run_dirs.extend(sorted((ROOT / "runs").glob("val100_*")))
    if not run_dirs:
        print("run ディレクトリを渡すこと（--auto で runs/val100_* を全部）", file=sys.stderr)
        return 2

    failures: list[str] = []
    missing: list[str] = []
    for run_dir in run_dirs:
        csvs = find_csvs(run_dir)
        if csvs:
            for directory in sorted((run_dir / "rows").iterdir()):
                if (
                    directory.is_dir()
                    and not (directory / "exports" / "pharmacophores.csv").is_file()
                ):
                    missing.append(f"{run_dir.name}/{directory.name}")
                    print(f"  **失敗** {directory} に出力 CSV が無い")
        if not csvs:
            name = resolve_name(run_dir.name)
            missing.append(name)
            print(f"\n===== {name}: 出力がまだ無い")
            continue
        for row_id, csv_path in csvs:
            # 系名は行の ID で決める。同じディレクトリの別の系で代用しない。
            name = resolve_name(row_id)
            expectation = EXPECTATIONS.get(name)
            print(f"\n===== {name}: {expectation.description if expectation else '期待値が未登録'}")
            if expectation is None:
                failures.append(f"{name}/{row_id}")
                print("  期待値が登録されていない（scripts/compare_validation.py に足すこと）")
                continue
            rows = read_rows(csv_path)
            ok, lines = check(expectation, rows)
            if arguments.require_default_sampling and not default_sampling(csv_path, rows):
                ok = False
                lines.append("  **失敗** 既定の保存間隔・解析フレーム・レプリカ数を確認できない")
            if arguments.require_default_sampling and not default_control(name, rows):
                ok = False
                lines.append("  **失敗** 解析モード・入力座標系・既定の core 判定が一致しない")
            print(f"  [{row_id}] {csv_path}")
            print(f"  {versions_of(csv_path)}")
            for line in lines:
                print(line)
            if not ok:
                failures.append(f"{name}/{row_id}")

    print("\n===== まとめ")
    print(f"  照合した系: {len(run_dirs)}、出力が無い: {len(missing)}、**失敗: {len(failures)}**")
    if failures:
        print(f"  失敗した系: {', '.join(failures)}")
    return 1 if failures or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
