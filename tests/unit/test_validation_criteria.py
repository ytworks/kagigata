"""検証系の照合基準（`scripts/compare_validation.py`）。

**基準そのものを検査する。** 突き合わせのスクリプトは「結果を見る前に期待値を
固定する」ためにあるので、**基準が何も検査していない**と目的を果たさない。

レビュー指摘 [P2] `scripts/compare_validation.py:146`: barnase–barstar の必須基準が
ラベルだけ「Asp35 または Asp39 との接触」で、条件は相互作用種しか見ていなかった。
そのため **SER7/ASN8 の HBDonor 1 件で通っていた** — 界面のどこで何が起きていても
通る基準で、陽性対照になっていない。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _module() -> Any:
    """スクリプトを読み込む。`scripts/` はパッケージではないのでパスから入れる。"""
    path = ROOT / "scripts" / "compare_validation.py"
    spec = importlib.util.spec_from_file_location("compare_validation", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # dataclass の解決に `sys.modules` の登録が要る。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_criterion_that_checks_nothing_is_refused() -> None:
    """**相互作用種だけの基準を作らせない。**

    「どこでもいいから HBDonor が 1 件」は「core が空でない」と同じで、
    既知の正解が復元されたことの検査にならない。
    """
    criterion = _module().Criterion
    with pytest.raises(ValueError, match="検証にならない"):
        criterion(label="界面のどこかの水素結合", interactions=("HBDonor",))


def test_the_barnase_criterion_rejects_the_row_that_used_to_pass_it() -> None:
    """**退行テスト。** 以前通っていた行が、いま落ちること。

    実際に通っていたのは barnase の SER7/ASN8 の HBDonor 1 件。
    期待していたのは barstar Asp35 / Asp39 の側鎖カルボキシラートである。
    """
    module = _module()
    criterion = module.EXPECTATIONS["barnase"].must[0]

    passed_before = {
        "protein_chain": "A",
        "protein_resseq": "7",
        "protein_resname": "SER",
        "protein_atoms": "OG",
        "ligand_chain": "B",
        "ligand_resseq": "8",
        "ligand_resname": "ASN",
        "ligand_atom_names": "ND2",
        "interaction_type": "HBDonor",
        "pharmacophore_type": "Donor",
    }
    assert not criterion.matches(passed_before), "界面のどこかの水素結合で陽性対照が通ってしまう"

    # 本来の正解（実測: runs/barnase の core 3 行目、Lys27 NZ ← barstar Asp39）。
    the_real_thing = {
        "protein_chain": "A",
        "protein_resseq": "27",
        "protein_resname": "LYS",
        "protein_atoms": "HZ1;HZ2;HZ3;NZ",
        "ligand_chain": "B",
        "ligand_resseq": "39",
        "ligand_resname": "ASP",
        "ligand_atom_names": "OD1;OD2",
        "interaction_type": "HBAcceptor",
        "pharmacophore_type": "Acceptor",
    }
    assert criterion.matches(the_real_thing), "正解が落ちている（絞りすぎ）"


def test_semicolon_separated_atom_names_are_parsed() -> None:
    """**原子名の区切りは `;`。** カンマだけで分けると 1 要素の集合になり、
    原子名の条件が**静かに成立しなくなる**（どの名前とも一致しない）。"""
    criterion = _module().Criterion(
        label="Asp189 の側鎖", resseq=189, resname="ASP", atoms=("OD1", "OD2")
    )
    row = {
        "protein_resseq": "189",
        "protein_resname": "ASP",
        "protein_atoms": "OD1;OD2",
        "interaction_type": "Cationic",
    }
    assert criterion.matches(row)
    assert not criterion.matches({**row, "protein_atoms": "OD1"}), (
        "片方の酸素だけで両座の塩橋と判定している"
    )


def test_every_required_criterion_checks_a_residue_or_an_atom() -> None:
    """**全系に渡って、必須・禁止の基準が具体的であること。**

    1 件ゆるいと、その系は陽性対照として機能しない。`Criterion` の構築時検査が
    あるので原理的には通るが、**期待値表全体を 1 回なめる**テストを置く
    （新しい系を足すときに気付けるのは構築時検査ではなくこちら）。
    """
    module = _module()
    for name, expectation in module.EXPECTATIONS.items():
        for criterion in (*expectation.must, *expectation.must_not):
            assert criterion.resseq is not None or criterion.resseqs or criterion.atoms, (
                f"{name}: 「{criterion.label}」が残基も原子名も見ていない"
            )


def test_the_mdm2_donor_criterion_names_both_sides() -> None:
    """**退行テスト。片側だけの照合で別の残基が当たっていた。**

    レビュー指摘 [P2] `scripts/compare_validation.py:219`: 「Trp23 NE1 →
    Leu54 O の Donor」を **Leu54 側だけ**で照合していたので、
    **Lys8 NZ → Leu54 O でも一致した**。界面には同じ相手に供与する残基が
    複数あるので、片側では特定できない。
    """
    module = _module()
    criterion = next(
        item
        for item in module.EXPECTATIONS["mdm2"].watch
        if "Trp23" in item.label and "Donor" in item.label
    )

    def row(resseq: str, resname: str, atoms: str) -> dict[str, str]:
        return {
            "protein_chain": "A",
            "protein_resseq": "54",
            "protein_resname": "LEU",
            "protein_atoms": "O",
            "ligand_chain": "B",
            "ligand_resseq": resseq,
            "ligand_resname": resname,
            "ligand_atom_names": atoms,
            "interaction_type": "HBDonor",
            "pharmacophore_type": "Donor",
        }

    # 本来の正解（実測: runs/mdm2 の core rank 3 が LEU54 ← TRP23）。
    assert criterion.matches(row("23", "TRP", "NE1")), "正解が落ちている（絞りすぎ）"
    # 別の残基が同じ相手に供与しているだけの行。
    assert not criterion.matches(row("8", "LYS", "NZ")), (
        "Lys8 NZ → Leu54 O で Trp23 の条件が通ってしまう"
    )
    # 同じ残基でも別の原子（主鎖 N）なら別の設計指示である。
    assert not criterion.matches(row("23", "TRP", "N")), (
        "Trp23 の主鎖 N でインドール NH の条件が通ってしまう"
    )


def test_the_hydrophobic_criteria_know_the_current_family_names() -> None:
    """**退行テスト。族名を変えたのに期待値を直していなかった。**

    レビュー指摘 [P2]: 疎水の点は `LumpedHydrophobe` で出すようにしたので、
    `Hydrophobe` だけを期待する基準は**自分の正解を落とす**（MDM2–p53 の
    Phe19 は、まさに疎水・芳香が正解の系である）。

    期待値を結果に合わせて緩めるのではなく、**出力の語彙が変わったことを
    期待値に反映する**。どちらの族名でも当たるのが正しい（fdef が
    `Hydrophobe` を原子 1 個、環や脂肪鎖の全体を `LumpedHydrophobe` と
    定義しているため、分子によってどちらにもなる）。
    """
    module = _module()
    phe19 = next(item for item in module.EXPECTATIONS["mdm2"].must if "Phe19" in item.label)
    assert "LumpedHydrophobe" in phe19.pharmacophores, phe19.pharmacophores
    assert "Hydrophobe" in phe19.pharmacophores, phe19.pharmacophores

    def row(family: str) -> dict[str, str]:
        return {
            "ligand_resseq": "19",
            "ligand_resname": "PHE",
            "interaction_type": "Hydrophobic",
            "pharmacophore_type": family,
        }

    assert phe19.matches(row("LumpedHydrophobe")), "新しい族名で正解が落ちる"
    assert phe19.matches(row("Hydrophobe"))
    assert not phe19.matches(row("Donor"))


def test_the_barnase_criterion_rejects_a_backbone_oxygen() -> None:
    """**退行テスト（偽陽性）。主鎖 O が側鎖の正解として通っていた。**

    レビュー指摘 [P2] `scripts/compare_validation.py:271`: ラベルに
    「側鎖カルボキシラート（OD1 または OD2）」と書いてあるのに、条件に
    原子名を入れていなかった。そのため **Asp39 の主鎖 O と Ser7 の
    `HBAcceptor` が陽性になった**。

    主鎖のカルボニルは側鎖カルボキシラートとは別の設計指示である
    （側鎖は変異で消せるが主鎖は消せない）。
    """
    module = _module()
    criterion = module.EXPECTATIONS["barnase"].must[0]

    def row(ligand_atoms: str, interaction: str = "HBAcceptor") -> dict[str, str]:
        return {
            "protein_chain": "A",
            "protein_resseq": "7",
            "protein_resname": "SER",
            "protein_atoms": "OG",
            "ligand_chain": "B",
            "ligand_resseq": "39",
            "ligand_resname": "ASP",
            "ligand_atom_names": ligand_atoms,
            "interaction_type": interaction,
            "pharmacophore_type": "Acceptor",
        }

    assert not criterion.matches(row("O")), "Asp39 の主鎖 O が側鎖の正解として通っている"
    assert not criterion.matches(row("N;O")), "主鎖の原子だけで通っている"
    # 側鎖なら通る（偽陰性にしない）。
    assert criterion.matches(row("OD1"))
    assert criterion.matches(row("OD1;OD2"))


def test_the_salt_bridge_criterion_uses_the_ligand_side_charge_direction() -> None:
    """**退行テスト（偽陰性）。電荷の向きが逆で塩橋が落ちていた。**

    レビュー指摘 [P2]: `Cationic`（= リガンドが陽イオン）を要求していたので、
    **barstar Asp39 と barnase Arg83 の塩橋が陰性になった**。barstar の Asp は
    リガンド側なので陰イオンであり、出るのは `Anionic` である
    （`pharm/mapping.py` の `role` が「どちら側が供与するか」を定めている）。

    実データ（`runs/barnase`）でも `Anionic ARG87 ← ASP39` の形で出ている。
    """
    module = _module()
    criterion = next(item for item in module.EXPECTATIONS["barnase"].watch if "Arg83" in item.label)

    def row(interaction: str, ligand_atoms: str = "OD1;OD2") -> dict[str, str]:
        return {
            "protein_chain": "A",
            "protein_resseq": "83",
            "protein_resname": "ARG",
            "protein_atoms": "NE;NH1;NH2",
            "ligand_chain": "B",
            "ligand_resseq": "39",
            "ligand_resname": "ASP",
            "ligand_atom_names": ligand_atoms,
            "interaction_type": interaction,
            "pharmacophore_type": "NegIonizable",
        }

    assert criterion.matches(row("Anionic")), "リガンド基準の塩橋が落ちている"
    # 向きが逆の行では当たらない。
    assert not criterion.matches(row("Cationic"))
    # 主鎖では当たらない。
    assert not criterion.matches(row("Anionic", ligand_atoms="O"))
    # 相手の残基が違えば当たらない。
    assert not criterion.matches({**row("Anionic"), "ligand_resseq": "35"})


def test_atoms_any_and_atoms_mean_different_things() -> None:
    """`atoms`（全部必要）と `atoms_any`（いずれか）を取り違えないこと。

    `atoms` は主鎖の偽陽性を止めるが、どちらの酸素が報告されるか分からない
    場面では**側鎖の偽陰性**を作る。両方を持っているのはそのため。
    """
    criterion = _module().Criterion
    both = criterion(label="両方", side="ligand", resseq=39, atoms=("OD1", "OD2"))
    either = criterion(label="いずれか", side="ligand", resseq=39, atoms_any=("OD1", "OD2"))
    row = {"ligand_resseq": "39", "ligand_atom_names": "OD1", "interaction_type": "Anionic"}
    assert not both.matches(row), "`atoms` が「いずれか」になっている"
    assert either.matches(row), "`atoms_any` が「全部」になっている"
