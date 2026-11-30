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
