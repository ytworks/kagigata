"""入力検証。

守っているのは3つで、どれも「5 日の計算に踏み込む前に止める」ためにある。

1. **全ての問題を1パスでまとめて返す。** 最初の誤りで止めると、利用者は直して
   走らせ直すのを何度も繰り返す。AI エージェントには特に高くつく。
2. **何も書かない。** 拒否で終わったときディレクトリが無傷であること。
3. **走らせてからでは高くつく誤りを捕まえる。** ボックスが溶媒に浮いている、
   PPI の鎖が接触していない。前者はドッキング1回分、後者は MD 1 本分を無駄にする。
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.inputs import validate_file
from kagigata.inputs.contacts import MIN_INTERFACE_CONTACTS

DATA = Path(__file__).parent.parent / "data"
RECEPTOR = DATA / "receptor.pdb"
TOUCHING = DATA / "complex_touching.pdb"
APART = DATA / "complex_apart.pdb"
WITH_METAL = DATA / "with_metal.pdb"

#: receptor.pdb のタンパク質を確実に覆うボックス。
#: フィクスチャは 1CRN 鎖 A（クランビン）。重原子の重心は (9.3, 9.8, 7.0)。
GOOD_BOX = {"X": "9.3", "Y": "9.8", "Z": "7.0", "DX": "20", "DY": "20", "DZ": "20"}


def write_csv(path: Path, rows: list[dict[str, str]], header: list[str] | None = None) -> Path:
    names = header or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def smallmol_row(**overrides: str) -> dict[str, str]:
    row = {"ID": "L1", "PDB": str(RECEPTOR), "SMILES": "CCO", **GOOD_BOX}
    row.update(overrides)
    return row


def ppi_row(**overrides: str) -> dict[str, str]:
    row = {"ID": "P1", "PDB": str(TOUCHING), "LIGAND_CHAINS": "B"}
    row.update(overrides)
    return row


def codes(report: object) -> list[str]:
    return [issue.code for issue in report.issues]  # type: ignore[attr-defined]


# --------------------------------------------------------------------------
# 正常系
# --------------------------------------------------------------------------
def test_valid_small_molecule_passes(tmp_path: Path) -> None:
    report = validate_file(write_csv(tmp_path / "in.csv", [smallmol_row()]), "small-molecule")
    assert report.ok, [i.to_payload() for i in report.issues]
    assert len(report.rows) == 1
    row = report.rows[0]
    assert row.row_id == "L1"
    assert row.box.size == (20.0, 20.0, 20.0)  # type: ignore[union-attr]


def test_valid_ppi_passes(tmp_path: Path) -> None:
    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row()]), "ppi")
    assert report.ok, [i.to_payload() for i in report.issues]
    row = report.rows[0]
    assert row.ligand_chains == ("B",)  # type: ignore[union-attr]
    # 受容体側は「リガンド以外の全ポリマー鎖」が既定。
    assert row.receptor_chains == ("A",)  # type: ignore[union-attr]


def test_text_cells_are_not_coerced(tmp_path: Path) -> None:
    """識別子 `00123` が `123` になって返ってこないこと（ankyra の規約）。"""
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(ID="00123")]), "small-molecule"
    )
    assert report.ok
    assert report.rows[0].row_id == "00123"


def test_per_row_overrides_are_read(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(
            tmp_path / "in.csv",
            [smallmol_row(MD_NS="50", REPLICAS="5", N_POSES="3")],
        ),
        "small-molecule",
    )
    assert report.ok
    row = report.rows[0]
    assert (row.md_ns, row.replicas, row.n_poses) == (50.0, 5, 3)  # type: ignore[union-attr]


# --------------------------------------------------------------------------
# **全部まとめて返すこと** — このファイルで最も大事なテスト
# --------------------------------------------------------------------------
def test_every_bad_row_is_reported_in_one_pass(tmp_path: Path) -> None:
    """4 行それぞれ別の誤りを仕込み、**1回の呼び出しで全部返ること**を見る。

    最初の誤りで止める実装なら、ここで 1 件しか返らない。
    """
    rows = [
        smallmol_row(ID="", NOTES="ID が空"),
        smallmol_row(ID="bad/id", NOTES="ID に使えない文字"),
        smallmol_row(ID="L3", SMILES="C(((", NOTES="SMILES が壊れている"),
        smallmol_row(ID="L4", DX="-4", NOTES="ボックスの辺長が負"),
    ]
    report = validate_file(write_csv(tmp_path / "in.csv", rows), "small-molecule")

    assert not report.ok
    assert report.n_rows == 4
    assert report.rows == [], "誤りのある行は1つも通さない"

    reported_rows = {issue.row for issue in report.errors}
    assert reported_rows == {2, 3, 4, 5}, (
        f"4 行すべてが報告されるべきだが {sorted(reported_rows)} しか出ていない"
    )
    assert "input_row_invalid" in codes(report)
    assert "invalid_smiles" in codes(report)
    assert "invalid_box" in codes(report)


def test_every_issue_carries_a_locus_and_a_hint(tmp_path: Path) -> None:
    """行番号と列名と対処法。これが無いと AI エージェントは直せない。"""
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(DX="-4")]), "small-molecule"
    )
    assert not report.ok
    for issue in report.errors:
        payload = issue.to_payload()
        assert payload["hint"], f"{issue.code} に対処法が無い"
        assert "locus" in payload, f"{issue.code} に locus が無い"
        assert payload["locus"]["row"] >= 1


def test_validation_writes_nothing(tmp_path: Path) -> None:
    """**計算に入る前の門。** 拒否で終わったときディレクトリが無傷であること。"""
    work = tmp_path / "work"
    work.mkdir()
    csv_path = write_csv(work / "in.csv", [smallmol_row(ID="bad/id")])
    before = sorted(p.name for p in work.iterdir())

    report = validate_file(csv_path, "small-molecule")
    assert not report.ok
    assert sorted(p.name for p in work.iterdir()) == before


# --------------------------------------------------------------------------
# ヘッダとモード
# --------------------------------------------------------------------------
def test_missing_required_column(tmp_path: Path) -> None:
    row = smallmol_row()
    del row["SMILES"]
    report = validate_file(write_csv(tmp_path / "in.csv", [row]), "small-molecule")
    assert not report.ok
    assert "invalid_input_csv" in codes(report)
    assert any("SMILES" in issue.message for issue in report.errors)


def test_mode_mismatch_is_named(tmp_path: Path) -> None:
    """`--mode` を必須にしている代わり、明らかな不整合は名指しで言う。

    ヘッダからの自動判定をしないのは、惜しい間違いに対して不可解なエラーを出すから。
    """
    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row()]), "small-molecule")
    assert not report.ok
    assert "mode_mismatch" in codes(report)
    mismatch = next(i for i in report.errors if i.code == "mode_mismatch")
    assert "LIGAND_CHAINS" in mismatch.message
    assert "--mode ppi" in mismatch.hint


def test_unknown_column_is_a_warning_not_silence(tmp_path: Path) -> None:
    """黙って無視すると、設定したつもりの値が効かないまま計算が走る。"""
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(TYPO_COLUMN="x")]), "small-molecule"
    )
    assert report.ok, "未知の列だけなら通る"
    assert any(i.severity == "warning" and "TYPO_COLUMN" in i.message for i in report.issues)


def test_strict_turns_warnings_into_failure(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(TYPO_COLUMN="x")]),
        "small-molecule",
        strict=True,
    )
    assert not report.ok


def test_header_errors_suppress_row_checks(tmp_path: Path) -> None:
    """ヘッダが壊れているなら行の検査は意味を持たない。

    全行が同じ誤りを出して本当の問題が埋もれるので、そこで止める。
    """
    row = smallmol_row()
    del row["SMILES"]
    report = validate_file(
        write_csv(tmp_path / "in.csv", [row, {**row, "ID": "L2"}]), "small-molecule"
    )
    assert len([i for i in report.errors if i.row == 1]) >= 1
    assert not [i for i in report.errors if i.row and i.row > 1]


def test_missing_file(tmp_path: Path) -> None:
    report = validate_file(tmp_path / "nope.csv", "small-molecule")
    assert not report.ok
    assert "input_not_found" in codes(report)


def test_empty_file_has_no_data_rows(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    path.write_text("ID,PDB,SMILES,X,Y,Z,DX,DY,DZ\n", encoding="utf-8")
    report = validate_file(path, "small-molecule")
    assert not report.ok
    assert any("データ行" in i.message for i in report.errors)


# --------------------------------------------------------------------------
# ID
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["bad/id", "../escape", "with space", "", "ドット.じゃない"])
def test_unsafe_ids_are_refused(tmp_path: Path, bad: str) -> None:
    """ID は run ディレクトリの名前になる。`../` を書かれて外に書き出さないための防御。"""
    report = validate_file(write_csv(tmp_path / "in.csv", [smallmol_row(ID=bad)]), "small-molecule")
    assert not report.ok


def test_duplicate_ids_are_refused(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(), smallmol_row()]), "small-molecule"
    )
    assert not report.ok
    duplicate = next(i for i in report.errors if "重複" in i.message)
    assert duplicate.row == 3, "2件目の行番号を指すこと"
    assert "2 行目" in duplicate.message, "1件目の行番号も伝えること"


# --------------------------------------------------------------------------
# ボックス
# --------------------------------------------------------------------------
def test_box_size_is_never_defaulted(tmp_path: Path) -> None:
    """**ankyra の教訓。** Uni-Dock2 が黙って 30³ を使い、利用者が気付かない。"""
    report = validate_file(write_csv(tmp_path / "in.csv", [smallmol_row(DX="")]), "small-molecule")
    assert not report.ok
    issue = next(i for i in report.errors if i.column == "DX")
    assert "既定値で補完しない" in issue.hint


def test_box_floating_in_solvent_is_refused(tmp_path: Path) -> None:
    """**走らせてから気付くとドッキング1回分を無駄にする典型的な誤り。**"""
    report = validate_file(
        write_csv(
            tmp_path / "in.csv",
            [smallmol_row(X="500", Y="500", Z="500")],
        ),
        "small-molecule",
    )
    assert not report.ok
    issue = next(i for i in report.errors if "浮いている" in i.message)
    assert issue.column == "X"
    assert "REF_LIGAND" in issue.hint


def test_box_too_large_is_refused(tmp_path: Path) -> None:
    """Vina のマップは RAM に載り体積に比例する。ワーカーを OOM させる前に落とす。"""
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(DX="100", DY="100", DZ="100")]),
        "small-molecule",
    )
    assert not report.ok
    assert any("体積" in i.message for i in report.errors)


def test_box_volume_limit_is_configurable(tmp_path: Path) -> None:
    config = Config(docking={"max_box_volume_a3": 1_000_000.0})  # type: ignore[arg-type]
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(DX="100", DY="100", DZ="100")]),
        "small-molecule",
        config,
    )
    # 体積は通るが、ボックスが大きすぎてタンパク質を覆う原子数は足りているので警告なし
    assert not [i for i in report.errors if "体積" in i.message]


def test_box_barely_touching_protein_warns(tmp_path: Path) -> None:
    """原子は入っているが数が足りない場合。拒否はせず警告する。

    構造の端に小さなボックスを置くと 3 原子だけ入る（実測）。
    拒否する 0 原子と、通る 20 原子以上の間。
    """
    report = validate_file(
        write_csv(
            tmp_path / "in.csv",
            [smallmol_row(X="23.0", Y="9.8", Z="7.0", DX="6", DY="6", DZ="6")],
        ),
        "small-molecule",
    )
    assert report.ok, "原子が入っているなら拒否はしない"
    assert any(i.severity == "warning" and "しかない" in i.message for i in report.issues)


def test_non_numeric_box_value(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(X="ここ")]), "small-molecule"
    )
    assert not report.ok
    assert any(i.column == "X" and "数値でない" in i.message for i in report.errors)


# --------------------------------------------------------------------------
# SMILES
# --------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["C(((", "nonsense[", ""])
def test_bad_smiles_is_refused(tmp_path: Path, bad: str) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(SMILES=bad)]), "small-molecule"
    )
    assert not report.ok
    assert "invalid_smiles" in codes(report)


def test_very_flexible_ligand_warns(tmp_path: Path) -> None:
    """20 ns では配座を探索しきれないことを伝える。拒否はしない。"""
    flexible = "CCCCCCCCCCCCCCCCCCCC"
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(SMILES=flexible)]), "small-molecule"
    )
    assert report.ok
    assert any("回転可能結合" in i.message for i in report.warnings)


# --------------------------------------------------------------------------
# PDB と鎖
# --------------------------------------------------------------------------
def test_missing_pdb_is_refused(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(PDB="/nope/x.pdb")]), "small-molecule"
    )
    assert not report.ok
    assert "input_not_found" in codes(report)


def test_unparseable_pdb_is_refused(tmp_path: Path) -> None:
    broken = tmp_path / "broken.pdb"
    broken.write_text("これは PDB ではない\n", encoding="utf-8")
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(PDB=str(broken))]), "small-molecule"
    )
    assert not report.ok


def test_chain_not_in_pdb_is_refused(tmp_path: Path) -> None:
    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row(LIGAND_CHAINS="Z")]), "ppi")
    assert not report.ok
    issue = next(i for i in report.errors if i.code == "invalid_chains")
    assert "Z" in issue.message
    assert "あるのは" in issue.message, "実在する鎖を示して直し方が分かるようにする"


def test_metal_warns(tmp_path: Path) -> None:
    """金属は通常の非結合パラメータでは流れ出し、目的の相互作用の幾何を壊す。"""
    report = validate_file(
        write_csv(
            tmp_path / "in.csv",
            [smallmol_row(PDB=str(WITH_METAL))],
        ),
        "small-molecule",
    )
    assert report.ok
    assert any("金属" in i.message for i in report.warnings)


# --------------------------------------------------------------------------
# PPI の界面
# --------------------------------------------------------------------------
def test_chains_that_do_not_touch_are_refused(tmp_path: Path) -> None:
    """**MD を流し終えてから『相互作用ゼロ』として気付くより、入口で落とす。**"""
    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row(PDB=str(APART))]), "ppi")
    assert not report.ok
    issue = next(i for i in report.errors if i.code == "no_interface")
    assert "界面を作っていない" in issue.message
    assert str(MIN_INTERFACE_CONTACTS) in issue.message


def test_a_chain_break_is_reported_before_the_md(tmp_path: Path) -> None:
    """**100 ns の MD の後に「鎖が切れていた」と気付かせない。**

    調製は切断を扱える（鎖を分けて終端処理する）ので警告に留める。ただし
    「未観測の領域の接触は測れない」ことは結果の読み方を変えるので、入口で言う。
    """
    lines = [
        line
        for line in TOUCHING.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.startswith(("ATOM  ", "HETATM"))
        and not (line[21] == "B" and int(line[22:26]) in {10, 11, 12, 13})
    ]
    gapped = tmp_path / "gapped.pdb"
    gapped.write_text("".join(lines) + "END\n", encoding="utf-8")

    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row(PDB=str(gapped))]), "ppi")
    assert report.ok, "切断は拒否ではなく警告"
    issue = next(i for i in report.warnings if "切れている" in i.message)
    assert "B:SER9" in issue.message and "B:ALA14" in issue.message
    assert "キャップ" in issue.message or "荷電末端" in issue.message

    strict = validate_file(
        write_csv(tmp_path / "in2.csv", [ppi_row(PDB=str(gapped))]), "ppi", strict=True
    )
    assert not strict.ok


def test_residues_that_will_be_dropped_are_reported(tmp_path: Path) -> None:
    """落とす残基を入口で名指しする。`COFACTOR` に書けば残ることも言う。"""
    report = validate_file(
        write_csv(tmp_path / "in.csv", [ppi_row(PDB=str(WITH_METAL), LIGAND_CHAINS="A")]), "ppi"
    )
    assert any("ZN" in i.message and "落とす" in i.message for i in report.warnings)


def test_same_chain_on_both_sides_is_refused(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [ppi_row(LIGAND_CHAINS="A,B", RECEPTOR_CHAINS="B")]),
        "ppi",
    )
    assert not report.ok
    assert any("両側にある" in i.message for i in report.errors)


def test_ligand_taking_all_chains_is_refused(tmp_path: Path) -> None:
    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row(LIGAND_CHAINS="A,B")]), "ppi")
    assert not report.ok
    assert any("受容体側の鎖が無い" in i.message for i in report.errors)


def test_ligand_resid_range_is_parsed(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [ppi_row(LIGAND_RESID_RANGE="2-5")]), "ppi"
    )
    assert report.ok
    assert report.rows[0].ligand_resid_range == (2, 5)  # type: ignore[union-attr]


@pytest.mark.parametrize("bad", ["5-2", "abc", "3"])
def test_bad_ligand_resid_range(tmp_path: Path, bad: str) -> None:
    report = validate_file(write_csv(tmp_path / "in.csv", [ppi_row(LIGAND_RESID_RANGE=bad)]), "ppi")
    assert any(i.column == "LIGAND_RESID_RANGE" for i in report.errors)


# --------------------------------------------------------------------------
# 報告の形
# --------------------------------------------------------------------------
def test_report_payload_is_machine_readable(tmp_path: Path) -> None:
    report = validate_file(
        write_csv(tmp_path / "in.csv", [smallmol_row(), smallmol_row(ID="bad/id")]),
        "small-molecule",
    )
    payload = report.to_payload()
    assert payload["mode"] == "small-molecule"
    assert payload["n_rows"] == 2
    assert payload["valid"] is False
    assert payload["n_errors"] >= 1
    assert isinstance(payload["issues"], list)
    assert payload["ids"] == ["L1"], "通った行の ID だけが並ぶ"


def test_hint_cannot_be_empty() -> None:
    """対処法を書けない指摘を作れないようにしてある。"""
    from kagigata.inputs.report import Issue

    with pytest.raises(ValueError, match="hint は必須"):
        Issue("some_code", "何か", "")


# --------------------------------------------------------------------------
# snapshot モード — 1 つのモードで 2 形を受ける
#
# **このモードで最も高くつく誤りは「座標系の不一致」である。** MD を流さないので
# 速く終わり、意味のない成果物がすぐ出る。不一致は 2 通りに現れるので、
# 片方だけ見るともう片方を素通りする（遠い / めり込んでいる）。
# --------------------------------------------------------------------------
def _snapshot_sdf(path: Path, *, offset: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Path:
    """クランビンの表面に載せたフェノールの SDF。

    **置き場は探索して決め、条件を満たしたことを assert する**（固定値を書かない。
    分子の向きで原子レベルの距離が変わるので、重心の位置だけでは決まらない）。
    採るのは:

    - 受容体の重原子との最短距離が 2.6 Å 以上（H 結合より近くしない）
    - 5.0 Å 以内の接触が `MIN_INTERFACE_CONTACTS` 以上（ポケットに載っている）

    `offset` を足すと、座標系の不一致（遠くに落ちる側）を再現できる。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.inputs.contacts import count_contacts_near, min_distance_to
    from kagigata.inputs.structure import read_structure

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=20261207) == 0
    conformer = molecule.GetConformer()
    coordinates = np.array(
        [list(conformer.GetAtomPosition(i)) for i in range(molecule.GetNumAtoms())]
    )
    heavy = [i for i, atom in enumerate(molecule.GetAtoms()) if atom.GetAtomicNum() != 1]

    info = read_structure(RECEPTOR)
    atoms = info.heavy_atoms(None)
    centre = atoms.mean(axis=0)
    # いちばん外に出ている原子の外側に置く（ポケットではなく表面でよい。
    # ここで見たいのは検証が通ることだけである）。
    surface = atoms[int(np.argmax(np.linalg.norm(atoms - centre, axis=1)))]
    outward = (surface - centre) / np.linalg.norm(surface - centre)

    for step in np.arange(2.0, 9.0, 0.25):
        moved = coordinates - coordinates.mean(axis=0) + surface + outward * float(step)
        points = moved[heavy]
        if (
            min_distance_to(info, None, points) >= 2.6
            and count_contacts_near(info, None, points) >= MIN_INTERFACE_CONTACTS
        ):
            break
    else:  # pragma: no cover - 届かないなら前提が崩れている
        raise AssertionError("条件を満たす置き場が見つからない")

    moved = moved + np.array(offset)
    for index in range(molecule.GetNumAtoms()):
        conformer.SetAtomPosition(index, moved[index].tolist())
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def test_a_snapshot_row_with_chains_is_accepted(tmp_path: Path) -> None:
    """**PPI の形。** 既存の PPI 入力と同じ列で、MD の列が無いだけ。"""
    csv_path = write_csv(
        tmp_path / "in.csv",
        [{"ID": "s1", "PDB": str(TOUCHING), "LIGAND_CHAINS": "B", "RECEPTOR_CHAINS": "A"}],
    )

    report = validate_file(csv_path, "snapshot")

    assert report.ok, [issue.message for issue in report.issues]
    assert len(report.rows) == 1
    row = report.rows[0]
    assert row.mode == "snapshot"
    assert row.ligand_is_chains is True
    assert row.ligand_sdf is None


def test_a_snapshot_row_with_a_posed_sdf_is_accepted(tmp_path: Path) -> None:
    """**低分子の形。** 配位子は入力 PDB の外にあり、SDF が化学と座標を決める。"""
    sdf = _snapshot_sdf(tmp_path / "lig.sdf")
    csv_path = write_csv(
        tmp_path / "in.csv", [{"ID": "s1", "PDB": str(RECEPTOR), "LIGAND_SDF": str(sdf)}]
    )

    report = validate_file(csv_path, "snapshot")

    assert report.ok, [issue.message for issue in report.issues]
    row = report.rows[0]
    assert row.ligand_is_chains is False
    assert row.ligand_sdf == sdf
    # 受容体鎖は空のままにせず、全ポリマー鎖に解決すること。
    assert row.receptor_chains, "空だと近さの計算で受容体が空集合になる"


def test_both_ligand_columns_is_refused(tmp_path: Path) -> None:
    """**どちらを解析したか分からなくなるので拒否する。** 片方を黙って採らない。"""
    sdf = _snapshot_sdf(tmp_path / "lig.sdf")
    csv_path = write_csv(
        tmp_path / "in.csv",
        [
            {
                "ID": "s1",
                "PDB": str(TOUCHING),
                "LIGAND_SDF": str(sdf),
                "LIGAND_CHAINS": "B",
            }
        ],
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert any("両方が埋まっている" in issue.message for issue in report.issues)


def test_neither_ligand_column_is_refused(tmp_path: Path) -> None:
    csv_path = write_csv(
        tmp_path / "in.csv", [{"ID": "s1", "PDB": str(TOUCHING), "LIGAND_CHAINS": ""}]
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert any("どちらも空" in issue.message for issue in report.issues)


def test_a_header_without_either_ligand_column_is_refused_once(tmp_path: Path) -> None:
    """**ファイル全体の問題は行数ぶん繰り返さない。** ヘッダで 1 回言う。"""
    csv_path = write_csv(
        tmp_path / "in.csv",
        [{"ID": f"s{i}", "PDB": str(TOUCHING)} for i in range(3)],
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    header_issues = [issue for issue in report.issues if "どちらかが要る" in issue.message]
    assert len(header_issues) == 1, [issue.message for issue in report.issues]


@pytest.mark.parametrize("column", ["MD_NS", "REPLICAS", "N_POSES", "CHAIN", "SMILES"])
def test_columns_that_cannot_be_honoured_are_refused(tmp_path: Path, column: str) -> None:
    """**満たせない列は黙って無視せず拒否する。**

    `MD_NS` を書いた人は MD が走ると思っているし、`CHAIN` を書いた人は受容体鎖を
    指定したと思っている。どちらも黙って無視されるのが最悪である。
    """
    csv_path = write_csv(
        tmp_path / "in.csv",
        [{"ID": "s1", "PDB": str(TOUCHING), "LIGAND_CHAINS": "B", column: "1"}],
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    named = [issue for issue in report.issues if issue.column == column]
    assert named, [issue.message for issue in report.issues]
    assert named[0].severity == "error"
    assert named[0].hint


def test_a_ligand_in_another_coordinate_frame_is_refused(tmp_path: Path) -> None:
    """**座標系の不一致: 遠くに落ちる側。** 接触が 0 件になる。"""
    sdf = _snapshot_sdf(tmp_path / "lig.sdf", offset=(500.0, 0.0, 0.0))
    csv_path = write_csv(
        tmp_path / "in.csv", [{"ID": "s1", "PDB": str(RECEPTOR), "LIGAND_SDF": str(sdf)}]
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    codes = {issue.code for issue in report.issues}
    assert "no_interface" in codes, [issue.message for issue in report.issues]


def test_a_ligand_buried_in_the_receptor_is_refused(tmp_path: Path) -> None:
    """**座標系の不一致: めり込む側。** 最短距離が化学的にあり得ない。

    `offset` を 0 にすると重心が受容体の重原子に重なるので、必ず 1.2 Å を下回る。
    接触数は多いので、この反例は**距離の床だけが捕まえられる**。
    """
    sdf = _snapshot_sdf(tmp_path / "lig.sdf")
    # 重心ではなく全原子を受容体の原子に寄せて、確実にめり込ませる。
    from rdkit import Chem

    from kagigata.inputs.structure import read_structure

    molecule = next(iter(Chem.SDMolSupplier(str(sdf), removeHs=False)))
    conformer = molecule.GetConformer()
    target = read_structure(RECEPTOR).heavy_atoms(None)[0]
    for index in range(molecule.GetNumAtoms()):
        conformer.SetAtomPosition(index, target.tolist())
    writer = Chem.SDWriter(str(sdf))
    try:
        writer.write(molecule)
    finally:
        writer.close()

    csv_path = write_csv(
        tmp_path / "in.csv", [{"ID": "s1", "PDB": str(RECEPTOR), "LIGAND_SDF": str(sdf)}]
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert any("めり込んでいる" in issue.message for issue in report.issues)


def test_snapshot_chains_that_do_not_touch_are_refused(tmp_path: Path) -> None:
    """**接触していない 2 鎖。** PPI と同じ関数・同じ閾値で判定する。"""
    csv_path = write_csv(
        tmp_path / "in.csv",
        [{"ID": "s1", "PDB": str(APART), "LIGAND_CHAINS": "B", "RECEPTOR_CHAINS": "A"}],
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert any(issue.code == "no_interface" for issue in report.issues)
    assert any(str(MIN_INTERFACE_CONTACTS) in issue.message for issue in report.issues)


def test_a_resid_range_with_a_posed_sdf_is_refused(tmp_path: Path) -> None:
    """`LIGAND_RESID_RANGE` は鎖の形だけの列。SDF の配位子に残基範囲は無い。"""
    sdf = _snapshot_sdf(tmp_path / "lig.sdf")
    csv_path = write_csv(
        tmp_path / "in.csv",
        [
            {
                "ID": "s1",
                "PDB": str(RECEPTOR),
                "LIGAND_SDF": str(sdf),
                "LIGAND_RESID_RANGE": "1-5",
            }
        ],
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert any(issue.code == "conflicting_arguments" for issue in report.issues)


def test_a_broken_sdf_is_named(tmp_path: Path) -> None:
    sdf = tmp_path / "lig.sdf"
    sdf.write_text("これは分子ではない\n", encoding="utf-8")
    csv_path = write_csv(
        tmp_path / "in.csv", [{"ID": "s1", "PDB": str(RECEPTOR), "LIGAND_SDF": str(sdf)}]
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert any(issue.code == "invalid_ligand_sdf" for issue in report.issues)


def test_validate_writes_nothing_for_snapshot(tmp_path: Path) -> None:
    """**拒否で終わってもディレクトリは無傷。** 計算に入る前の門である。"""
    work = tmp_path / "work"
    work.mkdir()
    csv_path = write_csv(work / "in.csv", [{"ID": "s1", "PDB": str(APART), "LIGAND_CHAINS": "B"}])
    before = sorted(p.name for p in work.iterdir())

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert sorted(p.name for p in work.iterdir()) == before
    assert csv_path.read_text(encoding="utf-8").startswith("ID,PDB,LIGAND_CHAINS")


def test_a_refused_column_does_not_hide_the_row_problems(tmp_path: Path) -> None:
    """**1 パスで全部返すという約束を、拒否する列が壊さないこと。**

    実行して見つけた欠陥: ヘッダのエラーで行の検査を飛ばしていたので、`MD_NS` が
    1 つあるだけで「界面が無い」が隠れた。利用者は `MD_NS` を消して流し直して
    から初めて本当の問題を知ることになる（AI エージェントには特に高くつく往復）。

    短絡が要るのは「列の構成が壊れていて全行が同じ誤りを出す」ときだけである。
    """
    csv_path = write_csv(
        tmp_path / "in.csv",
        [
            {
                "ID": "s1",
                "PDB": str(APART),
                "LIGAND_CHAINS": "B",
                "RECEPTOR_CHAINS": "A",
                "MD_NS": "100",
            }
        ],
    )

    report = validate_file(csv_path, "snapshot")

    codes = {issue.code for issue in report.issues}
    assert "invalid_input_csv" in codes, [i.message for i in report.issues]
    assert "no_interface" in codes, [i.message for i in report.issues]


def test_a_broken_column_set_still_short_circuits(tmp_path: Path) -> None:
    """**逆向きも守る。** 列の構成が壊れているなら行の検査は飛ばす。

    どちらの配位子の列も無ければ、全行が「どちらも空」を出すので本当の問題が
    埋もれる。ヘッダで 1 回言って止める。
    """
    csv_path = write_csv(
        tmp_path / "in.csv",
        [{"ID": f"s{i}", "PDB": str(APART)} for i in range(5)],
    )

    report = validate_file(csv_path, "snapshot")

    assert not report.ok
    assert report.n_rows == 0, "行の検査に進んでいる"
    assert len([i for i in report.issues if "どちらかが要る" in i.message]) == 1
