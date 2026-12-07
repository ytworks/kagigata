"""視覚出力（PyMOL の色・2D 相互作用図・3D ノートブック）。**CPU のみ。**

ここが守るのは「絵が嘘をつかないこと」である。数値の検査は
`test_tail_integration.py` と `test_output_schema.py` が持つ。絵に固有の
壊れ方は 3 つあり、どれも落ちずに静かに起きる:

1. 種を語彙に足して色を足し忘れる → 既定の色に倒れる（白い球は背景に溶けた）
2. 残基ラベルが潰れる → 挿入コードと負の残基番号が別の残基に化ける
3. ノートブックが開けない JSON になる → Jupyter が黙って「壊れています」と言う
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest

from kagigata.exports import colours
from kagigata.io.schema import COLUMN_NAMES
from kagigata.io.vocabulary import PHARMACOPHORE_TYPES, TIERS


# --------------------------------------------------------------------------
# 色の網羅性
# --------------------------------------------------------------------------
def test_every_pharmacophore_type_has_a_colour() -> None:
    """**語彙の全種に色がある。**

    修正前のコードでは `LumpedHydrophobe` が表に無く、`COLOURS.get(..., "white")`
    が働いて**疎水接触の主役が白い球**で描かれていた（実測で、低分子の run の
    rank 1 がその種）。色が無いことは例外にならず既定の色に倒れるので、
    機械に数えさせるしかない。
    """
    missing = [name for name in PHARMACOPHORE_TYPES if name not in colours.COLOURS]
    assert not missing, f"色の無いファーマコフォア種: {missing}"


def test_the_pymol_and_css_tables_cover_the_same_types() -> None:
    """**PyMOL の色名と CSS の色は 1 行で対になっている。**

    2 つの表に分けると片方だけに種が足され、同じ点が PyMOL とノートブックで
    別の色に出る。そうなると、どちらが正しいか読み手には分からない。
    """
    for name, entry in colours.COLOURS.items():
        assert entry.pymol, f"{name} に PyMOL の色名が無い"
        assert entry.css.startswith("#"), f"{name} の CSS 色が 16 進でない: {entry.css!r}"
        assert len(entry.css) == 7, f"{name} の CSS 色の桁が違う: {entry.css!r}"


def test_distinguishable_hydrophobe_colours() -> None:
    """**`Hydrophobe` と `LumpedHydrophobe` は別の色。**

    同じ疎水接触から 2 通りの座標定義（構成原子と基の重心）で行が出るので、
    同じ色だと重なった球が 1 つに見え、どちらの定義の点か絵から読めない。
    """
    assert colours.COLOURS["Hydrophobe"].css != colours.COLOURS["LumpedHydrophobe"].css
    assert colours.COLOURS["Hydrophobe"].pymol != colours.COLOURS["LumpedHydrophobe"].pymol


def test_an_unknown_type_is_loud_not_invisible() -> None:
    """知らない種は**目立つ色**にする。白は背景に溶けて気付けなかった。"""
    fallback = colours.colour_of("NotAFamily")
    assert fallback == colours.FALLBACK
    assert fallback.pymol not in {"white", "grey80"}


def test_every_tier_has_an_opacity() -> None:
    """ティアの語彙と透明度の表が対応する。"""
    missing = [tier for tier in TIERS if tier not in colours.TRANSPARENCY]
    assert not missing, f"透明度の無いティア: {missing}"
    # core がいちばん濃い（絵の主張の強さがティアと一致する）。
    assert colours.opacity_of("core") > colours.opacity_of("supporting")
    assert colours.opacity_of("supporting") > colours.opacity_of("marginal")


def test_the_pymol_script_uses_the_shared_table() -> None:
    """PyMOL スクリプトの色は共有の表から来る（2 か所に持たない）。"""
    from kagigata.exports import pymol_out

    projected = dict(pymol_out.COLOURS)
    transparency = dict(pymol_out.TRANSPARENCY)
    assert projected == {name: entry.pymol for name, entry in colours.COLOURS.items()}
    assert transparency == colours.TRANSPARENCY


# --------------------------------------------------------------------------
# 2D 相互作用図（ProLIF の LigNetwork）
# --------------------------------------------------------------------------
#: ベンザミジン（本番の `examples/trypsin` と同じ配位子）。
#: 水素を足した並びが `N1 C2 N3 C4…C9 H10…H18` になる（実測で確認した本番の命名）。
_BENZAMIDINE = "NC(=[NH2+])c1ccccc1"


@pytest.fixture
def ligand_sdf(tmp_path: Path) -> Path:
    """本番と同じ形の `ligand.sdf`（水素付き・立体配座あり）。

    **立体配座を入れる。** 2D 図はポーズの配座に合わせて描くので、配座が無いと
    その経路が通らない（本番の SDF はドッキングポーズなので必ず持っている）。
    """
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.AddHs(Chem.MolFromSmiles(_BENZAMIDINE))
    assert AllChem.EmbedMolecule(molecule, randomSeed=20261207) == 0
    path = tmp_path / "ligand.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _row(**overrides: Any) -> dict[str, Any]:
    """出力 CSV の 1 行。**全列を持つ**（本番の行と同じ形で渡す）。"""
    row = dict.fromkeys(COLUMN_NAMES, "")
    row.update(
        {
            "ID": "ben1",
            "tier": "core",
            "rank": 1,
            "source_mode": "small-molecule",
            "binding_mode_id": "pose_0",
            "protein_chain": "A",
            "protein_resseq": 189,
            "protein_resname": "ASP",
            "interaction_type": "Hydrophobic",
            "pharmacophore_type": "Hydrophobe",
            "ligand_atom_names": "C4",
            "occupancy": 0.9,
            "mean_distance_a": 3.8,
        }
    )
    row.update(overrides)
    return row


def test_atom_names_map_back_to_the_sdf_atom_order(ligand_sdf: Path) -> None:
    """**原子名 → RDKit の原子番号。** 規則は `<元素記号><番号+1>`。

    実測（`runs/gaff2-check`）: SDF が `N C N C C C C C C H×9`、部分集合トポロジが
    `N1 C2 N3 C4 … H18`。この対応が崩れると 2D 図が別の原子に辺を引く。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import atom_indices_by_name, read_ligand

    molecule = read_ligand(ligand_sdf)
    by_name = atom_indices_by_name(molecule)
    assert by_name["N1"] == 0
    assert by_name["C6"] == 5
    assert molecule.GetAtomWithIdx(by_name["C6"]).GetSymbol() == "C"
    assert molecule.GetAtomWithIdx(by_name["H10"]).GetSymbol() == "H"
    # **水素まで入る。** `removeHs=False` でないと並びが全部ずれる。
    assert len(by_name) == molecule.GetNumAtoms() == 18


def test_an_atom_name_that_is_not_in_the_molecule_is_dropped_with_a_reason(
    ligand_sdf: Path,
) -> None:
    """**推測で埋めない。** 元素が合わない名前は落として理由を残す。

    `N6` は 6 番目が炭素なので存在しない。別の原子に当てるより落ちるほうがよい
    （間違った原子に辺を引いた図は、間違っていることが分からない）。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    drawn = records_for([_row(ligand_atom_names="N6")], read_ligand(ligand_sdf))
    assert not drawn.edges
    assert len(drawn.dropped) == 1
    assert "分子に無い原子名" in drawn.dropped[0]["reason"]
    assert "N6" in drawn.dropped[0]["reason"]


def test_a_donor_puts_the_hydrogen_second(ligand_sdf: Path) -> None:
    """**`HBDonor` は `atoms[1]` が描画される**（prolif の `_DISPLAYED_ATOM`）。

    保存されている原子名は `";".join(sorted(...))` で綴り順に潰れているので
    元の順序が無い（`H10;N1` の H が先に来る）。順序は化学から決め直す。
    **原子番号で水素を判定する** — 単独の Hg イオンは原子名が `HG1` で、
    名前では水素と区別できない。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = read_ligand(ligand_sdf)
    drawn = records_for([_row(interaction_type="HBDonor", ligand_atom_names="H10;N1")], molecule)
    atoms = drawn.edges[0]["atoms"]
    assert len(atoms) == 2
    assert molecule.GetAtomWithIdx(atoms[0]).GetAtomicNum() != 1, "重原子が先"
    assert molecule.GetAtomWithIdx(atoms[1]).GetAtomicNum() == 1, "水素が後"


def test_a_ring_interaction_uses_the_defining_atoms(ligand_sdf: Path) -> None:
    """**π 系は環の全原子が要る**（prolif が重心を計算する）。

    接触原子（環のうち触った 1〜2 個）では重心が環の中心にならない。座標を
    決めた fdef の定義原子（`point_atoms`）が環そのものなので、そちらを使う。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    drawn = records_for(
        [
            _row(
                interaction_type="PiStacking",
                pharmacophore_type="Aromatic",
                ligand_atom_names="C6;C8",
                point_atoms="C4+C5+C6+C7+C8+C9",
            )
        ],
        read_ligand(ligand_sdf),
    )
    assert drawn.edges[0]["atoms"] == (3, 4, 5, 6, 7, 8)


def test_a_ring_interaction_without_enough_atoms_is_dropped(ligand_sdf: Path) -> None:
    """環の重心を出せないときは落とす（prolif の中で落ちるより先に止める）。"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    drawn = records_for(
        [_row(interaction_type="PiStacking", ligand_atom_names="C6;C8", point_atoms="")],
        read_ligand(ligand_sdf),
    )
    assert not drawn.edges
    assert "環の重心" in drawn.dropped[0]["reason"]


def test_candidate_rows_are_counted_not_drawn(ligand_sdf: Path) -> None:
    """候補の行は辺にしない（同じ接触の別の座標定義）。**数は記録に残す。**"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    rows = [_row(), _row(candidate_of="A189-Hydrophobic-c4", ligand_atom_names="C5")]
    drawn = records_for(rows, read_ligand(ligand_sdf))
    assert len(drawn.edges) == 1
    assert any("候補の行" in item["reason"] for item in drawn.dropped)
    assert any("1 行" in str(item["what"]) for item in drawn.dropped)


def test_rows_below_the_occupancy_threshold_are_dropped_with_a_reason(
    ligand_sdf: Path,
) -> None:
    """閾値で落ちた行は数と理由を残す。**「相互作用が無い」と区別できるように。**"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    drawn = records_for([_row(occupancy=0.02)], read_ligand(ligand_sdf), min_occupancy=0.1)
    assert not drawn.edges
    assert "占有率" in drawn.dropped[0]["reason"]


def test_the_occupancy_becomes_the_edge_width(ligand_sdf: Path) -> None:
    """**占有率が辺の太さになる**（これが「MD の結果に基づいた図」の中身）。

    prolif は `width = weight * 6` で描く（実測）。占有率をそのまま weight に
    入れているので、太い辺は持続的な接触である。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import build_network, read_ligand, records_for

    molecule = read_ligand(ligand_sdf)
    drawn = records_for([_row(occupancy=0.75)], molecule)
    network = build_network(drawn, molecule)
    sink = io.StringIO()
    network.save(sink)  # 辺を組ませる（HTML を書くときに作られる）
    assert sink.getvalue()
    interaction_edges = [edge for edge in network.edges if edge.get("group") == "interaction"]
    assert len(interaction_edges) == 1
    # **係数は prolif が持つ。** 数字を写すとあちらが変えた日にこちらが
    # 「太さは占有率」を検査しないまま通る。
    assert interaction_edges[0]["width"] == pytest.approx(0.75 * network._max_interaction_width)


def test_insertion_codes_and_negative_residue_numbers_survive(
    tmp_path: Path, ligand_sdf: Path
) -> None:
    """**挿入コードと負の残基番号がラベルに残る。**

    prolif の `ResidueId.from_string` は `"ASP113A.A"` を `ASP113.A` に、
    `"LEU-1.A"` を `LEU0`（鎖も落ちる）に潰す。`str(ResidueId(...))` を経由して
    ラベルを作ると、**挿入コードの違う 2 残基が図の上で同じ箱になる** — この
    リポジトリが `identity_of` で直したのと同じ壊れ方である。
    `_make_interactions` は渡した文字列をそのままラベルに使うので、自分で組めば残る。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    rows = [
        _row(protein_resname="ASP", protein_resseq=113, protein_icode="A"),
        _row(
            protein_resname="LEU",
            protein_resseq=-1,
            ligand_atom_names="C5",
            interaction_type="Hydrophobic",
        ),
    ]
    path, payload = write_lignetwork(tmp_path / "lignetwork.html", rows, ligand_sdf)
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "ASP113A.A" in text, "挿入コードが落ちている"
    assert "LEU-1.A" in text, "負の残基番号が潰れている"
    assert payload["residues"] == ["ASP113A.A", "LEU-1.A"]


def test_no_html_is_written_when_there_is_nothing_to_draw(tmp_path: Path, ligand_sdf: Path) -> None:
    """**空の図を書かない。** 代わりに落とした理由を記録に残す。

    空の HTML があると「相互作用が無かった」と読めるが、実際は閾値で全部
    落ちたのかもしれない。書かないで理由を残すほうが区別できる。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    target = tmp_path / "lignetwork.html"
    path, payload = write_lignetwork(target, [_row(occupancy=0.0)], ligand_sdf)
    assert path is None
    assert not target.exists()
    assert payload["n_edges"] == 0
    assert payload["n_dropped"] == 1
    assert "書いていない" in payload["note"]


# --------------------------------------------------------------------------
# 3D ノートブック（py3Dmol）
# --------------------------------------------------------------------------
#: 挿入コード（113 と 113A）と負の残基番号を持つ最小の PDB。
#: **桁をずらさないこと** — 通し番号は 7-11 桁、鎖は 22 桁、残基番号は 23-26 桁、
#: 挿入コードは 27 桁（3Dmol のパーサと同じ切り方）。
_PDB_WITH_ICODES = """\
ATOM      1  N   ASP A 113      0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ASP A 113      1.000   0.000   0.000  1.00  0.00           C
ATOM      3  N   TYR A 113A     2.000   0.000   0.000  1.00  0.00           N
ATOM      4  CA  TYR A 113A     3.000   0.000   0.000  1.00  0.00           C
ATOM      5  N   LEU A  -1      4.000   0.000   0.000  1.00  0.00           N
END
"""


def _write_notebook(
    tmp_path: Path, rows: list[dict[str, Any]], **overrides: Any
) -> tuple[Path, dict[str, Any]]:
    from kagigata.exports.notebook import write_notebook

    exports = tmp_path / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    options: dict[str, Any] = {
        "reference_pdb": tmp_path / "reference.pdb",
        "source_mode": "ppi",
        "row_id": "r1",
    }
    options.update(overrides)
    return write_notebook(exports, rows, **options)


def test_the_notebook_is_a_valid_nbformat_4_document(tmp_path: Path) -> None:
    """**Jupyter が開ける JSON であること。**

    nbformat 4 の code セルは `outputs` と `execution_count` を必須にしている。
    欠けると Jupyter は「ノートブックが壊れています」と言って開かない —
    `nbformat` を使わずに組んでいるので、形は自分で検査するしかない。
    """
    import json

    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    path, _ = _write_notebook(tmp_path, [_row(source_mode="ppi")])

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["nbformat"] == 4
    assert document["metadata"]["kernelspec"]["name"] == "python3"
    assert document["cells"], "セルが無い"
    for cell in document["cells"]:
        assert cell["cell_type"] in {"code", "markdown"}
        assert cell["source"], f"中身の無いセル: {cell['cell_type']}"
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_the_reference_structure_is_copied_with_its_hash(tmp_path: Path) -> None:
    """**構造を複製する。** CSV の `reference_pdb` は相対パスで作業ディレクトリに依る。

    複製すれば `exports/` だけを渡して開ける。sha256 を残すので来歴は切れない。
    """
    from kagigata.files import sha256_of

    reference = tmp_path / "reference.pdb"
    reference.write_text(_PDB_WITH_ICODES, encoding="utf-8")
    path, record = _write_notebook(tmp_path, [_row()])

    copied = path.parent / record["reference"]["path"]
    assert copied.is_file()
    assert copied.read_text(encoding="utf-8") == _PDB_WITH_ICODES
    assert record["reference"]["sha256"] == sha256_of(reference)
    assert record["reference"]["source"] == str(reference)


def test_insertion_codes_select_different_atoms(tmp_path: Path) -> None:
    """**挿入コードの違う残基は別の原子を選ぶ。**

    3Dmol の選択で残基番号を使うと `resi 113` が `113A` も掴む（PyMOL
    スクリプトで `resi 113A` と書いて直した [P1] 欠陥と同じもの）。だから
    参照 PDB をこちらで読んで原子の通し番号に解いてある。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(protein_resname="ASP", protein_resseq=113, interaction_id="a"),
        _row(protein_resname="TYR", protein_resseq=113, protein_icode="A", interaction_id="b"),
        _row(protein_resname="LEU", protein_resseq=-1, interaction_id="c"),
    ]
    _path, record = _write_notebook(tmp_path, rows)

    # **113 と 113A は別の原子。** 残基番号だけで選ぶと両方掴む。
    assert record["residues"]["ASP113.A"]["serials"] == [1, 2]
    assert record["residues"]["TYR113A.A"]["serials"] == [3, 4]
    assert not set(record["residues"]["ASP113.A"]["serials"]) & set(
        record["residues"]["TYR113A.A"]["serials"]
    ), "挿入コードが混ざっている"
    # **負の残基番号も解ける**（部分集合トポロジでは 9999 になる番号）。
    assert record["residues"]["LEU-1.A"]["serials"] == [5]


def test_the_notebook_looks_the_residue_up_instead_of_spelling_it(tmp_path: Path) -> None:
    """**ラベルは行ごとに解いて渡す。**

    ノートブックの側で綴りを組むと（挿入コードを入れ忘れるなど）照合表の鍵と
    食い違い、接触残基の棒が静かに出なくなる。だから `interaction_id` →
    ラベルの対応を記録に入れる。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [_row(protein_resseq=113, protein_icode="A", interaction_id="A113A-Hydrophobic-c1-s0")]
    _path, record = _write_notebook(tmp_path, rows)
    assert record["row_residue"] == {"A113A-Hydrophobic-c1-s0": "ASP113A.A"}
    assert set(record["row_residue"].values()) <= set(record["residues"])


def test_residues_absent_from_the_reference_are_named(tmp_path: Path) -> None:
    """**参照 PDB に無い残基を名指しする。**

    膜は系の組み立て時に足すので、脂質の接触は入力 PDB に相手が居ない
    （`membrane.exclude_lipid_interactions: false` の run）。点は描けるが
    棒は出ない、という事実を記録に残す。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [_row(protein_resname="POP", protein_resseq=9001, protein_chain="M")]
    _path, record = _write_notebook(tmp_path, rows)

    assert record["residues_not_in_reference"] == ["POP9001.M"]
    assert any("参照 PDB に無い残基" in note["reason"] for note in record["notes"])


def test_a_missing_reference_is_reported_not_guessed(tmp_path: Path) -> None:
    """参照 PDB が無くてもノートブックは書く。**理由を記録に残す。**

    `reference_pdb` は相対パスなので、`report` を別の作業ディレクトリから
    叩くと外れる。そのとき点だけを描くのは正しい（座標は CSV にある）が、
    構造が出ない理由が分からないと「壊れている」と読まれる。
    """
    path, record = _write_notebook(tmp_path, [_row()], reference_pdb="no/such/file.pdb")

    assert path.is_file()
    assert record["reference"]["path"] == ""
    assert not (path.parent / "viewer" / "reference.pdb").exists()
    assert any("見つからない" in note["reason"] for note in record["notes"])


def test_the_worst_frame_verdict_is_reported(tmp_path: Path) -> None:
    """**最悪の `frame_verdict` を出す。** 良い方を出すと座標の品質で嘘をつく。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(frame_verdict="GREEN", interaction_id="a"),
        _row(frame_verdict="RED", interaction_id="b"),
        _row(frame_verdict="AMBER", interaction_id="c"),
    ]
    _path, record = _write_notebook(tmp_path, rows)
    assert record["frame_verdict"] == "RED"
    # RED の注意書きが本文に入る（「座標を信用しない」）。
    import json

    document = json.loads((_path).read_text(encoding="utf-8"))
    intro = "".join(document["cells"][0]["source"])
    assert "RED" in intro
    assert "信用しない" in intro


def test_the_small_molecule_ligand_is_copied_and_gets_the_2d_cells(
    tmp_path: Path, ligand_sdf: Path
) -> None:
    """**低分子のリガンドを重ねる。**

    入力 PDB に低分子は存在しないので、これが無いと視覚出力にリガンドが
    一切映らない（PyMOL スクリプトの現状）。2D 図のセルも低分子だけに付く。
    """
    import json

    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    path, record = _write_notebook(
        tmp_path,
        [_row(source_mode="small-molecule")],
        source_mode="small-molecule",
        ligand_sdfs={"pose_0": ligand_sdf},
    )

    assert record["ligands"]["pose_0"]["path"] == "viewer/ligand.pose_0.sdf"
    assert (path.parent / "viewer" / "ligand.pose_0.sdf").is_file()
    sources = "".join("".join(cell["source"]) for cell in json.loads(path.read_text())["cells"])
    assert "save_png" in sources, "PNG を得る唯一の経路がノートブックに無い"
    assert "lignetwork" in sources


def test_ppi_has_no_2d_cells(tmp_path: Path) -> None:
    """**PPI に 2D 図のセルは付かない。** LigNetwork はリガンドの分子を要求する。"""
    import json

    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    path, record = _write_notebook(tmp_path, [_row(source_mode="ppi", ligand_chain="D")])

    assert record["ligands"] == {}
    assert record["ligand_chains"] == ["D"]
    sources = "".join("".join(cell["source"]) for cell in json.loads(path.read_text())["cells"])
    assert "save_png" not in sources


def test_the_notebook_carries_the_shared_colour_table(tmp_path: Path) -> None:
    """**色は共有の表から来る。** PyMOL と違う色で同じ点を描かないため。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    _path, record = _write_notebook(tmp_path, [_row()])

    assert record["colours"] == {name: entry.css for name, entry in colours.COLOURS.items()}
    assert record["fallback_colour"] == colours.FALLBACK.css
    assert record["opacity"]["core"] == colours.opacity_of("core")


def test_the_notebook_does_not_duplicate_the_numbers(tmp_path: Path) -> None:
    """**成果物の数値をノートブックに写さない。**

    写すと CSV と 2 つの真実ができる。ノートブックは実行時に CSV を読むので、
    座標が中に入っていないことを検査する。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    path, _record = _write_notebook(tmp_path, [_row(x=12.3456, y=1.0, z=2.0)])
    text = path.read_text(encoding="utf-8")
    assert "12.3456" not in text
    assert "pharmacophores.csv" in text, "CSV を読む経路が無い"
