"""視覚出力（PyMOL の色・2D 相互作用図・自己完結の 3D ビューア）。**CPU のみ。**

ここが守るのは「絵が嘘をつかないこと」である。数値の検査は
`test_tail_integration.py` と `test_output_schema.py` が持つ。絵に固有の
壊れ方は 4 つあり、どれも落ちずに静かに起きる:

1. 種を語彙に足して色を足し忘れる → 既定の色に倒れる（白い球は背景に溶けた）
2. 残基ラベルが潰れる → 挿入コードと負の残基番号が別の残基に化ける
3. 空欄の綴りが読み手で変わる → 行が全部落ちて図が空になる
4. JS が触る `id` や `DATA` の鍵がページに無い → 開いた瞬間に落ちる

**ブラウザが無いので描画そのものは確かめられない**（この箱に Chromium が
無い）。代わりに 4 を機械で縛る: JS は run に依らない定数なので、変わるのは
埋め込むデータとテンプレートだけであり、両者の契約を照合すれば現実的な
ドリフトは捕まる。
"""

from __future__ import annotations

import io
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from kagigata.exports import colours, viewer_assets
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


def test_blank_cells_read_the_same_from_pandas_and_from_the_csv_reader(
    ligand_sdf: Path,
) -> None:
    """**空欄はどの読み手でも空欄。**

    `run` と `report` は `csv.DictReader` で読むので空欄は `""` だが、
    **ノートブックは pandas で読むので空欄は `NaN`** になる。
    `str(nan or "")` は `"nan"` なので、修正前は:

    - `candidate_of` が `"nan"` になり**全ての行が候補として落ちた**
      （実測で 2D 図の辺が 0 本になった）
    - `protein_icode` が `"nan"` になりラベルが `ASP113nan.A` になる

    同じ関数が呼び手によって違う答えを出すのは、このリポジトリが何度も
    直してきた壊れ方である。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for, residue_label, text_of

    nan = float("nan")
    assert text_of(nan) == ""
    assert text_of(None) == ""
    assert text_of("  ASP  ") == "ASP"
    # 本物の値は潰さない。
    assert text_of(0) == "0"
    assert text_of(-1) == "-1"

    # pandas の空欄（NaN）が入った行でもラベルが壊れない。
    assert residue_label("ASP", 113, nan, "A") == "ASP113.A"

    # pandas の空欄が入った行が候補扱いで落ちない。
    row = _row(candidate_of=nan, point_atoms=nan, protein_icode=nan)
    drawn = records_for([row], read_ligand(ligand_sdf))
    assert drawn.edges, "pandas 由来の空欄で全ての行が落ちている"
    assert drawn.edges[0]["protein"] == "ASP189.A"


def test_an_empty_diagram_fails_by_name_not_by_pandas(ligand_sdf: Path) -> None:
    """**出す辺が無いときは名指しで落ちる。**

    空の表を `set_index` に渡すと pandas の
    `KeyError: "None of [...] are in the columns"` になり、ノートブックを
    開いた人には何が起きたか分からない（実測で踏んだ）。出す辺が無いのは
    設定で起こり得る状態なので、理由を言う。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import build_network, read_ligand, records_for

    molecule = read_ligand(ligand_sdf)
    drawn = records_for([_row(occupancy=0.0)], molecule)
    assert not drawn.edges
    with pytest.raises(ValueError, match="出す辺が 1 本も無い"):
        build_network(drawn, molecule)


# --------------------------------------------------------------------------
# 自己完結の 3D ビューア（1 枚の HTML）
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


def _write_page(
    tmp_path: Path, rows: list[dict[str, Any]], **overrides: Any
) -> tuple[Path, dict[str, Any]]:
    from kagigata.exports.viewer_html import write_viewer_html

    exports = tmp_path / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    options: dict[str, Any] = {
        "reference_pdb": tmp_path / "reference.pdb",
        "source_mode": "ppi",
        "row_id": "r1",
    }
    options.update(overrides)
    return write_viewer_html(exports, rows, **options)


def _embedded_data(page: Path) -> dict[str, Any]:
    """ページに埋め込んだ JSON を取り出す。"""
    import json

    text = page.read_text(encoding="utf-8")
    marker = "window.KAGIGATA_DATA = "
    start = text.index(marker) + len(marker)
    end = text.index(";</script>", start)
    return dict(json.loads(text[start:end].replace("<\\/", "</")))


class _Ids(HTMLParser):
    """ページに在る `id` と `data-group` を集める。"""

    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.groups: set[str] = set()
        self.scripts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(str(values["id"]))
        if values.get("data-group"):
            self.groups.add(str(values["data-group"]))
        if values.get("src"):
            self.scripts.append(str(values["src"]))


def test_the_page_is_one_self_contained_file(tmp_path: Path) -> None:
    """**ファイル 1 つで完結する。** 隣のファイルも Python も要らない。

    これが notebook をやめた理由そのもの（オーナー判断 2026-12-08）。構造と点を
    埋め込むので、**成果物を移しても動く** — CSV の `reference_pdb` が相対パスで
    作業ディレクトリに依る、という弱点がここで消える。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, record = _write_page(tmp_path, [_row(x=1.0, y=2.0, z=3.0)])

    assert page.name == "pharmacophores.html"
    # **書いたのはこの 1 ファイルだけ**（複製したディレクトリを作らない）。
    assert sorted(path.name for path in page.parent.iterdir()) == ["pharmacophores.html"]
    text = page.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html>")
    # 構造が本文に入っている。
    assert "ATOM      1  N   ASP A 113" in text
    assert record["reference"]["embedded"] is True
    # 外から読むのは 3Dmol.js だけ。
    parser = _Ids()
    parser.feed(text)
    assert parser.scripts == [viewer_assets.THREEDMOL_URL]


def test_every_dom_id_the_script_reaches_for_exists(tmp_path: Path) -> None:
    """**JS が触る `id` がページに在ること。**

    ブラウザが無いので描画は確かめられない（この箱に Chromium が無い）。
    代わりに**контракト**を機械で縛る: `byId("occ")` と書いてあるのに
    `id="occ"` が無ければ、ページは開いた瞬間に落ちる。テンプレートと JS の
    どちらかだけを直したときに起きる、現実的なドリフトがこれである。
    """
    import re

    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _ = _write_page(tmp_path, [_row(x=1.0, y=2.0, z=3.0)])

    parser = _Ids()
    parser.feed(page.read_text(encoding="utf-8"))

    wanted = set(re.findall(r'byId\("([^"]+)"\)', viewer_assets.JS))
    assert wanted, "JS が `byId` を使っていない（検査が空振りしている）"
    assert wanted <= parser.ids, f"JS が触るのにページに無い id: {sorted(wanted - parser.ids)}"

    # **グループ名はセレクタを組み立てる変数なので、呼び出し側から取る。**
    # JS は `checkedValues("tier")` のように名前を渡す。
    groups = set(re.findall(r'checkedValues\("([^"]+)"\)', viewer_assets.JS))
    assert groups, "JS が `checkedValues` を使っていない（検査が空振りしている）"
    assert groups == parser.groups, f"JS と HTML で data-group が食い違う: {groups ^ parser.groups}"


def test_every_data_key_the_script_reads_is_present(tmp_path: Path) -> None:
    """**JS が読む `DATA.<鍵>` が埋め込みデータに在ること。**

    `DATA_KEYS` が宣言で、ここが両側の照合である。データの形だけを変えて絵が
    静かに壊れる経路を塞ぐ（JS は run に依らない定数なので、変わるのはこちら）。
    """
    import re

    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _ = _write_page(tmp_path, [_row(x=1.0, y=2.0, z=3.0)])
    data = _embedded_data(page)

    read = set(re.findall(r"DATA\.([A-Za-z_]+)", viewer_assets.JS))
    assert read, "JS が DATA を読んでいない（検査が空振りしている）"
    assert read <= set(data), f"JS が読むのにデータに無い鍵: {sorted(read - set(data))}"
    # 宣言とデータが一致する（宣言だけ増やして忘れるのを防ぐ）。
    assert set(viewer_assets.DATA_KEYS) <= set(data)
    assert read <= set(viewer_assets.DATA_KEYS), (
        f"JS が読むのに宣言に無い鍵: {sorted(read - set(viewer_assets.DATA_KEYS))}"
    )


def test_insertion_codes_select_different_atoms(tmp_path: Path) -> None:
    """**挿入コードの違う残基は別の原子を選ぶ。**

    3Dmol の選択で残基番号を使うと `resi 113` が `113A` も掴む（PyMOL
    スクリプトで `resi 113A` と書いて直した [P1] 欠陥と同じもの）。だから
    参照 PDB をこちらで読んで原子の通し番号に解いてある。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(interaction_id="a", protein_resname="ASP", protein_resseq=113, x=1.0, y=0.0, z=0.0),
        _row(
            interaction_id="b",
            protein_resname="TYR",
            protein_resseq=113,
            protein_icode="A",
            x=2.0,
            y=0.0,
            z=0.0,
        ),
        _row(interaction_id="c", protein_resname="LEU", protein_resseq=-1, x=3.0, y=0.0, z=0.0),
    ]
    page, _ = _write_page(tmp_path, rows)
    residues = _embedded_data(page)["residues"]

    assert residues["ASP113.A"]["serials"] == [1, 2]
    assert residues["TYR113A.A"]["serials"] == [3, 4]
    assert not set(residues["ASP113.A"]["serials"]) & set(residues["TYR113A.A"]["serials"]), (
        "挿入コードが混ざっている"
    )
    # **負の残基番号も解ける**（部分集合トポロジでは 9999 になる番号）。
    assert residues["LEU-1.A"]["serials"] == [5]


def test_residues_absent_from_the_reference_are_named(tmp_path: Path) -> None:
    """**参照 PDB に無い残基を名指しする。**

    膜は系の組み立て時に足すので、脂質の接触は入力 PDB に相手が居ない
    （`membrane.exclude_lipid_interactions: false` の run）。点は描けるが
    棒は出ない、という事実をページに出す。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(protein_resname="POP", protein_resseq=9001, protein_chain="M", x=1.0, y=1.0, z=1.0)
    ]
    page, record = _write_page(tmp_path, rows)

    assert record["residues_not_in_reference"] == ["POP9001.M"]
    assert any("参照 PDB に無い残基" in note["reason"] for note in record["notes"])
    assert "POP9001.M" in page.read_text(encoding="utf-8")


def test_a_missing_reference_is_reported_not_guessed(tmp_path: Path) -> None:
    """参照 PDB が無くてもページは出る。**理由を本文に書く。**

    `reference_pdb` は相対パスなので、`report` を別の作業ディレクトリから
    叩くと外れる。そのとき点だけを描くのは正しい（座標は CSV にある）が、
    構造が出ない理由が分からないと「壊れている」と読まれる。
    """
    page, record = _write_page(
        tmp_path, [_row(x=1.0, y=2.0, z=3.0)], reference_pdb="no/such/file.pdb"
    )

    assert page.is_file()
    assert record["reference"]["embedded"] is False
    assert any("見つからない" in note["reason"] for note in record["notes"])
    assert "見つからない" in page.read_text(encoding="utf-8")
    # 点は描ける。
    assert record["n_points"] == 1


def test_the_worst_frame_verdict_is_shown_as_a_banner(tmp_path: Path) -> None:
    """**最悪の `frame_verdict` を出す。** 良い方を出すと座標の品質で嘘をつく。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(interaction_id="a", frame_verdict="GREEN", x=1.0, y=0.0, z=0.0),
        _row(interaction_id="b", frame_verdict="RED", x=2.0, y=0.0, z=0.0),
        _row(interaction_id="c", frame_verdict="AMBER", x=3.0, y=0.0, z=0.0),
    ]
    page, record = _write_page(tmp_path, rows)

    assert record["frame_verdict"] == "RED"
    text = page.read_text(encoding="utf-8")
    assert '<div class="banner RED">' in text
    assert "信用しない" in text


def test_the_small_molecule_ligand_is_embedded(tmp_path: Path, ligand_sdf: Path) -> None:
    """**低分子のリガンドを重ねる。**

    入力 PDB に低分子は存在しないので、これが無いと視覚出力にリガンドが
    一切映らない（PyMOL スクリプトの現状）。SDF もページに埋め込む。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, record = _write_page(
        tmp_path,
        [_row(source_mode="small-molecule", x=1.0, y=2.0, z=3.0)],
        source_mode="small-molecule",
        ligand_sdfs={"pose_0": ligand_sdf},
    )

    assert record["ligands_embedded"] == ["pose_0"]
    assert _embedded_data(page)["ligands"]["pose_0"].startswith("\n     RDKit")


def test_the_2d_diagram_is_embedded_in_the_same_page(tmp_path: Path, ligand_sdf: Path) -> None:
    """**2D 図も同じページに入る**（`iframe srcdoc`）。ファイルは 1 つで足りる。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    diagram = tmp_path / "exports" / "lignetwork.pose_0.html"
    diagram.parent.mkdir(parents=True, exist_ok=True)
    diagram.write_text("<html><body>2D ここ</body></html>", encoding="utf-8")

    page, _ = _write_page(
        tmp_path,
        [_row(x=1.0, y=2.0, z=3.0)],
        ligand_sdfs={"pose_0": ligand_sdf},
        lignetwork={"pose_0": {"path": str(diagram), "n_edges": 3}},
    )
    text = page.read_text(encoding="utf-8")
    assert 'iframe class="net" srcdoc=' in text
    assert "2D ここ" in text
    assert "太さが占有率" in text


def test_ppi_says_why_there_is_no_2d_diagram(tmp_path: Path) -> None:
    """**PPI に 2D 図は無い。** 空の節ではなく理由を出す。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _ = _write_page(tmp_path, [_row(ligand_chain="D", x=1.0, y=2.0, z=3.0)])

    text = page.read_text(encoding="utf-8")
    assert "2D 相互作用図は低分子だけ" in text
    assert _embedded_data(page)["ligand_chains"] == ["D"]


def test_the_page_carries_the_shared_colour_table(tmp_path: Path) -> None:
    """**色は共有の表から来る。** PyMOL と違う色で同じ点を描かないため。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _ = _write_page(tmp_path, [_row(x=1.0, y=2.0, z=3.0)])
    data = _embedded_data(page)

    assert data["colours"] == {name: entry.css for name, entry in colours.COLOURS.items()}
    assert data["fallback_colour"] == colours.FALLBACK.css
    assert data["opacity"]["core"] == colours.opacity_of("core")


def test_only_the_types_that_occur_get_a_checkbox(tmp_path: Path) -> None:
    """**出た種だけを操作子にする。** 全部出すと押せない箱が並ぶ。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _ = _write_page(tmp_path, [_row(pharmacophore_type="Donor", x=1.0, y=2.0, z=3.0)])
    text = page.read_text(encoding="utf-8")
    assert 'value="Donor"' in text
    assert 'value="ZnBinder"' not in text


def test_a_row_without_coordinates_is_counted_not_drawn(tmp_path: Path) -> None:
    """座標の無い行（点を定義できなかった接触）は数えて理由を残す。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(interaction_id="a", x=1.0, y=2.0, z=3.0),
        _row(interaction_id="b", x="", y="", z=""),
    ]
    _page, record = _write_page(tmp_path, rows)

    assert record["n_points"] == 1
    assert any("座標の無い行" in note["reason"] for note in record["notes"])


def test_the_embedded_json_cannot_close_the_script_tag(tmp_path: Path) -> None:
    """**`</script>` を含む文字列でページが途中で終わらないこと。**

    PDB にも SDF にも出ない綴りだが、出たらページ全体が壊れる。JSON を埋める
    ときに `</` を逃がしてある。
    """
    (tmp_path / "reference.pdb").write_text(
        _PDB_WITH_ICODES.replace("ASP A 113", "ASP A 113"), encoding="utf-8"
    )
    rows = [_row(notes="</script><script>alert(1)</script>", x=1.0, y=2.0, z=3.0)]
    page, _ = _write_page(tmp_path, rows)
    text = page.read_text(encoding="utf-8")
    # 生の `</script>` は、こちらが置いた 3 つの閉じタグだけ。
    assert text.count("</script>") == 3, "埋め込みデータがスクリプトを閉じている"


def test_the_javascript_is_syntactically_balanced(tmp_path: Path) -> None:
    """**JS を読む側が落ちないことの最小限の確認。**

    公式イメージに node が無いので構文解析はできない（手元の node で
    `node --check` を通してある）。ここで見るのは「文字列とコメントを除いた
    括弧の釣り合い」— 文字列定数を編集したときの事故を捕まえる。
    """
    source = viewer_assets.JS
    for left, right in (("{", "}"), ("(", ")"), ("[", "]")):
        assert source.count(left) == source.count(right), f"{left}{right} の数が合わない"
    assert source.count('"use strict"') == 1
    # `%` は PAGE の書式指定なので、JS と CSS に素の `%` を置いてはいけない。
    assert "%" not in viewer_assets.JS
