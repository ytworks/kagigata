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
    assert "太さは成立フレームの割合" in text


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


# --------------------------------------------------------------------------
# レビュー指摘（PR #4）の退行テスト
# --------------------------------------------------------------------------
def _frames(
    group: dict[str, Any], hits: dict[str, list[int]], n_frames: int
) -> list[dict[str, Any]]:
    """`io/frames.frame_rows` と同じ形のフレーム記録。

    `hits` は `{接触原子のラベル: 成立したフレーム}`。**成立しなかったフレームも
    書く**（本番と同じ。分母はこの記録だけで決まる）。

    本番の記録は接触原子（`ligand_atoms`）と座標を決めた原子（`point_atoms`）の
    両方を持つ。**辺の端点は接触原子で決まる**（レビュー指摘 [P1]）。
    """
    records: list[dict[str, Any]] = []
    for frame in range(n_frames):
        present = [atoms for atoms, frames in hits.items() if frame in frames]
        if not present:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": False,
                    "ligand_atoms": "",
                    "point_atoms": "",
                }
            )
            continue
        for atoms in present:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": True,
                    "ligand_atoms": atoms,
                    "point_atoms": atoms,
                }
            )
    return records


#: フレーム記録と出力 CSV の行を突き合わせる鍵（本番と同じ列）。
_GROUP = {
    "binding_mode_id": "pose_0",
    "protein_chain": "A",
    "protein_resseq": 189,
    "protein_icode": "",
    "protein_resname": "ASP",
    "interaction_type": "Cationic",
    "ligand_feature_id": "n0",
}


def _two_subsite_rows() -> list[dict[str, Any]]:
    """同じ残基に 2 つの原子が接触する 2 行（接触原子は共通）。"""
    shared = "N1;N3"
    return [
        _row(
            interaction_id=f"s{index}",
            protein_chain="A",
            protein_resseq=189,
            protein_resname="ASP",
            interaction_type="Cationic",
            pharmacophore_type="PosIonizable",
            ligand_feature_id="n0",
            ligand_atom_names=shared,
            point_atoms=atoms,
            occupancy=1.0,
            subsite_occupancy=0.5,
            n_subsites=2,
            subsite_index=index,
        )
        for index, atoms in enumerate(("N1", "N3"))
    ]


def test_alternating_contacts_each_get_half(ligand_sdf: Path) -> None:
    """**[P1] 交互に接触する 2 原子は各 50%。**

    レビューの再現条件 1: 12 フレーム中 6 回ずつ交互。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    records = _frames(_GROUP, {"N1": list(range(0, 6)), "N3": list(range(6, 12))}, 12)
    drawn = records_for(
        _two_subsite_rows(),
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
    )

    assert len(drawn.edges) == 2, "2 つの原子が 1 本の辺に潰れている"
    assert [edge["weight"] for edge in drawn.edges] == [pytest.approx(0.5)] * 2
    assert drawn.estimated_occupancy is False, "記録から数えたのに推定と言っている"


def test_simultaneous_contacts_each_get_full(ligand_sdf: Path) -> None:
    """**[P1] 同時に接触する 2 原子は各 100%。**

    レビューの再現条件 2（1 巡目の修正が落としたほう）: 両方が 12/12 フレームで
    **同時に**接触する。`subsite_occupancy` は観測点数の割合なので、掛けると
    どちらも 50% になった。**フレームを原子ごとに重複除去して数える**のが正しい。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    both = list(range(12))
    records = _frames(_GROUP, {"N1": both, "N3": both}, 12)
    drawn = records_for(
        _two_subsite_rows(),
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
    )

    assert len(drawn.edges) == 2
    assert [edge["weight"] for edge in drawn.edges] == [pytest.approx(1.0)] * 2, (
        "同時成立なのに占有率が半分になっている"
    )


def test_without_frame_records_the_occupancy_is_marked_as_an_estimate(
    ligand_sdf: Path,
) -> None:
    """**記録が無ければ原子ごとに分けられない。** 推定であることを図に出す。"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    drawn = records_for(_two_subsite_rows(), read_ligand(ligand_sdf))
    assert drawn.estimated_occupancy is True
    assert all(edge["weight"] == pytest.approx(1.0) for edge in drawn.edges)


def test_the_estimate_is_visible_in_the_figure_record(tmp_path: Path, ligand_sdf: Path) -> None:
    """推定だったことが HTML を書いた記録に出る（図を見る人に届く）。"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    _path, payload = write_lignetwork(
        tmp_path / "lignetwork.pose_0.html", _two_subsite_rows(), ligand_sdf
    )
    assert payload["estimated_occupancy"] is True
    assert "推定値" in payload["note"]


def test_a_single_subsite_row_keeps_the_group_occupancy(ligand_sdf: Path) -> None:
    """サブサイトが 1 つの行は占有率をそのまま使う（掛け算で薄めない）。"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    drawn = records_for(
        [_row(occupancy=0.8, subsite_occupancy=1.0, n_subsites=1)], read_ligand(ligand_sdf)
    )
    assert drawn.edges[0]["weight"] == pytest.approx(0.8)
    assert drawn.estimated_occupancy is True, "記録が無いので推定である"


def test_the_halogen_is_the_drawn_atom_for_a_halogen_bond(tmp_path: Path) -> None:
    """**[P2] ハロゲン結合の辺が炭素に付かないこと。**

    レビューの再現条件: C–Br の `XBDonor` は `ligand_atom_names` が `Br2;C1` の
    綴り順で保存され、**両方が重原子なので並べ替えが起きず**、prolif が
    `atoms[1]` として C1 を描いた。供与原子はハロゲンである。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("BrC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "halide.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()

    ligand = read_ligand(path)
    names = {ligand.GetAtomWithIdx(i).GetSymbol(): i for i in range(ligand.GetNumAtoms())}
    drawn = records_for(
        [_row(interaction_type="XBDonor", ligand_atom_names="BR1;C2", point_atoms="")], ligand
    )
    atoms = drawn.edges[0]["atoms"]
    # prolif は XBDonor で `atoms[1]` を描く。そこがハロゲンでなければならない。
    assert atoms[1] == names["Br"], "描画原子が炭素になっている"


def test_the_acceptor_is_the_drawn_atom_for_an_acceptor(tmp_path: Path) -> None:
    """**[P2] 受容側の辺が炭素に付かないこと。**

    レビューの再現条件: C=O の `XBAcceptor` は `C1;O2` の順で保存され、
    `_DISPLAYED_ATOM` に無い種は `atoms[0]` が描かれるので**先頭の C1**に
    辺が付いた。受容原子は O である。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("CC=O"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "aldehyde.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()

    ligand = read_ligand(path)
    oxygen = next(
        i for i in range(ligand.GetNumAtoms()) if ligand.GetAtomWithIdx(i).GetSymbol() == "O"
    )
    drawn = records_for(
        [_row(interaction_type="XBAcceptor", ligand_atom_names="C2;O3", point_atoms="")], ligand
    )
    assert drawn.edges[0]["atoms"][0] == oxygen, "描画原子が炭素になっている"


def test_a_donor_without_an_explicit_hydrogen_still_gets_one(ligand_sdf: Path) -> None:
    """**供与体の水素を分子から補う。**

    `point_atoms` は重原子しか挙げないことがある。そのまま渡すと prolif が
    `atoms[1]` を引いて IndexError になる（`_DISPLAYED_ATOM["HBDonor"] = 1`）。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = read_ligand(ligand_sdf)
    drawn = records_for(
        [_row(interaction_type="HBDonor", ligand_atom_names="N1", point_atoms="N1")], molecule
    )
    atoms = drawn.edges[0]["atoms"]
    assert len(atoms) >= 2, "水素が無いので prolif が atoms[1] を引けない"
    assert molecule.GetAtomWithIdx(atoms[1]).GetAtomicNum() == 1


def test_two_rings_on_one_residue_do_not_point_at_the_same_centroid(tmp_path: Path) -> None:
    """**[P2] 同じ残基への別の環で、両方の辺が同じ環を指さないこと。**

    レビューの再現条件: ビフェニルの 2 環がそれぞれ `PHE10.A` と `FaceToFace`
    接触すると、prolif 2.2.3 は重心ノードの ID を `(リガンド, 残基, 種)` で作る
    ので 2 行目が 1 行目を上書きし、**両方の辺が同じ環を指した**。

    **固定した版では正しく描けない**ので、占有率の高い環だけを描いて落とした環を
    記録に残す（落ちた環は記録で分かるが、間違った環は絵から分からない）。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1-c1ccccc1"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "biphenyl.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    ligand = read_ligand(path)

    rows = [
        _row(
            interaction_id="r0",
            protein_resname="PHE",
            protein_resseq=10,
            interaction_type="FaceToFace",
            pharmacophore_type="Aromatic",
            point_atoms="C1+C2+C3+C4+C5+C6",
            occupancy=0.9,
        ),
        _row(
            interaction_id="r1",
            protein_resname="PHE",
            protein_resseq=10,
            interaction_type="FaceToFace",
            pharmacophore_type="Aromatic",
            point_atoms="C7+C8+C9+C10+C11+C12",
            occupancy=0.4,
        ),
    ]
    drawn = records_for(rows, ligand)

    assert len(drawn.edges) == 1, "同じ重心 ID の辺が 2 本残っている（両方が同じ環を指す）"
    assert drawn.edges[0]["weight"] == pytest.approx(0.9), "占有率の高い環を残していない"
    assert any("重心ノード" in item["reason"] for item in drawn.dropped)


def test_a_stale_diagram_is_removed_when_the_threshold_empties_it(
    tmp_path: Path, ligand_sdf: Path
) -> None:
    """**[P2] 閾値で辺が 0 本になったら古い図を残さないこと。**

    レビューの再現条件: 占有率 0.4 の 1 行を `--min-occupancy 0.1` で出し、同じ
    run に `0.9` を指定すると `n_edges=0` でも前回の HTML が残り、**新しい条件で
    除外した接触が `exports/` から開けた**。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    target = tmp_path / "lignetwork.pose_0.html"
    rows = [_row(occupancy=0.4)]

    first, _ = write_lignetwork(target, rows, ligand_sdf, min_occupancy=0.1)
    assert first is not None and target.exists()

    second, payload = write_lignetwork(target, rows, ligand_sdf, min_occupancy=0.9)
    assert second is None
    assert not target.exists(), "古い条件の図が残っている"
    assert payload["removed_stale"] == str(target)


def test_a_swapped_reference_pdb_is_refused_not_overlaid(tmp_path: Path) -> None:
    """**[P1] 解析後に差し替えられた構造に古い点を重ねないこと。**

    レビューの再現条件: `report --viewer` で、解析後に同じパスの PDB を差し替える
    （参照原子の X を 11 Å から 71 Å に動かす）。点は 11 Å のままなのに、ページは
    **警告なしの GREEN** で新しい構造に重ねていた。
    """
    reference = tmp_path / "reference.pdb"
    reference.write_text(_PDB_WITH_ICODES, encoding="utf-8")
    recorded = __import__("kagigata.files", fromlist=["sha256_of"]).sha256_of(reference)

    # 解析後に中身を差し替える（パスは同じ）。
    reference.write_text(
        _PDB_WITH_ICODES.replace("0.000   0.000   0.000", "71.000   0.000   0.000"),
        encoding="utf-8",
    )
    page, record = _write_page(
        tmp_path, [_row(x=1.0, y=2.0, z=3.0)], expected_sha256=frozenset({recorded})
    )

    assert record["reference"]["embedded"] is False, "差し替えられた構造を重ねている"
    assert any("解析時と違う" in note["reason"] for note in record["notes"])
    assert "解析時と違う" in page.read_text(encoding="utf-8")
    # 点は描ける（座標は CSV にある）。
    assert record["n_points"] == 1


def test_a_matching_reference_is_still_embedded(tmp_path: Path) -> None:
    """照合が通れば従来どおり埋め込む（照合を入れて全部止めてしまわない）。"""
    reference = tmp_path / "reference.pdb"
    reference.write_text(_PDB_WITH_ICODES, encoding="utf-8")
    recorded = __import__("kagigata.files", fromlist=["sha256_of"]).sha256_of(reference)

    _page, record = _write_page(
        tmp_path, [_row(x=1.0, y=2.0, z=3.0)], expected_sha256=frozenset({recorded})
    )
    assert record["reference"]["embedded"] is True
    assert not any("解析時と違う" in note["reason"] for note in record["notes"])


def test_the_page_reports_the_version_of_the_csv_it_read(tmp_path: Path) -> None:
    """**[P2] 元の CSV の版を引き継ぐこと。**

    レビューの再現条件: `# analysis_version=18` の CSV に `report --viewer` を
    実行すると、HTML は「解析版 42」（現在の定数）と表示した。旧版とは残基帰属の
    扱いが違うので、どの版で測ったかを後から確かめられない。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, record = _write_page(
        tmp_path,
        [_row(x=1.0, y=2.0, z=3.0)],
        analysis_version="18",
        ranking_version="2",
    )
    assert record["analysis_version"] == "18"
    assert record["ranking_version"] == "2"
    text = page.read_text(encoding="utf-8")
    assert "解析版 18" in text
    assert "順位付け版 2" in text


def test_an_unknown_version_says_so(tmp_path: Path) -> None:
    """版が記録されていなければ「不明」と出す（現在の定数で埋めない）。"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    _page, record = _write_page(tmp_path, [_row(x=1.0, y=2.0, z=3.0)])
    assert record["analysis_version"] == "不明"
    assert record["ranking_version"] == "不明"


def test_the_banner_shows_the_measured_rmsd_and_no_threshold(tmp_path: Path) -> None:
    """**[P2] 帯に閾値を書かず、記録された判定と実測値を出すこと。**

    レビュー指摘: 閾値は設定で動く（`verdict_green_a=1.5` なら RMSD 1.4 Å は
    GREEN）のに、帯は「1.0 Å 未満」と断定していた。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(interaction_id="a", frame_verdict="GREEN", local_frame_rmsd=1.4, x=1.0, y=0.0, z=0.0),
        _row(interaction_id="b", frame_verdict="GREEN", local_frame_rmsd=0.9, x=2.0, y=0.0, z=0.0),
    ]
    page, _record = _write_page(tmp_path, rows)
    text = page.read_text(encoding="utf-8")

    assert "1.0 Å 未満" not in text, "設定で動く閾値を断定している"
    assert "1.4000 Å" in text, "記録された RMSD の最大値を出していない"


def test_no_verdict_is_unknown_not_green(tmp_path: Path) -> None:
    """**[P2] 判定が 1 件も無い成果物を GREEN と断定しないこと。**"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, record = _write_page(tmp_path, [_row(frame_verdict="", x=1.0, y=2.0, z=3.0)])

    assert record["frame_verdict"] == "UNKNOWN"
    assert "記録されていない" in page.read_text(encoding="utf-8")


def test_a_pose_without_points_can_still_be_selected(tmp_path: Path, ligand_sdf: Path) -> None:
    """**[P2] 点の無いポーズも選べること。**

    レビューの再現条件: 2 ポーズの SDF が揃っていて `pose_1` の行だけ座標が空だと、
    両方の SDF が埋め込まれるのに**プルダウンには `pose_0` しか出なかった**。
    接触点が得られなかったポーズでも、どの位置のリガンドを解析したかは見たい。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(interaction_id="a", binding_mode_id="pose_0", x=1.0, y=2.0, z=3.0),
        _row(interaction_id="b", binding_mode_id="pose_1", x="", y="", z=""),
    ]
    page, record = _write_page(
        tmp_path,
        rows,
        source_mode="small-molecule",
        ligand_sdfs={"pose_0": ligand_sdf, "pose_1": ligand_sdf},
    )

    assert record["poses"] == ["pose_0", "pose_1"]
    assert '<option value="pose_1">' in page.read_text(encoding="utf-8")


def test_axial_directions_carry_their_kind(tmp_path: Path) -> None:
    """**[P2] 軸と極性を区別できるよう `dir_kind` を点に載せること。**

    `dir_kind=axial`（環の法線）は正負が等価な軸で、固有ベクトルの符号は物理的な
    向きを表さない。片側だけに矢印を出すと環の一方の面が選ばれたように見える。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    rows = [
        _row(
            interaction_id="a",
            dir_kind="axial",
            direction_x=0.0,
            direction_y=0.0,
            direction_z=1.0,
            x=1.0,
            y=2.0,
            z=3.0,
        )
    ]
    page, _record = _write_page(tmp_path, rows)
    point = _embedded_data(page)["points"][0]
    assert point["dir_kind"] == "axial"
    # JS は軸を両側に描く。
    assert 'point.dir_kind === "axial" ? [1, -1] : [1]' in viewer_assets.JS


def test_the_table_is_built_without_innerhtml(tmp_path: Path) -> None:
    """**[P2] CSV の文字列をマークアップとして解釈させないこと。**

    `report --viewer` は保存済み CSV の `ligand_atom_names` などを読む。セルを
    連結して `innerHTML` に渡すと、そこに含まれる HTML が**共有先でページを開いた
    ときに**解釈される。
    """
    assert "innerHTML" not in viewer_assets.JS.replace("innerHTML に渡すと", "")
    assert "createTextNode" in viewer_assets.JS
    assert "textContent" in viewer_assets.JS

    # **CSV 由来の文字列は埋め込み JSON の中だけに在る**（本文に素で出ない）。
    # JSON の特殊文字の綴りに依存せず、復号後に元の文字列が得られることを見る。
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _record = _write_page(
        tmp_path,
        [_row(ligand_atom_names="<img src=x onerror=alert(1)>", x=1.0, y=2.0, z=3.0)],
    )
    text = page.read_text(encoding="utf-8")
    assert "<img src=x" not in text, "CSV の文字列が本文に素で入っている"
    assert "<img src=x" in _embedded_data(page)["points"][0]["atoms"]


def test_the_offline_guidance_separates_3d_from_2d(tmp_path: Path) -> None:
    """**[P2] 3D と 2D の依存先を分けて案内すること。**

    埋め込んだ 2D 図も描画時に unpkg から vis-network を読む。3Dmol.js が読めた
    かどうかとは独立なので、1 つの案内にまとめると嘘になる。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    page, _record = _write_page(tmp_path, [_row(x=1.0, y=2.0, z=3.0)])
    text = page.read_text(encoding="utf-8")

    assert "2D 図は別の依存先" in text
    assert 'id="net-offline"' in text, "2D タブに読み込み失敗の案内が無い"
    assert "checkNetworkFrames" in viewer_assets.JS


def test_a_group_definition_does_not_replace_the_contact_atoms(ligand_sdf: Path) -> None:
    """**群の定義原子で辺の相手を見失わないこと。**

    `LumpedHydrophobe` の `point_atoms` は環や鎖の**全原子**なので、それを辺の
    原子にすると `atoms[0]`（prolif が描く原子）が綴り順で決まる環の 1 原子に
    なり、**実際に触った原子と無関係の場所に辺が付く**。しかも同じ環に触った
    複数の行が 1 本に潰れる。

    これは [P1] の修正中にこちらが出した退行で、実測で `runs/ff-verify` の辺が
    10 本から 4 本に減った。単原子の定義だけを使うことで両方を満たす。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    ring = "C4+C5+C6+C7+C8+C9"
    rows = [
        _row(
            interaction_id="h0",
            pharmacophore_type="LumpedHydrophobe",
            point_atoms=ring,
            ligand_atom_names="C6;C8",
            occupancy=0.5,
        ),
        _row(
            interaction_id="h1",
            pharmacophore_type="LumpedHydrophobe",
            point_atoms=ring,
            ligand_atom_names="C5;C9",
            occupancy=0.4,
        ),
    ]
    drawn = records_for(rows, read_ligand(ligand_sdf))

    assert len(drawn.edges) == 2, "同じ環に触った 2 行が 1 本に潰れている"
    assert {edge["atoms"] for edge in drawn.edges} == {(5, 7), (4, 8)}


def test_a_fluorine_acceptor_is_not_dropped(tmp_path: Path) -> None:
    """**[P2] prolif が検出した受容原子を描画側で落とさないこと。**

    レビューの再現条件: prolif 2.2.3 はフルオロメタンの F を `HBAcceptor` として
    検出する（SMARTS に `[$([F&$(F-[#6])&!$(F-[#6][F,Cl,Br,I])])]` がある）。
    こちらが「受容原子は N/O/S/Se」という**手書きの元素一覧**を持っていたので
    辺が 0 本になった。元素を列挙せず prolif のパターンに聞く。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("CF"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "fluoromethane.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()

    ligand = read_ligand(path)
    fluorine = next(
        i for i in range(ligand.GetNumAtoms()) if ligand.GetAtomWithIdx(i).GetSymbol() == "F"
    )
    drawn = records_for(
        [_row(interaction_type="HBAcceptor", ligand_atom_names="F2", point_atoms="F2")], ligand
    )
    assert drawn.edges, "prolif が検出した F の辺が落ちている"
    assert drawn.edges[0]["atoms"][0] == fluorine


def test_the_halogen_survives_a_carbon_only_definition(tmp_path: Path) -> None:
    """**[P2] 定義原子が炭素でもハロゲン結合が消えないこと。**

    レビューの再現条件 2 巡目: C–Br の `XBDonor` は `ligand_atom_names=Br2;C1` に
    対して `point_atoms=C1`。「単原子の定義を優先」にしたので C1 だけが残り、
    **占有率 100% の辺が「鍵になる原子が無い」で除外された**。接触原子を残す。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("BrC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "halide.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()

    ligand = read_ligand(path)
    bromine = next(
        i for i in range(ligand.GetNumAtoms()) if ligand.GetAtomWithIdx(i).GetSymbol() == "Br"
    )
    drawn = records_for(
        [_row(interaction_type="XBDonor", ligand_atom_names="BR1;C2", point_atoms="C2")], ligand
    )
    assert drawn.edges, "ハロゲン結合の辺が落ちている"
    # prolif は XBDonor で `atoms[1]` を描く。そこがハロゲンでなければならない。
    assert drawn.edges[0]["atoms"][1] == bromine


def test_the_recorded_donor_hydrogen_is_kept(ligand_sdf: Path) -> None:
    """**[P2] CSV に記録された水素を別の水素に置き換えないこと。**

    レビューの再現条件: CSV の H7 を落としたあと、最初の隣接水素 H6 に辺が付いた。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = read_ligand(ligand_sdf)
    # ベンザミジンの N1（番号 0）には H10 と H11 が付く。CSV が H11 を記録した
    # なら H11 が描かれなければならない。
    drawn = records_for(
        [_row(interaction_type="HBDonor", ligand_atom_names="H11;N1", point_atoms="N1")],
        molecule,
    )
    atoms = drawn.edges[0]["atoms"]
    assert molecule.GetAtomWithIdx(atoms[1]).GetAtomicNum() == 1
    assert atoms[1] == 10, "記録された H11（番号 10）ではない水素が描かれている"


def test_conflicting_recorded_hashes_stop_the_overlay(tmp_path: Path) -> None:
    """**[P2] 記録が矛盾していたら重ね合わせを止めること。**

    レビューの再現条件: 同じ run の 2 ポーズに異なる SHA-256 を記録すると、
    どちらにも一致しない 3 つ目の PDB が `GREEN` で埋め込まれた（矛盾を
    「記録が無い」と同じ空集合に畳んでいたため）。
    """
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    _page, record = _write_page(
        tmp_path,
        [_row(x=1.0, y=2.0, z=3.0)],
        expected_sha256=frozenset({"a" * 64, "b" * 64}),
    )
    assert record["reference"]["embedded"] is False, "矛盾した記録のまま重ねている"
    assert any("矛盾" in note["reason"] for note in record["notes"])


def test_a_blank_csv_chain_is_not_attached_to_an_ambiguous_residue(tmp_path: Path) -> None:
    """**[P2] 鎖の記録が無い行を、同じ残基が複数の鎖にあるとき当てないこと。**

    レビューの再現条件: `ASP113` が鎖 A と B の両方にある参照構造に、鎖欄が空の
    旧 CSV を渡すと**警告なしで鎖 A に棒が付いた**。PDB の空欄に `A` を当てる
    規則を CSV 側にも当てていた。CSV の空欄は「帰属が記録されていない」である。
    """
    (tmp_path / "reference.pdb").write_text(
        "ATOM      1  N   ASP A 113      0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  N   ASP B 113     10.000   0.000   0.000  1.00  0.00           N\nEND\n",
        encoding="utf-8",
    )
    page, record = _write_page(
        tmp_path,
        [_row(protein_chain="", protein_resname="ASP", protein_resseq=113, x=1.0, y=2.0, z=3.0)],
    )
    residues = _embedded_data(page)["residues"]
    assert residues["ASP113"]["serials"] == [], "どちらの鎖か決めずに棒を付けている"
    assert any("決められない" in note["reason"] for note in record["notes"])


def test_a_blank_csv_chain_resolves_when_there_is_only_one(tmp_path: Path) -> None:
    """候補が 1 つなら使う（曖昧でないので推測ではない）。"""
    (tmp_path / "reference.pdb").write_text(
        "ATOM      1  N   ASP A 113      0.000   0.000   0.000  1.00  0.00           N\nEND\n",
        encoding="utf-8",
    )
    page, _record = _write_page(
        tmp_path,
        [_row(protein_chain="", protein_resname="ASP", protein_resseq=113, x=1.0, y=2.0, z=3.0)],
    )
    assert _embedded_data(page)["residues"]["ASP113"]["serials"] == [1]


def test_the_camera_uses_the_model_handle_not_a_count(tmp_path: Path) -> None:
    """**[P2] `getNumModels()` を呼ばないこと。**

    3Dmol 2.4.2 にあの関数は無く（手元の 3Dmol の配布物でも 0 件）、呼ぶと
    `TypeError` でカメラが動かなかった。`addModel()` の戻り値の `getID()` を使う。
    併せて `zoomTo()` と `zoom()` を同時にアニメーションさせない（遠ざかる）。
    """
    # 呼び出しの形で見る（説明の文には名前が出る）。
    assert "viewer.getNumModels" not in viewer_assets.JS
    assert "model.getID()" in viewer_assets.JS
    assert "viewer.center({model: id})" in viewer_assets.JS
    # 中心だけを動かす（倍率はいじらない）。
    assert "viewer.zoom(" not in viewer_assets.JS
    # **アニメーションを付けない**（移動中に別の行を選ぶと最終位置がずれる）。
    assert "viewer.center({model: id}, " not in viewer_assets.JS


def test_a_csv_with_no_rows_still_gets_a_page(tmp_path: Path, ligand_sdf: Path) -> None:
    """**[P2] 行が 0 件でもビューアを作ること。**

    レビューの再現条件: ヘッダだけの CSV と 2 ポーズの SDF を置いて
    `report --viewer` を実行すると、`n_interactions=0` だけで HTML が出なかった。
    リガンド構造が残っている run ならポーズは見せられる。復元できない項目
    （参照・判定）は「不明」と出す。
    """
    page, record = _write_page(
        tmp_path,
        [],
        reference_pdb="",
        source_mode="small-molecule",
        ligand_sdfs={"pose_0": ligand_sdf, "pose_1": ligand_sdf},
    )

    assert page.is_file()
    assert record["n_points"] == 0
    assert record["poses"] == ["pose_0", "pose_1"]
    assert record["frame_verdict"] == "UNKNOWN"
    assert record["ligands_embedded"] == ["pose_0", "pose_1"]
    # **「見つからない」と書かない**（探したわけではない）。
    assert any("記録されていない" in note["reason"] for note in record["notes"])
    assert "記録なし" in page.read_text(encoding="utf-8")


def test_two_atoms_of_one_ring_get_their_own_frame_counts(ligand_sdf: Path) -> None:
    """**[P1] 同じ環の 2 原子を 1 本の辺に潰さないこと。**

    レビューの再現条件: 同じ芳香環の C1 と C2 が同じ残基に 3/12 回と 9/12 回
    接触する。**両者の `point_atoms` は環全体**なので、座標定義で桶を分けると
    同じ桶に入り、C1 に 100% の辺が 1 本だけ付いた（ProLIF 付属の
    5-HT1B–エルゴタミン軌道でも 35/84 が 65/84 相当になった）。

    端点は**各観測の接触原子**で決まるので、そちらで数える。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = read_ligand(ligand_sdf)
    ring = "C4+C5+C6+C7+C8+C9"
    group = {**_GROUP, "interaction_type": "Hydrophobic", "ligand_feature_id": "c4"}
    # **接触原子は別、座標定義は共通**（環の重心）。これが反例の形。
    records: list[dict[str, Any]] = []
    for frame in range(12):
        present = []
        if frame < 3:
            present.append("C4")
        if frame < 9:
            present.append("C5")
        if not present:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": False,
                    "ligand_atoms": "",
                    "point_atoms": "",
                }
            )
            continue
        for atom in present:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": True,
                    "ligand_atoms": atom,
                    "point_atoms": ring,
                }
            )

    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="Hydrophobic",
        pharmacophore_type="LumpedHydrophobe",
        ligand_feature_id="c4",
        ligand_atom_names="C4;C5",
        point_atoms=ring,
        occupancy=1.0,
    )
    drawn = records_for(
        [row], molecule, frame_records=records, expected_frames={"rep0": 12}, min_occupancy=0.0
    )

    weights = sorted(round(edge["weight"], 4) for edge in drawn.edges)
    assert len(drawn.edges) == 2, "同じ環の 2 原子が 1 本の辺に潰れている"
    assert weights == [pytest.approx(3 / 12), pytest.approx(9 / 12)], weights
    assert drawn.estimated_occupancy is False


def test_a_csv_boolean_is_not_counted_as_present(ligand_sdf: Path) -> None:
    """**[P2] `frames.csv` の `False` を成立扱いしないこと。**

    レビューの再現条件: 12 フレーム中 3 回成立する接触が、Parquet から読むと
    25%、`frames.csv`（`DictReader`）から読むと **100%** になった。
    `bool("False")` が真だからである。既にある `_is_true` を通す。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    # **CSV から読んだ形**（真偽値が文字列）。
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": str(frame),
            "present": "True" if frame < 3 else "False",
            "ligand_atoms": "N1" if frame < 3 else "",
            "point_atoms": "N1" if frame < 3 else "",
        }
        for frame in range(12)
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=0.25,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(3 / 12), "文字列の False を成立と数えている"


def test_an_old_record_without_the_definition_column_falls_back_to_an_estimate(
    ligand_sdf: Path,
) -> None:
    """**[P2] 列が無いことを「0 フレーム成立」と読まないこと。**

    レビューの再現条件: 形式 7 の記録には `point_atoms` 列が無い。CSV 上は
    12/12 フレーム接触した π の行でも、旧形式の記録を添えると**辺が消えて
    `estimated_occupancy=False`**（実測値のつもり）になった。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    ring = "C4+C5+C6+C7+C8+C9"
    group = {**_GROUP, "interaction_type": "PiStacking", "ligand_feature_id": "c4"}
    # 形式 7: `point_atoms` が無い。
    records = [
        {**group, "run_id": "rep0", "frame": frame, "present": True, "ligand_atoms": "C4;C5"}
        for frame in range(12)
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="PiStacking",
        pharmacophore_type="Aromatic",
        ligand_feature_id="c4",
        ligand_atom_names="C4;C5",
        point_atoms=ring,
        occupancy=1.0,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
        min_occupancy=0.0,
    )

    assert drawn.edges, "旧形式の記録で辺が消えている"
    assert drawn.edges[0]["weight"] == pytest.approx(1.0)
    assert drawn.estimated_occupancy is True, "復元できないのに実測値と言っている"


def test_records_without_a_mode_are_not_shared_across_poses() -> None:
    """**[P2] モードを持たない記録を複数ポーズで使わないこと。**

    レビューの再現条件 2 巡。1 巡目は旧形式の記録が全モードに混ざった
    （`pose_0` 25%・`pose_1` 75% の入力で両方 50%）。2 巡目は**タグ付きと
    タグなしが混在する**場合で、`pose_0` のタグ付き run が 1/4、もう一方の run が
    3/4 でタグなしという入力で、`pose_0` の図が 25% のはずが 50%（実測扱い）に
    なった。
    """
    from kagigata.exports.edge_occupancy import untagged_records_are_usable
    from kagigata.runner.viewer import _records_for_mode

    # モードが 1 つなら曖昧さが無いので使う。
    assert untagged_records_are_usable({"pose_0"}) is True
    # 2 つ以上あるなら使わない（CSV から推定する）。
    assert untagged_records_are_usable({"pose_0", "pose_1"}) is False

    mixed = [
        {"binding_mode_id": "pose_0", "run_id": "rep0"},
        {"binding_mode_id": "", "run_id": "rep1"},
    ]
    # 候補が複数: **タグ付きだけ**（タグなしは混ぜない）。
    kept = _records_for_mode(mixed, "pose_0", accept_untagged=False)
    assert [item["run_id"] for item in kept] == ["rep0"]
    # 候補が 1 つ: タグなしも使える。
    kept = _records_for_mode(mixed, "pose_0", accept_untagged=True)
    assert [item["run_id"] for item in kept] == ["rep0", "rep1"]


def test_the_estimate_shows_on_the_standalone_figure(tmp_path: Path, ligand_sdf: Path) -> None:
    """**[P2] 推定値であることを単体の 2D HTML にも出すこと。**

    レビュー指摘: JSON には `estimated_occupancy=true` が入るのに図には何も
    出ていなかった。**HTML だけ受け取った人には実測値に見える。**
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    path, payload = write_lignetwork(
        tmp_path / "lignetwork.pose_0.html", _two_subsite_rows(), ligand_sdf
    )
    assert path is not None and payload["estimated_occupancy"] is True
    assert "推定値" in path.read_text(encoding="utf-8"), "単体の図に注記が無い"


def test_a_measured_figure_has_no_estimate_banner(tmp_path: Path, ligand_sdf: Path) -> None:
    """記録から数えた図に推定の帯を出さない（出すと狼少年になる）。"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    records = _frames(_GROUP, {"N1": list(range(0, 6)), "N3": list(range(6, 12))}, 12)
    path, payload = write_lignetwork(
        tmp_path / "lignetwork.pose_0.html",
        _two_subsite_rows(),
        ligand_sdf,
        frame_records=records,
        expected_frames={"rep0": 12},
    )
    assert payload["estimated_occupancy"] is False
    assert "推定値" not in path.read_text(encoding="utf-8")


def test_the_estimate_shows_on_the_embedded_figure(tmp_path: Path, ligand_sdf: Path) -> None:
    """**埋め込み版（3D ページの 2D タブ）にも出すこと。**"""
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES, encoding="utf-8")
    diagram = tmp_path / "exports" / "lignetwork.pose_0.html"
    diagram.parent.mkdir(parents=True, exist_ok=True)
    diagram.write_text("<html><body>2D</body></html>", encoding="utf-8")

    page, _ = _write_page(
        tmp_path,
        [_row(x=1.0, y=2.0, z=3.0)],
        ligand_sdfs={"pose_0": ligand_sdf},
        lignetwork={"pose_0": {"path": str(diagram), "estimated_occupancy": True}},
    )
    text = page.read_text(encoding="utf-8")
    assert "推定値を含む図です" in text
    assert "太さが占有率" not in text, "推定なのに実測のように書いている"


def test_an_undecided_chain_is_not_also_called_missing(tmp_path: Path) -> None:
    """**鎖が決まらない残基を「参照 PDB に無い」に入れないこと。**

    レビュー指摘: 候補の両鎖を警告したあと同じ残基を
    `residues_not_in_reference` にも入れていたので、ページ上で「複数の鎖に存在」と
    「参照 PDB に無い」が同時に出た。**参照には在る**ので矛盾して見える。
    """
    (tmp_path / "reference.pdb").write_text(
        "ATOM      1  N   ASP A 113      0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  N   ASP B 113     10.000   0.000   0.000  1.00  0.00           N\nEND\n",
        encoding="utf-8",
    )
    _page, record = _write_page(
        tmp_path,
        [_row(protein_chain="", protein_resname="ASP", protein_resseq=113, x=1.0, y=2.0, z=3.0)],
    )
    assert record["residues_with_undecided_chain"] == ["ASP113"]
    assert record["residues_not_in_reference"] == [], "参照に在るのに「無い」と言っている"


def test_the_frame_records_are_not_read_for_a_3d_only_report(tmp_path: Path) -> None:
    """**[P2] 2D 図を出さないなら Parquet を読まないこと。**

    レビュー指摘: `report --viewer` や PPI の `--viewer --lignetwork` でも
    `recorded.frame_records_of()` が Parquet 全体を観測ごとの辞書に展開していた。
    使うのは低分子の 2D 図だけである。
    """
    from kagigata.exports.csv_out import write_csv
    from kagigata.runner import postrun

    reference = tmp_path / "reference.pdb"
    reference.write_text(_PDB_WITH_ICODES, encoding="utf-8")
    run_dir = tmp_path / "out"
    exports = run_dir / "rows" / "r1" / "exports"
    exports.mkdir(parents=True)
    write_csv(
        exports / "pharmacophores.csv",
        [
            _row(
                ID="r1",
                protein_chain="A",
                protein_resname="ASP",
                protein_resseq=113,
                reference_pdb=str(reference),
                x=1.0,
                y=2.0,
                z=3.0,
            )
        ],
    )

    reads: list[str] = []
    original = postrun.frame_records_of

    def spy(directory: Any) -> Any:
        reads.append(str(directory))
        return original(directory)

    postrun.frame_records_of = spy  # type: ignore[assignment]
    try:
        # PPI（配位子の SDF が無い）で 2D も頼んでも読まない。
        postrun.report(run_dir, viewer=True, lignetwork=True)
        assert reads == [], f"使わない記録を読んでいる: {reads}"
    finally:
        postrun.frame_records_of = original  # type: ignore[assignment]


def test_one_acceptor_keeps_one_edge_when_the_neighbour_changes(tmp_path: Path) -> None:
    """**[P1] 描かれる原子が同じなら 1 本の辺にまとめること。**

    レビューの再現条件: ジメチルエーテルの O2 と `SER10.A` のハロゲン結合は
    12/12 フレーム成立する。角度に使う隣接炭素が 6 フレームずつ C1 と C3 に
    替わると prolif の一致は `(1, 0)` と `(1, 2)` に分かれるが、**LigNetwork が
    描く端点はどちらも O2** である。組を集計の鍵にしていたので 50% の辺が
    2 本でき、`min_occupancy=0.6` で**両方消えた**。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("COC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "ether.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    ligand = read_ligand(path)
    oxygen = next(
        i for i in range(ligand.GetNumAtoms()) if ligand.GetAtomWithIdx(i).GetSymbol() == "O"
    )

    group = {
        "binding_mode_id": "pose_0",
        "protein_chain": "A",
        "protein_resseq": 10,
        "protein_icode": "",
        "protein_resname": "SER",
        "interaction_type": "XBAcceptor",
        "ligand_feature_id": "o0",
    }
    # 6 フレームは C1 が、6 フレームは C3 が隣接炭素（**酸素は同じ**）。
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": frame,
            "present": True,
            "ligand_atoms": "C1;O2" if frame < 6 else "C3;O2",
            "point_atoms": "O2",
            "distance_a": 3.3,
        }
        for frame in range(12)
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=10,
        protein_resname="SER",
        interaction_type="XBAcceptor",
        ligand_feature_id="o0",
        ligand_atom_names="C1;O2",
        point_atoms="O2",
        occupancy=1.0,
    )
    drawn = records_for(
        [row], ligand, frame_records=records, expected_frames={"rep0": 12}, min_occupancy=0.6
    )

    assert len(drawn.edges) == 1, "同じ酸素への辺が分裂している"
    assert drawn.edges[0]["weight"] == pytest.approx(1.0), "閾値で消える値になっている"
    assert drawn.edges[0]["atoms"][0] == oxygen, "描画原子が酸素でない"


def test_each_edge_carries_its_own_distance(ligand_sdf: Path) -> None:
    """**[P2] 辺ごとの距離を出すこと。**

    レビューの再現条件: 同じ疎水接触群で C1 が 3 フレームすべて 3.50 Å、
    C2 が 9 フレームすべて 4.50 Å。占有率は 25% と 75% に分かれるのに、
    ツールチップは**両方 `4.25Å`**（CSV の群平均）だった。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "Hydrophobic", "ligand_feature_id": "c4"}
    records = []
    for frame in range(12):
        if frame < 3:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": True,
                    "ligand_atoms": "C4",
                    "point_atoms": "C4",
                    "distance_a": 3.50,
                }
            )
        if frame < 9:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": True,
                    "ligand_atoms": "C5",
                    "point_atoms": "C5",
                    "distance_a": 4.50,
                }
            )
        if frame >= 9:
            records.append(
                {
                    **group,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": False,
                    "ligand_atoms": "",
                    "point_atoms": "",
                    "distance_a": None,
                }
            )
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="Hydrophobic",
        ligand_feature_id="c4",
        ligand_atom_names="C4;C5",
        point_atoms="C4+C5",
        occupancy=1.0,
        mean_distance_a=4.25,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
        min_occupancy=0.0,
    )

    pairs = sorted((round(edge["weight"], 4), edge["distance"]) for edge in drawn.edges)
    assert pairs == [
        (pytest.approx(0.25), pytest.approx(3.50)),
        (pytest.approx(0.75), pytest.approx(4.50)),
    ], pairs


def test_short_records_fall_back_to_an_estimate(ligand_sdf: Path) -> None:
    """**[P2] 分母が縮んだ記録を実測値として出さないこと。**

    レビューの再現条件: CSV で 3/12（25%）、`frames_coverage.json` も 12 フレーム
    なのに、記録から**不成立の末尾 6 フレームだけが欠ける**と図が 3/6（50%）に
    なり、推定の注記も付かなかった。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    # 6 フレーム分の記録しかない（末尾の不成立が欠けている）。
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": frame,
            "present": frame < 3,
            "ligand_atoms": "N1" if frame < 3 else "",
            "point_atoms": "N1" if frame < 3 else "",
        }
        for frame in range(6)
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=0.25,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(0.25), "縮んだ分母で数えている"
    assert drawn.estimated_occupancy is True, "推定なのに実測値と言っている"


def test_only_generated_diagram_names_are_removed(tmp_path: Path) -> None:
    """**[P2] 利用者が置いたファイルを消さないこと。**

    レビューの再現条件: 比較用に `exports/lignetwork.review-copy.html` を置いて
    `report --lignetwork` を再実行したら**それも消えた**。`lignetwork.*.html` の
    グロブが控えまで拾っていた。消すのは自分が書く名前だけにする。
    """
    from kagigata.runner.viewer import _GENERATED_DIAGRAM

    assert _GENERATED_DIAGRAM.fullmatch("lignetwork.pose_0.html") is not None
    assert _GENERATED_DIAGRAM.fullmatch("lignetwork.pose_12.html") is not None
    # 利用者の控えや別名には当たらない。
    for name in (
        "lignetwork.review-copy.html",
        "lignetwork.pose_0.backup.html",
        "lignetwork.pose_a.html",
        "lignetwork.html",
        "my-lignetwork.pose_0.html",
    ):
        assert _GENERATED_DIAGRAM.fullmatch(name) is None, name


def test_the_same_acceptor_merges_across_feature_ids(tmp_path: Path) -> None:
    """**[P1] `ligand_feature_id` が分かれても同じ辺にまとめること。**

    レビューの再現条件: メトキシエタン（CCOC）で隣の炭素だけを 6 フレームずつ
    交替させると、ProLIF は同じ O3–`SER10.A` のハロゲン結合を 12/12 フレーム
    検出するが `ligand_feature_id` が `c1-2` と `c2-3` に分かれる。**図が描くのは
    同じ O3 なのに** 50% の辺が 2 本でき、閾値 60% で図自体が出なかった。

    **図は `ligand_feature_id` を区別しない。** (残基, 種, 描かれる原子) で
    和集合を取り、閾値はその統合後の値に当てる。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("CCOC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "methoxyethane.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    ligand = read_ligand(path)
    oxygen = next(
        i for i in range(ligand.GetNumAtoms()) if ligand.GetAtomWithIdx(i).GetSymbol() == "O"
    )

    base = {
        "binding_mode_id": "pose_0",
        "protein_chain": "A",
        "protein_resseq": 10,
        "protein_icode": "",
        "protein_resname": "SER",
        "interaction_type": "XBAcceptor",
    }
    # **特徴 ID が分かれる**（隣の炭素が替わるため）。酸素は同じ。
    records = []
    for frame in range(12):
        first = frame < 6
        records.append(
            {
                **base,
                "ligand_feature_id": "c1-2" if first else "c2-3",
                "run_id": "rep0",
                "frame": frame,
                "present": True,
                "ligand_atoms": "C2;O3" if first else "C4;O3",
                "point_atoms": "O3",
                "distance_a": 3.00,
            }
        )
        # 反対側の群は同じフレームで不成立（本番と同じく両群の行が揃う）。
        records.append(
            {
                **base,
                "ligand_feature_id": "c2-3" if first else "c1-2",
                "run_id": "rep0",
                "frame": frame,
                "present": False,
                "ligand_atoms": "",
                "point_atoms": "",
            }
        )

    rows = [
        _row(
            interaction_id=f"x{index}",
            protein_chain="A",
            protein_resseq=10,
            protein_resname="SER",
            interaction_type="XBAcceptor",
            ligand_feature_id=feature,
            ligand_atom_names="C2;O3",
            point_atoms="O3",
            occupancy=0.5,
        )
        for index, feature in enumerate(("c1-2", "c2-3"))
    ]
    drawn = records_for(
        rows,
        ligand,
        frame_records=records,
        expected_frames={"rep0": 12},
        min_occupancy=0.6,
    )

    assert len(drawn.edges) == 1, "同じ酸素への辺が特徴 ID で分裂している"
    assert drawn.edges[0]["weight"] == pytest.approx(1.0), "閾値で消える値になっている"
    assert drawn.edges[0]["atoms"][0] == oxygen


def test_a_missing_replica_falls_back_to_an_estimate(ligand_sdf: Path) -> None:
    """**[P2] 宣言されたレプリカが丸ごと欠けたら実測と言わないこと。**

    レビューの再現条件: rep0 は 12/12 成立、rep1 は 0/12 で、完全な記録からの図は
    50%。**rep1 の記録だけを全件除く**と、`frames is None` を素通りして同じ図が
    **100%（推定注記なし）**になった。run の集合とフレーム数の両方を見る。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    # rep1 の記録が 1 件も無い（宣言には在る）。
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": frame,
            "present": True,
            "ligand_atoms": "N1",
            "point_atoms": "N1",
        }
        for frame in range(12)
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=0.5,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12, "rep1": 12},
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(0.5), "欠けた run を無視して数えている"
    assert drawn.estimated_occupancy is True
    assert any("記録が無い" in item["reason"] for item in drawn.dropped)


def test_an_unattributable_declaration_falls_back_to_an_estimate(ligand_sdf: Path) -> None:
    """**[P2] 宣言をポーズに帰属できないときも推定にすること。**

    レビューの再現条件: 旧形式の `runs` だけの宣言で、4 フレームのうち不成立の
    2 フレームが欠けると CSV の 25% が**実測 50%** になった。ポーズごとの宣言が
    無いなら照合できないので、記録を実測として使わない。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": frame,
            "present": True,
            "ligand_atoms": "N1",
            "point_atoms": "N1",
        }
        for frame in range(1)
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=0.25,
    )
    # 宣言が無い（`None`）= ポーズに帰属できない旧形式。
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames=None,
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(0.25), "CSV の値に戻していない"
    assert drawn.estimated_occupancy is True
    assert any("宣言が無い" in item["reason"] for item in drawn.dropped)


def test_another_poses_runs_do_not_enter_the_denominator() -> None:
    """**[P2] 別ポーズの run を実測の分母に入れないこと。**

    レビューの再現条件: `pose_0` は 1/4 成立でタグなし、`pose_1` は 3/4 でタグ付き。
    **`pose_0` の CSV 行と SDF を消すと候補が 1 つになり**、残った全タグなし行を
    `pose_1` が取り込んで 75% が 50%（実測扱い）になった。

    run ID はポーズを含む（`ben1/pose_0/rep_0`）ので、**宣言された所属で濾す**。
    """
    from kagigata.runner.viewer import _records_for_mode

    records = [
        {"run_id": "r/pose_0/rep_0", "binding_mode_id": ""},
        {"run_id": "r/pose_1/rep_0", "binding_mode_id": "pose_1"},
    ]
    # 候補が 1 つでも、宣言の所属で濾せば別ポーズの run は入らない。
    kept = _records_for_mode(
        records, "pose_1", accept_untagged=True, declared_runs={"r/pose_1/rep_0"}
    )
    assert [item["run_id"] for item in kept] == ["r/pose_1/rep_0"]
    # 宣言が無ければ従来どおりタグで決める（候補が 1 つのときだけ空を許す）。
    kept = _records_for_mode(records, "pose_1", accept_untagged=True, declared_runs=None)
    assert len(kept) == 2


def test_a_gap_in_one_feature_group_is_not_hidden_by_another(tmp_path: Path) -> None:
    """**[P2] ある特徴群の欠損を別の群の不成立行で隠さないこと。**

    レビューの再現条件: メトキシエタンの O3–`SER10.A` は `c1-2` と `c2-3` が各
    6 フレームを受け持つ。`c2-3` のフレーム 6〜11 の行だけを除くと、**`c1-2` の
    不成立行がその番号を埋めるので照合が素通り**し、12/12 の辺が 50%
    （推定注記なし）になって閾値 60% で消えた。

    **統合するのは成立フレーム、照合するのは元の群。** 単位が違う。
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("CCOC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "methoxyethane.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    ligand = read_ligand(path)

    base = {
        "binding_mode_id": "pose_0",
        "protein_chain": "A",
        "protein_resseq": 10,
        "protein_icode": "",
        "protein_resname": "SER",
        "interaction_type": "XBAcceptor",
    }
    records = []
    for frame in range(12):
        first = frame < 6
        # 成立側。
        records.append(
            {
                **base,
                "ligand_feature_id": "c1-2" if first else "c2-3",
                "run_id": "rep0",
                "frame": frame,
                "present": True,
                "ligand_atoms": "C2;O3" if first else "C4;O3",
                "point_atoms": "O3",
                "distance_a": 3.00,
            }
        )
        # **`c2-3` のフレーム 6〜11 を落とす**（これが再現条件）。
        other = "c2-3" if first else "c1-2"
        if other == "c1-2":
            records.append(
                {
                    **base,
                    "ligand_feature_id": other,
                    "run_id": "rep0",
                    "frame": frame,
                    "present": False,
                    "ligand_atoms": "",
                    "point_atoms": "",
                }
            )

    rows = [
        _row(
            interaction_id=f"x{index}",
            protein_chain="A",
            protein_resseq=10,
            protein_resname="SER",
            interaction_type="XBAcceptor",
            ligand_feature_id=feature,
            ligand_atom_names="C2;O3",
            point_atoms="O3",
            occupancy=1.0,
        )
        for index, feature in enumerate(("c1-2", "c2-3"))
    ]
    drawn = records_for(
        rows, ligand, frame_records=records, expected_frames={"rep0": 12}, min_occupancy=0.6
    )

    assert drawn.estimated_occupancy is True, "欠損を見逃して実測と言っている"
    assert drawn.edges, "閾値で図が消えている"
    assert drawn.edges[0]["weight"] == pytest.approx(1.0), "CSV の値に戻していない"
    assert any("一致しない" in item["reason"] for item in drawn.dropped)


def test_frames_outside_the_declaration_fall_back_to_an_estimate(ligand_sdf: Path) -> None:
    """**[P2] 宣言の範囲外のフレームで占有率が 100% を超えないこと。**

    レビューの再現条件: 12 フレームの宣言のまま、同じ run の成立記録を
    フレーム番号 12・13・14 として追加すると、辺の幅が 7.5（**15/12 = 125%**）に
    なり推定注記も付かなかった。`len(frames) < total` では多い側が通る。

    **フレーム番号の集合が `{0, …, total-1}` と厳密に一致することを見る**
    （多い・少ない・番号違いを 1 つの比較で捕まえる）。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": frame,
            "present": True,
            "ligand_atoms": "N1",
            "point_atoms": "N1",
        }
        for frame in range(15)  # 宣言は 12。12・13・14 は範囲外。
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=1.0,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(1.0), "100% を超えている"
    assert drawn.edges[0]["weight"] <= 1.0
    assert drawn.estimated_occupancy is True
    assert any("範囲外" in item["reason"] for item in drawn.dropped)


def test_a_feature_group_with_no_records_at_all_is_caught(tmp_path: Path) -> None:
    """**[P2] 記録が丸ごと無い特徴群を見逃さないこと。**

    レビューの再現条件: メトキシエタンの `c2-3` の記録を**全件**消すと、その群が
    `seen` に現れないので照合が空振りし、50% が実測扱いで表示された。
    **「有るものを検める」のではなく「有るべきものが有るか」を検める。**
    """
    pytest.importorskip("prolif")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.exports.lignetwork import read_ligand, records_for

    molecule = Chem.AddHs(Chem.MolFromSmiles("CCOC"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=1) == 0
    path = tmp_path / "methoxyethane.sdf"
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    ligand = read_ligand(path)

    base = {
        "binding_mode_id": "pose_0",
        "protein_chain": "A",
        "protein_resseq": 10,
        "protein_icode": "",
        "protein_resname": "SER",
        "interaction_type": "XBAcceptor",
    }
    # **`c1-2` の記録だけ**（`c2-3` は 1 件も無い。CSV には行がある）。
    records = [
        {
            **base,
            "ligand_feature_id": "c1-2",
            "run_id": "rep0",
            "frame": frame,
            "present": frame < 6,
            "ligand_atoms": "C2;O3" if frame < 6 else "",
            "point_atoms": "O3" if frame < 6 else "",
            "distance_a": 3.00 if frame < 6 else None,
        }
        for frame in range(12)
    ]
    rows = [
        _row(
            interaction_id=f"x{index}",
            protein_chain="A",
            protein_resseq=10,
            protein_resname="SER",
            interaction_type="XBAcceptor",
            ligand_feature_id=feature,
            ligand_atom_names="C2;O3",
            point_atoms="O3",
            occupancy=0.5,
        )
        for index, feature in enumerate(("c1-2", "c2-3"))
    ]
    drawn = records_for(
        rows, ligand, frame_records=records, expected_frames={"rep0": 12}, min_occupancy=0.0
    )

    assert drawn.estimated_occupancy is True, "記録が無い群を見逃して実測と言っている"
    assert any("特徴群の記録が無い" in item["reason"] for item in drawn.dropped)


def test_all_groups_present_is_still_measured(ligand_sdf: Path) -> None:
    """照合を足して実測の経路を壊していないこと（狼少年にしない）。"""
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    records = _frames(_GROUP, {"N1": list(range(0, 6)), "N3": list(range(6, 12))}, 12)
    drawn = records_for(
        _two_subsite_rows(),
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 12},
    )
    assert drawn.estimated_occupancy is False
    assert [edge["weight"] for edge in drawn.edges] == [pytest.approx(0.5)] * 2


def test_a_non_integer_frame_number_is_not_rounded(ligand_sdf: Path) -> None:
    """**[P3] 不正なフレーム番号を整数に丸めないこと。**

    レビューの再現条件: 番号を `[0, 1, 2, 3.5]` にして 0 と 3.5 に成立記録を
    置くと、`int(float(...))` が **3.5 を 3 に変え**、4 フレームの宣言と一致した
    扱いになって CSV の 25% が**実測 50%** になった。

    **丸めない。落としもしない**（落とすと数が変わる）。記録そのものを
    信用せず、推定に倒す。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    records = []
    for index, frame in enumerate([0, 1, 2, 3.5]):
        present = index in (0, 3)
        records.append(
            {
                **group,
                "run_id": "rep0",
                "frame": frame,
                "present": present,
                "ligand_atoms": "N1" if present else "",
                "point_atoms": "N1" if present else "",
            }
        )
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=0.25,
    )
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 4},
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(0.25), "丸めた番号で数えている"
    assert drawn.estimated_occupancy is True
    assert any("整数でない" in item["reason"] for item in drawn.dropped)


def test_an_infinite_frame_number_does_not_crash(ligand_sdf: Path) -> None:
    """**[P3] `inf` で `report` ごと停止しないこと。**

    レビューの実測: `OverflowError: cannot convert float infinity to integer` で
    止まり、単体 2D 図もビューアも出力されなかった。
    """
    pytest.importorskip("prolif")
    from kagigata.exports.edge_occupancy import frame_number
    from kagigata.exports.lignetwork import read_ligand, records_for

    # 受け付けるのは有限かつ整数を表す値だけ。
    assert frame_number(0) == 0
    assert frame_number("7") == 7
    assert frame_number(3.0) == 3
    for bad in (3.5, float("inf"), float("-inf"), float("nan"), "", None, "x"):
        assert frame_number(bad) is None, bad

    group = {**_GROUP, "interaction_type": "HBAcceptor", "ligand_feature_id": "n0"}
    records = [
        {
            **group,
            "run_id": "rep0",
            "frame": float("inf"),
            "present": True,
            "ligand_atoms": "N1",
            "point_atoms": "N1",
        }
    ]
    row = _row(
        protein_chain="A",
        protein_resseq=189,
        protein_resname="ASP",
        interaction_type="HBAcceptor",
        ligand_feature_id="n0",
        ligand_atom_names="N1",
        point_atoms="N1",
        occupancy=0.25,
    )
    # 落ちずに推定へ倒れる。
    drawn = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=records,
        expected_frames={"rep0": 4},
        min_occupancy=0.0,
    )
    assert drawn.edges[0]["weight"] == pytest.approx(0.25)
    assert drawn.estimated_occupancy is True


def test_snapshot_page_preserves_rank_visibility_and_safe_text(tmp_path: Path) -> None:
    network = tmp_path / "edges.html"
    network.write_text("<p>2D</p>")
    (tmp_path / "reference.pdb").write_text(_PDB_WITH_ICODES)
    base = _row(
        source_mode="snapshot",
        rank="",
        tier="",
        occupancy="",
        x=0,
        y=1,
        z=2,
        mean_distance_a=float("inf"),
        snapshot_detected=True,
        snapshot_rank="3",
    )
    rows = [
        base,
        dict(base, snapshot_detected="False", candidate_of="primary"),
        dict(base, snapshot_rank="", snapshot_detected="", flags='["candidate_not_observed"]'),
        dict(base, x=float("inf")),
    ]
    page, metadata = _write_page(
        tmp_path,
        rows,
        source_mode="snapshot",
        row_id="P & <Q>",
        snapshot_score_version="42",
        lignetwork={"pose_0": {"path": str(network)}},
    )
    text = page.read_text()
    data = _embedded_data(page)
    assert "<title>kagigata — P &amp; &lt;Q&gt;</title>" in text
    assert data["row_id"] == "P & <Q>"
    assert metadata["snapshot_score_version"] == data["snapshot_score_version"] == "42"
    assert "幾何スコア版 42" in text and "辺の太さは一定" in text
    assert "太さは成立フレームの割合" not in text
    assert "ファーマコフォアの座標は MD 全体の統計" not in text
    assert "snapshot_rank_within_type" in data["claims"]
    assert [point["snapshot_detected"] for point in data["points"]] == [True, False, False]
    assert [point["rank"] for point in data["points"]] == [3, 3, None]
    assert data["points"][0]["label"].startswith("#3 Hydrophobe ")
    assert data["points"][0]["distance"] is None
    assert "!showUnobserved && point.snapshot_detected === false" in viewer_assets.JS
    assert "opacity = 0.65" in viewer_assets.JS
    assert '"Zn", "Mg"' in viewer_assets.JS


def test_reference_uses_the_analysed_altloc_and_first_model(tmp_path: Path) -> None:
    atom = _PDB_WITH_ICODES.splitlines()[0]
    alt_a = atom[:16] + "A" + atom[17:54] + "  0.30" + atom[60:]
    alt_b = atom[:6] + "    2" + atom[11:16] + "B" + atom[17:54] + "  0.70" + atom[60:]
    (tmp_path / "reference.pdb").write_text(
        f"MODEL        1\n{alt_a}\n{alt_b}\nENDMDL\nMODEL        2\n{atom}\nENDMDL\n"
    )
    page, _ = _write_page(tmp_path, [_row(protein_resseq=113, x=0, y=1, z=2)])
    reference = _embedded_data(page)["reference"]["text"]
    kept = [line for line in reference.splitlines() if line.startswith("ATOM")]
    assert len(kept) == 1
    assert int(kept[0][6:11]) == 2 and kept[0][16] == " "


def test_pymol_separates_poses_and_uncertainty_and_shows_both_axis_directions(
    tmp_path: Path,
) -> None:
    from kagigata.exports.pymol_out import write_pymol

    base = _row(
        x=0,
        y=1,
        z=2,
        rank="",
        snapshot_rank=3,
        tier="",
        occupancy="",
        snapshot_detected=True,
        protein_resseq=-1,
        dir_kind="axial",
        direction_x=1,
        direction_y=0,
        direction_z=0,
    )
    path = write_pymol(
        tmp_path / "points.pml",
        [
            base,
            dict(base, binding_mode_id="pose_1", snapshot_detected=False),
            dict(base, localized="False", dir_kind="polar"),
            dict(base, z="nan"),
        ],
        "data files/ref.pdb",
        single_frame=True,
    )
    script = path.read_text()
    assert 'load "data files/ref.pdb", receptor' in script
    assert 'label="#3 Hydrophobe ' in script
    assert r"resi \-1 and chain A" in script
    assert "pos=[2.000, 1.000, 2.000]" in script
    assert "pos=[-2.000, 1.000, 2.000]" in script
    assert script.count("pos=[-2.000, 1.000, 2.000]") == 2
    assert "group pose_0_pharmacophores," in script
    assert "group pose_0_unlocalized," in script
    assert "disable pose_1_unobserved" in script
    assert "hide labels, ph*" in script
    assert "set label_color, front" in script
    assert [s for s in script.splitlines() if s.startswith("show labels, ")] == [
        "show labels, ph0_3_Hydrophobe_ASP1"
    ]
    assert "nan" not in script


@pytest.mark.parametrize("with_records", [False, True])
def test_snapshot_network_keeps_observed_edges_when_a_ring_cannot_be_drawn(
    ligand_sdf: Path,
    tmp_path: Path,
    with_records: bool,
) -> None:
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import write_lignetwork

    valid = _row(
        source_mode="snapshot",
        occupancy="",
        snapshot_detected=True,
        ligand_atom_names="C4",
        point_atoms="C4",
        point_from_fdef=True,
    )
    invalid = dict(
        valid,
        interaction_type="PiStacking",
        pharmacophore_type="Aromatic",
        point_atoms="C4+C5+C6+UNKNOWN",
        point_from_fdef=False,
    )
    hidden = dict(valid, protein_resseq=99, snapshot_detected=False)
    records = _frames(valid, {"C4": [0]}, 1) + _frames(invalid, {"C4;C5;C6;UNKNOWN": [0]}, 1)
    path, info = write_lignetwork(
        tmp_path / "edges.html",
        [valid, invalid, hidden],
        ligand_sdf,
        single_frame=True,
        frame_records=records if with_records else None,
        expected_frames={"rep0": 1},
    )
    assert path and path.is_file()
    assert info["weight_meaning"] == "constant" and not info["estimated_occupancy"]
    assert [(edge["interaction"], edge["weight"]) for edge in info["edges"]] == [
        ("Hydrophobic", 1.0)
    ]
    assert any("UNKNOWN" in drop["reason"] for drop in info["dropped"])


def test_network_rejects_an_undeclared_run_instead_of_mixing_distances(ligand_sdf: Path) -> None:
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    row = _row(point_atoms="C4", mean_distance_a=3.8)
    record = dict(_frames(row, {"C4": [0]}, 1)[0], distance_a=3.0)
    result = records_for(
        [row],
        read_ligand(ligand_sdf),
        frame_records=[record, dict(record, run_id="extra", distance_a=8.0)],
        expected_frames={"rep0": 1},
    )
    assert result.estimated_occupancy
    assert result.edges[0]["distance"] == 3.8
    assert any("宣言に無い run" in drop["reason"] for drop in result.dropped)


def test_undrawable_pi_contact_does_not_merge_other_snapshot_endpoints(ligand_sdf: Path) -> None:
    pytest.importorskip("prolif")
    from kagigata.exports.lignetwork import read_ligand, records_for

    ordinary = _row(
        source_mode="snapshot", snapshot_detected=True, occupancy="", ligand_atom_names="C4;C5"
    )
    ring = dict(
        ordinary, interaction_type="PiStacking", ligand_atom_names="C4;C5;C6", point_from_fdef=False
    )
    records = _frames(ordinary, {"C4": [0], "C5": [0]}, 1)
    records.extend(_frames(ring, {"": [0]}, 1))
    drawn = records_for(
        [ordinary, ring],
        read_ligand(ligand_sdf),
        single_frame=True,
        frame_records=records,
        expected_frames={"rep0": 1},
    )
    assert {edge["atoms"] for edge in drawn.edges} == {(3,), (4,)}
    assert any("環の重心" in drop["reason"] for drop in drawn.dropped)


@pytest.mark.parametrize("ring", ["undrawable", "estimated", "below_threshold"])
def test_unresolved_pi_contact_preserves_other_measured_md_edges(
    ligand_sdf: Path, tmp_path: Path, ring: str
) -> None:
    pytest.importorskip("prolif")
    from kagigata.exports.csv_out import write_csv
    from kagigata.exports.lignetwork import write_lignetwork
    from kagigata.io.frames import COVERAGE_NAME, FRAMES_NAME, write_coverage, write_frames
    from kagigata.runner.postrun import report

    ordinary = _row(ligand_atom_names="C4;C5", ligand_feature_id="carbons", occupancy=0.75)
    aromatic = _row(
        interaction_type="PiStacking",
        pharmacophore_type="Aromatic",
        ligand_feature_id="ring",
        ligand_atom_names="C4;C5;C6",
        point_atoms="" if ring == "undrawable" else "C4+C5+C6+C7+C8+C9",
        point_from_fdef=ring != "undrawable",
        occupancy=0.25 if ring == "below_threshold" else 0.75,
    )
    rows = [ordinary, aromatic]
    # C4 の 2/4 だけが閾値を満たす。C5 と合算した群の 3/4 は使わない。
    records = _frames(ordinary, {"C4": [0, 1], "C5": [2]}, 4)
    hits = {"": [0]}
    if ring == "estimated":
        # 同じ残基・種では一部が端点不明なら、残りの 2/4 を実測値にしない。
        hits["C4;C5;C6;C7;C8;C9"] = [1, 2]
    records += _frames(aromatic, hits, 4)
    declared = {"rep0": 4}
    _, initial = write_lignetwork(
        tmp_path / "initial.html",
        rows,
        ligand_sdf,
        min_occupancy=0.5,
        frame_records=records,
        expected_frames=declared,
    )
    root = tmp_path / "rows" / "r1"
    out = root / "exports"
    out.mkdir(parents=True)
    sdf = root / "md" / "pose_0" / "system" / "ligand.sdf"
    sdf.parent.mkdir(parents=True)
    sdf.write_bytes(ligand_sdf.read_bytes())
    write_csv(out / "pharmacophores.csv", rows)
    write_coverage(out / COVERAGE_NAME, declared, runs_by_mode={"pose_0": declared})
    write_frames(out / FRAMES_NAME, records)
    [entry] = report(tmp_path, viewer=True, lignetwork=True, min_occupancy=0.5)["rows"]
    estimated = ring == "estimated"
    for result in (initial, entry["lignetwork"]["pose_0"]):
        [carbon] = [edge for edge in result["edges"] if edge["interaction"] == "Hydrophobic"]
        assert carbon["atoms"] == (3,)
        assert carbon["weight"] == 0.5
        assert not carbon["estimated_occupancy"]
        assert result["estimated_occupancy"] is estimated
        assert ("推定値" in Path(result["path"]).read_text()) is estimated
        if estimated:
            [pi] = [edge for edge in result["edges"] if edge["interaction"] == "PiStacking"]
            assert pi["estimated_occupancy"] and pi["weight"] == 0.75
        else:
            assert result["n_edges"] == 1
        if ring == "undrawable":
            assert any("環の重心" in drop["reason"] for drop in result["dropped"])
    assert ("推定値を含む図" in Path(entry["viewer"]["path"]).read_text()) is estimated
