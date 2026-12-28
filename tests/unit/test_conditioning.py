"""入力 PDB の整形（`prep/conditioning.py`）。

守っているのは**実測した 2 つの「黙って間違う」経路**である。

1. 未観測の欠損に力場がペプチド結合を捏造する。OpenMM の
   `createStandardBonds` は同じ鎖の連続残基を距離を見ずに繋ぐ。下のフィクスチャ
   （4INS 鎖 B から残基 10–13 を落としたもの）で、6.22 Å 離れた C–N に結合が
   張られ、最小化で **1.34 Å** まで引き寄せられる（切断を検出すれば 2.88 Å で
   開いたまま）。`createSystem` は成功し、**エラーは一度も出ない。**
2. C 末端アミドキャップが `removeHeterogens` で消え、消えた残基に OXT が
   付かないので力場テンプレートに当たらない。

フィクスチャは実在の構造（4INS 鎖 A+B）から残基を**削って**作る。合成した
主鎖は幾何が嘘になるので、キャップの位置を検査できない。
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.prep import conditioning
from kagigata.prep.caps import NME_N_ANGLE, NME_N_BOND, dihedral, place_atom
from kagigata.prep.conditioning import (
    condition_pdb,
    find_chain_breaks,
    keepable_residue_names,
    parse_residues,
)

DATA = Path(__file__).parent.parent / "data"
COMPLEX = DATA / "complex_touching.pdb"
WITH_METAL = DATA / "with_metal.pdb"

#: 部位の基準として「絶対に遠い」点。切断を荷電末端の経路に送る。
FAR_AWAY = ((1000.0, 1000.0, 1000.0),)


def coordinate_lines(path: Path) -> list[str]:
    return [
        line
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.startswith(("ATOM  ", "HETATM"))
    ]


def write_pdb(path: Path, lines: list[str]) -> Path:
    path.write_text("".join(lines) + "END\n", encoding="utf-8")
    return path


def without_residues(lines: list[str], chain: str, seqs: set[int]) -> list[str]:
    """`chain` の残基番号 `seqs` を落とす（= 未観測の領域を作る）。"""
    return [line for line in lines if not (line[21] == chain and int(line[22:26]) in seqs)]


def gapped(
    tmp_path: Path, chain: str = "B", seqs: frozenset[int] = frozenset({10, 11, 12, 13})
) -> Path:
    """鎖の内部に未観測の領域がある PDB。"""
    return write_pdb(
        tmp_path / "gapped.pdb", without_residues(coordinate_lines(COMPLEX), chain, set(seqs))
    )


def residue_atoms(path: Path, chain: str, seq: int) -> dict[str, np.ndarray]:
    residues, _ = parse_residues(path.read_text(encoding="utf-8").splitlines(keepends=True))
    for residue in residues:
        if residue.chain == chain and residue.seq == seq:
            return residue.atoms
    raise AssertionError(f"{chain}{seq} が無い")


def test_the_geometry_helper_reproduces_a_real_peptide_nitrogen() -> None:
    """`place_atom` が実在の次残基の N を再現する。

    **キャップの位置はここでしか検査できない。** 力場のテンプレート照合は
    結合シグネチャで通るので、座標が数 Å ずれていても `createSystem` は成功する。
    実際、法線の向きを間違えた最初の実装は**全てのキャップを 2.45 Å ずらした
    まま `createSystem` を通した**。

    上限 0.35 Å の根拠: 内部座標を実測値で与えた往復は誤差 0.0000 Å で、
    残るずれは理想値（1.329 Å / 116.2°）と実在の構造の差。4INS 鎖 A の全ての
    連続残基で最大 0.250 Å。最小化で緩む大きさであり、2 Å 台の誤りとは桁が違う。
    """
    residues, _ = parse_residues(COMPLEX.read_text(encoding="utf-8").splitlines(keepends=True))
    chain_a = [item for item in residues if item.chain == "A"]
    worst = 0.0
    for left, right in itertools.pairwise(chain_a):
        if not {"N", "CA", "C", "O"} <= set(left.atoms) or "N" not in right.atoms:
            continue
        placed = place_atom(
            left.atoms["N"],
            left.atoms["CA"],
            left.atoms["C"],
            NME_N_BOND,
            NME_N_ANGLE,
            dihedral(left.atoms["N"], left.atoms["CA"], left.atoms["C"], left.atoms["O"]) + 180.0,
        )
        worst = max(worst, float(np.linalg.norm(placed - right.atoms["N"])))
    assert worst < 0.35, f"再現した N が実測から {worst:.3f} Å ずれている"


def test_a_numbering_jump_that_is_really_bonded_is_not_a_break(tmp_path: Path) -> None:
    """番号が飛んでいても結合しているなら切断ではない。

    7RBT の「411→501」は切断ではなくリガンドの残基番号だった。番号で判定すると
    誤検出する。
    """
    lines = []
    for line in coordinate_lines(COMPLEX):
        if line[21] == "B" and int(line[22:26]) >= 14:
            lines.append(f"{line[:22]}{int(line[22:26]) + 50:4d}{line[26:]}")
        else:
            lines.append(line)
    path = write_pdb(tmp_path / "renumbered.pdb", lines)
    residues, _ = parse_residues(path.read_text(encoding="utf-8").splitlines(keepends=True))
    assert find_chain_breaks(residues, Config().prep.chain_break_a) == []


def test_a_real_gap_is_detected_by_distance(tmp_path: Path) -> None:
    """座標が離れていれば切断として検出する。"""
    path = gapped(tmp_path)
    residues, _ = parse_residues(path.read_text(encoding="utf-8").splitlines(keepends=True))
    found = find_chain_breaks(residues, Config().prep.chain_break_a)
    assert len(found) == 1
    left, right, distance = found[0]
    assert (residues[left].seq, residues[right].seq) == (9, 14)
    assert distance > 2.0


def test_a_far_break_becomes_charged_termini(tmp_path: Path) -> None:
    result = condition_pdb(gapped(tmp_path), Config(), site_points=FAR_AWAY)
    assert [item.treatment for item in result.breaks] == ["charged_termini"]
    assert result.breaks[0].reason == "break_far_from_site"
    assert result.caps_added == ()


def test_a_break_near_the_site_gets_neutral_caps(tmp_path: Path) -> None:
    """リガンドの隣の切断は中性キャップにする。

    荷電末端（OXT / NH3+）を結合ポケットの隣に置くと偽の `Anionic` /
    `Cationic` が出る。実測で GPCR の切断端はペプチドから 4–7 Å に来る。
    """
    path = gapped(tmp_path)
    near = residue_atoms(path, "B", 9)["C"]
    result = condition_pdb(path, Config(), site_points=(tuple(near),))
    assert [item.treatment for item in result.breaks] == ["neutral_caps"]
    assert len(result.caps_added) == 2
    assert {label.split(":")[1][:3] for label in result.caps_added} == {"NME", "ACE"}
    # キャップの番号は入力に実在する番号と衝突してはいけない。
    used = {item.seq for item in parse_residues(path.read_text().splitlines(keepends=True))[0]}
    assert all(int(label.split(":")[1][3:]) not in used for label in result.caps_added)


def test_caps_fall_back_to_charged_termini_when_they_would_clash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """置けば重なるなら置かない。**推測して黙って原子を重ねない。**"""
    path = gapped(tmp_path)
    near = residue_atoms(path, "B", 9)["C"]
    monkeypatch.setattr(conditioning, "CAP_CLASH_A", 99.0)
    result = condition_pdb(path, Config(), site_points=(tuple(near),))
    assert [item.treatment for item in result.breaks] == ["charged_termini"]
    assert result.breaks[0].reason == "cap_fallback_clash"
    assert result.breaks[0].cap_clearance_a is not None


def test_the_site_reference_is_required_for_capping(tmp_path: Path) -> None:
    """部位の基準が無ければキャップしない。**黙って既定の側に倒さない。**"""
    result = condition_pdb(gapped(tmp_path), Config())
    assert result.breaks[0].reason == "site_reference_absent"
    assert result.breaks[0].site_distance_a is None


def test_metals_are_dropped_but_recorded(tmp_path: Path) -> None:
    """力場に無い残基は落とす。**落としたことを記録する。**"""
    result = condition_pdb(WITH_METAL, Config())
    assert result.removed == {"ZN": 1}


def test_a_declared_cofactor_is_kept(tmp_path: Path) -> None:
    """`COFACTOR` 列は救済策として実装されている（以前はヒントだけだった）。"""
    result = condition_pdb(WITH_METAL, Config(), cofactor_resnames=("ZN",))
    assert result.removed == {}
    assert "ZN" in keepable_residue_names(keep_waters=False, cofactor_resnames=("ZN",))
    assert "ZN" not in keepable_residue_names(keep_waters=False)


def test_the_split_keeps_the_chain_id(tmp_path: Path) -> None:
    """分割しても鎖 ID を変えない。

    **鍵を変えてはいけない。** 残基の同定は `(鎖, 番号, 挿入コード)` で行うので、
    分割で鎖 ID を振り直すと入力 PDB との対応が全部ずれる。
    """
    result = condition_pdb(gapped(tmp_path), Config(), site_points=FAR_AWAY)
    chains = {line[21] for line in result.text.splitlines() if line.startswith("ATOM  ")}
    assert chains == {"A", "B"}
    assert result.text.count("TER") == 1


def test_the_conditioned_text_renumbers_serials_from_one(tmp_path: Path) -> None:
    """通し番号は振り直す（番号を参照するレコードは落としてある）。"""
    result = condition_pdb(gapped(tmp_path), Config(), site_points=FAR_AWAY)
    serials = [
        int(line[6:11])
        for line in result.text.splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    ]
    assert serials == list(range(1, len(serials) + 1))
    assert "CONECT" not in result.text


def test_serial_numbers_never_overflow_their_column() -> None:
    """通し番号は 5 桁を超えない。

    **6 桁になると以降の列が全部ずれ、座標が別の桁から読まれる。** 10 万原子を
    超える入力は実在する（膜系の溶媒化後は 20 万原子）。
    """
    from kagigata.prep.conditioning import _serial_field

    assert _serial_field(1) == "    1"
    assert _serial_field(99999) == "99999"
    with pytest.raises(ValueError, match="5 桁"):
        _serial_field(100000)


def test_the_record_says_what_was_done(tmp_path: Path) -> None:
    record = condition_pdb(gapped(tmp_path), Config(), site_points=FAR_AWAY).as_record()
    assert record["n_chain_breaks"] == 1
    assert record["chain_breaks"][0]["treatment"] == "charged_termini"
    assert math.isfinite(record["chain_breaks"][0]["distance_a"])
    assert "removed_residues" in record


# --- ここから下は PDBFixer と力場を通す（調製の結果そのものを検査する） ---


def bonded(topology: object, left: object, right: object) -> bool:
    return any(
        {first.index, second.index} == {left.index, right.index}
        for first, second in topology.bonds()  # type: ignore[attr-defined]
    )


def atom_of(topology: object, chain: str, seq: str, name: str) -> object:
    for residue in topology.residues():  # type: ignore[attr-defined]
        if residue.chain.id == chain and residue.id == seq:
            for atom in residue.atoms():
                if atom.name == name:
                    return atom
    raise AssertionError(f"{chain}{seq}.{name} が無い")


def test_a_gap_is_not_bridged_by_a_fabricated_bond(tmp_path: Path) -> None:
    """未観測の欠損を跨ぐペプチド結合を作らない。

    **これが本件の中核。** このフィクスチャでは 6.22 Å の C–N に結合が張られ、
    `createSystem` は成功し、最小化で 1.34 Å まで縮む（折りたたみが縫い合わされる）。
    エラーは一度も出ないので、検査はここでしかできない。
    """
    from kagigata.prep.system import prepare_protein

    topology, positions, info = prepare_protein(gapped(tmp_path), Config())
    left = atom_of(topology, "B", "9", "C")
    right = atom_of(topology, "B", "14", "N")
    assert not bonded(topology, left, right)

    coords = np.asarray([[v.x * 10, v.y * 10, v.z * 10] for v in positions])
    for first, second in topology.bonds():
        if {first.name, second.name} == {"C", "N"} and first.residue.index != second.residue.index:
            distance = float(np.linalg.norm(coords[first.index] - coords[second.index]))
            assert distance < 2.0, (
                f"{first.residue.id}-{second.residue.id} に {distance:.2f} Å の結合"
            )
    assert info["conditioning"]["n_chain_breaks"] == 1


def test_a_c_terminal_amide_cap_survives_and_the_force_field_accepts_it(tmp_path: Path) -> None:
    """C 末端アミドキャップを消さない。

    消すと（削除が末端処理の後なので）OXT も付かず、
    `No template found for residue (GLY) ... capping group?` になる。
    """
    from openmm import app

    from kagigata.prep.system import prepare_protein

    # **OXT を外してからキャップを付ける。** フィクスチャの C 末端には OXT が
    # 入っていて、キャップと両方あると「外部結合が 1 本多い」で力場に当たらない
    # （実在のキャップ付き PDB に OXT は入らない）。
    lines = [
        line
        for line in coordinate_lines(COMPLEX)
        if not (line[21] == "B" and int(line[22:26]) == 30 and line[12:16].strip() == "OXT")
    ]
    last = residue_atoms(COMPLEX, "B", 30)
    amide = place_atom(
        last["N"],
        last["CA"],
        last["C"],
        NME_N_BOND,
        NME_N_ANGLE,
        dihedral(last["N"], last["CA"], last["C"], last["O"]) + 180.0,
    )
    lines.append(
        f"HETATM 9999  N   NH2 B  31    "
        f"{amide[0]:8.3f}{amide[1]:8.3f}{amide[2]:8.3f}  1.00  0.00           N\n"
    )
    path = write_pdb(tmp_path / "capped.pdb", lines)

    topology, _positions, info = prepare_protein(path, Config())
    caps = [residue for residue in topology.residues() if residue.name in {"NH2", "NHE"}]
    assert len(caps) == 1, "キャップが消えている"
    assert {atom.name for atom in caps[0].atoms()} >= {"N"}
    assert info["conditioning"]["caps_kept"] == ["B:NH231"]
    app.ForceField("amber14-all.xml", "amber14/tip3p.xml").createSystem(
        topology, nonbondedMethod=app.NoCutoff
    )


def test_unobserved_residues_are_recorded_but_not_built(tmp_path: Path) -> None:
    """SEQRES があっても未観測の残基は建てない。**記録はする。**

    建てるのは座標の発明である（オーナー判断 2026-12-01）。以前は入力に
    SEQRES があると黙って建っていた（実在の構造で 20 残基建った例がある）。
    """
    from kagigata.prep.system import prepare_protein

    residues, _ = parse_residues(COMPLEX.read_text(encoding="utf-8").splitlines(keepends=True))
    seqres: list[str] = []
    # **両方の鎖に SEQRES を書く。** 片方だけだと PDBFixer が先頭の鎖に
    # 突き合わせて、観測されている残基まで「未観測」に数える。
    for chain in ("A", "B"):
        names = [item.name for item in residues if item.chain == chain]
        for index in range(0, len(names), 13):
            block = " ".join(f"{name:>3s}" for name in names[index : index + 13])
            seqres.append(f"SEQRES {index // 13 + 1:3d} {chain} {len(names):4d}  {block}\n")
    path = write_pdb(
        tmp_path / "with_seqres.pdb",
        [*seqres, *without_residues(coordinate_lines(COMPLEX), "B", {10, 11, 12, 13})],
    )

    topology, _positions, info = prepare_protein(path, Config())
    assert info["residues_not_built"], "未観測の残基が記録されていない"
    assert sum(item["n_residues"] for item in info["residues_not_built"]) == 4
    present = {
        (residue.chain.id, residue.id) for residue in topology.residues() if residue.chain.id == "B"
    }
    assert not {("B", str(seq)) for seq in (10, 11, 12, 13)} & present, "建ててしまっている"


def test_a_residue_the_force_field_cannot_place_is_named(tmp_path: Path) -> None:
    """力場に当たらない残基は `SYSTEM_BUILD_FAILED` で名指しする。

    包まないと `code="unexpected"` ＋「`--debug` で再実行して報告」になる
    （PPI 経路だけがそうなっていた）。`COFACTOR` で残した残基はここに到達する。

    **`ZN` では試せない。** amber14 にはイオンのテンプレートがあるので通る
    （実測）。力場が本当に知らない残基を置く。
    """
    from kagigata.engines.backend import get_backend
    from kagigata.errors import ErrorCode, KagigataError
    from kagigata.prep.system import build_system, prepare_protein

    stranger = [
        "HETATM 9001  C1  XYZ A 901      10.000  10.000  10.000  1.00  0.00           C\n",
        "HETATM 9002  C2  XYZ A 901      11.500  10.000  10.000  1.00  0.00           C\n",
    ]
    path = write_pdb(tmp_path / "stranger.pdb", [*coordinate_lines(COMPLEX), *stranger])

    dropped = condition_pdb(path, Config())
    assert dropped.removed == {"XYZ": 1}, "宣言しない限り落とす"

    topology, positions, _info = prepare_protein(path, Config(), cofactor_resnames=("XYZ",))
    assert any(residue.name == "XYZ" for residue in topology.residues())
    with pytest.raises(KagigataError) as caught:
        build_system(topology, positions, Config(), get_backend("openmm"))
    assert caught.value.code == ErrorCode.SYSTEM_BUILD_FAILED
    assert "XYZ" in caught.value.message or "template" in caught.value.message.lower()


def test_replacements_and_disulfides_are_recorded(tmp_path: Path) -> None:
    """置換した非標準残基と張れたジスルフィドを記録する。

    置換は今まで記録が無かった（チルゼパチドの `AIB→ALA` が黙って起きていた）。
    ジスルフィドは「無い」と「確かめていない」を区別するために出す。

    フィクスチャは **`AIB`**（α-アミノイソ酪酸）にする。チルゼパチドの 2 番と
    13 番がこれで、pdbfixer の置換表が `ALA` に倒す実物の経路である。
    """
    from kagigata.prep.system import prepare_protein

    lines = [
        f"{line[:17]}AIB{line[20:]}" if line[21] == "B" and int(line[22:26]) == 30 else line
        for line in coordinate_lines(COMPLEX)
    ]
    path = write_pdb(tmp_path / "with_aib.pdb", lines)
    _topology, _positions, info = prepare_protein(path, Config())
    assert info["nonstandard_replaced"] == ["B:AIB30 -> ALA"]
    # 4INS はインスリンなので鎖内・鎖間のジスルフィドを持つ。
    assert len(info["disulfides"]) >= 2


def test_break_termini_are_marked_for_the_output(tmp_path: Path) -> None:
    """切断で生まれた末端に印を付ける。

    `input_chain_terminals` は入力の鎖の先頭と末尾しか見ないので、切断端が
    漏れていた。調製はそこで鎖を分けるので、実際には荷電末端かキャップが付く。
    **閾値を渡さなければ印を付けない**（既定値で代用すると、閾値を変えた run で
    印と実際の分割が食い違う）。
    """
    from types import SimpleNamespace

    from kagigata.analysis.residue_context import chain_break_termini

    run = SimpleNamespace(input_frame=SimpleNamespace(input_pdb=str(gapped(tmp_path))))
    assert chain_break_termini(run, None) == set()
    found = chain_break_termini(run, Config().prep.chain_break_a)
    assert found == {"B:9", "B:14"}, found


def test_every_entry_point_passes_the_site_reference() -> None:
    """`prepare_protein` を呼ぶ全ての入口が部位の基準を渡す。

    **「入口が 2 つあるのに片方だけ」が PROGRESS.md で毎巡出てくる形**なので
    機械で見る。低分子は `prepare_poses` と `build_pose_system` の 2 か所から
    呼ぶので、片方だけだとトポロジが黙って違うものになる。
    """
    import ast

    package = Path(__file__).parent.parent.parent / "src" / "kagigata" / "stages"
    expected = {"prep_ppi.py": "site_chains", "prep_smallmol.py": "site_points"}
    for name, keyword in expected.items():
        tree = ast.parse((package / name).read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "prepare_protein"
        ]
        assert calls, f"{name} に prepare_protein の呼び出しが無い"
        for call in calls:
            assert keyword in {item.arg for item in call.keywords}, (
                f"{name} の prepare_protein 呼び出しに {keyword} が無い"
            )


# --------------------------------------------------------------------------
# 建てた原子の重なりの記録
# --------------------------------------------------------------------------
def _three_atom_topology() -> tuple[object, object]:
    """結合した 2 原子と、離れた 1 原子。座標は Å で与える。"""
    import numpy as np
    from openmm import app, unit

    topology = app.Topology()
    chain = topology.addChain("A")
    residue = topology.addResidue("GLU", chain)
    first = topology.addAtom("CA", app.element.carbon, residue)
    second = topology.addAtom("CB", app.element.carbon, residue)
    other = topology.addResidue("TYR", chain)
    topology.addAtom("O", app.element.oxygen, other)
    topology.addBond(first, second)
    positions = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 0.0, 0.0]])
    return topology, positions * 0.1 * unit.nanometer


def test_a_built_atom_on_top_of_another_atom_is_recorded() -> None:
    """**建てた重原子が既存の重原子に重なったら記録する。**

    PDBFixer は未観測の側鎖をテンプレートから置くだけで衝突を見ない。
    実測（2.9 Å の cryo-EM の GPCR）で 139 原子を建て、23 対が 2 Å 未満に
    入った（最小 0.95 Å）。重なりは入力には無く、調製で生まれる。
    """
    from kagigata.prep.system import _built_atom_clashes

    topology, positions = _three_atom_topology()
    # CB(1.5 Å) を建てたことにする。O は 1.0 Å 先にいる。
    records = _built_atom_clashes(topology, positions, [("A", "1", "CB")])
    assert len(records) == 1, records
    assert records[0]["built"] == "A:GLU1.CB"
    assert records[0]["other"] == "A:TYR2.O"
    assert records[0]["distance_a"] == 1.0


def test_bonded_neighbours_are_not_called_a_clash() -> None:
    """結合している相手は近いのが当たり前。数えない。

    数えると全ての建てた原子が「重なっている」ことになり、記録が使えない。
    """
    from kagigata.prep.system import _built_atom_clashes

    topology, positions = _three_atom_topology()
    # CA は CB と 1.5 Å で結合している。O は 2.5 Å 先なので閾値の外。
    assert _built_atom_clashes(topology, positions, [("A", "1", "CA")]) == []


def test_a_pair_of_built_atoms_is_recorded_once() -> None:
    """両方を建てた対を 2 回数えない。"""
    from kagigata.prep.system import _built_atom_clashes

    topology, positions = _three_atom_topology()
    records = _built_atom_clashes(topology, positions, [("A", "1", "CB"), ("A", "2", "O")])
    assert len(records) == 1, records


# --------------------------------------------------------------------------
# 入力が明示した鎖境界（`TER`）
# --------------------------------------------------------------------------
def _chain_with_mid_ter(path: Path) -> Path:
    """同じ鎖 ID の途中に `TER` を置いた入力。**境界の C–N は通常の距離**。

    距離判定では切断と見なされないので、`TER` だけが「別の鎖だ」と言っている。
    """
    coords = {
        (1, "N"): (0.0, 0.0, 0.0),
        (1, "CA"): (1.45, 0.0, 0.0),
        (1, "C"): (2.0, 1.4, 0.0),
        (1, "O"): (1.3, 2.4, 0.0),
        (2, "N"): (3.3, 1.45, 0.0),
        (2, "CA"): (4.0, 2.7, 0.0),
        (2, "C"): (5.5, 2.5, 0.0),
        (2, "O"): (6.1, 1.5, 0.0),
        # 3.N は 2.C から 1.33 Å（ふつうのペプチド結合の距離）。
        (3, "N"): (6.1, 3.6, 0.0),
        (3, "CA"): (7.5, 3.8, 0.0),
        (3, "C"): (8.0, 5.2, 0.0),
        (3, "O"): (7.3, 6.2, 0.0),
        (4, "N"): (9.3, 5.3, 0.0),
        (4, "CA"): (10.0, 6.6, 0.0),
        (4, "C"): (11.5, 6.4, 0.0),
        (4, "O"): (12.1, 5.4, 0.0),
    }
    lines: list[str] = []
    serial = 0
    for seq in (1, 2, 3, 4):
        for name in ("N", "CA", "C", "O"):
            serial += 1
            x, y, z = coords[(seq, name)]
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} GLY A{seq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}\n"
            )
        if seq == 2:
            serial += 1
            lines.append(f"TER   {serial:5d}      GLY A   2\n")
    path.write_text("".join(lines) + "END\n")
    return path


@pytest.mark.parametrize(("seq", "atom"), [(2, "C"), (3, "N")])
def test_ter_with_missing_peptide_atom_has_null_distance(tmp_path: Path, seq, atom) -> None:
    source = _chain_with_mid_ter(tmp_path / "missing.pdb")
    source.write_text(
        "".join(
            line
            for line in source.read_text().splitlines(keepends=True)
            if not (
                line.startswith("ATOM") and int(line[22:26]) == seq and line[12:16].strip() == atom
            )
        )
    )
    result = condition_pdb(source, Config())
    (boundary,) = result.breaks
    assert "declared_ter" in boundary.reason
    assert boundary.distance_a is None
    record = json.loads(json.dumps(result.as_record(), allow_nan=False))
    assert record["chain_breaks"][0]["distance_a"] is None


def test_an_input_ter_is_carried_through_as_a_chain_boundary(tmp_path: Path) -> None:
    """**入力の `TER` を落とさない。**

    `TER` は wwPDB の仕様で「ここで鎖が終わる」の明示であり、同じ鎖 ID が
    後に続く入力は正当（同じ ID だが別のポリマー）。**距離では分からない** —
    境界の前後が通常のペプチド結合の距離（1.33 Å）でも別の鎖である。

    レビュー指摘の退行テスト。修正前は整形が `TER` を落としていたので、
    実測で **整形後の `TER` が 0 本・鎖が 1 本・2.C–3.N が結合**した。
    この PR が直した欠陥 1（未観測の欠損にペプチド結合を捏造する）と同じ形。
    """
    import io

    from pdbfixer import PDBFixer

    from kagigata.prep.conditioning import condition_pdb

    source = _chain_with_mid_ter(tmp_path / "mid_ter.pdb")
    result = condition_pdb(source, Config(), site_chains=("A",))

    assert sum(1 for line in result.text.splitlines() if line.startswith("TER")) == 1, (
        "整形後に TER が残っていない（入力が明示した境界が消えた）"
    )
    record = result.as_record()
    assert record["n_chain_breaks"] == 1, record
    assert "declared_ter" in record["chain_breaks"][0]["reason"], record["chain_breaks"][0]

    # **PDBFixer が境界を跨いで結合しないこと。** これが本体の検査。
    fixer = PDBFixer(pdbfile=io.StringIO(result.text))
    pairs = {
        tuple(sorted((f"{a.residue.id}.{a.name}", f"{b.residue.id}.{b.name}")))
        for a, b in fixer.topology.bonds()
    }
    assert ("2.C", "3.N") not in pairs, "入力が TER で分けた境界にペプチド結合が張られた"
    assert len(list(fixer.topology.chains())) == 2, "鎖が 2 本に分かれていない"


def test_a_ter_at_the_end_of_a_chain_is_not_reported_as_a_break(tmp_path: Path) -> None:
    """鎖の最後の `TER` はふつうの末端。切断として記録しない。

    すべての `TER` を切断にすると、ふつうの入力で偽の切断が大量に出る。
    """
    from kagigata.prep.conditioning import condition_pdb

    # 残基 1-2 を**通常のペプチド結合の距離**に置き、最後に TER を付ける。
    coords = {
        (1, "N"): (0.0, 0.0, 0.0),
        (1, "CA"): (1.45, 0.0, 0.0),
        (1, "C"): (2.0, 1.4, 0.0),
        (1, "O"): (1.3, 2.4, 0.0),
        (2, "N"): (3.3, 1.45, 0.0),
        (2, "CA"): (4.0, 2.7, 0.0),
        (2, "C"): (5.5, 2.5, 0.0),
        (2, "O"): (6.1, 1.5, 0.0),
    }
    source = tmp_path / "end_ter.pdb"
    lines: list[str] = []
    serial = 0
    for seq in (1, 2):
        for name in ("N", "CA", "C", "O"):
            serial += 1
            x, y, z = coords[(seq, name)]
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} GLY A{seq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}\n"
            )
    serial += 1
    lines.append(f"TER   {serial:5d}      GLY A   2\n")
    source.write_text("".join(lines) + "END\n")

    record = condition_pdb(source, Config(), site_chains=("A",)).as_record()
    assert record["n_chain_breaks"] == 0, record


def test_a_conect_declared_bond_survives_conditioning(tmp_path: Path) -> None:
    """**入力の `CONECT` を落とさない。**

    **OpenMM は `CONECT` を読んで結合を張る。** 実測 — Cys の SG 同士を
    7.9 Å（自動の S–S 判定は約 2.5 Å まで）に置いて `CONECT` で宣言すると、
    素の入力では結合が立つ。整形が `CONECT` を落としていたので、
    **両方の原子が残っているのに宣言された結合が失われていた**（レビュー指摘）。

    通し番号は振り直すので、`CONECT` も新しい番号に書き直す必要がある。
    """
    import io

    from openmm.app import PDBFile

    from kagigata.prep.conditioning import condition_pdb

    cys = {
        "N": (0.0, 0.0, 0.0),
        "CA": (1.45, 0.0, 0.0),
        "C": (2.0, 1.4, 0.0),
        "O": (1.3, 2.4, 0.0),
        "CB": (2.1, -1.2, 0.0),
        "SG": (3.9, -1.2, 0.0),
    }
    lines: list[str] = []
    serial = 0
    sg: dict[str, int] = {}
    for chain, shift in (("A", 0.0), ("B", 7.9)):
        for name, (x, y, z) in cys.items():
            serial += 1
            if name == "SG":
                sg[chain] = serial
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} CYS {chain}   1    "
                f"{x + shift:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}\n"
            )
        serial += 1
        lines.append(f"TER   {serial:5d}      CYS {chain}   1\n")
    lines.append(f"CONECT{sg['A']:5d}{sg['B']:5d}\n")
    source = tmp_path / "conect.pdb"
    source.write_text("".join(lines) + "END\n")

    def sg_bonds(text: str) -> list[tuple[str, str]]:
        topology = PDBFile(io.StringIO(text)).topology
        return [
            (f"{a.residue.chain.id}:{a.name}", f"{b.residue.chain.id}:{b.name}")
            for a, b in topology.bonds()
            if a.name == "SG" and b.name == "SG"
        ]

    assert sg_bonds(source.read_text()), "素の入力で CONECT が効いていない（前提が崩れた）"

    conditioned = condition_pdb(source, Config(), site_chains=("B",)).text
    assert [line for line in conditioned.splitlines() if line.startswith("CONECT")], (
        "整形後に CONECT が残っていない"
    )
    assert sg_bonds(conditioned), "整形後に CONECT 由来の結合が失われた"


def test_a_conect_to_a_dropped_atom_is_not_written(tmp_path: Path) -> None:
    """落とした残基を指す `CONECT` は書かない（新しい番号が無い）。

    結晶リガンドなど力場に渡せない残基は落とすので、そこへの結合は書けない。
    黙って古い番号を書くと**別の原子を指す**ことになる。
    """
    from kagigata.prep.conditioning import condition_pdb

    lines = [
        "ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N\n",
        "ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00  0.00           C\n",
        "ATOM      3  C   GLY A   1       2.000   1.400   0.000  1.00  0.00           C\n",
        "ATOM      4  O   GLY A   1       1.300   2.400   0.000  1.00  0.00           O\n",
        # 力場に渡せない結晶リガンド。落ちる。
        "HETATM    5  C1  41Y A   2       8.000   0.000   0.000  1.00  0.00           C\n",
        "CONECT    4    5\n",
        "END\n",
    ]
    source = tmp_path / "dropped.pdb"
    source.write_text("".join(lines))

    result = condition_pdb(source, Config(), site_chains=("A",))
    assert "41Y" in result.as_record()["removed_residues"], result.as_record()
    assert not [line for line in result.text.splitlines() if line.startswith("CONECT")], (
        "落とした原子を指す CONECT が書かれている"
    )


def test_a_modres_declared_parent_keeps_the_residue(tmp_path: Path) -> None:
    """**入力の `MODRES` が宣言した親残基を使う。**

    pdbfixer の固定の置換表（144 件）に無い修飾残基でも、入力が標準の親を
    `MODRES` で書いていれば `replaceNonstandardResidues` が直せる。
    実測 — 素の PDBFixer は `MODRES ... MLI A 1 ILE` から
    `('MLI', 'ILE')` を返す。

    レビュー指摘の退行テスト。修正前は名前が表に無いと**その前に落としていた**
    ので、PDBFixer が `MODRES` を読む機会が無かった（実測で `MLI` が消え、
    `findNonstandardResidues()` が空になった）。
    """
    import io

    from pdbfixer import PDBFixer

    from kagigata.prep.conditioning import condition_pdb

    ile = {
        "N": (0.0, 0.0, 0.0),
        "CA": (1.45, 0.0, 0.0),
        "C": (2.0, 1.4, 0.0),
        "O": (1.3, 2.4, 0.0),
        "CB": (2.1, -1.2, 0.0),
        "CG1": (3.6, -1.2, 0.0),
        "CG2": (1.6, -2.4, 0.0),
        "CD1": (4.2, -2.5, 0.0),
    }
    gly = {"N": (3.3, 1.45, 0.0), "CA": (4.0, 2.7, 0.0), "C": (5.5, 2.5, 0.0), "O": (6.1, 1.5, 0.0)}
    lines = ["MODRES 1ABC MLI A    1  ILE  MODIFIED ISOLEUCINE\n"]
    serial = 0
    for resname, atoms, seq in (("MLI", ile, 1), ("GLY", gly, 2)):
        for name, (x, y, z) in atoms.items():
            serial += 1
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} {resname} A{seq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}\n"
            )
    source = tmp_path / "modres.pdb"
    source.write_text("".join(lines) + "END\n")

    result = condition_pdb(source, Config(), site_chains=("A",))
    record = result.as_record()
    assert "MLI" not in record["removed_residues"], f"MODRES の残基が落ちた: {record}"
    assert record["modres_parents"] == {"MLI": "ILE"}, record

    fixer = PDBFixer(pdbfile=io.StringIO(result.text))
    assert [residue.name for residue in fixer.topology.residues()] == ["MLI", "GLY"]
    fixer.findNonstandardResidues()
    assert [(residue.name, new) for residue, new in fixer.nonstandardResidues] == [("MLI", "ILE")]


def test_a_residue_with_no_declared_parent_is_still_dropped(tmp_path: Path) -> None:
    """`MODRES` が無い未知の残基は従来どおり落とす。

    力場に渡せない結晶リガンドを残すと `createSystem` がテンプレート照合で
    落ちる。残す根拠は**入力の宣言**だけである。
    """
    from kagigata.prep.conditioning import condition_pdb

    source = tmp_path / "unknown.pdb"
    source.write_text(
        "ATOM      1  N   GLY A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  GLY A   1       1.450   0.000   0.000  1.00  0.00           C\n"
        "HETATM    3  C1  41Y A   2       8.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    record = condition_pdb(source, Config(), site_chains=("A",)).as_record()
    assert record["removed_residues"] == {"41Y": 1}, record
    assert record["modres_parents"] == {}, record


def test_a_conect_whose_base_atom_is_dropped_creates_no_bond(tmp_path: Path) -> None:
    """**致命的なバグの退行テスト。入力に無い結合を新設していた。**

    レビュー指摘: 残った番号を詰めて並べていたので、`CONECT` の起点（第 1 欄）が
    落ちると**最初の相手が起点に繰り上がった**。実測 — 落とす原子 15 が
    SG(A)=6 と SG(B)=13 に結合した入力（`CONECT 15 6 13`）から
    `CONECT 6 12` が出て、**20 Å 離れた SG 同士に捏造されたジスルフィド**が
    できた。この PR が直した欠陥 1（結合の捏造）と同じ形である。

    起点が残っているときだけ、各相手を個別に引き直す。
    """
    import io

    from openmm.app import PDBFile

    from kagigata.prep.conditioning import condition_pdb

    cys = {
        "N": (0.0, 0.0, 0.0),
        "CA": (1.45, 0.0, 0.0),
        "C": (2.0, 1.4, 0.0),
        "O": (1.3, 2.4, 0.0),
        "CB": (2.1, -1.2, 0.0),
        "SG": (3.9, -1.2, 0.0),
    }
    lines: list[str] = []
    serial = 0
    sg: dict[str, int] = {}
    # SG 同士を 20 Å 離す（距離での自動判定も効かない）。
    for chain, shift in (("A", 0.0), ("B", 20.0)):
        for name, (x, y, z) in cys.items():
            serial += 1
            if name == "SG":
                sg[chain] = serial
            lines.append(
                f"ATOM  {serial:5d} {name:<4s} CYS {chain}   1    "
                f"{x + shift:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}\n"
            )
        serial += 1
        lines.append(f"TER   {serial:5d}      CYS {chain}   1\n")
    # 落ちる残基（力場に渡せない）。これが両方の SG に結合している。
    serial += 1
    dropped = serial
    lines.append(
        f"HETATM{serial:5d} C1   41Y A   9      10.000   0.000   0.000  1.00  0.00           C\n"
    )
    lines.append(f"CONECT{dropped:5d}{sg['A']:5d}{sg['B']:5d}\n")
    lines.append(f"CONECT{sg['A']:5d}{dropped:5d}\n")
    lines.append(f"CONECT{sg['B']:5d}{dropped:5d}\n")
    source = tmp_path / "dropped_base.pdb"
    source.write_text("".join(lines) + "END\n")

    result = condition_pdb(source, Config(), site_chains=("B",))
    assert "41Y" in result.as_record()["removed_residues"], result.as_record()
    assert not [line for line in result.text.splitlines() if line.startswith("CONECT")], (
        "落とした原子を起点にした CONECT が書かれている"
    )
    topology = PDBFile(io.StringIO(result.text)).topology
    assert not [(a, b) for a, b in topology.bonds() if a.name == "SG" and b.name == "SG"], (
        "入力に無い SG–SG 結合が新設された"
    )


def test_a_conect_after_endmdl_is_still_read(tmp_path: Path) -> None:
    """**`ENDMDL` の後の `CONECT` を読む。**

    wwPDB のレコード順では `CONECT` は座標セクションの**後**に来るので、
    複数モデルの入力では `ENDMDL` の後にある。レビュー指摘 — そこで読み取りを
    打ち切っていたので、実測で整形後の `CONECT` が 0 行になり結合が消えた。
    """
    import io

    from openmm.app import PDBFile

    from kagigata.prep.conditioning import condition_pdb

    cys = {
        "N": (0.0, 0.0, 0.0),
        "CA": (1.45, 0.0, 0.0),
        "C": (2.0, 1.4, 0.0),
        "O": (1.3, 2.4, 0.0),
        "CB": (2.1, -1.2, 0.0),
        "SG": (3.9, -1.2, 0.0),
    }
    body: list[str] = []
    serial = 0
    sg: dict[str, int] = {}
    for chain, shift in (("A", 0.0), ("B", 7.9)):
        for name, (x, y, z) in cys.items():
            serial += 1
            if name == "SG":
                sg[chain] = serial
            body.append(
                f"ATOM  {serial:5d} {name:<4s} CYS {chain}   1    "
                f"{x + shift:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {name[0]:>2s}\n"
            )
        serial += 1
        body.append(f"TER   {serial:5d}      CYS {chain}   1\n")

    source = tmp_path / "models.pdb"
    source.write_text(
        "MODEL        1\n"
        + "".join(body)
        + "ENDMDL\n"
        + "MODEL        2\n"
        + "".join(body)
        + "ENDMDL\n"
        + f"CONECT{sg['A']:5d}{sg['B']:5d}\n"
        + f"CONECT{sg['B']:5d}{sg['A']:5d}\n"
        + "END\n"
    )

    result = condition_pdb(source, Config(), site_chains=("B",))
    assert [line for line in result.text.splitlines() if line.startswith("CONECT")], (
        "ENDMDL の後の CONECT を読んでいない"
    )
    topology = PDBFile(io.StringIO(result.text)).topology
    assert [(a, b) for a, b in topology.bonds() if a.name == "SG" and b.name == "SG"], (
        "複数モデルの入力で CONECT 由来の結合が失われた"
    )
