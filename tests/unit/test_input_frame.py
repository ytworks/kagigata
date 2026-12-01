"""**入力 PDB の座標系への復元。本プロダクトの中核で、最大のリスク。**

出力列 `coord_frame` はリテラル `input_pdb` を名乗る。つまり `x,y,z` は利用者が
渡した PDB の座標系でなければならない。

**実測で分かったこと（計画の前提を 1 つ訂正する）。** 計画は
「`Modeller.addSolvent` が溶質を箱の中心へ移すので数十 Å ずれる」としていたが、
`padding=` を使うこの経路では**溶質は 1 Å も動かない**（対応原子の最大変位
0.0000 Å。箱は溶質の周りにその場で作られる）。したがって現在の経路では、参照座標を
トポロジから取っても数値は同じになる。

**では何が危ないのか。実測した危険はこちら:**

    入力 327 原子 → PDBFixer で 642 原子（水素 315 個が重原子の間に挿入される）
    原子番号で対応させると 平均 13.5 Å / 最大 29.0 Å ずれる

つまり生きている危険は「平行移動」ではなく「**原子番号のずれ**」である。番号で
対応させた座標は構造のように見えて別の原子を指すので、まさに「もっともらしく
壊れる」。だから対応は `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で取り、
調製時に 1 回だけ決めて `frame.json` に固定する。

残る理由（いずれも現経路では発火していないが、入れておく価値がある）:

- MD は並進・回転でドリフトするので、フレームごとの重ね合わせには入力座標系の
  参照が要る
- `membrane.enabled` のときの `addMembrane` は配向を変える（§6.6）
- 溶媒化の経路を `boxSize=` に変えると溶質は動く。そのとき**黙って間違う**のでなく、
  入力 PDB に固定した参照があれば正しいままになる

GPU は要らない（PDBFixer と Modeller は CPU）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config

pytest.importorskip("openmm")
pytest.importorskip("pdbfixer")

DATA = Path(__file__).parent.parent / "data"

#: 入力。水素が無い実構造（利用者が渡すのはこういうもの）。
INPUT_PDB = DATA / "receptor.pdb"

#: 往復の許容値（Å）。計画 §12 の数字。
TOLERANCE_A = 0.1


@pytest.fixture(scope="module")
def prepared() -> tuple:
    """入力 PDB を実際に調製して溶媒化する。**本番と同じ経路。**"""
    from openmm import unit

    from kagigata.engines.backend import StockOpenMM
    from kagigata.prep.system import build_system, prepare_protein

    config = Config()
    topology, positions, _info = prepare_protein(INPUT_PDB, config)
    built = build_system(topology, positions, config, StockOpenMM())
    coordinates_a = np.asarray(
        built.positions.value_in_unit(unit.angstrom)
        if unit.is_quantity(built.positions)
        else built.positions,
        dtype=float,
    )
    return built, coordinates_a


@pytest.fixture(scope="module")
def frame(prepared: tuple):
    from kagigata.frame.inputframe import build_input_frame

    built, _coordinates = prepared
    return build_input_frame(built.topology, INPUT_PDB)


def test_solvation_does_not_move_the_solute_on_the_padding_path(prepared: tuple, frame) -> None:
    """**実測した事実を固定する。** `padding=` の溶媒化は溶質を動かさない。

    計画は「溶質が箱中心へ移るので数十 Å ずれる」としていたが、この経路では
    動かない。固定しておくのは、**上流が変わったら気付きたい**から。
    `boxSize=` に変えたり OpenMM の挙動が変わったりすると、ここが落ちる。
    そのとき入力 PDB に固定した参照があるので結果は正しいままだが、
    「前提が変わった」ことは知らせたい。
    """
    _built, coordinates = prepared
    mapped = frame.mapped_indices
    input_indices = np.array([frame.atom_map[int(i)] for i in mapped], dtype=int)
    deviations = np.linalg.norm(coordinates[mapped] - frame.input_positions[input_indices], axis=1)
    assert float(deviations.max()) < 1e-3, (
        f"溶媒化が溶質を {deviations.max():.3f} Å 動かした。"
        "この経路では動かないはずなので、上流の挙動が変わっている"
    )


def test_most_input_heavy_atoms_are_mapped(frame) -> None:
    """入力 PDB の重原子がほぼ全部対応すること。"""
    assert frame.provenance["mapped_heavy_fraction"] > 0.99, frame.provenance
    # 水素は入力に無いので対応しない。これは正常。
    assert frame.provenance["n_unmapped_hydrogen"] > 0, "水素が足されていない（前提が崩れた）"


def test_restores_to_the_input_pdb_frame_within_a_tenth_of_an_angstrom(
    prepared: tuple, frame
) -> None:
    """**最重要。実際の調製経路を通した座標が入力 PDB に 0.1 Å 以内で戻ること。**

    剛体変換しか掛かっていないので（MD はしていない）、Kabsch が正しく効けば
    ほぼ厳密に戻る。戻らなければ、参照座標の取り方が間違っている。
    """
    from kagigata.frame.rigidcore import rigid_core_from_reference
    from kagigata.frame.superpose import superpose

    built, coordinates = prepared
    config = Config()

    atom_names = [str(atom.name) for atom in built.topology.atoms()]
    chain_ids = [str(atom.residue.chain.id or "A") for atom in built.topology.atoms()]
    residue_numbers = [int(atom.residue.id) for atom in built.topology.atoms()]
    elements = [
        str(atom.element.symbol) if atom.element is not None else "C"
        for atom in built.topology.atoms()
    ]

    core = rigid_core_from_reference(
        frame.reference_positions(),
        atom_names=atom_names,
        chain_ids=chain_ids,
        residue_numbers=residue_numbers,
        elements=elements,
        cutoff_a=config.frame.rigid_core_cutoff_a,
        backbone_only=config.frame.backbone_only,
    )
    # 参照座標に NaN が混ざっていないこと（混ざると Kabsch が NaN を返す）。
    assert np.isfinite(core.reference).all(), "参照座標に NaN がある"

    restored, fit = superpose(coordinates, core.indices, core.reference)

    assert fit < TOLERANCE_A, f"剛直コアのフィット RMSD が {fit:.4f} Å"

    # **コア以外の対応原子も戻っていること。** コアだけ合わせても、系全体が
    # 剛体として戻っていなければ出力座標は使えない。
    mapped = frame.mapped_indices
    input_indices = np.array([frame.atom_map[int(i)] for i in mapped], dtype=int)
    deviations = np.linalg.norm(restored[mapped] - frame.input_positions[input_indices], axis=1)
    assert float(deviations.max()) < TOLERANCE_A, (
        f"対応原子の最大ずれが {deviations.max():.4f} Å（{TOLERANCE_A} Å 以内が条件）。"
        f"RMSD は {np.sqrt((deviations**2).mean()):.4f} Å"
    )


def test_mapping_by_atom_index_is_badly_wrong(prepared: tuple) -> None:
    """**対の検査。生きている危険はこちら。**

    PDBFixer が水素を重原子の間に挿入するので、調製後トポロジの原子番号 i は
    入力 PDB の原子番号 i ではない。番号で対応させると**平均 13 Å、最大 29 Å**
    ずれる。ずれた座標は構造のように見えるので、目でも気付けない。

    鍵（鎖・残基番号・挿入コード・原子名）で対応させる設計の理由がこれ。
    """
    from kagigata.frame.inputframe import _atoms_of_pdb

    _built, coordinates = prepared
    _keys, input_positions = _atoms_of_pdb(INPUT_PDB)

    naive = np.linalg.norm(coordinates[: len(input_positions)] - input_positions, axis=1)
    assert float(naive.mean()) > 5.0, (
        f"原子番号で対応させても平均 {naive.mean():.2f} Å しかずれない。"
        "水素が挿入されていないなら前提が崩れている"
    )


def test_frame_round_trips_through_disk(prepared: tuple, frame, tmp_path: Path) -> None:
    """`frame.json` に固定して読み直せること。

    **調製時に 1 回だけ決めて二度と導出し直さない**のが設計判断（計画 §2）。
    導出のたびに結果が揺れると残基対応が静かに壊れるので、ディスクを経由する。
    """
    from kagigata.frame.inputframe import InputFrame

    frame.save(tmp_path)
    loaded = InputFrame.load(tmp_path)
    assert loaded.atom_map == frame.atom_map
    assert loaded.input_pdb_sha256 == frame.input_pdb_sha256
    assert loaded.n_topology_atoms == frame.n_topology_atoms
    np.testing.assert_allclose(loaded.input_positions, frame.input_positions)
    np.testing.assert_allclose(
        loaded.reference_positions(), frame.reference_positions(), equal_nan=True
    )


def test_a_mismatched_input_pdb_is_refused(prepared: tuple) -> None:
    """**別の構造を渡したら拒否すること。**

    対応が少ないまま進めると、少数の原子でフィットして回転が一意に決まらない。
    黙って数 Å ずれた座標を出すより、入力の間違いとして落ちるほうがよい。
    """
    from kagigata.frame.inputframe import InputFrameError, build_input_frame

    built, _coordinates = prepared
    with pytest.raises(InputFrameError) as caught:
        build_input_frame(built.topology, DATA / "complex_touching.pdb")
    assert caught.value.hint
    assert "鎖" in caught.value.hint or "CHAIN" in caught.value.hint


def test_the_subset_mapping_survives_insertion_codes(tmp_path: Path) -> None:
    """**退行テスト。挿入コードが落ちて別残基の座標を拾っていた。**

    レビュー指摘 [P1]: 復元は部分集合 PDB を読み直し、
    `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で入力 PDB に当て直していた。
    ところが mdtraj の PDB 書き出しで**挿入コードが落ち、負の残基番号が
    9999 になる**（実測）。`14` と `14A` の鍵が衝突するので、復元が
    **同番号の別残基の座標**を拾う。

    レビューの実測 — ポケットの番号を `13 / 14` から `14 / 14A` に変えるだけで
    既知のベンゼン環中心が **0.7063 Å** ずれ、参照原子が 9 個未対応・
    12 個が別残基に対応した。局所フィット 1.0425 Å とポーズ QC を通過するので
    出力を見ても気付けない。

    直し方は MD が書く `subset_atoms.json`（XTC 内番号 → 全系の原子番号）と
    調製時の対応（全系 → 入力 PDB）を継ぐこと。記録が無い古い run では鍵で
    引き直すしかないが、**衝突した鍵は捨てる**（誤対応を作らない）。
    """
    import json

    import mdtraj
    import numpy as np

    from kagigata.frame.inputframe import InputFrame, _atoms_of_pdb
    from kagigata.frame.subset import SUBSET_ATOMS_JSON
    from kagigata.runner.restore import _frame_for_subset

    atoms = [
        ("A", -1, " ", "GLY", "N", 0.0),
        ("A", -1, " ", "GLY", "CA", 1.0),
        ("A", 14, " ", "LEU", "N", 2.0),
        ("A", 14, " ", "LEU", "CA", 3.0),
        ("A", 14, " ", "LEU", "CB", 4.0),
        ("A", 14, "A", "TYR", "N", 20.0),
        ("A", 14, "A", "TYR", "CA", 21.0),
        ("A", 14, "A", "TYR", "CE2", 22.0),
    ]
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        "\n".join(
            "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
            "  1.00  0.00           C".format(
                serial, (" " + name)[:4], resname, chain, resseq, icode, x, 0.0, 0.0
            )
            for serial, (chain, resseq, icode, resname, name, x) in enumerate(atoms, start=1)
        )
        + "\nEND\n",
        encoding="utf-8",
    )
    full = InputFrame(
        input_pdb=str(input_pdb),
        input_pdb_sha256="",
        # 全系 = 入力そのまま（この検査では水素の挿入を入れない）。
        atom_map={index: index for index in range(len(atoms))},
        input_positions=_atoms_of_pdb(input_pdb)[1],
        n_topology_atoms=len(atoms),
    )

    # 部分集合 = LEU14 と TYR14A の 6 原子（全系番号 2..7）。
    subset = [2, 3, 4, 5, 6, 7]
    job = tmp_path / "job"
    job.mkdir()
    topology = mdtraj.Topology()
    chain = topology.add_chain()
    for resseq, resname, names in [
        (14, "LEU", ("N", "CA", "CB")),
        (14, "TYR", ("N", "CA", "CE2")),
    ]:
        residue = topology.add_residue(resname, chain, resSeq=resseq)
        for name in names:
            topology.add_atom(name, mdtraj.element.carbon, residue)
    mdtraj.Trajectory(np.zeros((1, 6, 3)), topology).save_pdb(str(job / "subset_topology.pdb"))

    # **挿入コードは PDB から消えている**（だから鍵では区別できない）。
    written = {key[1] for key in _atoms_of_pdb(job / "subset_topology.pdb")[0]}
    assert written == {14}, "この検査の前提（PDB で挿入コードが落ちる）が崩れている"

    # 記録があれば全部正しく対応する。
    (job / SUBSET_ATOMS_JSON).write_text(
        json.dumps({"format": 1, "n_atoms": len(subset), "system_indices": subset}),
        encoding="utf-8",
    )
    mapped = _frame_for_subset(full, job / "subset_topology.pdb").atom_map
    assert mapped == dict(enumerate(subset)), "記録した写像を使っていない"

    # 記録が無い古い run では、**誤対応を作らず未対応にする**。
    (job / SUBSET_ATOMS_JSON).unlink()
    fallback = _frame_for_subset(full, job / "subset_topology.pdb").atom_map
    wrong = {
        subset_index: input_index
        for subset_index, input_index in fallback.items()
        if input_index != subset[subset_index]
    }
    assert not wrong, f"別残基に対応させている: {wrong}"


def test_the_residue_identity_comes_from_the_input_pdb(tmp_path: Path) -> None:
    """同定は**入力 PDB から**取ること（挿入コードと負番号が残る）。

    解析が読む部分集合トポロジは PDB 経由なので、挿入コードが落ち、負の
    残基番号が 9999 になる（レビュー指摘 [P1]）。ProLIF の残基ラベルはその
    トポロジ由来なので、入力 PDB の同定で上書きする。
    """
    from kagigata.analysis.fingerprint import identified_residue
    from kagigata.frame.inputframe import InputFrame, identities_by_topology_atom

    atoms = [
        ("A", -1, " ", "GLY", "N"),
        ("A", 113, " ", "LEU", "CB"),
        ("A", 113, "A", "TYR", "CE2"),
    ]
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        "\n".join(
            "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
            "  1.00  0.00           C".format(
                serial, (" " + name)[:4], resname, chain, resseq, icode, 0.0, 0.0, 0.0
            )
            for serial, (chain, resseq, icode, resname, name) in enumerate(atoms, start=1)
        )
        + "\nEND\n",
        encoding="utf-8",
    )
    frame = InputFrame(
        input_pdb=str(input_pdb),
        input_pdb_sha256="",
        # 部分集合の番号 0,1,2 が入力の 0,1,2 に対応する例。
        atom_map={0: 0, 1: 1, 2: 2},
        input_positions=np.zeros((3, 3)),
        n_topology_atoms=3,
    )
    identities = identities_by_topology_atom(frame)
    assert identities[0] == ("A", -1, "", "GLY", "N"), "負の残基番号が残らない"
    assert identities[2] == ("A", 113, "A", "TYR", "CE2"), "挿入コードが残らない"

    # 上書き: トポロジ由来のラベル（9999 / 挿入コードなし）を入力の同定で直す。
    assert identified_residue(identities, (2,), ("A", 113, "LEU")) == ("A", 113, "A", "TYR")
    assert identified_residue(identities, (0,), ("A", 9999, "GLY")) == ("A", -1, "", "GLY")
    # 表が無い／当たらないときは渡されたラベルに倒す（挿入コードは空）。
    assert identified_residue(None, (2,), ("A", 113, "LEU")) == ("A", 113, "", "LEU")
    assert identified_residue(identities, (7,), ("A", 113, "LEU")) == ("A", 113, "", "LEU")


def test_an_old_run_does_not_match_an_insertion_residue_to_the_plain_number(
    tmp_path: Path,
) -> None:
    """**退行テスト。対応表の無い旧 run で、挿入残基を通常番号へ誤対応させた。**

    レビュー指摘 [P1]（9 巡目）: 挿入コードを**空として**照合していたので、
    入力に `Cys11` と `Ser11A` があり **11A だけが保存範囲に入った**配座で、
    11A の原子が入力の `11`（Cys）に当たった。剛体運動だけの 40 フレームでも
    既知の環中心が **0.49677 Å** ずれ、判定は GREEN でその点が必須クエリに
    入った（対応表があれば 0.00292 Å）。

    部分集合 PDB は挿入コードを持たないので、入力側も
    `(鎖, 整数番号, 原子名)` で引き、**候補が 2 つ以上あるなら対応させない**。
    """
    import mdtraj

    from kagigata.frame.inputframe import InputFrame, _atoms_of_pdb
    from kagigata.runner.restore import _frame_for_subset

    atoms = [
        ("A", 10, " ", "GLY", "N", 0.0),
        ("A", 10, " ", "GLY", "CA", 1.0),
        ("A", 11, " ", "CYS", "N", 2.0),
        ("A", 11, " ", "CYS", "CA", 3.0),
        ("A", 11, " ", "CYS", "SG", 4.0),
        ("A", 11, "A", "SER", "N", 30.0),
        ("A", 11, "A", "SER", "CA", 31.0),
        ("A", 11, "A", "SER", "OG", 32.0),
    ]
    input_pdb = tmp_path / "input.pdb"
    input_pdb.write_text(
        "\n".join(
            "ATOM  {:5d} {:<4s} {:3s} {:1s}{:4d}{:1s}   {:8.3f}{:8.3f}{:8.3f}"
            "  1.00  0.00           C".format(
                serial, (" " + name)[:4], resname, chain, resseq, icode, x, 0.0, 0.0
            )
            for serial, (chain, resseq, icode, resname, name, x) in enumerate(atoms, start=1)
        )
        + "\nEND\n",
        encoding="utf-8",
    )
    full = InputFrame(
        input_pdb=str(input_pdb),
        input_pdb_sha256="",
        atom_map={index: index for index in range(len(atoms))},
        input_positions=_atoms_of_pdb(input_pdb)[1],
        n_topology_atoms=len(atoms),
    )

    # 部分集合 = Ser11A の 3 原子だけ。**対応表は置かない**（旧 run）。
    job = tmp_path / "job"
    job.mkdir()
    topology = mdtraj.Topology()
    chain = topology.add_chain()
    residue = topology.add_residue("SER", chain, resSeq=11)
    for name in ("N", "CA", "OG"):
        topology.add_atom(name, mdtraj.element.carbon, residue)
    mdtraj.Trajectory(np.zeros((1, 3, 3)), topology).save_pdb(str(job / "subset_topology.pdb"))

    got = _frame_for_subset(full, job / "subset_topology.pdb")
    wanted = [5, 6, 7]
    wrong = {
        subset_index: input_index
        for subset_index, input_index in got.atom_map.items()
        if input_index != wanted[subset_index]
    }
    assert not wrong, f"挿入残基を別残基に対応させている: {wrong}"
    # `OG` は 11A にしか無いので対応し、`N` / `CA` は決まらないので対応しない。
    assert set(got.atom_map) == {2}
    assert got.provenance["n_subset_mapped"] == 1


def test_atoms_absent_from_the_input_are_attributed_by_the_prep_record(tmp_path: Path) -> None:
    """**退行テスト。調製で補った原子の所属が隣の残基に付いた。**

    レビュー指摘 [P2]（13 巡目）: 入力 PDB に対応が無い原子（調製で補った
    重原子・水素）の所属は、部分集合トポロジで「最初に対応が付いた原子」から
    決めていた。部分集合 PDB は挿入コードを落とすので、`106` と `106A` が
    統合され**隣の残基**が選ばれる。実測 — 入力に無いのは CYS106A の SG
    だけなのに、`rebuilt_region` が R:CYS106 に付き 106A からは消えた。

    調製時のトポロジは挿入コードを持っているので、`subset_atoms.json` に
    `(鎖, 番号, 挿入コード, 残基名, 原子名)` を書いておけば一意に決まる。
    """
    import openmm.app as app

    from kagigata.frame.inputframe import fill_identities_from_prep
    from kagigata.frame.subset import SUBSET_ATOMS_JSON, _write_subset_atoms, prep_identities

    topology = app.Topology()
    chain = topology.addChain(id="R")
    plain = topology.addResidue("CYS", chain, id="106", insertionCode=" ")
    inserted = topology.addResidue("CYS", chain, id="106", insertionCode="A")
    element = app.element.get_by_symbol("S")
    carbon = app.element.get_by_symbol("C")
    topology.addAtom("CA", carbon, plain)  # 全系 0
    topology.addAtom("SG", element, plain)  # 全系 1
    topology.addAtom("CA", carbon, inserted)  # 全系 2
    topology.addAtom("SG", element, inserted)  # 全系 3（入力に無い原子）

    job = tmp_path / "job"
    job.mkdir()
    subset = np.array([0, 1, 2, 3], dtype=int)
    _write_subset_atoms(job / SUBSET_ATOMS_JSON, subset, topology)

    recorded = prep_identities(job)
    # 挿入コード付きの残基が、番号だけの残基と区別されて残っている。
    assert recorded[3] == ("R", 106, "A", "CYS", "SG")
    assert recorded[1] == ("R", 106, "", "CYS", "SG")

    # 入力 PDB で対応が付いた原子は入力側を優先し、付かなかった 3 番だけを埋める。
    from_input = {
        0: ("R", 106, "", "CYS", "CA"),
        1: ("R", 106, "", "CYS", "SG"),
        2: ("R", 106, "A", "CYS", "CA"),
    }
    filled = fill_identities_from_prep(job, from_input)
    assert filled[0] == from_input[0]
    assert filled[3] == ("R", 106, "A", "CYS", "SG"), "補完原子が隣の残基に付いている"

    # 記録が無い古い run では何も足さない（所属を決めないままにする）。
    empty = tmp_path / "old"
    empty.mkdir()
    assert fill_identities_from_prep(empty, from_input) == from_input
