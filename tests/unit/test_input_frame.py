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
