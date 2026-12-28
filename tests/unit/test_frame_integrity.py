"""参照座標系の一意性と PBC の独立な対照。"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.frame.diagnostics import summarise
from kagigata.frame.inputframe import (
    InputFrameError,
    build_input_frame,
    identities_by_topology_atom,
)
from kagigata.frame.pbc import fix_frame, image_near, make_whole, minimum_image_distances
from kagigata.frame.rigidcore import RigidCoreError, rigid_core_from_reference, shared_indices
from kagigata.frame.superpose import kabsch
from kagigata.prep.conditioning import condition_pdb


def test_first_model_and_altloc_match_preparation_with_filtered_chains(tmp_path: Path) -> None:
    from openmm import app

    source = Path(__file__).parents[1] / "data" / "complex_touching.pdb"
    first = next(line for line in source.read_text().splitlines() if line.startswith("ATOM"))
    low = first[:16] + "A" + first[17:30] + "   8.000" + first[38:54] + "  0.20" + first[60:]
    high = low[:16] + "B" + low[17:30] + "   2.000" + low[38:54] + "  0.80" + low[60:]
    water = "HETATM    4  O   HOH W   2       0.123   0.234   0.345  1.00  0.00           O  "
    spectator = first[:21] + "Z" + first[22:]
    pdb = tmp_path / "alt.pdb"
    pdb.write_text(
        "\n".join(
            (
                "MODEL        1",
                low,
                high,
                spectator,
                water,
                "ENDMDL",
                "MODEL        2",
                first,
                "ENDMDL",
                "END",
                "",
            )
        )
    )
    chains = (first[21],)
    conditioned = condition_pdb(pdb, Config(), chains=chains)
    path = tmp_path / "prepared.pdb"
    path.write_text(conditioned.text)
    structure = app.PDBFile(str(path))
    result = build_input_frame(structure.topology, pdb, chains=chains)
    assert result.provenance["n_input_heavy"] == 1
    assert result.provenance["mapped_heavy_fraction"] == 1
    assert result.reference_positions()[0, 0] == 2.0
    assert structure.getPositions()[0][0]._value == pytest.approx(0.2)
    assert identities_by_topology_atom(result)[0][0] == chains[0]


def test_atom_mapping_rejects_ambiguity_and_keeps_mercury(tmp_path: Path) -> None:
    path = tmp_path / "metal.pdb"
    path.write_text(
        "HETATM    1 HG    HG A   1       0.123   0.234   0.345  1.00  0.00          HG  \nEND\n"
    )
    residue = SimpleNamespace(id="1", name="HG", chain=SimpleNamespace(id=" "))
    atom = SimpleNamespace(residue=residue, name="HG", element=SimpleNamespace(symbol="Hg"))
    topology = SimpleNamespace(atoms=lambda: [atom])
    frame = build_input_frame(topology, path, cofactor_resnames=("HG",))
    assert frame.provenance["n_input_heavy"] == 1
    assert frame.atom_map == {0: 0}
    with pytest.raises(InputFrameError):
        build_input_frame(
            SimpleNamespace(atoms=lambda: [atom, atom]), path, cofactor_resnames=("HG",)
        )
    residue.name = "LIG"
    with pytest.raises(InputFrameError):
        build_input_frame(topology, path, cofactor_resnames=("HG",))


def test_core_excludes_bystanders_caps_and_calcium_before_threshold() -> None:
    keys = dict(
        positions=np.zeros((15, 3)),
        atom_names=["CA"] * 15,
        residue_numbers=list(range(15)),
        chain_ids=["A"] * 14 + ["B"],
        residue_names=["GLY"] * 12 + ["CA", "ACE", "ALA"],
        elements=["C"] * 12 + ["Ca", "C", "C"],
        receptor_chains=("A",),
    )
    core = rigid_core_from_reference(**keys)
    np.testing.assert_array_equal(core.indices, np.arange(12))
    with pytest.raises(RigidCoreError):
        rigid_core_from_reference(**keys, allowed_indices=set(range(11)))


def test_shared_selection_precedes_remapping_in_both_runs() -> None:
    def run(mapping):
        return SimpleNamespace(
            input_frame=SimpleNamespace(input_pdb_sha256="same", atom_map=mapping)
        )

    first, second = run({0: 7, 1: 11, 2: 19}), run({1: 7, 3: 19})
    assert shared_indices([first, second]) == {0, 2}
    assert shared_indices([second, first]) == {1, 3}


def test_kabsch_and_diagnostics_reject_invalid_or_degenerate_fits() -> None:
    points = np.arange(12, dtype=float).reshape(4, 3)
    with pytest.raises(ValueError):
        kabsch(points, points)
    points[0, 1] = np.nan
    with pytest.raises(ValueError):
        kabsch(points, points)
    bad = summarise([0.2, np.nan])
    assert bad["verdict"] == "RED" and bad["mean_a"] is None
    drifted = summarise([0.4] * 75 + [2.6] * 25)
    assert drifted["verdict"] == "RED" and drifted["possibly_bimodal"]
    assert not summarise([0.4] * 99 + [3.0])["possibly_bimodal"]


def test_skew_box_uses_shortest_cartesian_image() -> None:
    box = np.array([[2.0, 0.0, 0.0], [0.9, 1.8, 0.0], [1.0, 0.8, 1.7]])
    delta = np.array([0.48, 0.48, 0.48]) @ box
    candidates = [delta - np.array(shift) @ box for shift in product(range(-2, 3), repeat=3)]
    expected = min(candidates, key=np.linalg.norm)
    pair = np.array([np.zeros(3), delta])
    assert minimum_image_distances(pair[:1], pair[1:], box)[0] == pytest.approx(
        np.linalg.norm(expected)
    )
    np.testing.assert_allclose(make_whole(pair, box, [np.arange(2)])[1], expected)
    np.testing.assert_allclose(image_near(pair, box, np.array([1]), np.zeros(3))[1], expected)


def test_retained_lipids_do_not_displace_small_ligand() -> None:
    # 両端をまたぐ界面。32 分子以上の脂質を残しても基準点を動かさない。
    box = np.eye(3) * 10
    coordinates = np.zeros((70, 3))
    coordinates[:3, 0] = 0.2
    coordinates[3, 0] = 9.9
    coordinates[4:, 0] = np.linspace(1, 9, 66)
    components = [np.arange(3), np.array([3]), *np.arange(4, 70).reshape(-1, 2)]
    fixed = fix_frame(
        coordinates,
        box,
        components,
        np.array([3]),
        np.delete(np.arange(70), 3),
        lipid_indices=set(range(4, 70)),
    )
    assert np.linalg.norm(fixed[3] - fixed[0]) == pytest.approx(0.3)


def test_solvent_and_chains_are_consistent():
    from types import SimpleNamespace

    from kagigata.frame.subset import NON_SOLUTE_RESIDUES, excluded_from_trajectory
    from kagigata.prep.chains import chains_present
    from kagigata.prep.membrane import SOLVENT_RESNAMES
    from kagigata.stages.md import _restrained_indices

    assert SOLVENT_RESNAMES == NON_SOLUTE_RESIDUES
    assert all(excluded_from_trajectory(name) for name in SOLVENT_RESNAMES)
    residues = [SimpleNamespace(name=name) for name in (*sorted(NON_SOLUTE_RESIDUES), "ALA")]
    topology = SimpleNamespace(
        chains=lambda: [
            SimpleNamespace(id="W", residues=lambda: residues[:-1]),
            SimpleNamespace(id=" ", residues=lambda: residues[-1:]),
        ],
        atoms=lambda: [
            SimpleNamespace(index=i, residue=res, element=SimpleNamespace(symbol="C"))
            for i, res in enumerate(residues)
        ],
    )
    assert chains_present(topology) == ("A",)
    assert _restrained_indices(SimpleNamespace(topology=topology)) == [len(residues) - 1]
