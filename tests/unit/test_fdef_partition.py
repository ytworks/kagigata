"""共鳴等価な原子の接触を束ねても、検索点は RDKit の定義原子に置く。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kagigata.analysis.fingerprint import FingerprintResult, Observation
from kagigata.analysis.grouping import _group_observations
from kagigata.analysis.molecules import ChainTemplate
from kagigata.analysis.rank import rank_groups
from kagigata.config import Config
from kagigata.exports.csv_out import rows_for
from kagigata.exports.query_points import select_points
from kagigata.stages.analyze import TrajectoryInput

Chem = pytest.importorskip("rdkit.Chem")


@pytest.mark.parametrize("ppi", [False, True], ids=["benzamidinium", "aspartate"])
@pytest.mark.parametrize("overlap", [False, True], ids=["two-peaks", "one-peak"])
def test_resonance_equivalent_contacts_keep_only_the_fdef_point(ppi: bool, overlap: bool) -> None:
    """片方だけに fdef 定義がある。もう片方の接触が隣の峰に一度入り込む。"""
    from rdkit import RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures

    if ppi:
        smiles = "N[C@@H](CC(=O)[O-])C(=O)O"
        interaction, family, definition = "HBAcceptor", "Acceptor", "SingleAtomAcceptor"
        defined, other, labels = 4, 5, ("OD1", "OD2")
    else:
        smiles = "NC(=[NH2+])c1ccccc1"
        interaction, family, definition = "Cationic", "PosIonizable", "PosN"
        defined, other, labels = 2, 0, ("N3", "N1")
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=5) == 0
    xyz = molecule.GetConformer().GetPositions()
    # 実装の候補選択を通さず、RDKit でこの官能基の定義と位置を確かめる。
    factory = ChemicalFeatures.BuildFeatureFactory(
        str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    )
    [feature] = [
        f
        for f in factory.GetFeaturesForMol(molecule, includeOnly=family)
        if {defined, other}.intersection(f.GetAtomIds())
    ]
    assert (feature.GetType(), feature.GetAtomIds()) == (definition, (defined,))
    expected = np.array(feature.GetPos())
    shift = expected - xyz[other]
    assert np.linalg.norm(shift) > 2.1

    atoms = [
        SimpleNamespace(name=f"X{i}", element=a.GetSymbol(), segid="B", resid=1)
        for i, a in enumerate(molecule.GetAtoms())
    ]
    atoms[defined].name, atoms[other].name = labels
    partner = len(atoms)
    atoms.append(SimpleNamespace(name="NZ" if ppi else "OD1", segid="A", resid=189))
    frames = {}
    observations = []
    for frame in range(100):
        # 交互に各 50 回。陰性対照では両原子が同じ位置で接触する。
        index = defined if frame % 2 else other
        offset = 0.0
        if index == other:
            offset = 1.0 if overlap else (0.7 if frame == 0 else 0.0)
        ligand = xyz + offset * shift
        frames[frame] = np.vstack([ligand, ligand[index] + [0.0, 0.0, 3.0]])
        observations.append(
            Observation(
                frame=frame,
                interaction=interaction,
                protein_chain="A",
                protein_resseq=189,
                protein_resname="LYS" if ppi else "ASP",
                protein_atoms=(partner,),
                ligand_atoms=(index,),
                ligand_chain="B" if ppi else "",
                ligand_resseq=1 if ppi else 0,
                ligand_resname="ASP" if ppi else "",
                distance=3.0,
                strict=True,
            )
        )
    inputs = TrajectoryInput(
        run_id="rep0",
        topology=Path("reference.pdb"),
        trajectory=Path("traj.xtc"),
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=ppi,
    )
    config = Config()
    groups = _group_observations(
        FingerprintResult(observations, len(frames)),
        frames,
        SimpleNamespace(atoms=atoms),
        inputs,
        config,
        frames[0],
        ChainTemplate("B", molecule, np.arange(molecule.GetNumAtoms())),
    )
    ranked = rank_groups(groups, config, frame_interval_ns=0.01, md_ns_per_run=1.0)
    rows = rows_for(
        ranked,
        source_mode="ppi" if ppi else "small-molecule",
        reference_pdb="reference.pdb",
        n_poses=1,
        n_replicas=1,
        row_id="case",
    )
    primary = [row for row in rows if not row["candidate_of"]]
    assert len({row["ligand_feature_id"] for row in primary}) == 1
    assert all(row["rank"] == 1 and row["occupancy"] == 1.0 for row in primary)
    chosen = select_points(rows, top_k=4)
    if overlap:
        assert len(primary) == 1 and primary[0]["point_from_fdef"] is False
        assert chosen == []
        return

    assert len(primary) == 2
    assert all(row["subsite_occupancy"] == 0.5 for row in primary)
    [backed] = [row for row in primary if row["point_from_fdef"]]
    [bare] = [row for row in primary if not row["point_from_fdef"]]
    assert chosen == [backed]
    assert backed["pharmacophore_type"] == family
    assert (backed["point_definition"], backed["point_atoms"]) == (definition, labels[0])
    assert bare["point_definition"] == bare["point_atoms"] == ""
    np.testing.assert_allclose([backed[k] for k in "xyz"], expected, atol=1e-4)
    # 隣の峰に入った 1 点も、未定義側の平均と割合に含める。
    np.testing.assert_allclose([bare[k] for k in "xyz"], xyz[other] + 0.7 * shift / 50, atol=1e-4)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ([True] * 6 + [False] * 4, [False] * 6 + [True] * 4),  # 由来別の中心が近すぎる
        ([True] * 19 + [False], [False] * 80),  # 由来別の少数群が 20% 未満
        ([True, False] * 5, [False, True] * 5),  # どちらの峰にも多数派がない
    ],
)
def test_origin_alone_cannot_override_spatial_criteria(left, right):
    from kagigata.stats.cluster import split_point_cloud

    points = np.array([[0, 0, 0]] * len(left) + [[3, 0, 0]] * len(right))
    result = split_point_cloud(points, source_flags=left + right)
    assert sorted((s.centre[0], len(s.members)) for s in result.subsites) == [
        (0, len(left)),
        (pytest.approx(3), len(right)),
    ]
