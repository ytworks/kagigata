"""実行側の頭部と見積もりが行別のポーズ数と受容体の条件を共有する。"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.engines.vina_engine import DockedPose, DockingResult
from kagigata.files import atomic_write_json, read_json, sha256_of
from kagigata.frame.inputframe import InputFrame
from kagigata.inputs.rows import SmallMoleculeRow
from kagigata.prep.ligand_topology import ANCHOR_NPY, LIGAND_SDF
from kagigata.prep.reference import ReferenceChanged
from kagigata.prep.store import META_JSON, POSITIONS_NPY, SYSTEM_XML, TOPOLOGY_PDB
from kagigata.runner.pipeline import head_poses
from kagigata.runner.plan import build_plan
from kagigata.runner.rundir import RunDir
from kagigata.specs import LigandSpec, PoseSpec


@pytest.mark.parametrize("requested", [None, 1, 2])
def test_pose_count_and_reuse_in_the_actual_head(tmp_path, monkeypatch, requested):
    pdb = tmp_path / "receptor.pdb"
    pdb.write_text("END\n")
    row = SmallMoleculeRow(2, "r", pdb, n_poses=requested, receptor_chains=("A",), smiles="C")
    config = Config.model_validate({"docking": {"top_n": 4}, "md": {"replicas": 1}})
    directory = RunDir.create(tmp_path / "out")
    plan = build_plan([row], config, row.mode, ["GPU-a"])
    topology = SimpleNamespace(residues=lambda: [])
    positions = object()
    calls = []
    built = []

    def prepare(*args, **kwargs):
        calls.append(kwargs)
        return topology, positions, {}

    def receptor(top, pos, config):
        assert top is topology and pos is positions
        return "RECEPTOR", {}

    def dock(*args, **kwargs):
        lines = [
            f"ATOM      1  C   LIG A   1    {i * 20:8.3f}{0.0:8.0f}{0.0:8.0f}  1.00  0.00    +0.000 C"
            for i in range(4)
        ]
        return [
            DockingResult(
                row.row_id, [DockedPose(i, -9 + i, (), line) for i, line in enumerate(lines)]
            )
        ]

    def build(row, config, system_dir, *, pose, receptor_topology, receptor_positions, **kwargs):
        assert receptor_topology is topology and receptor_positions is positions
        built.append(pose.pose_index)
        system_dir.mkdir(parents=True)
        for name in (META_JSON, SYSTEM_XML, TOPOLOGY_PDB, POSITIONS_NPY, ANCHOR_NPY, LIGAND_SDF):
            (system_dir / name).write_text("{}")
        InputFrame(str(pdb), sha256_of(pdb), {0: 0}, np.zeros((1, 3)), 1).save(system_dir)
        return PoseSpec(
            row.row_id,
            pose.pose_index,
            ("A",),
            LigandSpec(kind="small_molecule", chains=("X",), smiles=row.smiles),
            system_dir,
            system_dir,
        )

    monkeypatch.setattr("kagigata.prep.system.prepare_protein", prepare)
    monkeypatch.setattr("kagigata.prep.receptor.prepare_receptor_pdbqt", receptor)
    monkeypatch.setattr("kagigata.prep.ligand.prepare_ligand_pdbqt", lambda *a, **k: ("", None, {}))
    monkeypatch.setattr("kagigata.engines.vina_engine.dock_ligands", dock)
    monkeypatch.setattr("kagigata.engines.poses.pose_to_rdkit", lambda _: None)
    monkeypatch.setattr("kagigata.stages.prep_smallmol._build_pose", build)
    monkeypatch.setattr(
        "kagigata.prep.reference.check_prep_conditions_unchanged", lambda *a, **k: None
    )
    poses = head_poses(row, config, directory)
    expected = 4 if requested is None else requested
    assert len(poses) == len(plan.jobs) == expected
    assert head_poses(row, config, directory) == poses
    assert len(calls) == 1 and calls[0]["chains"] == ("A",) and calls[0]["seed"] > 0
    assert len(built) == expected
    different_host = Config.model_validate(
        {
            "docking": {
                "workers": 1,
                "threads_per_worker": 2,
                "cpu_budget": 2,
                "max_box_volume_a3": 50000,
            }
        }
    )
    assert head_poses(row, different_host, directory) == poses
    assert len(calls) == 1
    # 初期の版 1 は実行資源まで記録していた。過去の記録を改変せずに読み取る。
    cache = directory.row_dir("r") / "md" / "docking.json"
    saved = read_json(cache)
    docking = saved["conditions"]["docking"]
    docking.update(workers=8, cpu_budget=32, threads_per_worker=4, max_box_volume_a3=64000)
    atomic_write_json(cache, saved)
    before = cache.read_bytes()
    assert head_poses(row, different_host, directory) == poses
    assert cache.read_bytes() == before
    exhausted = docking.pop("exhaustiveness")
    atomic_write_json(cache, saved)
    with pytest.raises(ReferenceChanged):
        head_poses(row, different_host, directory)
    docking["exhaustiveness"] = exhausted
    atomic_write_json(cache, saved)
    with pytest.raises(ReferenceChanged):
        head_poses(row, Config.model_validate({"docking": {"scoring": "vinardo"}}), directory)
    if requested is not None:
        assert head_poses(row, Config.model_validate({"docking": {"top_n": 3}}), directory) == poses
    else:
        with pytest.raises(ReferenceChanged):
            head_poses(row, Config.model_validate({"docking": {"top_n": 3}}), directory)
    with pytest.raises(ReferenceChanged):
        head_poses(replace(row, smiles="N"), config, directory)
    (poses[-1].system_dir / LIGAND_SDF).write_text("changed")
    with pytest.raises(ReferenceChanged):
        head_poses(row, config, directory)
    assert len(calls) == 1


def test_receptor_writer_cannot_drop_a_metal(monkeypatch):
    meeko = pytest.importorskip("meeko")
    from kagigata.prep.receptor import ReceptorPrepError, prepare_receptor_pdbqt

    atoms = [SimpleNamespace(element=SimpleNamespace(symbol=s)) for s in ("C", "Zn", "H")]
    topology = SimpleNamespace(atoms=lambda: atoms)
    monkeypatch.setattr("kagigata.prep.receptor.write_pdb_string", lambda *a: "")

    def prepare(*args, **kwargs):
        assert not kwargs["allow_bad_res"]
        return object()

    monkeypatch.setattr(meeko.Polymer, "from_pdb_string", prepare)
    monkeypatch.setattr(
        meeko.PDBQTWriterLegacy,
        "write_string_from_polymer",
        lambda *a: ("ATOM   C\nATOM  HD\n", ""),
    )
    with pytest.raises(ReceptorPrepError, match="重原子数"):
        prepare_receptor_pdbqt(topology, None, Config())


def test_embedding_retry_stays_in_the_signed_seed_range(monkeypatch):
    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem

    from kagigata.prep.ligand import molecule_from_smiles
    from kagigata.seeds import MAX_SEED

    original = AllChem.EmbedMolecule
    seen = []

    def retry(molecule, params):
        seen.append(params.randomSeed)
        if len(seen) == 1:
            return -1
        return original(molecule, params)

    monkeypatch.setattr(AllChem, "EmbedMolecule", retry)
    assert molecule_from_smiles("CCO", seed=MAX_SEED).GetNumConformers() == 1
    assert seen == [MAX_SEED, 1]
