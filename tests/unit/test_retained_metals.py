"""入力由来の金属、溶媒化で増えたイオンと保存済み軌道を区別する。"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kagigata import jsonio
from kagigata.cli import main
from kagigata.config import Config
from kagigata.errors import ErrorCode, RunDirConflict
from kagigata.files import atomic_write_json, read_json
from kagigata.frame.inputframe import FRAME_JSON, build_input_frame
from kagigata.frame.subset import (
    SUBSET_ATOMS_JSON,
    _PbcCorrectedXTCReporter,
    _write_subset_atoms,
    _write_subset_topology,
    subset_selection,
)
from kagigata.inputs import validate_file
from kagigata.inputs.rows import PpiRow, SmallMoleculeRow, SnapshotRow
from kagigata.prep.chains import chain_atom_indices, chains_present
from kagigata.prep.cofactors import check_cofactors_reusable
from kagigata.prep.store import META_JSON, load_built
from kagigata.prep.system import prepare_protein
from kagigata.runner.manifest import Manifest
from kagigata.runner.md_job import run_md_job
from kagigata.runner.pipeline import head_poses, md_jobs_for
from kagigata.runner.postrun import reanalyze
from kagigata.runner.preflight import check_md_reusable
from kagigata.runner.rundir import RunDir
from kagigata.stages.prep_smallmol import _receptor_chains
from kagigata.stages.snapshot import SnapshotPrepError, prepare_snapshot

DATA = Path(__file__).parents[1] / "data"
METAL = "HETATM 9999 ZN    ZN M 900       4.326  20.205  15.000  1.00  0.00          ZN  "


def _complex(tmp_path: Path, ligand: str = "B") -> Path:
    # B:ALA30 の OXT (2.226,20.205,15.000) から x 方向へ 2.100 Å。
    pdb = tmp_path / "metal.pdb"
    text = (DATA / "complex_touching.pdb").read_text().split("END\n")[0]
    pdb.write_text(text + METAL + "\nEND\n")
    source = tmp_path / "input.csv"
    source.write_text(f"ID,PDB,LIGAND_CHAINS,COFACTOR\nr,{pdb},{ligand}, zn;ZN \n")
    return source


def _observed_contact(directory: Path) -> dict[str, str]:
    path = directory / "rows/r/exports/pharmacophores.csv"
    with path.open() as handle:
        rows = csv.DictReader(line for line in handle if not line.startswith("#"))
        (contact,) = [
            row
            for row in rows
            if row["interaction_type"].startswith("Metal")
            and "candidate_not_observed" not in row["flags"]
        ]
    assert contact["pharmacophore_type"] == "ZnBinder"
    assert float(contact["mean_distance_a"]) == pytest.approx(2.1, abs=0.01)
    return contact


@pytest.mark.parametrize("name", ["ZN", "MG", "CA"])
@pytest.mark.parametrize("chain", ["M", "A"])
def test_input_ion_is_the_only_exception(tmp_path: Path, name: str, chain: str) -> None:
    app = pytest.importorskip("openmm.app")
    pdb = tmp_path / "metals.pdb"
    first = next(
        line for line in (DATA / "receptor.pdb").read_text().splitlines() if line.startswith("ATOM")
    )
    pdb.write_text(
        first + "\nTER\n" + METAL.replace("ZN", name).replace(" M 900", f" {chain} 900") + "\nEND\n"
    )
    topology = app.PDBFile(str(pdb)).topology
    original = topology.getNumAtoms()
    element = list(topology.atoms())[-1].element
    # 溶媒化後に同名のイオンが同鎖・同番号に存在しても採用しない。
    for added in (chain, "S"):
        residue = topology.addResidue(name, topology.addChain(added), "900")
        topology.addAtom(name, element, residue)
    row = SmallMoleculeRow(2, "r", pdb, cofactor_resnames=(name.lower(),))
    frame = build_input_frame(
        topology, pdb, cofactor_resnames=row.cofactor_resnames, original_atom_count=original
    )
    retained = frame.retained_metals
    assert retained == {1}
    assert chains_present(topology) == ("A",)
    assert _receptor_chains(row, topology, retained_metals=retained) == (
        ("A", "M") if chain == "M" else ("A",)
    )
    assert chain_atom_indices(topology, (chain,), retained_metals=retained).tolist() == (
        [1] if chain == "M" else [0, 1]
    )
    assert subset_selection(topology, np.array([]), retained_metals=retained).tolist() == [0, 1]
    assert subset_selection(topology, np.array([])).tolist() == [0]
    if chain == "M":
        restricted = build_input_frame(
            topology, pdb, chains=("A",), cofactor_resnames=(" zn ",), original_atom_count=original
        )
        assert not restricted.retained_metals


def test_separate_metal_chain_without_element_column(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    source = _complex(tmp_path)
    path = tmp_path / "metal.pdb"
    text = path.read_text().replace(METAL, METAL[:12] + " ZN " + METAL[16:76])
    path.write_text(text)
    (row,) = validate_file(source, "ppi").rows
    assert row.receptor_chains == ("A", "M")
    source.write_text(f"ID,PDB,LIGAND_CHAINS,RECEPTOR_CHAINS,COFACTOR\nr,{path},B,A,zn\n")
    (row,) = validate_file(source, "ppi").rows
    assert row.receptor_chains == ("A",)


def test_mse_is_retained_without_changing_chain_case(tmp_path: Path) -> None:
    pytest.importorskip("pdbfixer")
    pdb = tmp_path / "mse.pdb"
    pdb.write_text(
        "HETATM    1 SE   MSE a   1       1.900   2.100   3.000  1.00  0.00          SE  \nEND\n"
    )
    names = (" mse ", "MsE")
    row = SnapshotRow(2, "r", pdb, cofactor_resnames=names, receptor_chains=("a",))
    assert row.cofactor_resnames == ("MSE",)
    topology, _, prep = prepare_protein(
        pdb, Config(), cofactor_resnames=names, seed=7, force_cpu=True
    )
    assert not prep["nonstandard_replaced"]
    assert prep["cofactor_resnames"] == ["MSE"]
    frame = build_input_frame(topology, pdb, cofactor_resnames=names, chains=row.receptor_chains)
    assert frame.atom_map == {0: 0}


@pytest.mark.parametrize(("chain", "name"), [("X", "ZN"), ("M", "LIG")])
def test_snapshot_sdf_collision_is_refused_before_adding_ligand(
    tmp_path: Path, chain: str, name: str
) -> None:
    pytest.importorskip("pdbfixer")
    chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    ligand = chem.AddHs(chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(ligand, randomSeed=7) == 0
    sdf = tmp_path / "ligand.sdf"
    with chem.SDWriter(str(sdf)) as writer:
        writer.write(ligand)
    pdb = tmp_path / "metal.pdb"
    pdb.write_text(METAL[:17] + f"{name:>3} {chain}" + METAL[22:] + "\nEND\n")
    source = tmp_path / "input.csv"
    source.write_text(f"ID,PDB,LIGAND_SDF,COFACTOR\nr,{pdb},{sdf},{name.lower()}\n")
    assert any(
        issue.code == ErrorCode.INVALID_CHAINS and "衝突" in issue.message
        for issue in validate_file(source, "snapshot").errors
    )
    row = SnapshotRow(2, "r", pdb, ligand_sdf=sdf, cofactor_resnames=(name.lower(),))
    with pytest.raises(SnapshotPrepError, match="衝突") as caught:
        prepare_snapshot(row, Config(), tmp_path / "pose_0")
    assert caught.value.code == ErrorCode.INVALID_CHAINS
    assert not (tmp_path / "pose_0/system/ligand.sdf").exists()


@pytest.mark.parametrize(
    ("ligand", "interaction", "direction"),
    [
        ("B", "MetalAcceptor", "ligand_chelates"),
        ("A;M", "MetalDonor", "ligand_chelated"),
    ],
)
def test_snapshot_observed_zinc_in_both_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ligand: str, interaction: str, direction: str
) -> None:
    pytest.importorskip("prolif")
    monkeypatch.setattr("kagigata.runner.resources.free_disk_gb", lambda _: 100.0)
    directory = tmp_path / "out"
    args = [
        "run",
        "--mode",
        "snapshot",
        "--input",
        str(_complex(tmp_path, ligand)),
        "--output",
        str(directory),
    ]
    assert main(args) == 0
    contact = _observed_contact(directory)
    assert contact["snapshot_detected"] == "True"
    assert contact["interaction_type"] == interaction
    assert contact["interaction_direction"] == direction
    jsonio.reset_for_tests()
    assert main(args) == 0
    assert _observed_contact(directory) == contact
    jsonio.reset_for_tests()
    assert main(["analyze", "--output", str(directory), "--reanalyze"]) == 0
    assert _observed_contact(directory) == contact


def test_snapshot_sdf_metal_without_chain_joins_existing_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B30 を同じ位置の酢酸イオン SDF に置き換え、鎖欄が空の Zn を残す。"""
    pytest.importorskip("prolif")
    from rdkit import Chem

    monkeypatch.setattr("kagigata.runner.resources.free_disk_gb", lambda _: 100.0)
    lines = (DATA / "complex_touching.pdb").read_text().splitlines()
    pdb = tmp_path / "receptor.pdb"
    pdb.write_text(
        "".join(line + "\n" for line in lines if line[21:26] != "B  30" and line != "END")
        + METAL.replace(" M 900", "   900")
        + "\nEND\n"
    )
    acetate = Chem.MolFromSmiles("CC(=O)[O-]")
    conformer = Chem.Conformer(4)
    for i, position in enumerate(
        (
            (0.148, 20.539, 13.902),
            (0.991, 20.467, 15.167),
            (0.427, 20.710, 16.268),
            (2.226, 20.205, 15.000),
        )
    ):
        conformer.SetAtomPosition(i, position)
    acetate.AddConformer(conformer)
    sdf = tmp_path / "acetate.sdf"
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(acetate)
    source = tmp_path / "input.csv"
    source.write_text(f"ID,PDB,LIGAND_SDF,COFACTOR\nr,{pdb},{sdf},zn\n")
    (row,) = validate_file(source, "snapshot").rows
    assert row.receptor_chains == ("A", "B")
    directory = tmp_path / "out"
    assert (
        main(["run", "--mode", "snapshot", "--input", str(source), "--output", str(directory)]) == 0
    )
    contact = _observed_contact(directory)
    assert contact["protein_chain"] == "A" and contact["point_definition"] == "ZnBinder5"


def test_periodic_metal_control_and_legacy_preflight(tmp_path: Path) -> None:
    """溶媒化した実系に既知の 2 フレームを入れ、MD の writer と再解析の出口まで見る。"""
    pytest.importorskip("prolif")
    from openmm import unit

    source = _complex(tmp_path)
    (row,) = validate_file(source, "ppi").rows
    assert isinstance(row, PpiRow)
    assert row.cofactor_resnames == ("ZN",)
    assert row.receptor_chains == ("A", "M")
    directory = RunDir.create(tmp_path / "md")
    config = Config.model_validate({"md": {"replicas": 1, "ns": 0.02}})
    directory.write_resolved_config(config)
    Manifest.for_run(mode="ppi", input_path=source, config=config.dump()).save(directory.path)
    (pose,) = head_poses(row, config, directory)
    (reused,) = head_poses(row, config, directory)
    assert reused.receptor_chains == pose.receptor_chains == ("A", "M")
    (job,) = md_jobs_for([pose], row, config, directory)
    system = pose.system_dir
    built, ligand, _ = load_built(system)
    retained = check_cofactors_reusable(row, system)
    (metal,) = retained
    subset = subset_selection(built.topology, ligand, retained_metals=retained)
    xyz = np.array(built.positions.value_in_unit(unit.nanometer))
    # 箱を 1 個またいでも Zn–OXT が 2.10 Å のまま。次のフレームでは 30 Å 離す。
    xyz[metal, 0] += 10
    state = SimpleNamespace(
        getPositions=lambda **kwargs: xyz * unit.nanometer,
        getPeriodicBoxVectors=lambda: np.eye(3) * 10 * unit.nanometer,
        getTime=lambda: time_ps * unit.picosecond,
    )
    simulation = SimpleNamespace(
        context=SimpleNamespace(getState=lambda **kwargs: state), topology=built.topology
    )
    _write_subset_topology(job.job_dir / "subset_topology.pdb", simulation, subset, ligand)
    record = job.job_dir / SUBSET_ATOMS_JSON
    _write_subset_atoms(record, subset, built.topology)
    reporter = _PbcCorrectedXTCReporter(
        str(job.job_dir / "traj.000.xtc"),
        1,
        subset=subset,
        topology=built.topology,
        ligand_indices=ligand,
    )
    try:
        time_ps = 10
        reporter.report(simulation, state)
        time_ps = 20
        xyz[metal, 0] += 3
        reporter.report(simulation, state)
    finally:
        reporter.close()
    job.write_state(state="done", completed_ns=0.02)
    assert run_md_job(directory.path, job.job_id, config)["state"] == "done"
    reanalyze(directory.path)
    contact = _observed_contact(directory.path)
    assert contact["interaction_type"] == "MetalAcceptor"
    assert contact["protein_chain"] == "M" and contact["protein_resname"] == "ZN"
    assert contact["point_definition"] == "ZnBinder5"
    assert float(contact["occupancy"]) == float(contact["occupancy_strict"]) == 0.5

    # 単独起動で system.json が消えたり COFACTOR の宣言だけ空になっても、
    # 既存の完了を根拠に job.json を更新しない。
    previous = job.state_path.read_bytes()
    metadata = system / META_JSON
    original = metadata.read_bytes()
    meta = read_json(metadata)
    meta["prep"]["cofactor_resnames"] = []
    atomic_write_json(metadata, meta)
    with pytest.raises(RunDirConflict):
        run_md_job(directory.path, job.job_id, config)
    metadata.unlink()
    with pytest.raises(RunDirConflict):
        run_md_job(directory.path, job.job_id, config)
    metadata.write_bytes(original)
    assert previous == job.state_path.read_bytes()

    # 旧 frame.json は atom_map から入力金属だけを復元できる。
    frame = read_json(system / FRAME_JSON)
    frame["provenance"].pop("retained_metal_indices")
    atomic_write_json(system / FRAME_JSON, frame)
    meta = read_json(system / META_JSON)
    meta["prep"].pop("cofactor_resnames")
    atomic_write_json(system / META_JSON, meta)
    check_md_reusable([row], config, directory, force=False)
    legacy = Manifest.load(directory.path)
    assert legacy is not None
    legacy.input_sha256 = ""
    legacy.save(directory.path)
    assert run_md_job(directory.path, job.job_id, config)["state"] == "done"
    record.unlink()
    assert check_cofactors_reusable(row, system, job_dir=job.job_dir) == retained

    # 旧 writer の欠落を再現。拒否しても既存ファイルの内容は変えない。
    _write_subset_atoms(record, subset[subset != metal], built.topology)
    path = job.job_dir / "subset_topology.pdb"
    path.write_text(
        "".join(line for line in path.read_text().splitlines(True) if " ZN " not in line)
    )
    before = {p: p.read_bytes() for p in directory.path.rglob("*") if p.is_file()}
    for action in (
        lambda: check_md_reusable([row], config, directory, force=False),
        lambda: run_md_job(directory.path, job.job_id, config),
        lambda: reanalyze(directory.path),
    ):
        with pytest.raises(RunDirConflict) as caught:
            action()
        assert "--force-rerun md" in caught.value.hint
    check_md_reusable([row], config, directory, force=True)
    assert before == {p: p.read_bytes() for p in directory.path.rglob("*") if p.is_file()}

    # 調製時の欠落は MD からやり直しても回復できない。
    del frame["atom_map"][str(metal)]
    atomic_write_json(system / FRAME_JSON, frame)
    with pytest.raises(RunDirConflict) as caught:
        check_md_reusable([row], config, directory, force=True)
    assert "別の出力先" in caught.value.hint and "--force-rerun md" not in caught.value.hint
