"""合成軌道の真値を、同じ水素結合のフレーム記録と出力 CSV で照合する。"""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from kagigata.config import Config
from kagigata.exports import rows_for, write_csv
from kagigata.runner.rows import read_rows

DATA = Path(__file__).resolve().parents[1] / "data"
TOPOLOGY = DATA / "synthetic_complex_topology.pdb"


@pytest.mark.parametrize(
    ("pattern", "expected_frames", "raw_events", "lifetime_ns", "censored"),
    [
        ("always", range(40), 1, 0.40, True),
        ("half", range(20), 1, 0.20, False),
        # 1 フレームの穴を埋めても、末尾の不成立は埋めない。
        ("alternating", range(0, 40, 2), 20, 0.39, False),
    ],
)
def test_trajectory_matches_known_hydrogen_bond(
    tmp_path: Path,
    pattern: str,
    expected_frames: range,
    raw_events: int,
    lifetime_ns: float,
    censored: bool,
) -> None:
    pytest.importorskip("prolif")
    from kagigata.stages.analyze import TrajectoryInput, analyze

    make_trajectory = runpy.run_path(str(DATA / "make_trajectory.py"))["make_complex_trajectory"]
    trajectory = tmp_path / f"{pattern}.xtc"
    truth = make_trajectory(TOPOLOGY, trajectory, pattern=pattern)
    assert truth["close_frames"] == list(expected_frames)
    run = TrajectoryInput(
        run_id="rep0",
        topology=TOPOLOGY,
        trajectory=trajectory,
        ligand_chains=("B",),
        protein_chains=("A",),
        ligand_is_protein=True,
    )
    config = Config.model_validate(
        {"md": {"save_interval_ps": 10.0}, "analysis": {"flicker_frames": 1}}
    )
    result = analyze([run], config, md_ns_per_run=0.4)
    assert result.n_frames == 40
    rows = rows_for(
        result.ranked,
        source_mode="ppi",
        reference_pdb=str(DATA / "complex_touching.pdb"),
        n_poses=1,
        n_replicas=1,
        row_id=pattern,
    )
    saved = read_rows(write_csv(tmp_path / "pharmacophores.csv", rows))
    [donor] = [
        row
        for row in saved
        if row["interaction_type"] == "HBDonor"
        and (row["protein_chain"], row["protein_resname"], row["protein_resseq"])
        == ("A", "CYS", "6")
        and (row["ligand_chain"], row["ligand_resname"], row["ligand_resseq"]) == ("B", "LEU", "6")
        and not row["candidate_of"]
    ]
    assert donor["protein_atoms"] == "O"
    assert set(donor["ligand_atom_names"].split(";")) == {"H", "N"}
    assert donor["pharmacophore_type"] == "Donor" and donor["point_from_fdef"] == "True"
    assert float(donor["occupancy"]) == len(expected_frames) / 40
    assert int(donor["n_events_raw"]) == raw_events
    assert int(donor["n_events"]) == 1
    assert float(donor["mean_lifetime_ns"]) == pytest.approx(lifetime_ns)
    assert donor["lifetime_is_lower_bound"] == str(censored)
    # 参照トポロジの LEU6.B:N (通し番号 400) と CYS6.A:O (82) の座標、Å。
    nitrogen = np.array([-8.529, 4.400, 10.604])
    oxygen = np.array([-9.395, 6.288, 12.666])
    assert donor["frame_verdict"] == "GREEN" and donor["localized"] == "True"
    np.testing.assert_allclose([float(donor[axis]) for axis in "xyz"], nitrogen, atol=0.02)
    direction = np.array([float(donor[f"direction_{axis}"]) for axis in "xyz"])
    assert np.dot(direction, (oxygen - nitrogen) / np.linalg.norm(oxygen - nitrogen)) > 0.999
    [interaction] = [
        item
        for item in result.ranked
        if item.rank == int(donor["rank"]) and item.group.candidate_of is None
    ]
    assert np.flatnonzero(interaction.group.series_by_run["rep0"]).tolist() == list(expected_frames)
