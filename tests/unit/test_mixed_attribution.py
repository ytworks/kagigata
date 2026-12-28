"""同じ対称クラスの接触でも、fdef の裏付けがある観測だけを検索点に数える。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from kagigata.exports.cooccurrence import cooccurrence_from_records
from kagigata.exports.csv_out import write_csv
from kagigata.exports.kagiana_query import select_points, write_queries_per_mode
from kagigata.io.frames import read_frames, write_frames
from kagigata.runner.rows import read_rows


@pytest.mark.parametrize("storage", ["memory", "parquet", "csv", "legacy_csv"])
@pytest.mark.parametrize("ppi", [False, True])
def test_contact_centroid_does_not_support_a_nearby_search_point(
    tmp_path: Path, storage: str, ppi: bool
) -> None:
    """フレーム 1 は接触重心だけが検索半径内。旧記録には由来の列が無い。"""
    backed, fallback = ("OD1", "OD2") if ppi else ("N3", "N1")
    site: dict[str, Any] = {
        "rank": 1,
        "source_mode": "ppi" if ppi else "small-molecule",
        "binding_mode_id": "pose_0",
        "protein_chain": "A",
        "protein_resseq": 189,
        "protein_icode": "",
        "protein_resname": "ARG" if ppi else "ASP",
        "ligand_feature_id": "ASP1.B:OD1+OD2" if ppi else "c0",
        "ligand_atom_names": f"{backed};{fallback}",
        "interaction_id": "site-s0",
        "interaction_type": "HBAcceptor" if ppi else "Cationic",
        "pharmacophore_type": "Acceptor" if ppi else "PosIonizable",
        "point_definition": "SingleAtomAcceptor" if ppi else "PosN",
        "point_atoms": backed,
        "point_from_fdef": True,
        "occupancy_per_run": {"rep0": 1.0},
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "r68": 0.5,
    }
    if ppi:
        site.update(ligand_chain="B", ligand_resseq=1, ligand_icode="", ligand_resname="ASP")
    bare = dict(
        site,
        interaction_id="site-s1",
        x=2.3,
        point_from_fdef=False,
        point_definition="",
        point_atoms="",
    )
    donor = dict(
        site,
        rank=2,
        interaction_id="donor-s0",
        interaction_type="HBDonor",
        pharmacophore_type="Donor",
        ligand_feature_id="ASP1.B:backbone" if ppi else "c2",
        point_definition="SingleAtomDonor",
        ligand_atom_names="N",
        point_atoms="N",
        x=6.0,
    )
    rows = [site, bare, donor]
    records = [
        dict(row, run_id="rep0", frame=frame, present=True, ligand_atoms=atom, x=x)
        for frame in range(2)
        for row, atom, x in (
            (site, backed, 0.0 if frame == 0 else 2.4),
            (bare, fallback, 2.3 if frame == 0 else 0.1),
            (donor, "N", 6.0),
        )
    ]
    if storage != "memory":
        rows = read_rows(write_csv(tmp_path / "pharmacophores.csv", rows))
        if storage == "parquet":
            path = write_frames(tmp_path / "frames.parquet", records)
        else:
            path = tmp_path / "frames.csv"
            if storage == "legacy_csv":
                for record in records:
                    del record["point_atoms"]
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        records = read_frames(path)

    coverage = {"rep0": 2}
    occupancy = cooccurrence_from_records(records, "pose_0", frames_by_run=coverage)
    # 同じフレームに複数観測があっても、生の接触と解析の分母は保持する。
    assert sum(map(len, occupancy.occupied.values())) == 6
    report: dict[str, Any] = {}
    chosen = select_points(rows, 4, occupancy, report=report)
    assert [row["interaction_id"] for row in chosen] == ["site-s0", "donor-s0"]
    frames = {("rep0", 0), ("rep0", 1)} if storage == "legacy_csv" else {("rep0", 0)}
    assert report["cooccurrence_support"]["frames_per_point"][0] == frames
    [published] = write_queries_per_mode(
        tmp_path, {0: rows}, top_k=4, records=records, frames_by_run=coverage
    )
    assert published["cooccurrence_verified"] is True
    assert published["cooccurrence"]["n_frames_all_points"] == len(frames)
    assert published["cooccurrence"]["n_frames_analysed"] == 2
