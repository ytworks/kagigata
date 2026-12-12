#!/usr/bin/env python3
"""スパイク: 頭部が run ディレクトリに何を書くか。出力は `spikes/out/`。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kagigata.config.schema import Config  # noqa: E402
from kagigata.inputs.rows import SnapshotRow  # noqa: E402
from kagigata.stages.snapshot import prepare_snapshot, run_id_of  # noqa: E402

OUT = ROOT / "spikes" / "out"
RECEPTOR = ROOT / "tests" / "data" / "receptor.pdb"
TOUCHING = ROOT / "tests" / "data" / "complex_touching.pdb"


def show(label: str, pose_dir: Path) -> None:
    print(f"\n--- {label}: {pose_dir.relative_to(OUT)} ---")
    for path in sorted(pose_dir.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(pose_dir)}  {path.stat().st_size} B")


def main() -> int:
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== 低分子の形（SDF）===")
    sm_dir = OUT / "head_sm" / "md" / "pose_0"
    row = SnapshotRow(
        row_number=2,
        row_id="sm1",
        pdb_path=RECEPTOR,
        ligand_sdf=OUT / "spike_ligand.sdf",
    )
    spec = prepare_snapshot(row, config, sm_dir)
    print(f"run_id {run_id_of(row.row_id)}")
    print(f"kind {spec.ligand.kind} / is_protein {spec.ligand.is_protein}")
    print(f"ligand_chains {spec.ligand_chains} / receptor {spec.receptor_chains}")
    print(f"net_charge {spec.ligand.net_charge} / smiles {spec.ligand.smiles}")
    print(
        f"anchor_from {spec.provenance['anchor_from']} "
        f"/ n_anchor {spec.provenance['n_anchor_atoms']}"
    )
    show("低分子", sm_dir)

    print("\n2 回目（再利用されるか）")
    again = prepare_snapshot(row, config, sm_dir)
    print(f"  同じ鎖か: {again.receptor_chains == spec.receptor_chains}")

    print("\n=== PPI の形（鎖）===")
    ppi_dir = OUT / "head_ppi" / "md" / "pose_0"
    ppi_row = SnapshotRow(
        row_number=2,
        row_id="ins1",
        pdb_path=TOUCHING,
        ligand_chains=("B",),
        receptor_chains=("A",),
    )
    ppi_spec = prepare_snapshot(ppi_row, config, ppi_dir)
    print(f"kind {ppi_spec.ligand.kind} / is_protein {ppi_spec.ligand.is_protein}")
    print(f"ligand_chains {ppi_spec.ligand_chains} / receptor {ppi_spec.receptor_chains}")
    print(f"anchor_from {ppi_spec.provenance['anchor_from']}")
    show("PPI", ppi_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
