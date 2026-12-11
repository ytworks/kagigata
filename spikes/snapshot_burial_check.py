#!/usr/bin/env python3
"""スパイク: 接触残基の ΔSASA が**行ごとに変わる量**として取れるか。

既存の `ligand_res_rel_burial` は低分子形では計算されず（`ligand_is_protein` で
門が閉じる）、しかも「リガンド鎖の残基が界面で何割埋まったか」なので低分子では
全行同じ値になる。スコアの項に使えるのは「**この接触を担うタンパク質残基が
リガンドの結合でどれだけ覆われたか**」で、それは新規実装である。

    scripts/in_docker.sh python spikes/snapshot_burial_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kagigata.analysis.residue_metrics import residue_key  # noqa: E402
from kagigata.config.schema import Config  # noqa: E402
from kagigata.inputs.ligand_file import read_posed_ligand  # noqa: E402
from kagigata.prep.ligand_topology import add_ligand  # noqa: E402
from kagigata.prep.system import prepare_protein  # noqa: E402
from kagigata.specs import LIGAND_RESNAME  # noqa: E402

RECEPTOR = ROOT / "tests" / "data" / "receptor.pdb"
SDF = ROOT / "spikes" / "out" / "benzamidine_pose.sdf"


def main() -> int:
    import mdtraj
    from openmm import unit

    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    posed = read_posed_ligand(SDF)
    centre = tuple(float(v) for v in posed.heavy_coordinates.mean(axis=0))
    topology, positions, _ = prepare_protein(RECEPTOR, config, site_points=(centre,))
    topology, positions = add_ligand(topology, positions, posed.molecule)

    coordinates = np.array(positions.value_in_unit(unit.nanometer), dtype=float)
    md_top = mdtraj.Topology.from_openmm(topology)
    frame = mdtraj.Trajectory(coordinates[None, :, :], md_top)

    ligand = [
        atom.index
        for atom in md_top.atoms
        if str(atom.residue.name).strip().upper() == LIGAND_RESNAME
    ]
    receptor = [atom.index for atom in md_top.atoms if atom.index not in set(ligand)]
    print(f"原子 {md_top.n_atoms}（配位子 {len(ligand)} / 受容体 {len(receptor)}）")

    complex_sasa = mdtraj.shrake_rupley(frame, mode="residue")[0]
    alone = frame.atom_slice(receptor)
    alone_sasa = mdtraj.shrake_rupley(alone, mode="residue")[0]
    print(f"残基 複合体 {len(complex_sasa)} / 受容体のみ {len(alone_sasa)}")

    # 受容体残基は出現順で対応する（`atom_slice` が並びを保つ）。
    order = [
        index
        for index, residue in enumerate(md_top.residues)
        if str(residue.name).strip().upper() != LIGAND_RESNAME
    ]
    buried: dict[str, float] = {}
    for alone_index, complex_index in enumerate(order):
        if alone_index >= len(alone_sasa) or alone_sasa[alone_index] <= 0:
            continue
        residue = list(md_top.residues)[complex_index]
        delta = float(alone_sasa[alone_index]) - float(complex_sasa[complex_index])
        key = residue_key(
            str(getattr(residue.chain, "chain_id", "") or "A").strip() or "A",
            int(residue.resSeq),
            str(getattr(residue, "insertionCode", "") or "").strip(),
        )
        buried[key] = round(delta / float(alone_sasa[alone_index]), 4)

    print("\n生の SASA（nm^2）:")
    for alone_index, complex_index in enumerate(order):
        if alone_index >= len(alone_sasa):
            continue
        residue = list(md_top.residues)[complex_index]
        a, c = float(alone_sasa[alone_index]), float(complex_sasa[complex_index])
        if a - c > 0.001:
            print(
                f"  {residue.name}{residue.resSeq:<4d} 単独 {a:.4f} 複合体 {c:.4f} "
                f"Δ {a - c:.4f} nm^2 = {(a - c) * 100:.2f} A^2"
            )

    covered = {k: v for k, v in buried.items() if v > 0.001}
    print(f"\n覆われた残基 {len(covered)} / 全 {len(buried)}")
    for key, value in sorted(covered.items(), key=lambda item: -item[1])[:8]:
        print(f"  {key:12s} {value:.4f}")
    print(f"\n値の範囲 {min(buried.values()):.4f} 〜 {max(buried.values()):.4f}")
    print("**行ごとに変わるか**:", len(set(covered.values())) > 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
