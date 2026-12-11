#!/usr/bin/env python3
"""**スパイク: 合成したトポロジを解析が読み戻せるか。**

スナップショットの低分子の形は、受容体に水素を付けて配位子を鎖 `X` として足し、
その 1 枚を「1 フレームの軌道」として解析に渡す。全体がこの仮定に乗っている:

    mdtraj が書いた PDB を `analysis/molecules.load_templates` が読み、
    鎖 `X` のテンプレートが SDF と同じ原子数を持つ

**これを実測していなかった。** `Modeller` が足した鎖を mdtraj がどう書くかは
版に依るので、ここで確かめる。出力は `spikes/out/`（追跡しない）。

    scripts/in_docker.sh python spikes/snapshot_topology_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from kagigata.analysis.molecules import load_templates  # noqa: E402
from kagigata.config.schema import Config  # noqa: E402
from kagigata.frame.inputframe import build_input_frame  # noqa: E402
from kagigata.frame.subset import write_frame_pdb  # noqa: E402
from kagigata.inputs.contacts import count_contacts_near, min_distance_to  # noqa: E402
from kagigata.inputs.ligand_file import read_posed_ligand  # noqa: E402
from kagigata.inputs.structure import read_structure  # noqa: E402
from kagigata.prep.ligand_topology import add_ligand  # noqa: E402
from kagigata.prep.system import prepare_protein  # noqa: E402
from kagigata.specs import LIGAND_CHAIN_ID, LIGAND_RESNAME  # noqa: E402

OUT = ROOT / "spikes" / "out"
RECEPTOR = ROOT / "tests" / "data" / "receptor.pdb"


def place_ligand(sdf: Path) -> Path:
    """クランビンの表面にフェノールを置いた SDF を書く。探索して assert する。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=20261207) == 0
    conformer = molecule.GetConformer()
    coordinates = np.array(
        [list(conformer.GetAtomPosition(i)) for i in range(molecule.GetNumAtoms())]
    )
    heavy = [i for i, a in enumerate(molecule.GetAtoms()) if a.GetAtomicNum() != 1]

    info = read_structure(RECEPTOR)
    atoms = info.heavy_atoms(None)
    centre = atoms.mean(axis=0)
    surface = atoms[int(np.argmax(np.linalg.norm(atoms - centre, axis=1)))]
    outward = (surface - centre) / np.linalg.norm(surface - centre)

    for step in np.arange(2.0, 9.0, 0.25):
        moved = coordinates - coordinates.mean(axis=0) + surface + outward * float(step)
        points = moved[heavy]
        closest = min_distance_to(info, None, points)
        contacts = count_contacts_near(info, None, points)
        if closest >= 2.6 and contacts >= 10:
            print(f"  置き場: 外向き {step:.2f} Å / 最短 {closest:.2f} Å / 接触 {contacts} 対")
            break
    else:
        raise AssertionError("条件を満たす置き場が無い")

    for index in range(molecule.GetNumAtoms()):
        conformer.SetAtomPosition(index, moved[index].tolist())
    writer = Chem.SDWriter(str(sdf))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return sdf


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]

    print("1. 配位子を置く")
    posed = read_posed_ligand(place_ligand(OUT / "spike_ligand.sdf"))
    print(
        f"  原子 {posed.record['n_atoms']}（重原子 {posed.record['n_heavy_atoms']}）"
        f" / 電荷 {posed.record['net_charge']} / {posed.record['canonical_smiles']}"
    )

    print("2. 受容体に水素を付ける（build_system は呼ばない）")
    centroid = tuple(float(v) for v in posed.heavy_coordinates.mean(axis=0))
    topology, positions, prep_info = prepare_protein(RECEPTOR, config, site_points=(centroid,))
    print(f"  調製後 {topology.getNumAtoms()} 原子 / 鎖 {[c.id for c in topology.chains()]}")

    print("3. 入力 PDB との原子対応（配位子を足す前）")
    frame = build_input_frame(topology, RECEPTOR)
    mapped = len(frame.atom_map)
    print(f"  対応 {mapped} 原子 / sha256 {frame.input_pdb_sha256[:12]}…")

    print("4. 配位子を鎖 X として足す")
    combined_topology, combined_positions = add_ligand(topology, positions, posed.molecule)
    n_atoms = combined_topology.getNumAtoms()
    chains = [c.id for c in combined_topology.chains()]
    print(f"  合成後 {n_atoms} 原子 / 鎖 {chains}")
    assert LIGAND_CHAIN_ID in chains, chains

    print("5. mdtraj で PDB を書く")
    frame_pdb = OUT / "spike_frame.pdb"
    write_frame_pdb(frame_pdb, combined_topology, combined_positions)
    text = frame_pdb.read_text(encoding="utf-8")
    ligand_lines = [
        line
        for line in text.splitlines()
        if line.startswith(("ATOM", "HETATM")) and line[17:20].strip() == LIGAND_RESNAME
    ]
    written_chains = sorted(
        {line[21] for line in text.splitlines() if line.startswith(("ATOM", "HETATM"))}
    )
    print(
        f"  {frame_pdb.stat().st_size} バイト / 鎖欄 {written_chains} / "
        f"{LIGAND_RESNAME} の行 {len(ligand_lines)}"
    )
    print(f"  CONECT 行 {sum(1 for line in text.splitlines() if line.startswith('CONECT'))}")

    print("6. 解析がその PDB を読み戻せるか（ここが本題）")
    templates = load_templates(frame_pdb)
    by_chain = getattr(templates, "by_chain", None)
    print(f"  テンプレートの鎖: {sorted(by_chain)}" if by_chain else f"  {templates!r}")
    ok = True
    if by_chain is None or LIGAND_CHAIN_ID not in by_chain:
        print(f"  ✗ 鎖 {LIGAND_CHAIN_ID} のテンプレートが無い")
        ok = False
    else:
        template = by_chain[LIGAND_CHAIN_ID]
        n_template = len(template.parent_indices)
        print(
            f"  鎖 {LIGAND_CHAIN_ID} のテンプレート原子数 {n_template} / "
            f"SDF の原子数 {posed.molecule.GetNumAtoms()}"
        )
        if n_template != posed.molecule.GetNumAtoms():
            print("  ✗ 原子数が合わない（analyze._with_known_chemistry が落ちる）")
            ok = False
    for chain in [c for c in chains if c != LIGAND_CHAIN_ID]:
        if by_chain is None or chain not in by_chain:
            print(f"  ✗ 受容体鎖 {chain} のテンプレートが無い")
            ok = False

    print(f"\n{'通った' if ok else '通らない'}（prep: {sorted(prep_info)[:6]}…）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
