"""挿入コードが埋没度の鍵から落ちるか（レビュー指摘 [P1]）。

`mdtraj.Topology.from_openmm` が挿入コードを運ばないなら、`A:10` と `A:10A` が
同じ鍵になり、**あとに来た方が前の方を上書きする**（面積が入れ替わり、片方が
消える）。挿入コードは実在する（抗体の CDR、キモトリプシン番号付け）。

挿入コード付きのフィクスチャが無いので、`complex_touching.pdb` の受容体鎖の
残基 11 を `10A` に付け替えて作る。OpenMM は残基の同一性を (resSeq, icode) で
見るので、これで別の残基 2 つになる。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from kagigata.config.schema import Config
from kagigata.prep.system import prepare_protein
from kagigata.stages.snapshot import receptor_burial_a2

SRC = Path(__file__).resolve().parent.parent / "tests" / "data" / "complex_touching.pdb"
OUT = Path(__file__).resolve().parent / "out"


def with_insertion_code(path: Path) -> Path:
    """鎖 A の残基 11 を `10A` に付け替えた PDB を書く。"""
    lines = []
    changed = 0
    for line in SRC.read_text().splitlines(keepends=True):
        if line.startswith(("ATOM", "HETATM")) and line[21] == "A" and line[22:26] == "  11":
            line = line[:22] + "  10" + "A" + line[27:]
            changed += 1
        lines.append(line)
    assert changed > 0, "付け替える残基が無い"
    path.write_text("".join(lines))
    print(f"残基 11 → 10A に付け替えた原子: {changed}")
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdb = with_insertion_code(OUT / "icode.pdb")
    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    topology, positions, _info = prepare_protein(
        pdb, config, site_chains=("B",), seed=7, force_cpu=True
    )

    import mdtraj

    md_top = mdtraj.Topology.from_openmm(topology)
    openmm_residues = list(topology.residues())
    print(f"\n残基の数: OpenMM {len(openmm_residues)} / mdtraj {md_top.n_residues}")

    print("\n鎖 A の残基 9〜12 の見え方:")
    for position, (omm, mdt) in enumerate(zip(openmm_residues, md_top.residues, strict=True)):
        chain = (omm.chain.id or "A").strip()
        if chain != "A" or not (9 <= int(omm.id) <= 12):
            continue
        print(
            f"  [{position}] OpenMM {omm.name} {omm.id!r} icode={omm.insertionCode!r}"
            f"  /  mdtraj {mdt.name} resSeq={mdt.resSeq}"
            f" icode={getattr(mdt, 'insertionCode', '<属性なし>')!r}"
        )

    ligand = np.array(
        [a.index for a in topology.atoms() if (a.residue.chain.id or "A").strip() == "B"],
        dtype=int,
    )
    burial = receptor_burial_a2(topology, positions, ligand)
    keys = [k for k in burial if ":10" in k or ":11" in k]
    print(f"\n埋没度の鍵（10 と 11 の周り）: {sorted(keys)}")
    print(f"  それぞれの面積: {{{', '.join(f'{k}: {burial[k]}' for k in sorted(keys))}}}")
    print(
        f"\n鍵の総数 {len(burial)} / 受容体残基の数 {sum(1 for r in openmm_residues if (r.chain.id or 'A').strip() == 'A')}"
    )


if __name__ == "__main__":
    main()
