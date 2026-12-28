"""入力由来の補因子が保存系と解析用軌道の両方に残っているか照合する。"""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Any

from ..errors import ErrorCode, RunDirConflict
from ..files import read_json
from ..frame.inputframe import (
    AtomIdentity,
    InputFrame,
    InputFrameError,
    atom_identities_of_pdb,
    identities_by_topology_atom,
)
from ..frame.subset import SUBSET_ATOMS_JSON
from ..inputs.rows import PpiRow, SmallMoleculeRow
from ..inputs.structure import METAL_ELEMENTS, WATER_RESIDUES
from .reference import check_reference_unchanged
from .store import META_JSON, TOPOLOGY_PDB


def _selected_metals(row: PpiRow | SmallMoleculeRow, frame: InputFrame) -> dict[int, AtomIdentity]:
    """古い系でも、保存時の atom_map を使う。現在のトポロジから対応を再推定しない。"""
    chains = row.receptor_chains if isinstance(row, SmallMoleculeRow) else ()
    names = set(row.cofactor_resnames) - WATER_RESIDUES
    expected = {
        atom[:4]
        for atom in atom_identities_of_pdb(row.pdb_path)
        if atom[3].upper() in names and (not chains or atom[0] in chains)
    }
    mapped = identities_by_topology_atom(frame)
    if expected - {atom[:4] for atom in mapped.values()}:
        # 旧版では小文字で宣言した MSE 等が置換されたり、金属が未対応になっていた。
        raise ValueError("入力の補因子が調製後の原子対応に無い")
    return {
        index: atom
        for index, atom in mapped.items()
        if atom[:4] in expected and atom[3].upper() in METAL_ELEMENTS
    }


def _pdb_atoms(path: Path, limit: int | None = None) -> list[AtomIdentity]:
    """書き出し順のまま読む。部分集合 PDB で挿入コードが落ちても原子を統合しない。"""
    with path.open(encoding="utf-8") as handle:
        records = (line for line in handle if line.startswith(("ATOM  ", "HETATM")))
        return [
            (
                line[21:22].strip() or "A",
                int(line[22:26]),
                line[26:27].strip(),
                line[17:20].strip().upper(),
                line[12:16].strip().upper(),
            )
            for line in islice(records, limit)
        ]


def _check_subset(job_dir: Path, metals: dict[int, AtomIdentity]) -> None:
    atoms = _pdb_atoms(job_dir / "subset_topology.pdb")
    record = job_dir / SUBSET_ATOMS_JSON
    if not record.exists():
        # 旧版の PDB だけで一意に同定できるときに限り再利用する。
        if any(atoms.count(atom) != 1 for atom in metals.values()):
            raise ValueError("旧トポロジで金属を一意に確認できない")
        return
    indices = read_json(record)["system_indices"]
    if (
        not isinstance(indices, list)
        or len(indices) != len(atoms)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("軌道の原子対応とトポロジの原子数が一致しない")
    for index, atom in metals.items():
        if index not in indices:
            raise ValueError(f"軌道に {atom} が無い")
        written = atoms[indices.index(index)]
        # mdtraj は挿入コードを落とし、負の番号を 4 桁で折り返す。
        if written != (atom[0], atom[1] % 10000, "", atom[3], atom[4]):
            raise ValueError(f"軌道の金属 {atom} の位置に {written} がある")


def _check_pose(
    spec: dict[str, Any], metal_chains: set[str], ligand: set[str], receptor: set[str]
) -> None:
    """金属の鎖が反対側や、解析から除いた鎖に紛れ込んでいないことも確認する。"""
    if (
        metal_chains & set(spec["receptor_chains"]) != receptor
        or metal_chains & set(spec["ligand"]["chains"]) != metal_chains & ligand
    ):
        raise ValueError("保存ポーズの金属の鎖指定が入力と一致しない")


def check_cofactors_reusable(
    row: PpiRow | SmallMoleculeRow, system_dir: Path, *, job_dir: Path | None = None
) -> frozenset[int]:
    """保存系を検査し、必要ならその試行の部分集合も調べる。何も書き換えない。

    強制実行でも保存系は使い回すので検査する。MD から直せるのは軌道の欠落だけ。
    """
    try:
        meta = read_json(system_dir / META_JSON)
        declared = meta.get("prep", {}).get("cofactor_resnames")
        if declared is not None and declared != list(row.cofactor_resnames):
            raise ValueError("保存した COFACTOR 指定が違う")
        if not row.cofactor_resnames:
            return frozenset()
        frame = InputFrame.load(system_dir)
        check_reference_unchanged(frame, row.pdb_path, row_id=row.row_id, what="保存した系")
        selected = _selected_metals(row, frame)
        metals = {
            i: (c, r, ins, res.upper(), atom.upper())
            for i, (c, r, ins, res, atom) in selected.items()
        }
        if "retained_metal_indices" in frame.provenance and frame.retained_metals != metals.keys():
            raise ValueError("金属の原子番号の記録と入力の対応が一致しない")
        if not metals:
            return frozenset()
        # 溶媒を含む全系では残基番号が 9999 を超える。入力由来の範囲だけ読む。
        system = _pdb_atoms(system_dir / TOPOLOGY_PDB, max(metals) + 1)
        ligand = set(row.ligand_chains) if isinstance(row, PpiRow) else set()
        ligand_atoms = set(meta["ligand_indices"])
        metal_chains = {atom[0] for atom in metals.values()}
        receptor = (
            (metal_chains & set(row.receptor_chains))
            if row.receptor_chains
            else metal_chains - ligand
        )
        for index, atom in metals.items():
            if index < 0 or system[index] != atom:
                raise ValueError(f"保存系で金属 {atom} の原子番号が違う")
            if (atom[0] in ligand) != (index in ligand_atoms):
                raise ValueError(f"保存系で金属 {atom} のリガンド指定が違う")
        pose = system_dir.parent / "pose.json"
        if isinstance(row, SmallMoleculeRow):
            # 低分子の鎖はドッキングの完了記録から再利用され、MD の強制実行では変わらない。
            if pose.is_file():
                _check_pose(read_json(pose), metal_chains, ligand, receptor)
            record = system_dir.parent.parent / "docking.json"
            if record.is_file():
                for spec in read_json(record)["poses"]:
                    _check_pose(spec, metal_chains, ligand, receptor)
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        InputFrameError,
    ) as error:
        raise RunDirConflict(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row.row_id}: 保存系の COFACTOR を確認できない（{error}）",
            "元の記録を復元するか、別の出力先で調製からやり直すこと",
        ) from error
    if job_dir is not None:
        try:
            _check_subset(job_dir, metals)
            if pose.is_file():
                _check_pose(read_json(pose), metal_chains, ligand, receptor)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise RunDirConflict(
                ErrorCode.MANIFEST_MISMATCH,
                f"{job_dir}: 保存軌道の COFACTOR を確認できない（{error}）",
                f"別の出力先を使うか、run --force-rerun md --rows {row.row_id} で"
                "この行の旧試行を退避して再計算すること",
            ) from error
    return frozenset(metals)
