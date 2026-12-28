"""調製後のトポロジと**入力 PDB** の原子対応。本プロダクトの中核。

## なぜこれが要るか

出力列 `coord_frame` はリテラル `input_pdb` を名乗る。つまり `x,y,z` は
**利用者が渡した PDB の座標系**でなければならない。

**実測で計画の前提を 1 つ訂正した。** 計画は「`Modeller.addSolvent` が溶質を箱の
中心に移すので数十 Å ずれる」としていたが、`padding=` を使うこの経路では
**溶質は 1 Å も動かない**（対応原子の最大変位 0.0000 Å。箱は溶質の周りにその場で
作られる）。したがって今の経路では、参照をトポロジから取っても数値は変わらない。

**生きている危険は平行移動ではなく原子番号のずれである**（実測）:

    入力 327 原子 → PDBFixer で 642 原子（水素 315 個が重原子の間に挿入される）
    原子番号で対応させると 平均 13.5 Å / 最大 29.0 Å ずれる

番号で対応させた座標は構造のように見えて別の原子を指すので、目でも気付けない。
だから対応は `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で取る。

参照を入力 PDB に固定しておく理由は、ほかに 3 つある（いずれも現経路では
発火していないが、発火したときに**黙って間違わない**ことに意味がある）:

- MD は並進・回転でドリフトするので、フレームごとの重ね合わせには入力座標系の
  参照が要る
- `membrane.enabled` のときの `addMembrane` は配向を変える（計画 §6.6）
- 溶媒化を `boxSize=` に変えると溶質は動く

## 何をするか

調製後トポロジの原子 → 入力 PDB の原子の写像を `(鎖, 残基番号, 挿入コード,
原子名)` で作り、**調製時に 1 回だけ決めて `frame.json` に固定する**（計画 §2 の
判断 5。二度と導出し直さない。導出のたびに結果が揺れると、残基対応が静かに壊れる）。

水素と、PDBFixer が補った原子は入力 PDB に無い。それらは:

- 重ね合わせの土台に**使えない**（入力座標が無いので参照にならない）
- 出力では `rebuilt_region` として印を付ける対象になる（観測値のように見せない）
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ErrorCode, KagigataError
from ..files import atomic_write_json
from ..inputs.pdb_atoms import selected_atoms
from ..inputs.rows import normalized_cofactors
from ..inputs.structure import (
    AMINO_ACID_NAMES,
    CAP_RESIDUES,
    METAL_ELEMENTS,
    WATER_RESIDUES,
    is_hydrogen,
)

#: `frame.json` の名前。ポーズ単位で置く。
FRAME_JSON = "frame.json"

#: 対応が付いた重原子の割合がこれを下回ると拒否する。
#:
#: 入力 PDB の重原子はほぼ全部がトポロジに残るはずで、大きく欠けるのは
#: 「鎖の選択を間違えた」「別の構造を渡した」のような**入力の間違い**である。
#: 黙って少数の原子でフィットすると、回転が一意に決まらないまま座標が出る。
MIN_MAPPED_FRACTION = 0.8


class InputFrameError(KagigataError):
    """入力 PDB との対応が取れない。"""


@dataclass(frozen=True)
class InputFrame:
    """調製後トポロジと入力 PDB の対応。**調製時に固定する。**"""

    input_pdb: str
    input_pdb_sha256: str
    #: 調製後トポロジの原子番号 → 入力 PDB の原子番号。
    #: 入力 PDB に無い原子（水素、補われた原子）は入らない。
    atom_map: dict[int, int]
    #: 入力 PDB の全原子座標（Å）。参照座標はここから取る。
    input_positions: np.ndarray
    #: 調製後トポロジの原子数。読み直したときの取り違えを検出する。
    n_topology_atoms: int = 0
    #: 対応の記録。provenance に入れる。
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def mapped_indices(self) -> np.ndarray:
        """入力 PDB に対応が付いたトポロジ原子番号（昇順）。"""
        return np.array(sorted(self.atom_map), dtype=int)

    @property
    def retained_metals(self) -> frozenset[int]:
        """入力 PDB から明示保持した金属の全系原子番号。溶媒化で足したイオンは含まない。"""
        return frozenset(self.provenance.get("retained_metal_indices", ()))

    def reference_positions(self) -> np.ndarray:
        """トポロジの各原子に対応する**入力 PDB の座標**。

        対応が無い原子は NaN。剛直コアの選択はこの NaN を見て候補から外す。
        """
        positions = np.full((self.n_topology_atoms, 3), np.nan, dtype=float)
        for topology_index, input_index in self.atom_map.items():
            positions[int(topology_index)] = self.input_positions[int(input_index)]
        return positions

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / FRAME_JSON
        atomic_write_json(
            path,
            {
                "input_pdb": self.input_pdb,
                "input_pdb_sha256": self.input_pdb_sha256,
                "n_topology_atoms": self.n_topology_atoms,
                # 鍵は JSON で文字列になる。読むときに int に戻す。
                "atom_map": {str(key): int(value) for key, value in self.atom_map.items()},
                "input_positions": self.input_positions.tolist(),
                "provenance": self.provenance,
            },
        )
        return path

    @classmethod
    def load(cls, directory: str | Path) -> InputFrame:
        path = Path(directory) / FRAME_JSON
        if not path.exists():
            raise InputFrameError(
                ErrorCode.RESUME_STATE_MISSING,
                f"{path} が無い。入力 PDB との原子対応が記録されていない",
                "調製のステージを先に走らせること。"
                "これが無いと出力座標が入力 PDB の座標系にならない",
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            input_pdb=str(payload["input_pdb"]),
            input_pdb_sha256=str(payload["input_pdb_sha256"]),
            atom_map={int(key): int(value) for key, value in payload["atom_map"].items()},
            input_positions=np.array(payload["input_positions"], dtype=float),
            n_topology_atoms=int(payload["n_topology_atoms"]),
            provenance=dict(payload.get("provenance") or {}),
        )


#: 入力 PDB の原子 1 つの同定: (鎖, 符号付き残基番号, 挿入コード, 残基名, 原子名)。
AtomIdentity = tuple[str, int, str, str, str]


def atom_identities_of_pdb(pdb_path: str | Path) -> list[AtomIdentity]:
    """入力 PDB の ATOM/HETATM を**同定の組**にする。固定幅で読む。

    対応を作るときと同じモデル・代替位置を使い、残基名を含めて返す。
    """
    found: list[AtomIdentity] = []
    lines = Path(pdb_path).read_text(encoding="utf-8").splitlines()
    for index in selected_atoms(lines):
        line = lines[index]
        found.append(
            (
                (line[21:22].strip() or "A"),
                int(line[22:26]),
                line[26:27].strip(),
                line[17:20].strip(),
                line[12:16].strip(),
            )
        )
    return found


def identities_by_topology_atom(frame: Any) -> dict[int, AtomIdentity]:
    """トポロジの原子番号 → **入力 PDB での同定**。

    部分集合トポロジの番号で引ける形にして返す（`frame.atom_map` が
    「トポロジ番号 → 入力 PDB の原子番号」なので、それを通す）。

    **これが要るのは、トポロジ側の PDB では同定が壊れているから。**
    レビュー指摘 [P1]: mdtraj で書いた部分集合 PDB は**挿入コードを落とし、
    負の残基番号を 9999 にする**。その PDB から残基を同定すると、
    `113` と `113A` が 1 つの残基に混ざり（実測: 12 行が 11 行に減り、
    別残基の CB と CE2 が同じ行に入った。`PYTHONHASHSEED` で表示名が変わる）、
    入力の `-1` が出力で `9999` になる。同定は**入力 PDB から取る**。
    """
    identities = atom_identities_of_pdb(frame.input_pdb)
    # 旧 frame.json は altloc を含む未選択の全行で番号を振っていた。
    if len(identities) != len(frame.input_positions):
        identities = [
            (
                line[21:22].strip() or "A",
                int(line[22:26]),
                line[26:27].strip(),
                line[17:20].strip(),
                line[12:16].strip(),
            )
            for line in Path(frame.input_pdb).read_text(encoding="utf-8").splitlines()
            if line.startswith(("ATOM", "HETATM"))
        ]
    found: dict[int, AtomIdentity] = {}
    for topology_index, input_index in frame.atom_map.items():
        if 0 <= int(input_index) < len(identities):
            found[int(topology_index)] = identities[int(input_index)]
    return found


def _key_of(chain: str, resseq: int, icode: str, atom_name: str) -> tuple[str, int, str, str]:
    """対応の鍵。**原子名まで含める。** 残基だけでは原子が決まらない。"""
    return (chain.strip() or "A", int(resseq), icode.strip(), atom_name.strip().upper())


def _atoms_of_pdb(pdb_path: str | Path) -> tuple[list[tuple[str, int, str, str]], np.ndarray]:
    """PDB の ATOM/HETATM を鍵と座標にする。**固定幅で読む**（桁が正）。"""
    keys: list[tuple[str, int, str, str]] = []
    coordinates: list[list[float]] = []
    lines = Path(pdb_path).read_text(encoding="utf-8").splitlines()
    for index in selected_atoms(lines):
        line = lines[index]
        keys.append(
            _key_of(
                chain=line[21:22],
                resseq=int(line[22:26]),
                icode=line[26:27],
                atom_name=line[12:16],
            )
        )
        coordinates.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return keys, np.array(coordinates, dtype=float).reshape(-1, 3)


def _atoms_of_topology(topology: Any) -> list[tuple[str, int, str, str]]:
    """OpenMM の `Topology` を鍵にする。"""
    keys: list[tuple[str, int, str, str]] = []
    for atom in topology.atoms():
        residue = atom.residue
        keys.append(
            _key_of(
                chain=str(residue.chain.id or "A"),
                resseq=int(residue.id),
                icode=str(getattr(residue, "insertionCode", "") or ""),
                atom_name=str(atom.name),
            )
        )
    return keys


def build_input_frame(
    topology: Any,
    input_pdb: str | Path,
    *,
    sha256: str | None = None,
    chains: tuple[str, ...] = (),
    cofactor_resnames: tuple[str, ...] = (),
    original_atom_count: int | None = None,
) -> InputFrame:
    """調製後トポロジと入力 PDB の対応を作る。**調製時に 1 回だけ呼ぶ。**

    対応が付かない原子（水素、PDBFixer が補った原子）は写像に入らない。
    それらは重ね合わせの土台に使えず、出力では `rebuilt_region` の対象になる。
    """
    from ..files import sha256_of

    input_pdb = Path(input_pdb)
    input_keys, input_positions = _atoms_of_pdb(input_pdb)
    topology_keys = _atoms_of_topology(topology)

    lines = input_pdb.read_text(encoding="utf-8").splitlines()
    source = [lines[index] for index in selected_atoms(lines)]
    by_key: dict[tuple[str, int, str, str, str], int] = {}
    heavy: set[int] = set()
    cofactors = set(normalized_cofactors(cofactor_resnames))
    retained = AMINO_ACID_NAMES | CAP_RESIDUES | cofactors
    metals: set[int] = set()
    for index, (key, line) in enumerate(zip(input_keys, source, strict=True)):
        name = line[17:20].strip().upper()
        if name in WATER_RESIDUES or (chains and key[0] not in chains):
            continue
        if line.startswith("HETATM") and name not in retained:
            continue
        identity = (*key, name)
        if identity in by_key:
            raise InputFrameError(
                ErrorCode.REFERENCE_FRAME_UNRELIABLE,
                f"入力 PDB の原子が重複している: {identity}",
                "鎖・番号・挿入コード・残基名・原子名を一意にすること",
            )
        by_key[identity] = index
        if name in cofactors and name in METAL_ELEMENTS:
            metals.add(index)
        if not is_hydrogen(key[3], line[76:78].strip()):
            heavy.add(index)

    atom_map: dict[int, int] = {}
    seen: set[int] = set()
    unmapped_heavy = 0
    unmapped_hydrogen = 0
    for topology_index, (key, atom) in enumerate(zip(topology_keys, topology.atoms(), strict=True)):
        name = str(atom.residue.name).strip().upper()
        found = by_key.get((*key, name))
        if original_atom_count is not None and topology_index >= original_atom_count:
            found = None  # 調製後に足した水・イオン・配位子
        if found is None:
            symbol = str(getattr(getattr(atom, "element", None), "symbol", "") or "")
            if is_hydrogen(key[3], symbol):
                unmapped_hydrogen += 1
            else:
                unmapped_heavy += 1
            continue
        if found in seen:
            raise InputFrameError(
                ErrorCode.REFERENCE_FRAME_UNRELIABLE,
                f"複数の原子が同じ入力原子を指す: {key} {name}",
                "鎖・番号・挿入コード・残基名・原子名を一意にすること",
            )
        seen.add(found)
        atom_map[topology_index] = found

    n_input_heavy = len(heavy)
    mapped_heavy = len(heavy & seen)
    if metals - seen:
        raise InputFrameError(
            ErrorCode.REFERENCE_FRAME_UNRELIABLE,
            "COFACTOR で指定した金属を調製後の原子に対応付けられない",
            "入力 PDB と調製後の鎖・残基番号・金属の原子名を確かめること",
        )
    fraction = (mapped_heavy / n_input_heavy) if n_input_heavy else 0.0
    if fraction < MIN_MAPPED_FRACTION:
        raise InputFrameError(
            ErrorCode.REFERENCE_FRAME_UNRELIABLE,
            f"入力 PDB の重原子 {n_input_heavy} 個のうち {mapped_heavy} 個しか"
            f"調製後のトポロジに対応しない（{fraction:.0%}、下限 {MIN_MAPPED_FRACTION:.0%}）",
            "鎖の選択（CHAIN / LIGAND_CHAINS）が入力 PDB と合っているか確かめること。"
            "対応が少ないまま進めると、出力座標が入力 PDB の座標系にならない",
            details={
                "n_input_heavy": n_input_heavy,
                "n_mapped_heavy": mapped_heavy,
                "n_unmapped_heavy_in_topology": unmapped_heavy,
            },
        )

    return InputFrame(
        input_pdb=str(input_pdb),
        input_pdb_sha256=sha256 or sha256_of(input_pdb),
        atom_map=atom_map,
        input_positions=input_positions,
        n_topology_atoms=len(topology_keys),
        provenance={
            "n_input_atoms": len(input_keys),
            "n_input_heavy": n_input_heavy,
            "n_topology_atoms": len(topology_keys),
            "n_mapped": len(atom_map),
            "retained_metal_indices": [
                i for i, source_index in atom_map.items() if source_index in metals
            ],
            "n_mapped_heavy": mapped_heavy,
            "mapped_heavy_fraction": round(fraction, 4),
            # 補われた原子は観測値ではない。`rebuilt_region` の元になる。
            "n_unmapped_heavy": unmapped_heavy,
            "n_unmapped_hydrogen": unmapped_hydrogen,
            "n_duplicate_input_keys": 0,
            "key": "(鎖, 残基番号, 挿入コード, 原子名, 残基名)",
            "note": (
                "重ね合わせの参照座標は入力 PDB から取る。調製後トポロジの座標は "
                "addSolvent が溶質を箱中心へ移しているので参照にならない"
            ),
        },
    )


def fill_identities_from_prep(
    job_dir: Any, identity_of: dict[int, tuple[str, int, str, str, str]]
) -> dict[int, tuple[str, int, str, str, str]]:
    """入力 PDB に無い原子の所属を、調製時の記録（`prep_residues`）で埋める。

    入力に**ある**原子は入力側の同定を優先する（挿入コードまで一致する）。
    記録が無ければ何もしない（所属は決められないままにする）。
    """
    from .subset import prep_identities

    recorded = prep_identities(job_dir)
    if not recorded:
        return identity_of
    filled = dict(identity_of)
    for index, identity in recorded.items():
        filled.setdefault(int(index), identity)
    return filled


def spread_identities_within_residues(
    universe: Any, identity_of: dict[int, tuple[str, int, str, str, str]]
) -> dict[str, Any]:
    """トポロジ残基の中で、対応が付いた原子の残基帰属を残りの原子へ広げる。

    同じ残基の原子が**複数の入力残基**を指しているときは広げない（どれか
    決まらないので未帰属のまま）。原子名はその原子自身のものを使う。
    """
    spread = dict(identity_of)
    for residue in getattr(universe, "residues", ()) or ():
        atoms = list(getattr(residue, "atoms", ()) or ())
        resolved = {
            (found[0], found[1], found[2], found[3])
            for atom in atoms
            if (found := identity_of.get(int(getattr(atom, "index", -1)))) is not None
        }
        if len(resolved) != 1:
            continue
        chain, resseq, icode, resname = next(iter(resolved))
        for atom in atoms:
            index = int(getattr(atom, "index", -1))
            if index not in spread:
                spread[index] = (chain, resseq, icode, resname, str(getattr(atom, "name", "")))
    return spread


__all__ = [
    "FRAME_JSON",
    "MIN_MAPPED_FRACTION",
    "InputFrame",
    "InputFrameError",
    "build_input_frame",
    "fill_identities_from_prep",
    "spread_identities_within_residues",
]
