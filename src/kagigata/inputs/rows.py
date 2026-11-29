"""入力 CSV の列名と行モデル。

**列名は ankyra の綴りに合わせる**（`SMILES` 固定・大文字、ボックスは
`X,Y,Z,DX,DY,DZ`）。ボックスファイルとライブラリ CSV を2つのプロダクト間で無変換に
行き来させるため。新しい綴りを発明すると、その利点が消える。

セルは**文字列として読む**（`csv` モジュールを使い pandas の型推論を通さない）。
識別子 `00123` が `123` になって返ってこないようにするため。ankyra の規約。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

Mode = Literal["small-molecule", "ppi"]

#: ドッキングボックスの列。ankyra の `BOX_FILE_COLUMNS` と同一。
BOX_COLUMNS: Final[tuple[str, ...]] = ("X", "Y", "Z", "DX", "DY", "DZ")

#: SMILES の列名。ankyra の `SMILES_COLUMN` と同一。
SMILES_COLUMN: Final = "SMILES"

#: 低分子モードの必須列。
SMALL_MOLECULE_REQUIRED: Final[tuple[str, ...]] = ("ID", "PDB", SMILES_COLUMN, *BOX_COLUMNS)

#: 低分子モードの任意列。
SMALL_MOLECULE_OPTIONAL: Final[tuple[str, ...]] = (
    "CHAIN",
    "REF_LIGAND",
    "COFACTOR",
    "N_POSES",
    "MD_NS",
    "REPLICAS",
    "NOTES",
)

#: PPI モードの必須列。
PPI_REQUIRED: Final[tuple[str, ...]] = ("ID", "PDB", "LIGAND_CHAINS")

#: PPI モードの任意列。
PPI_OPTIONAL: Final[tuple[str, ...]] = (
    "RECEPTOR_CHAINS",
    "LIGAND_RESID_RANGE",
    "COFACTOR",
    "MD_NS",
    "REPLICAS",
    "NOTES",
)

#: モード → (必須列, 任意列)
COLUMNS_BY_MODE: Final[dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "small-molecule": (SMALL_MOLECULE_REQUIRED, SMALL_MOLECULE_OPTIONAL),
    "ppi": (PPI_REQUIRED, PPI_OPTIONAL),
}

#: ID に許す文字。run ディレクトリの名前になるので、パス区切りや空白を許さない。
#: 誤って `../` を書かれたときに外へ書き出さないための防御でもある。
ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: 鎖の指定を分ける文字。`B,C` と `B C` と `B;C` のどれでも受ける。
_CHAIN_SPLIT: Final = re.compile(r"[,\s;]+")


def split_chains(value: str) -> tuple[str, ...]:
    """鎖の指定を組にする。重複は落として順序は保つ。"""
    seen: list[str] = []
    for part in _CHAIN_SPLIT.split(value.strip()):
        if part and part not in seen:
            seen.append(part)
    return tuple(seen)


@dataclass(frozen=True)
class Box:
    """ドッキングボックス。中心と辺長（Å）。"""

    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float

    @property
    def center(self) -> tuple[float, float, float]:
        return (self.center_x, self.center_y, self.center_z)

    @property
    def size(self) -> tuple[float, float, float]:
        return (self.size_x, self.size_y, self.size_z)

    @property
    def volume(self) -> float:
        return self.size_x * self.size_y * self.size_z

    def contains(self, point: tuple[float, float, float], margin: float = 0.0) -> bool:
        """点がボックス（＋余白）の中にあるか。"""
        return all(abs(point[i] - self.center[i]) <= self.size[i] / 2.0 + margin for i in range(3))


@dataclass(frozen=True)
class _CommonRow:
    """両モードに共通の部分。"""

    #: CSV の行番号（1 始まり、ヘッダを 1 行目とする）。エラーの locus に入る。
    row_number: int
    row_id: str
    pdb_path: Path
    cofactor_resnames: tuple[str, ...] = ()
    md_ns: float | None = None
    replicas: int | None = None
    notes: str = ""


@dataclass(frozen=True)
class SmallMoleculeRow(_CommonRow):
    """低分子モードの1行。ドッキング → 上位ポーズ → MD へ進む。"""

    smiles: str = ""
    box: Box = field(default_factory=lambda: Box(0, 0, 0, 0, 0, 0))
    receptor_chains: tuple[str, ...] = ()
    ref_ligand_resname: str = ""
    n_poses: int | None = None

    @property
    def mode(self) -> Mode:
        return "small-molecule"


@dataclass(frozen=True)
class PpiRow(_CommonRow):
    """PPI モードの1行。ポーズは1つなので MD から始まる。"""

    ligand_chains: tuple[str, ...] = ()
    receptor_chains: tuple[str, ...] = ()
    ligand_resid_range: tuple[int, int] | None = None

    @property
    def mode(self) -> Mode:
        return "ppi"


__all__ = [
    "BOX_COLUMNS",
    "COLUMNS_BY_MODE",
    "ID_PATTERN",
    "PPI_OPTIONAL",
    "PPI_REQUIRED",
    "SMALL_MOLECULE_OPTIONAL",
    "SMALL_MOLECULE_REQUIRED",
    "SMILES_COLUMN",
    "Box",
    "Mode",
    "PpiRow",
    "SmallMoleculeRow",
    "split_chains",
]
