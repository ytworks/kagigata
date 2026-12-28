"""入力 CSV の列名と行モデル。

**列名は ankyra の綴りに合わせる**（`SMILES` 固定・大文字、ボックスは
`X,Y,Z,DX,DY,DZ`）。ボックスファイルとライブラリ CSV を2つのプロダクト間で無変換に
行き来させるため。新しい綴りを発明すると、その利点が消える。

セルは**文字列として読む**（`csv` モジュールを使い pandas の型推論を通さない）。
識別子 `00123` が `123` になって返ってこないようにするため。ankyra の規約。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

Mode = Literal["small-molecule", "ppi", "snapshot"]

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

#: 配置済み配位子の SDF の列名。**入力 PDB と同じ座標系**であることを要求する。
LIGAND_SDF_COLUMN: Final = "LIGAND_SDF"

#: スナップショットモードの必須列。
SNAPSHOT_REQUIRED: Final[tuple[str, ...]] = ("ID", "PDB")

#: スナップショットモードで **ちょうど 1 つ**要る列。どちらを書いたかが行の形を決める。
#:
#: `LIGAND_SDF` なら低分子の形（配位子は入力 PDB の**外**にあり、SDF が化学と座標の
#: 両方を決める）。`LIGAND_CHAINS` なら PPI の形（配位子は入力 PDB の**中**の鎖）。
#:
#: **モードを 1 つに保ったまま行で形を宣言させる。** こうすると出力の契約が 1 つで
#: 済む（クレーム本文 1 本・`source_mode` 1 値・列の判定表 1 つ）。`--mode` は従来
#: どおり必須なので「ヘッダからモードを推測する」ことにはならず、両方ある・どちらも
#: 無いは名指しで拒否する。
SNAPSHOT_EXACTLY_ONE: Final[tuple[str, ...]] = (LIGAND_SDF_COLUMN, "LIGAND_CHAINS")

#: スナップショットモードの任意列。**MD 関係の列は 1 つも無い。**
SNAPSHOT_OPTIONAL: Final[tuple[str, ...]] = (
    "RECEPTOR_CHAINS",
    "LIGAND_RESID_RANGE",
    "COFACTOR",
    "NOTES",
)

#: モード → (必須列, 任意列)
COLUMNS_BY_MODE: Final[dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "small-molecule": (SMALL_MOLECULE_REQUIRED, SMALL_MOLECULE_OPTIONAL),
    "ppi": (PPI_REQUIRED, PPI_OPTIONAL),
    "snapshot": (SNAPSHOT_REQUIRED, SNAPSHOT_EXACTLY_ONE + SNAPSHOT_OPTIONAL),
}

#: モード → ちょうど 1 つ要る列の組。ヘッダの検査が 1 回だけ見る。
EXACTLY_ONE_BY_MODE: Final[dict[str, tuple[str, ...]]] = {
    "snapshot": SNAPSHOT_EXACTLY_ONE,
}

#: モード → その列があったら**拒否する**（理由, ヒント）。
#:
#: **満たせない列は黙って解決せず拒否する**（家の規則）。汎用の「未知の列」警告では
#: 弱い — `MD_NS` を書いた人は MD が走ると思っているし、`CHAIN` を書いた人は
#: 受容体鎖を指定したと思っている。どちらも黙って無視されるのが最悪である。
REFUSED_BY_MODE: Final[dict[str, dict[str, tuple[str, str]]]] = {
    "snapshot": {
        "MD_NS": (
            "snapshot モードは MD を流さないので MD_NS は効かない",
            "列を消すこと。MD を流すなら --mode ppi か --mode small-molecule を使うこと",
        ),
        "REPLICAS": (
            "snapshot モードは MD を流さないのでレプリカが無い",
            "列を消すこと。独立な軌道が要るなら --mode ppi か --mode small-molecule を使うこと",
        ),
        "N_POSES": (
            "snapshot モードはポーズを探索しないので N_POSES は効かない",
            "列を消すこと。投入した構造 1 つがそのまま唯一のポーズになる",
        ),
        "CHAIN": (
            "snapshot モードの受容体鎖の列名は RECEPTOR_CHAINS である",
            "CHAIN を RECEPTOR_CHAINS に直すこと（1 つのものに 2 つの名前を置かない）",
        ),
        SMILES_COLUMN: (
            "snapshot モードは SMILES から配位子を作らない",
            f"配置済みの配位子を {LIGAND_SDF_COLUMN} に書くこと"
            "（結合次数と形式電荷と座標はその SDF が決める）",
        ),
    },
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


def normalized_cofactors(names: Iterable[str]) -> tuple[str, ...]:
    """残基名だけを大文字に揃える。鎖 ID は大文字と小文字を区別する。"""
    return tuple(dict.fromkeys(name.strip().upper() for name in names if name.strip()))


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "cofactor_resnames", normalized_cofactors(self.cofactor_resnames))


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


@dataclass(frozen=True)
class SnapshotRow(_CommonRow):
    """スナップショットモードの1行。**MD を流さず、入力構造 1 つを解析する。**

    2 形を受ける。検証が**ちょうど片方**を保証するので、下流は
    `ligand_is_chains` を見れば足りる。

    | | `ligand_sdf` | `ligand_chains` |
    |---|---|---|
    | 配位子はどこに | 入力 PDB の**外**（SDF が化学と座標を決める） | 入力 PDB の**中**の鎖 |
    | `LigandSpec.kind` | `small_molecule` | `chain` |
    | アンカーが要るか | 要る（参照座標に配位子が無い） | 要らない |

    `md_ns` と `replicas` は `_CommonRow` から継がれるが**常に `None`** である
    （その列を書くと検証が拒否する）。
    """

    ligand_sdf: Path | None = None
    ligand_chains: tuple[str, ...] = ()
    receptor_chains: tuple[str, ...] = ()
    ligand_resid_range: tuple[int, int] | None = None

    @property
    def mode(self) -> Mode:
        return "snapshot"

    @property
    def ligand_is_chains(self) -> bool:
        """配位子が入力 PDB の中の鎖か（PPI の形か）。"""
        return bool(self.ligand_chains)


__all__ = [
    "BOX_COLUMNS",
    "COLUMNS_BY_MODE",
    "EXACTLY_ONE_BY_MODE",
    "ID_PATTERN",
    "LIGAND_SDF_COLUMN",
    "PPI_OPTIONAL",
    "PPI_REQUIRED",
    "REFUSED_BY_MODE",
    "SMALL_MOLECULE_OPTIONAL",
    "SMALL_MOLECULE_REQUIRED",
    "SMILES_COLUMN",
    "SNAPSHOT_EXACTLY_ONE",
    "SNAPSHOT_OPTIONAL",
    "SNAPSHOT_REQUIRED",
    "Box",
    "Mode",
    "PpiRow",
    "SmallMoleculeRow",
    "SnapshotRow",
    "normalized_cofactors",
    "split_chains",
]
