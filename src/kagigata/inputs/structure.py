"""入力 PDB の中身を見る道具。

入力検証が「書いてある通りの構造が本当にあるか」を確かめるために使う。
ここで落とせる誤りは、ドッキングや MD を走らせてから気付くと数時間を無駄にする:

- ボックスが溶媒の中に浮いている（タンパク質原子を1個も含まない）。典型的な誤りで、
  ドッキングを1回まるごと走らせてから気付くことになる。
- PPI で指定した2つの鎖が実際には接触していない。MD を流し終えてから
  「相互作用ゼロ」として現れる。
- 鎖の名前が PDB に無い。

読み取りは gemmi。PDB と mmCIF の両方を読めて速く、既に依存に入っている
（Meeko 0.8.0 が宣言せずに import するので明示的に入れてある）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import numpy as np

from .pdb_atoms import altloc_priority, selected_atoms
from .rows import normalized_cofactors

#: 金属とみなす元素。ポケット内にあると通常の非結合パラメータでは扱えず、
#: 金属が流れ出して目的の相互作用の幾何が壊れるので、検証で警告する。
METAL_ELEMENTS: Final[frozenset[str]] = frozenset(
    {
        "ZN",
        "MG",
        "CA",
        "MN",
        "FE",
        "CU",
        "NI",
        "CO",
        "CD",
        "HG",
        "K",
        "NA",
        "MO",
        "W",
        "V",
        "CR",
        "PT",
        "PD",
        "AU",
        "AG",
    }
)

#: 滴定可能で、プロトン化状態が Donor / Acceptor を反転させ得る残基。
TITRATABLE_RESIDUES: Final[frozenset[str]] = frozenset({"HIS", "ASP", "GLU", "CYS", "LYS", "TYR"})

#: 水とみなす残基名。
WATER_RESIDUES: Final[frozenset[str]] = frozenset({"HOH", "WAT", "DOD", "TIP3"})

#: 脂質として扱う残基名。**出力から除く判定と、剛直コアに入れない判定**の両方に使う。
LIPID_RESNAMES = frozenset(
    {
        # **lipid21 / lipid17 が置く 3 文字の名前。** PDB の残基名は 3 文字なので、
        # `addMembrane(lipidType="POPC")` が作る残基は **`POP`** になる。
        # 4 文字の名前だけを並べていたら脂質を 1 つも認識できず、
        # 実測で 108 残基あるのに `n_lipid_residues: 0` になった。
        "POP",
        "POE",
        "POS",
        "POG",
        "POA",
        "DOP",
        "DPP",
        "DMP",
        "DLP",
        # 4 文字で来る場合（力場や変換経路による）。
        "POPC",
        "POPE",
        "POPS",
        "POPG",
        "POPA",
        "POPI",
        "DOPC",
        "DOPE",
        "DOPS",
        "DPPC",
        "DMPC",
        "DLPC",
        # コレステロール。
        "CHL",
        "CHL1",
        "CHOL",
        # 頭部と尾部に分かれる力場のための断片名。
        "PA",
        "PC",
        "PE",
        "PG",
        "PS",
        "OL",
        "ST",
        "MY",
        "PH-",
    }
)

#: アミノ酸として扱う残基名（標準 20 ＋ プロトン化状態つきの別名）。
#: 別名は ff14SB にテンプレートがあるので、落とすと残基が静かに消える。
#: **この層に置いてあるのは、入力検証と調製の両方が同じ集合を見るため。**
AMINO_ACID_NAMES: Final[frozenset[str]] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
) | frozenset({"HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN"})


@dataclass(frozen=True)
class ChainInfo:
    """1本の鎖の概要。"""

    name: str
    n_residues: int
    n_atoms: int
    is_polymer: bool
    resname_sample: tuple[str, ...]


@dataclass(frozen=True)
class StructureInfo:
    """入力 PDB の概要。重い座標は `coordinates` に分けて持つ。"""

    path: Path
    chains: tuple[ChainInfo, ...]
    #: 鎖名 → その鎖の重原子座標 (n, 3)。水と水素は含まない。
    coordinates: dict[str, np.ndarray]
    #: 見つかった金属の (残基名, 鎖名)。
    metals: tuple[tuple[str, str], ...]
    #: 見つかった非水のヘテロ残基名。補因子や結晶リガンドの候補。
    hetero_resnames: tuple[str, ...]

    @property
    def chain_names(self) -> tuple[str, ...]:
        return tuple(chain.name for chain in self.chains)

    @property
    def polymer_chain_names(self) -> tuple[str, ...]:
        return tuple(chain.name for chain in self.chains if chain.is_polymer)

    def default_receptor_chains(
        self, cofactors: tuple[str, ...], ligand: tuple[str, ...] = ()
    ) -> tuple[str, ...]:
        """ポリマー鎖に、明示した金属が別の鎖にある場合はその鎖を加える。"""
        polymer = [name for name in self.polymer_chain_names if name not in ligand]
        if not polymer:
            return ()
        wanted = normalized_cofactors(cofactors)
        metals = [chain for name, chain in self.metals if name in wanted and chain not in ligand]
        return tuple(dict.fromkeys(polymer + metals))

    def heavy_atoms(self, chains: tuple[str, ...] | None = None) -> np.ndarray:
        """指定した鎖（省略時は全部）の重原子座標をまとめて返す。"""
        names = self.chain_names if chains is None else chains
        arrays = [self.coordinates[name] for name in names if name in self.coordinates]
        if not arrays:
            return np.empty((0, 3))
        return np.concatenate(arrays, axis=0)


class StructureReadError(Exception):
    """PDB を読めなかった。検証が構造化エラーに変換する。"""


def read_structure(path: str | Path) -> StructureInfo:
    """PDB / mmCIF を読んで概要を返す。

    同じファイルを複数行が参照することは普通にあるので（同一受容体に複数の SMILES）、
    結果をキャッシュする。
    """
    resolved = Path(path).resolve()
    try:
        stat = resolved.stat()
    except OSError as error:
        raise StructureReadError(str(error)) from error
    return _read_cached(str(resolved), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)


def _atoms_of(residue: Any) -> list[Any]:
    """gemmi が読む PDB と mmCIF でも調製時と同じ代替位置を選ぶ。"""
    chosen: dict[str, Any] = {}
    for atom in residue:
        old = chosen.get(atom.name)
        if old is None or altloc_priority(atom.occ, atom.altloc) < altloc_priority(
            old.occ, old.altloc
        ):
            chosen[atom.name] = atom
    return list(chosen.values())


@lru_cache(maxsize=32)
def _read_cached(resolved: str, _mtime_ns: int, _ctime_ns: int, _size: int) -> StructureInfo:
    try:
        import gemmi
    except ImportError as error:  # pragma: no cover - 環境の問題
        raise StructureReadError(f"gemmi を import できない: {error}") from error

    path = Path(resolved)
    try:
        structure = gemmi.read_structure(resolved)
    except Exception as error:
        raise StructureReadError(f"{type(error).__name__}: {error}") from error

    if len(structure) == 0:
        raise StructureReadError("モデルが1つも入っていない")

    # 調製・原子対応と同じく空鎖は A。既に A があれば座標を上書きせず結合する。
    if any(not chain.name.strip() for chain in structure[0]):
        for chain in structure[0]:
            if not chain.name.strip():
                chain.name = "A"
        structure.merge_chain_parts()
    model = structure[0]
    chains: list[ChainInfo] = []
    coordinates: dict[str, list[list[float]]] = {}
    metals: list[tuple[str, str]] = []
    hetero: set[str] = set()

    for chain in model:
        points: list[list[float]] = []
        resnames: list[str] = []
        n_atoms = 0
        n_polymer_residues = 0
        for residue in chain:
            resname = residue.name.strip().upper()
            resnames.append(resname)
            if resname in WATER_RESIDUES:
                continue
            info = gemmi.find_tabulated_residue(residue.name)
            if info is not None and info.is_amino_acid():
                n_polymer_residues += 1
            elif resname not in WATER_RESIDUES:
                hetero.add(resname)
            for atom in _atoms_of(residue):
                element = atom.element.name.strip().upper()
                if element == "H":
                    continue
                n_atoms += 1
                points.append([atom.pos.x, atom.pos.y, atom.pos.z])
                # 元素欄が空の単原子金属も、調製・原子対応と同じ残基名で拾う。
                if (element in METAL_ELEMENTS or resname in METAL_ELEMENTS) and (
                    info is None or not info.is_amino_acid()
                ):
                    metals.append((resname, chain.name))

        coordinates[chain.name] = points  # type: ignore[assignment]
        chains.append(
            ChainInfo(
                name=chain.name,
                n_residues=len(chain),
                n_atoms=n_atoms,
                is_polymer=n_polymer_residues >= 2,
                resname_sample=tuple(resnames[:5]),
            )
        )

    return StructureInfo(
        path=path,
        chains=tuple(chains),
        coordinates={
            name: (np.array(points, dtype=float) if points else np.empty((0, 3)))
            for name, points in coordinates.items()
        },
        metals=tuple(dict.fromkeys(metals)),
        hetero_resnames=tuple(sorted(hetero)),
    )


#: C 末端アミド・N 末端アセチルなどのキャップ残基。
#:
#: **落とすと力場に当たらない。** pdbfixer の `proteinResidues` は標準 20 残基
#: だけなので `removeHeterogens` はキャップを非標準として消す。消えた残基には
#: OXT が付かない（末端処理は削除より前に走る）ので、実測で
#: `No template found for residue (GLY) ... capping group?` になった。
CAP_RESIDUES: Final[frozenset[str]] = frozenset({"NH2", "NHE", "ACE", "NME"})


@dataclass
class SourceResidue:
    """入力 PDB の 1 残基。行の位置と重原子の座標を持つ。

    **テキストから読む。** gemmi の読み方（`read_structure`）は残基を正規化して
    しまうので、調製が PDBFixer に渡すテキストを組み直すには行の位置が要る。
    """

    chain: str
    seq: int
    icode: str
    name: str
    #: この残基の座標行の添字（入力の順序のまま）。
    lines: list[int] = field(default_factory=list)
    #: 重原子の名前 → 座標（Å）。同じ名前が複数あれば最初のもの（altloc A）。
    atoms: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return f"{self.chain}:{self.name}{self.seq}{self.icode.strip()}"

    def heavy(self) -> np.ndarray:
        """重原子の座標（n, 3）。"""
        if not self.atoms:
            return np.zeros((0, 3))
        return np.asarray(list(self.atoms.values()), dtype=float)


def is_hydrogen(name: str, element: str) -> bool:
    """原子名・元素欄から水素を判定する（`frame/inputframe.py` と同じ規則）。"""
    if element:
        return element.upper() == "H"
    stripped = name.strip()
    return bool(stripped) and (stripped[0] == "H" or stripped[0].isdigit())


def parse_residues(lines: Sequence[str]) -> tuple[list[SourceResidue], int]:
    """座標行を残基に束ねる。**先頭モデルだけ**を読む。

    返すのは `(残基の並び, 入力に入っていた MODEL の数)`。並びは入力の行順で、
    これは OpenMM が `createStandardBonds` で結合を張る順序と同じ。
    """
    n_models = sum(1 for line in lines if line.startswith("MODEL "))
    residues: list[SourceResidue] = []
    index: dict[tuple[str, int, str], SourceResidue] = {}
    for position in selected_atoms(lines):
        line = lines[position]
        try:
            seq = int(line[22:26])
        except ValueError:
            continue
        name = line[17:20].strip()
        key = (line[21], seq, line[26])
        residue = index.get(key)
        if residue is None or residue.name != name:
            residue = SourceResidue(chain=line[21], seq=seq, icode=line[26], name=name)
            index[key] = residue
            residues.append(residue)
        residue.lines.append(position)
        atom_name = line[12:16].strip()
        element = line[76:78].strip() if len(line) >= 78 else ""
        if not is_hydrogen(atom_name, element) and atom_name not in residue.atoms:
            try:
                residue.atoms[atom_name] = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float
                )
            except ValueError:
                continue
    return residues, max(1, n_models)


def read_source_residues(path: str | Path) -> tuple[list[SourceResidue], int]:
    """ファイルから `parse_residues` する。"""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return parse_residues(text.splitlines(keepends=True))


def find_chain_breaks(
    residues: Sequence[SourceResidue], threshold_a: float
) -> list[tuple[int, int, float]]:
    """連続残基の C(i)–N(i+1) 距離が閾値を超える箇所。

    **番号の飛びでは判定しない。** 7RBT の「411→501」は切断ではなくリガンド
    `41Y` の残基番号で、番号で判定すると誤検出する。逆に番号が連続していても
    座標が離れていることがある。見るのは距離だけ。

    `C` と `N` の両方を持つ残基の対だけを見るので、核酸や遊離分子は対象外。

    **検証と調製で同じ実装を使う。** 片方だけが切断を見ていると、「検証では
    何も言われなかったのに調製が鎖を分ける」という食い違いが出る。
    """
    found: list[tuple[int, int, float]] = []
    for position in range(len(residues) - 1):
        left, right = residues[position], residues[position + 1]
        if left.chain != right.chain:
            continue
        carbon, nitrogen = left.atoms.get("C"), right.atoms.get("N")
        if carbon is None or nitrogen is None:
            continue
        distance = float(np.linalg.norm(carbon - nitrogen))
        if distance > threshold_a:
            found.append((position, position + 1, distance))
    return found


def terminated_residue_indices(lines: Sequence[str], residues: Sequence[SourceResidue]) -> set[int]:
    """入力の `TER` が「ここで鎖が終わる」と言っている残基の添字。

    **PDB の `TER` は鎖境界の明示である**（wwPDB の仕様）。同じ鎖 ID が `TER` の
    後にも続く入力は正当で、「同じ ID だが別のポリマー」を意味する。

    **距離では分からない。** 境界の前後が通常のペプチド結合の距離（1.33 Å）に
    置かれていても、`TER` があれば別の鎖である。実測 — 鎖 A の途中に `TER` を
    置いた入力で、整形が `TER` を落としたために `findMissingAtoms` の前に
    2.C–3.N が結合され、**入力が明示した境界を跨ぐペプチド結合が張られた**
    （鎖は 1 本になった）。`find_chain_breaks` の距離判定と**併用する**。

    `parse_residues` と同じく**先頭モデルだけ**を見る。
    """
    import bisect

    ends: dict[int, int] = {}
    for index, residue in enumerate(residues):
        if residue.lines:
            ends[max(residue.lines)] = index
    ordered = sorted(ends)
    found: set[int] = set()
    for position, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("TER"):
            continue
        spot = bisect.bisect_left(ordered, position) - 1
        if spot >= 0:
            found.add(ends[ordered[spot]])
    return found


def modres_parents(lines: Sequence[str]) -> dict[str, str]:
    """入力の `MODRES` が宣言した「修飾残基 → 標準の親残基」。

    **PDB は部位ごとに親残基を宣言できる**（wwPDB の `MODRES`）。pdbfixer の
    固定の置換表（144 件）に無い残基でも、入力がこう書いていれば標準残基に
    直せる。実測 — `MODRES ... MLI A 1 ILE` と宣言した入力を素の PDBFixer に
    渡すと `findNonstandardResidues()` が `('MLI', 'ILE')` を返す。

    レビュー指摘: 残基名が固定の表に無いと**その前に落としていた**ので、
    PDBFixer が MODRES を読む機会が無かった（実測で `MLI` が消えた）。

    桁は wwPDB の仕様（1-6 記録名 / 13-15 修飾残基名 / 25-27 標準の親残基名）。
    親の名前が空、または修飾残基名と同じ行は無視する。
    """
    parents: dict[str, str] = {}
    for line in lines:
        if not line.startswith("MODRES"):
            continue
        name = line[12:15].strip().upper()
        parent = line[24:27].strip().upper()
        if name and parent and name != parent:
            parents[name] = parent
    return parents


def keepable_residue_names(
    keep_waters: bool, cofactor_resnames: Sequence[str] = ()
) -> frozenset[str]:
    """力場まで到達させる残基名。

    **pdbfixer 自身の表を使う。** `removeHeterogens` が残すのは標準の
    タンパク質・DNA・RNA 残基だけなので、同じ表を引けば従来の挙動を保てる。
    置換表（`MSE→MET` など 144 件）の残基も残す — `replaceNonstandardResidues`
    が標準名に直すので落としてはいけない（**チルゼパチドの `AIB` がこれ**）。

    `prep` ではなくここに置いてあるのは、**入力検証が「この残基は落ちる」と
    言えるようにする**ため。100 ns の MD の後に気付かせない。
    """
    from pdbfixer.pdbfixer import (  # pdbfixer 1.12
        dnaResidues,
        proteinResidues,
        rnaResidues,
        substitutions,
    )

    names = set(proteinResidues) | set(dnaResidues) | set(rnaResidues)
    names |= set(substitutions)
    names |= set(AMINO_ACID_NAMES)
    names |= set(CAP_RESIDUES)
    names.update(normalized_cofactors(cofactor_resnames))
    if keep_waters:
        names |= set(WATER_RESIDUES)
    return frozenset(names)


def substitutable_residue_names() -> frozenset[str]:
    """`replaceNonstandardResidues` が標準名に倒す残基名。"""
    from pdbfixer.pdbfixer import substitutions  # pdbfixer 1.12

    return frozenset(substitutions)


def count_atoms_in_box(
    info: StructureInfo,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    chains: tuple[str, ...] | None = None,
) -> int:
    """ボックスの中にあるタンパク質重原子の数。

    0 なら、そのボックスは溶媒の中に浮いている。ドッキングを走らせる前に落とす。
    """
    points = info.heavy_atoms(chains)
    if points.size == 0:
        return 0
    half = np.array(size, dtype=float) / 2.0
    delta = np.abs(points - np.array(center, dtype=float))
    return int(np.count_nonzero(np.all(delta <= half, axis=1)))


def titratable_near(
    info: StructureInfo,
    center: tuple[float, float, float],
    radius_a: float = 8.0,
) -> tuple[str, ...]:
    """指定点の近くにある滴定可能な残基。

    プロトン化状態は結果ではなく仮定であり、他のあらゆる誤差源を支配する。
    ここで拾ったものを出力列でフラグする。
    """
    found: set[str] = set()
    try:
        import gemmi
    except ImportError:  # pragma: no cover
        return ()
    structure = gemmi.read_structure(str(info.path))
    if len(structure) == 0:
        return ()
    origin = np.array(center, dtype=float)
    for chain in structure[0]:
        for residue in chain:
            resname = residue.name.strip().upper()
            if resname not in TITRATABLE_RESIDUES:
                continue
            for atom in _atoms_of(residue):
                point = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                if float(np.linalg.norm(point - origin)) <= radius_a:
                    found.add(f"{resname}{residue.seqid.num}.{chain.name}")
                    break
    return tuple(sorted(found))


# **接触の数え方は `inputs/contacts` に移したが、ここからも引けるようにしておく。**
# `count_interface_contacts` は長くこのモジュールの入口だったので、移したことを
# 外から `ImportError` で知らされるのは筋が悪い（計画が他の 2 件の移動で
# 「再公開して既存の入口を壊さない」と決めている規約でもある）。
# 新しく書くものは `inputs/contacts` から直接引くこと。
from .contacts import (  # noqa: E402  (末尾に置くのは再公開であることを示すため)
    DEFAULT_CONTACT_CUTOFF_A,
    MIN_INTERFACE_CONTACTS,
    count_contacts_near,
    count_interface_contacts,
    min_distance_to,
)

__all__ = [
    "DEFAULT_CONTACT_CUTOFF_A",
    "METAL_ELEMENTS",
    "MIN_INTERFACE_CONTACTS",
    "TITRATABLE_RESIDUES",
    "ChainInfo",
    "StructureInfo",
    "StructureReadError",
    "count_atoms_in_box",
    "count_contacts_near",
    "count_interface_contacts",
    "min_distance_to",
    "modres_parents",
    "read_structure",
    "terminated_residue_indices",
    "titratable_near",
]
