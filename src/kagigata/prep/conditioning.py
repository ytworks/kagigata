"""入力 PDB を PDBFixer に渡す前に整える。

**なぜ要るか。実測で踏んだ 2 つの誤りがここで消える。**

1. **未観測の欠損に力場がペプチド結合を捏造する（無言）。** 7JQD の鎖 A は
   A43–A52 が未観測（REMARK 465）で、`A42.C–A53.N` は **11.66 Å** 離れている。
   OpenMM の `createStandardBonds` は同じ鎖の連続残基を**距離を見ずに**繋ぐので、
   11.66 Å のペプチド結合が張られ、初期 PE が 2.58e+05 kJ/mol になる。
   それでも `createSystem` は**成功し**、最小化すると両断片が引き寄せられて
   **1.34 Å** になる。つまり受容体の折りたたみが縫い合わされた状態で MD が走り、
   エラーは一度も出ない。GPCR では同じ切断が 1 構造に 1〜3 件ある。

2. **C 末端アミドキャップが消えて力場に当たらない（エラー）。** pdbfixer の
   `proteinResidues` は標準 20 残基だけなので `removeHeterogens` が `NH2` を
   非標準として消す。しかも削除は `findMissingAtoms` の**後**なので、キャップが
   あった残基には OXT が付かない。結果は
   `No template found for residue (GLY) ... Is the chain missing a terminal
   capping group?` で、PPI 経路ではこれが `code="unexpected"` になる。

**方針は「座標を発明せず、やったことを全部記録する」。** 未観測の残基は建てない
（オーナー判断 2026-12-01）。切断は鎖を分けて両端を終端処理し、リガンドに近い
切断端だけ中性キャップ（ACE / NME）にする — 荷電末端を結合ポケットの隣に置くと
偽の `Anionic` / `Cationic` が出るため。

**入力 PDB をディスク上で書き換えない。** あのファイルは参照座標系の出所であり、
`prep/reference.py` が sha256 を照合し `frame/inputframe.py` が原子対応の分母に
使う。整形はメモリ内のテキストだけで行い、PDBFixer には `pdbfile=` で渡す。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from ..config.schema import Config
from ..inputs.structure import WATER_RESIDUES
from .orient import AMINO_ACIDS

#: キャップ残基。**落とすと力場に当たらない。** `NH2` は PDB の綴り、`NHE` は
#: Amber の綴りで、ff14SB は結合シグネチャで照合するのでどちらでも `NHE`
#: テンプレートに当たる（実測: `NH2`（N, HN1, HN2）が通る）。
CAP_RESIDUES: Final[frozenset[str]] = frozenset({"NH2", "NHE", "ACE", "NME"})

#: 置いたキャップの重原子がこの距離（Å）以内に既存の重原子を持つなら、
#: キャップを置かずに荷電末端へ落とす。**推測して黙って原子を重ねない。**
CAP_CLASH_A: Final = 1.5

#: ACE の向き（下流残基の φ に相当するねじれ）の候補（度）。
#: 本当の φ は未観測なので決められない。衝突が最も少ない向きを選ぶ。
ACE_TORSIONS: Final[tuple[int, ...]] = tuple(range(-180, 180, 30))

#: キャップの内部座標（結合長 Å・結合角 度）。ff14SB の平衡値。
NME_N_BOND: Final = 1.329
NME_N_ANGLE: Final = 116.2
NME_CH3_BOND: Final = 1.449
NME_CH3_ANGLE: Final = 121.9
ACE_C_BOND: Final = 1.335
ACE_C_ANGLE: Final = 121.7
ACE_CH3_BOND: Final = 1.508
ACE_CH3_ANGLE: Final = 116.6
ACE_O_BOND: Final = 1.229
ACE_O_ANGLE: Final = 122.9

#: キャップに使える残基番号の上限。これを超えたら採番を諦める。
MAX_CAP_SEQUENCE: Final = 9000

#: 書き直すか落とす座標系のレコード。原子の通し番号を振り直すので、
#: 番号を参照するレコード（CONECT・ANISOU・MASTER）は残せない。
#: SEQRES などの残りは**そのまま通す** — `findMissingResidues` が未観測の残基を
#: 報告できるのは SEQRES があるときだけなので、記録のために要る。
_COORDINATE_RECORDS: Final[tuple[str, ...]] = (
    "ATOM  ",
    "HETATM",
    "TER",
    "ANISOU",
    "CONECT",
    "MASTER",
    "SIGATM",
    "SIGUIJ",
    "END",
    "MODEL ",
    "ENDMDL",
)


@dataclass
class SourceResidue:
    """入力 PDB の 1 残基。行の位置と重原子の座標を持つ。"""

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


@dataclass(frozen=True)
class ChainBreak:
    """検出した鎖の切断 1 件と、それに対してやったこと。"""

    chain: str
    upstream: str
    downstream: str
    #: 実測した C(i)–N(i+1) 距離（Å）。
    distance_a: float
    #: 切断端からリガンド・部位までの最短距離（Å）。基準が無ければ None。
    site_distance_a: float | None
    #: `neutral_caps` または `charged_termini`。
    treatment: str
    #: その処置を選んだ理由。
    reason: str
    #: 置いた（または置こうとした）キャップと既存原子の最短距離（Å）。
    #: キャップを試していなければ None。
    cap_clearance_a: float | None = None

    def as_record(self) -> dict[str, Any]:
        return {
            "chain": self.chain,
            "upstream": self.upstream,
            "downstream": self.downstream,
            "distance_a": round(self.distance_a, 3),
            "site_distance_a": (
                None if self.site_distance_a is None else round(self.site_distance_a, 2)
            ),
            "treatment": self.treatment,
            "reason": self.reason,
            "cap_clearance_a": (
                None if self.cap_clearance_a is None else round(self.cap_clearance_a, 2)
            ),
        }


@dataclass
class Conditioned:
    """PDBFixer に渡すテキストと、整形でやったことの記録。"""

    text: str
    breaks: tuple[ChainBreak, ...] = ()
    #: 落とした残基の数（残基名 → 残基数）。
    removed: dict[str, int] = field(default_factory=dict)
    #: 残したキャップ残基のラベル（入力に実在する）。
    caps_kept: tuple[str, ...] = ()
    #: 置いたキャップ残基のラベル（**入力 PDB に無い原子**）。
    caps_added: tuple[str, ...] = ()
    #: 入力に入っていた MODEL の数。先頭モデルだけを使う。
    n_models: int = 1

    def as_record(self) -> dict[str, Any]:
        return {
            "chain_breaks": [item.as_record() for item in self.breaks],
            "n_chain_breaks": len(self.breaks),
            "removed_residues": dict(sorted(self.removed.items())),
            "caps_kept": list(self.caps_kept),
            "caps_added": list(self.caps_added),
            "n_models_in_input": self.n_models,
            "note": (
                "未観測の残基は建てない。鎖の切断は分割して終端処理し、"
                "リガンドに近い切断端だけ中性キャップにする。"
                "キャップの原子は入力 PDB に無いので参照座標には使えない"
            ),
        }


def _is_hydrogen(name: str, element: str) -> bool:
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
    for position, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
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
        if not _is_hydrogen(atom_name, element) and atom_name not in residue.atoms:
            try:
                residue.atoms[atom_name] = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float
                )
            except ValueError:
                continue
    return residues, max(1, n_models)


def keepable_residue_names(config: Config, cofactor_resnames: Sequence[str]) -> frozenset[str]:
    """力場まで到達させる残基名。

    **pdbfixer 自身の表を使う。** `removeHeterogens` が残すのは標準の
    タンパク質・DNA・RNA 残基だけなので、同じ表を引けば従来の挙動を保てる。
    置換表（`MSE→MET` など 144 件）の残基も残す — `replaceNonstandardResidues`
    が標準名に直すので落としてはいけない（**チルゼパチドの `AIB` がこれ**）。
    """
    from pdbfixer.pdbfixer import (  # pdbfixer 1.12
        dnaResidues,
        proteinResidues,
        rnaResidues,
        substitutions,
    )

    names = set(proteinResidues) | set(dnaResidues) | set(rnaResidues)
    names |= set(substitutions)
    names |= set(AMINO_ACIDS)
    names |= set(CAP_RESIDUES)
    names |= {name.strip().upper() for name in cofactor_resnames if name.strip()}
    if config.prep.keep_waters:
        names |= set(WATER_RESIDUES)
    return frozenset(names)


def find_chain_breaks(
    residues: Sequence[SourceResidue], threshold_a: float
) -> list[tuple[int, int, float]]:
    """連続残基の C(i)–N(i+1) 距離が閾値を超える箇所。

    **番号の飛びでは判定しない。** 7RBT の「411→501」は切断ではなくリガンド
    `41Y` の残基番号で、番号で判定すると誤検出する。逆に番号が連続していても
    座標が離れていることがある。見るのは距離だけ。

    `C` と `N` の両方を持つ残基の対だけを見るので、核酸や遊離分子は対象外。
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


def place_atom(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond: float,
    angle_deg: float,
    torsion_deg: float,
) -> np.ndarray:
    """`a-b-c` に続く原子 `d` を内部座標から置く（NeRF）。

    `bond` は `c-d`、`angle_deg` は `b-c-d`、`torsion_deg` は二面角 `a-b-c-d`。
    """
    bc_hat = (c - b) / np.linalg.norm(c - b)
    normal = np.cross(a - b, bc_hat)
    length = np.linalg.norm(normal)
    if length < 1e-8:
        raise ValueError("a-b-c が一直線なので向きが決まらない")
    normal = normal / length
    in_plane = np.cross(normal, bc_hat)
    angle, torsion = math.radians(angle_deg), math.radians(torsion_deg)
    return c + (
        -bond * math.cos(angle) * bc_hat
        + bond * math.sin(angle) * math.cos(torsion) * in_plane
        + bond * math.sin(angle) * math.sin(torsion) * normal
    )


def dihedral(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> float:
    """二面角 `a-b-c-d`（度）。"""
    b1_hat = (c - b) / np.linalg.norm(c - b)
    v = (a - b) - np.dot(a - b, b1_hat) * b1_hat
    w = (d - c) - np.dot(d - c, b1_hat) * b1_hat
    return math.degrees(math.atan2(float(np.dot(np.cross(b1_hat, v), w)), float(np.dot(v, w))))


def nme_atoms(residue: SourceResidue) -> dict[str, np.ndarray] | None:
    """`residue` の C 末端側に置く NME の重原子。置けなければ None。

    N は**本来の次残基の N と同じ sp2 位置**に置く（O の二面角から 180 度回す）。
    CH3 はトランスアミドで決まるので、向きの自由度は無い。
    """
    try:
        n, ca, c, o = (residue.atoms[name] for name in ("N", "CA", "C", "O"))
    except KeyError:
        return None
    try:
        amide = place_atom(n, ca, c, NME_N_BOND, NME_N_ANGLE, dihedral(n, ca, c, o) + 180.0)
        methyl = place_atom(ca, c, amide, NME_CH3_BOND, NME_CH3_ANGLE, 180.0)
    except ValueError:
        return None
    return {"N": amide, "CH3": methyl}


def ace_atoms(residue: SourceResidue, torsion_deg: float) -> dict[str, np.ndarray] | None:
    """`residue` の N 末端側に置く ACE の重原子。置けなければ None。

    `torsion_deg` は下流残基の φ に相当する向き（未観測なので候補から選ぶ）。
    O と CH3 はトランスペプチドの平面で決まる。
    """
    try:
        n, ca, c = (residue.atoms[name] for name in ("N", "CA", "C"))
    except KeyError:
        return None
    try:
        carbonyl = place_atom(c, ca, n, ACE_C_BOND, ACE_C_ANGLE, torsion_deg)
        methyl = place_atom(ca, n, carbonyl, ACE_CH3_BOND, ACE_CH3_ANGLE, 180.0)
        oxygen = place_atom(ca, n, carbonyl, ACE_O_BOND, ACE_O_ANGLE, 0.0)
    except ValueError:
        return None
    return {"CH3": methyl, "C": carbonyl, "O": oxygen}


def _min_distance(points: np.ndarray, others: np.ndarray) -> float:
    """2 つの点群の最短距離。どちらかが空なら無限。"""
    if points.size == 0 or others.size == 0:
        return math.inf
    diff = np.asarray(points)[:, None, :] - np.asarray(others)[None, :, :]
    return float(np.sqrt((diff * diff).sum(axis=-1)).min())


def _format_atom(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    seq: int,
    position: np.ndarray,
    element: str,
) -> str:
    """ATOM 行を桁で組む（13-16 原子名、18-20 残基名、23-26 残基番号、31-54 座標）。"""
    spelled = f" {name:<3s}" if len(name) < 4 else name
    return (
        f"ATOM  {serial:5d} {spelled} {resname:>3s} {chain:1s}{seq:4d}    "
        f"{position[0]:8.3f}{position[1]:8.3f}{position[2]:8.3f}"
        f"  1.00  0.00          {element:>2s}\n"
    )


def _free_sequence_numbers(
    residues: Sequence[SourceResidue], chain: str, how_many: int
) -> list[int]:
    """`chain` で未使用の残基番号。**入力に実在する番号とは必ず違う。**

    `frame/inputframe.py` は `(鎖, 番号, 挿入コード, 原子名)` で引くので、
    衝突するとキャップの座標が入力の原子に当たる。
    """
    used = {item.seq for item in residues if item.chain == chain}
    candidate = (max(used) if used else 0) + 1
    picked: list[int] = []
    while len(picked) < how_many and candidate < MAX_CAP_SEQUENCE:
        if candidate not in used:
            picked.append(candidate)
        candidate += 1
    return picked


def condition_pdb(
    pdb_path: str | Path,
    config: Config,
    *,
    site_chains: Sequence[str] = (),
    site_points: Sequence[Sequence[float]] = (),
    cofactor_resnames: Sequence[str] = (),
) -> Conditioned:
    """PDBFixer に渡すテキストを作る。

    `site_chains` / `site_points` は「結合部位がどこか」を示す基準で、切断端を
    中性キャップにするかどうかの判定にだけ使う。PPI ではリガンドの鎖、低分子では
    ドッキングボックスの中心を渡す。**同じ入力に対しては、どの入口からでも同じ
    基準を渡すこと**（片方だけだとトポロジが黙って違うものになる）。
    """
    lines = Path(pdb_path).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    residues, n_models = parse_residues(lines)
    keepable = keepable_residue_names(config, cofactor_resnames)

    removed: dict[str, int] = {}
    kept: list[SourceResidue] = []
    for residue in residues:
        if residue.name in keepable:
            kept.append(residue)
        else:
            removed[residue.name] = removed.get(residue.name, 0) + 1

    site = [np.asarray(point, dtype=float).reshape(3) for point in site_points]
    wanted = {chain.strip() for chain in site_chains if chain.strip()}
    for residue in kept:
        if residue.chain.strip() in wanted:
            site.extend(residue.heavy())
    site_array = np.asarray(site, dtype=float) if site else np.zeros((0, 3))

    #: 既に置いたキャップの重原子。次のキャップの衝突判定に入れる。
    placed: list[np.ndarray] = []
    breaks: list[ChainBreak] = []
    caps_after: dict[int, dict[str, np.ndarray]] = {}
    caps_before: dict[int, dict[str, np.ndarray]] = {}
    split_after: set[int] = set()

    for left_index, right_index, distance in find_chain_breaks(kept, config.prep.chain_break_a):
        left, right = kept[left_index], kept[right_index]
        split_after.add(left_index)
        site_distance = _min_distance(np.concatenate([left.heavy(), right.heavy()]), site_array)
        clearance: float | None = None
        if site_array.size == 0:
            treatment, reason = "charged_termini", "site_reference_absent"
        elif site_distance > config.prep.cap_breaks_within_a:
            treatment, reason = "charged_termini", "break_far_from_site"
        else:
            treatment, reason, clearance = _try_caps(
                kept, left_index, right_index, placed, caps_after, caps_before
            )
        breaks.append(
            ChainBreak(
                chain=left.chain,
                upstream=left.label,
                downstream=right.label,
                distance_a=distance,
                site_distance_a=None if site_array.size == 0 else site_distance,
                treatment=treatment,
                reason=reason,
                cap_clearance_a=clearance,
            )
        )

    text, caps_added = _emit(lines, kept, residues, split_after, caps_after, caps_before)
    return Conditioned(
        text=text,
        breaks=tuple(breaks),
        removed=removed,
        caps_kept=tuple(item.label for item in kept if item.name in CAP_RESIDUES),
        caps_added=tuple(caps_added),
        n_models=n_models,
    )


def _try_caps(
    kept: Sequence[SourceResidue],
    left_index: int,
    right_index: int,
    placed: list[np.ndarray],
    caps_after: dict[int, dict[str, np.ndarray]],
    caps_before: dict[int, dict[str, np.ndarray]],
) -> tuple[str, str, float | None]:
    """中性キャップを置けるか試す。置けたら記録して `neutral_caps` を返す。

    **キャップが結合する残基自身は衝突の相手から外す。** NME の N は上流残基の
    C から 1.33 Å の位置（本来の次残基の N の位置）に置くので、自分の結合相手を
    衝突と数えると必ず「置けない」になる（実測で 7RGP の界面近傍の切断が
    そうなった）。外すのは**その残基だけ**で、他の原子との重なりは引き続き見る。
    """
    left, right = kept[left_index], kept[right_index]
    nme = nme_atoms(left)
    ace_candidates = [ace_atoms(right, float(torsion)) for torsion in ACE_TORSIONS]
    if nme is None or any(item is None for item in ace_candidates):
        return "charged_termini", "cap_fallback_backbone_incomplete", None

    def others(skip: int) -> np.ndarray:
        blocks = [item.heavy() for index, item in enumerate(kept) if index != skip]
        return np.concatenate([*blocks, *placed]) if blocks else np.zeros((0, 3))

    nme_clearance = _min_distance(np.asarray(list(nme.values())), others(left_index))
    if nme_clearance < CAP_CLASH_A:
        return "charged_termini", "cap_fallback_clash", nme_clearance

    ace_others = others(right_index)
    best, best_clearance = None, -math.inf
    for candidate in ace_candidates:
        assert candidate is not None
        clearance = _min_distance(np.asarray(list(candidate.values())), ace_others)
        if clearance > best_clearance:
            best, best_clearance = candidate, clearance
    clearance = min(nme_clearance, best_clearance)
    if best is None or best_clearance < CAP_CLASH_A:
        return "charged_termini", "cap_fallback_clash", clearance

    caps_after[left_index] = nme
    caps_before[right_index] = best
    placed.append(np.asarray(list(nme.values())))
    placed.append(np.asarray(list(best.values())))
    return "neutral_caps", "break_near_site", clearance


def _emit(
    lines: Sequence[str],
    kept: Sequence[SourceResidue],
    all_residues: Sequence[SourceResidue],
    split_after: set[int],
    caps_after: dict[int, dict[str, np.ndarray]],
    caps_before: dict[int, dict[str, np.ndarray]],
) -> tuple[str, list[str]]:
    """整形したテキストと、置いたキャップのラベル。

    原子の通し番号は 1 から振り直す（番号を参照するレコードは落としてある）。
    """
    header = [
        line for line in lines if line[:6].strip() and not line.startswith(_COORDINATE_RECORDS)
    ]

    wanted: dict[str, int] = {}
    for index in [*caps_after, *caps_before]:
        chain = kept[index].chain
        wanted[chain] = wanted.get(chain, 0) + 1
    pools = {
        chain: _free_sequence_numbers(all_residues, chain, count) for chain, count in wanted.items()
    }

    body: list[str] = []
    added: list[str] = []
    serial = 0

    def emit_cap(resname: str, chain: str, atoms: dict[str, np.ndarray]) -> None:
        nonlocal serial
        pool = pools.get(chain) or []
        seq = pool.pop(0) if pool else MAX_CAP_SEQUENCE
        for name, position in atoms.items():
            serial += 1
            body.append(_format_atom(serial, name, resname, chain, seq, position, name[0]))
        added.append(f"{chain}:{resname}{seq}")

    for index, residue in enumerate(kept):
        if index in caps_before:
            emit_cap("ACE", residue.chain, caps_before[index])
        for position in residue.lines:
            serial += 1
            body.append(f"{lines[position][:6]}{serial:5d}{lines[position][11:]}")
        if index in caps_after:
            emit_cap("NME", residue.chain, caps_after[index])
        if index in split_after:
            body.append("TER\n")

    return "".join([*header, *body, "END\n"]), added


__all__ = [
    "ACE_TORSIONS",
    "CAP_CLASH_A",
    "CAP_RESIDUES",
    "ChainBreak",
    "Conditioned",
    "SourceResidue",
    "ace_atoms",
    "condition_pdb",
    "dihedral",
    "find_chain_breaks",
    "keepable_residue_names",
    "nme_atoms",
    "parse_residues",
    "place_atom",
]
