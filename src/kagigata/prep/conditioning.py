"""入力 PDB を PDBFixer に渡す前に整える。

**なぜ要るか。実測で踏んだ 2 つの誤りがここで消える。**

1. **未観測の欠損に力場がペプチド結合を捏造する（無言）。** OpenMM の
   `createStandardBonds` は同じ鎖の連続残基を**距離を見ずに**繋ぐ。実測
   （`tests/data/complex_touching.pdb` の鎖 B から残基 10–13 を落としたもの）:
   `B9.C–B14.N` は 6.22 Å 離れているのに結合が張られ、初期 PE 6.39e+04 kJ/mol、
   **最小化すると 1.34 Å まで引き寄せられる**。それでも `createSystem` は
   **成功し**、エラーは一度も出ない。つまり折りたたみが縫い合わされた状態で
   MD が走る。切断点に `TER` を入れると結合は張られず、同じ最小化のあとも
   2.88 Å で開いたままになる。
   実在の cryo-EM 構造では 1 構造に 1〜3 件あり、欠損は 9.6–14.6 Å に達する。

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

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from ..config.schema import Config
from ..inputs.structure import (
    CAP_RESIDUES,
    SourceResidue,
    find_chain_breaks,
    keepable_residue_names,
    parse_residues,
    terminated_residue_indices,
)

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

    #: 判定に使った閾値。**系の使い回しの照合に要る** — 変えれば鎖を分ける場所も
    #: 切断端の処置も変わるので、同じ設定で計算したことにならない。
    thresholds: dict[str, float] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        return {
            "thresholds": dict(self.thresholds),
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
    normal = np.cross(b - a, bc_hat)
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


def _serial_field(serial: int) -> str:
    """通し番号の 5 桁（7-11 桁目）。

    **桁をあふれさせてはいけない。** 6 桁になると以降の列が全部ずれ、座標が
    別の桁から読まれる（黙って壊れる形）。PDB の 99,999 を超える入力では
    番号を巡回させる — CONECT を落としてあるので番号は参照されない。
    """
    return f"{serial % 100000:5d}"


def _format_atom(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    seq: int,
    position: np.ndarray,
    element: str,
) -> str:
    """ATOM 行を桁で組む（13-16 原子名、18-20 残基名、23-26 残基番号、31-54 座標）。

    **キャップ専用。** 原子名は 1 文字元素（N / C / O）だけを想定して 14 桁目から
    置く。2 文字元素（CL・ZN）は 13 桁目からでなければならないので、ここで
    組んではいけない。
    """
    spelled = f" {name:<3s}" if len(name) < 4 else name
    return (
        f"ATOM  {_serial_field(serial)} {spelled} {resname:>3s} {chain:1s}{seq:4d}    "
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
    keepable = keepable_residue_names(config.prep.keep_waters, cofactor_resnames)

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

    # **入力の `TER` を鎖境界として引き継ぐ。** `TER` は wwPDB の仕様で
    # 「ここで鎖が終わる」の明示であり、**距離では分からない**（境界の前後が
    # 通常のペプチド結合の距離に置かれていても別の鎖である）。
    #
    # レビュー指摘: 以前は `_COORDINATE_RECORDS` で `TER` を落とし、距離で
    # 検出した切断点にだけ書き直していた。実測 — 鎖 A の途中に `TER` を置いた
    # 入力（境界の C–N は 1.33 Å）で、整形後の `TER` が 0 本になり、
    # **PDBFixer が 2.C–3.N を結合して鎖が 1 本になった**。この PR が直した
    # 欠陥 1（未観測の欠損にペプチド結合を捏造する）と同じ形である。
    #
    # 添字は `residues`（落とす前）の並びなので、`kept` の並びに写し直す。
    kept_position = {id(residue): index for index, residue in enumerate(kept)}
    declared: list[tuple[int, int]] = []
    for index in sorted(terminated_residue_indices(lines, residues)):
        left_index = kept_position.get(id(residues[index]))
        if left_index is None or left_index + 1 >= len(kept):
            continue  # 落とした残基、または最後の残基（鎖の自然な末端）
        if kept[left_index].chain != kept[left_index + 1].chain:
            continue  # 鎖 ID が変わる = ふつうの末端。OpenMM が鎖を分ける
        declared.append((left_index, left_index + 1))

    found = [
        (left, right, distance)
        for left, right, distance in find_chain_breaks(kept, config.prep.chain_break_a)
    ]
    # 距離で見つけた切断と、入力が宣言した境界を合わせる（重複は距離側を採る）。
    by_distance = {left for left, _right, _distance in found}
    for left_index, right_index in declared:
        if left_index in by_distance:
            continue
        carbon = kept[left_index].atoms.get("C")
        nitrogen = kept[right_index].atoms.get("N")
        distance = (
            float(np.linalg.norm(carbon - nitrogen))
            if carbon is not None and nitrogen is not None
            else float("nan")
        )
        found.append((left_index, right_index, distance))
    found.sort(key=lambda item: item[0])

    for left_index, right_index, distance in found:
        left, right = kept[left_index], kept[right_index]
        declared_here = left_index not in by_distance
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
                # **どちらが見つけたかを言う。** 距離で見つけた切断と、入力の
                # `TER` が宣言した境界は別物で、後者は距離が正常でも境界である。
                reason=f"{reason}+declared_ter" if declared_here else reason,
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
        thresholds={
            "chain_break_a": float(config.prep.chain_break_a),
            "cap_breaks_within_a": float(config.prep.cap_breaks_within_a),
        },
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

    原子の通し番号は 1 から振り直し、**`CONECT` は新しい番号に書き直して残す**。

    レビュー指摘: 以前は `CONECT` を落としていた（「番号を参照するレコードは
    残せない」）。だが **OpenMM は `CONECT` を読んで結合を張る**（実測: SG 同士を
    7.9 Å に置いても `CONECT` があれば結合が立つ。自動の S–S 判定は約 2.5 Å まで）。
    落とすと、**両方の原子が残っているのに入力が宣言した結合が失われる**。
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

    #: 入力の通し番号 → 書き出した通し番号。`CONECT` を書き直すのに使う。
    renumbered: dict[int, int] = {}

    for index, residue in enumerate(kept):
        if index in caps_before:
            emit_cap("ACE", residue.chain, caps_before[index])
        for position in residue.lines:
            serial += 1
            # 通し番号が読めない行は `CONECT` から引けない（無視する）。
            with contextlib.suppress(ValueError):
                renumbered[int(lines[position][6:11])] = serial
            body.append(f"{lines[position][:6]}{_serial_field(serial)}{lines[position][11:]}")
        if index in caps_after:
            emit_cap("NME", residue.chain, caps_after[index])
        if index in split_after:
            body.append("TER\n")

    return "".join([*header, *body, *_conect_lines(lines, renumbered), "END\n"]), added


#: `CONECT` が原子の通し番号を置く桁（1 始まりで 7-11, 12-16, 17-21, 22-26, 27-31）。
_CONECT_FIELDS: Final[tuple[tuple[int, int], ...]] = (
    (6, 11),
    (11, 16),
    (16, 21),
    (21, 26),
    (26, 31),
)


def _conect_lines(lines: Sequence[str], renumbered: dict[int, int]) -> list[str]:
    """入力の `CONECT` を新しい通し番号で書き直す。

    **残った原子の分だけ残す。** 片方が落ちた結合は書けない（番号が無い）。
    相手が 1 つも残らなかった行は出さない。先頭モデルだけを見る
    （`parse_residues` と同じ）。
    """
    out: list[str] = []
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("CONECT"):
            continue
        mapped: list[int] = []
        for start, stop in _CONECT_FIELDS:
            field = line[start:stop].strip()
            if not field:
                continue
            try:
                serial = int(field)
            except ValueError:
                continue
            new = renumbered.get(serial)
            if new is not None:
                mapped.append(new)
        # 1 つ目は結合の起点。起点と相手が 1 つ以上残っていなければ書けない。
        if len(mapped) < 2:
            continue
        fields = "".join(f"{value:5d}" for value in mapped[:5])
        out.append(f"CONECT{fields}\n")
    return out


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
