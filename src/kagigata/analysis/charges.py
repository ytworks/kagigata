"""イオン化する側鎖に形式電荷を付ける。**塩橋が検出できるかどうかを決める。**

## なぜ要るか（実測）

解析は軌道のトポロジ（PDB）から RDKit に分子を作らせる。PDB は形式電荷を持たない
ので、RDKit は価を満たすために**暗黙の水素を足す**。実測:

    ASP189 CG   結合 [CB single, OD1 double, OD2 single]
    ASP189 OD1  電荷 0、明示 H 0、暗黙 H 0
    ASP189 OD2  電荷 0、明示 H 0、**暗黙 H 1**   ← RDKit が足した

つまり pH 7.4 でカルボキシラート（−1）であるべき側鎖が、**中性のカルボン酸**として
復元される。ProLIF の `Anionic` / `Cationic` は形式電荷（と共鳴形の SMARTS）を見るので、
**塩橋が原理的に検出されない**。実測でトリプシン–ベンザミジンの Asp189 が
`HBDonor` としてしか出なかった（本来は S1 の塩橋）。

## 何を根拠に電荷を決めるか

**明示的な水素の数が真を語る。** 構造は PDBFixer が `prep.ph`（既定 7.4）で
プロトン化したものなので、「カルボキシラートに H が無い」は観測であって欠落では
ない。したがって:

- カルボキシル酸素に**明示的な H が無ければ** −1（暗黙の H を禁じる）
- アンモニウム・グアニジニウム・プロトン化ヒスチジンは RDKit が価から +1 を
  推論する（実測で LYS NZ は H 3 本から +1 になっていた）。念のため同じ規則で
  確かめる

**プロトン化状態は結果ではなく仮定である**（`docs/protocol.md`）。ここで推定を
足すのではなく、調製が決めた状態を**失わないようにする**のが役目である。
"""

from __future__ import annotations

from typing import Any

#: 負に帯電する側鎖の酸素。(残基名, 原子名) → これらに明示 H が無ければ −1。
#:
#: 同じ残基の 2 つの酸素は共鳴等価なので、**どちらか一方**に電荷を置く
#: （両方に置くと −2 になる）。二重結合を持つ側ではなく単結合側に置く。
CARBOXYLATE_OXYGENS: dict[str, tuple[str, ...]] = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
    # C 末端。`OXT` は PDBFixer が付ける。
    "": ("OXT",),
}

#: 正に帯電する側鎖の窒素。RDKit が価から推論するが、確認に使う。
CATIONIC_NITROGENS: dict[str, tuple[str, ...]] = {
    "LYS": ("NZ",),
    "ARG": ("NE", "NH1", "NH2"),
    "HIS": ("ND1", "NE2"),
    "HIP": ("ND1", "NE2"),
}


def _explicit_hydrogens(atom: Any) -> int:
    return sum(1 for neighbour in atom.GetNeighbors() if neighbour.GetSymbol() == "H")


def fix_formal_charges(molecule: Any) -> dict[str, int]:
    """イオン化する側鎖に形式電荷を付ける。付けた数を返す。

    **その場で書き換える。** 返すのは記録用の集計で、provenance に入れる。
    """
    from rdkit import Chem

    assigned = {"carboxylate": 0, "already_charged": 0}

    # 残基ごとに、カルボキシル酸素をまとめて見る。
    by_residue: dict[tuple[str, int, str], list[Any]] = {}
    for atom in molecule.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is None or atom.GetSymbol() != "O":
            continue
        name = info.GetName().strip().upper()
        residue = info.GetResidueName().strip().upper()
        wanted = set(CARBOXYLATE_OXYGENS.get(residue, ())) | set(CARBOXYLATE_OXYGENS[""])
        if name in wanted:
            key = (info.GetChainId() or "A", info.GetResidueNumber(), residue)
            by_residue.setdefault(key, []).append(atom)

    for oxygens in by_residue.values():
        if any(atom.GetFormalCharge() != 0 for atom in oxygens):
            assigned["already_charged"] += 1
            continue
        # 明示的な H を持つ酸素があれば、そこはプロトン化されている（中性の酸）。
        if any(_explicit_hydrogens(atom) > 0 for atom in oxygens):
            continue
        # **単結合側に −1 を置く。** 二重結合側に置くと価が合わない。
        single = [
            atom
            for atom in oxygens
            if all(str(bond.GetBondType()) == "SINGLE" for bond in atom.GetBonds())
        ]
        target = single[0] if single else oxygens[0]
        target.SetFormalCharge(-1)
        # **暗黙の水素を禁じる。** これを忘れると RDKit が H を足し直して
        # 価が合わなくなる（これが元の症状の原因そのもの）。
        target.SetNoImplicit(True)
        target.SetNumExplicitHs(0)
        assigned["carboxylate"] += 1

    if assigned["carboxylate"]:
        Chem.SanitizeMol(molecule)
    return assigned


def charge_summary(molecule: Any) -> dict[str, Any]:
    """電荷の集計。provenance に入れる。"""
    from rdkit import Chem

    positive = sum(1 for atom in molecule.GetAtoms() if atom.GetFormalCharge() > 0)
    negative = sum(1 for atom in molecule.GetAtoms() if atom.GetFormalCharge() < 0)
    return {
        "net_formal_charge": int(Chem.GetFormalCharge(molecule)),
        "n_positive_atoms": positive,
        "n_negative_atoms": negative,
        "note": (
            "明示的な水素の数から決めた。構造は prep.ph でプロトン化されているので、"
            "カルボキシラートに H が無いのは観測であって欠落ではない"
        ),
    }


__all__ = [
    "CARBOXYLATE_OXYGENS",
    "CATIONIC_NITROGENS",
    "charge_summary",
    "fix_formal_charges",
]
