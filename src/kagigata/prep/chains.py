"""どの鎖がリガンドで、どの鎖が受容体か。**自動判定はしない。**

どちらをリガンドと見るかは科学的な判断である。構造から推測して外すと
「なぜか結果が変わる」という最悪の形で間違えるので、入力が指定し、ここは
**指定を調製後のトポロジに突き合わせるだけ**にする。既定は 1 つだけ置く
（受容体 = 「リガンド以外の全鎖」）。

**なぜ `prep/` に在るか。** これを使う頭部が 4 つある（低分子、PPI、
スナップショットの 2 形）。`stages/*` は互いを import しない規約なので
（`scripts/check_layering.py` の `NO_SIBLING_IMPORTS`）、共有する部品は 1 つ下の
層に置く。

`prep/ligand_topology.py` と分けてあるのは関心が違うから。あちらは
「配位子をトポロジにどう足すか」（鎖 ID・残基名・原子名の規約）で、
こちらは「どの鎖がどちら側か」である。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..errors import ErrorCode, KagigataError
from ..frame.subset import excluded_from_trajectory


class ChainResolutionError(KagigataError):
    """鎖の指定を調製後の構造に突き合わせられない。"""


def chains_present(
    topology: Any, *, retained_metals: frozenset[int] = frozenset()
) -> tuple[str, ...]:
    """調製後トポロジにある鎖 ID（出現順、重複なし）。

    **空の鎖 ID は `A` と読む。** PDB の桁が空のときの既定であり、解析側
    （`frame/inputframe.py`）と同じ規則にしておかないと、鎖欄が空の単鎖 PDB で
    片方だけが `A` を名乗って突き合わせが外れる。
    """
    return tuple(
        dict.fromkeys(
            str(chain.id or "").strip() or "A"
            for chain in topology.chains()
            if not hasattr(chain, "residues")
            or any(
                not excluded_from_trajectory(residue.name)
                or (
                    retained_metals
                    and any(atom.index in retained_metals for atom in residue.atoms())
                )
                for residue in chain.residues()
            )
        )
    )


def chain_atom_indices(
    topology: Any, chains: tuple[str, ...], *, retained_metals: frozenset[int] = frozenset()
) -> np.ndarray:
    """指定した鎖の原子番号（調製後トポロジでの番号）。"""
    wanted = {chain.strip() for chain in chains}
    return np.array(
        [
            atom.index
            for atom in topology.atoms()
            if (str(atom.residue.chain.id or "").strip() or "A") in wanted
            and (atom.index in retained_metals or not excluded_from_trajectory(atom.residue.name))
        ],
        dtype=int,
    )


def receptor_chains_of(
    wanted: tuple[str, ...],
    topology: Any,
    *,
    ligand_chain_id: str,
    retained_metals: frozenset[int] = frozenset(),
) -> tuple[str, ...]:
    """受容体側の鎖。`wanted` が空なら**配位子の鎖以外の全鎖**。

    低分子の形（配位子を `ligand_chain_id` の鎖として足した構造）で使う。

    空のまま下流に渡してはいけない。解析は鎖で分子を切り出すので、空だと
    受容体側のテンプレートが作れない（実測で、解析のずっと先で
    `'NoneType' object has no attribute 'GetNumAtoms'` になった）。
    """
    present = chains_present(topology, retained_metals=retained_metals)
    if wanted:
        asked = tuple(chain.strip() for chain in wanted)
        missing = [chain for chain in asked if chain not in present]
        if missing:
            raise ChainResolutionError(
                ErrorCode.INVALID_CHAINS,
                f"指定された鎖 {', '.join(missing)} が調製後の構造に無い"
                f"（ある鎖: {', '.join(present)}）",
                "入力 PDB の鎖 ID を確かめること",
            )
        return asked
    receptor = tuple(chain for chain in present if chain != ligand_chain_id)
    if not receptor:
        raise ChainResolutionError(
            ErrorCode.INVALID_CHAINS,
            f"受容体側の鎖が無い（ある鎖: {', '.join(present)}）",
            "入力 PDB にタンパク質の鎖があるか確かめること",
        )
    return receptor


def resolve_complex_chains(
    topology: Any,
    ligand_chains: tuple[str, ...],
    receptor_chains: tuple[str, ...],
    *,
    retained_metals: frozenset[int] = frozenset(),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(リガンド鎖, 受容体鎖) を決める。複合体がそのまま入力である形で使う。

    `receptor_chains` が空なら「リガンド以外の全鎖」。**水と脂質は入らない**
    （調製で水は落としており、脂質は膜オプションのときだけ現れる）。
    """
    present = chains_present(topology, retained_metals=retained_metals)
    ligand = tuple(chain.strip() for chain in ligand_chains)

    missing = [chain for chain in ligand if chain not in present]
    if missing:
        raise ChainResolutionError(
            ErrorCode.INVALID_CHAINS,
            f"LIGAND_CHAINS の鎖 {', '.join(missing)} が調製後の構造に無い"
            f"（ある鎖: {', '.join(present)}）",
            "入力 PDB の鎖 ID を確かめること。調製で水や補因子が落ちている場合、"
            "その鎖はここに現れない",
        )

    receptor = (
        tuple(chain.strip() for chain in receptor_chains)
        if receptor_chains
        else tuple(chain for chain in present if chain not in set(ligand))
    )
    if not receptor:
        raise ChainResolutionError(
            ErrorCode.INVALID_CHAINS,
            f"受容体側の鎖が無い（リガンド {', '.join(ligand)}、ある鎖 {', '.join(present)}）",
            "LIGAND_CHAINS が全鎖を指していないか確かめること。PPI には相互作用する相手が要る",
        )
    missing = [chain for chain in receptor if chain not in present]
    if missing:
        raise ChainResolutionError(
            ErrorCode.INVALID_CHAINS,
            f"RECEPTOR_CHAINS の鎖 {', '.join(missing)} が調製後の構造に無い",
            "鎖 ID と、保持する補因子の COFACTOR 指定を確かめること",
        )
    overlap = set(ligand) & set(receptor)
    if overlap:
        raise ChainResolutionError(
            ErrorCode.INVALID_CHAINS,
            f"鎖 {', '.join(sorted(overlap))} がリガンドと受容体の両方に入っている",
            "LIGAND_CHAINS と RECEPTOR_CHAINS が重ならないようにすること",
        )
    return ligand, receptor


__all__ = [
    "ChainResolutionError",
    "chain_atom_indices",
    "chains_present",
    "receptor_chains_of",
    "resolve_complex_chains",
]
