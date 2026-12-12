"""軌道を ProLIF に渡せる分子にする。**MDAnalysis の結合次数推測を使わない。**

ここは設計を一度変えた箇所で、理由を残しておく価値がある。

当初は ProLIF の `fp.run(traj, lig_ag, prot_ag)` に MDAnalysis の AtomGroup を
渡していた。これは ProLIF の標準的な使い方だが、**MDAnalysis の結合次数推測が実在の
タンパク質で破綻する**。試した 3 本の鎖のうち 2 本が `KeyError: 4`（四重結合を
作ろうとする）で落ちた:

    1CRN 鎖 A              推測 OK
    4INS（インスリン）鎖 A  推測 OK
    4INS 鎖 B              失敗
    1BRS（バルナーゼ）鎖 A  推測 OK
    1BRS 鎖 D              失敗

構造固有の癖ではなく系統的な制約なので、**実 PPI では必ず踏む**。

代わりに RDKit に PDB を読ませる。`proximityBonding=True` にすると残基テンプレートと
距離から結合次数が入り、実測で芳香 52 原子・二重結合 62 本という正しい化学になった。
MDAnalysis は**座標を読むためだけ**に使う。

**CONECT を書いてはいけない。** 書くと RDKit のテンプレートと衝突して、水素に
3 本の結合が付く（`Explicit valence for atom H, 3`）。これも実測で踏んだ。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..frame.subset import prep_bonds
from .charges import fix_formal_charges


@dataclass
class ChainTemplate:
    """1 つの鎖の RDKit 分子と、元のトポロジでの原子番号。

    `parent_indices` を持つのが要点。ProLIF が返す番号はこの部分分子の中の番号なので、
    元のトポロジに戻すために写像が要る。
    """

    chain: str
    molecule: Any
    #: この部分分子の原子 i が、元のトポロジの何番か。
    parent_indices: np.ndarray
    n_residues: int = 0
    #: **鎖をまたぐ共有結合を切られた原子**（元のトポロジの番号）。
    #:
    #: 切られた側は結合相手を 1 つ失った形で残るので、**配位数に依存する化学
    #: フィーチャが偽に成立する**。実測（インスリン A+B の鎖間ジスルフィド）—
    #: 分割前の分子で硫黄に当たるフィーチャは **0 件**なのに、鎖ごとに切ると
    #: 切られた 4 本の硫黄に `ZnBinder1`（`[S;D1]-[#6]`）が当たる（degree 1 ＋
    #: 不対電子 1 個）。鎖内のジスルフィド（degree 2）は正しく 1 件も当たらない。
    #: つまり**鎖をまたぐかどうかだけでフィーチャが生えていた。**
    severed_atoms: frozenset[int] = frozenset()

    def with_coordinates(self, coordinates: np.ndarray) -> Any:
        """元のトポロジの全原子座標から、この鎖の配座を差し替えた分子を返す。"""
        from rdkit.Chem import Conformer

        molecule = self.molecule
        conformer = Conformer(molecule.GetNumAtoms())
        chosen = coordinates[self.parent_indices]
        for index in range(molecule.GetNumAtoms()):
            conformer.SetAtomPosition(index, chosen[index].tolist())
        copy = type(molecule)(molecule)
        copy.RemoveAllConformers()
        copy.AddConformer(conformer, assignId=True)
        return copy


@dataclass
class TopologyTemplates:
    """トポロジから作った鎖ごとのテンプレート。**1 回だけ作って使い回す。**

    フレームごとに作り直すと、結合次数や芳香性の割り当てが揺れることがあり、
    **1 つの相互作用が 2 つの型ラベルに割れる**。
    """

    by_chain: dict[str, ChainTemplate] = field(default_factory=dict)
    n_atoms: int = 0
    note: str = ""
    #: 鎖ごとに付けた形式電荷の集計。provenance に入れる。
    charges: dict[str, dict[str, int]] = field(default_factory=dict)
    #: 鎖ごとの残基名（重複を除いた集合）。**脂質の鎖を見つけるのに要る。**
    resnames_by_chain: dict[str, frozenset[str]] = field(default_factory=dict)

    def lipid_chains(self) -> tuple[str, ...]:
        """脂質残基を含む鎖。

        **膜を組んだあとの鎖は、調製時の鎖の一覧に入っていない。** 受容体の鎖は
        `prepare_protein` のトポロジから決めるが、膜は `build_system` が**その
        あとで**足す。だから脂質は相互作用の相手側に一度も入っていなかった
        （`membrane.exclude_lipid_interactions=false` にしても POP の行が出ない。
        レビュー指摘 E）。軌道には残っているので、ここで見つけられる。
        """
        from ..prep.membrane import is_lipid

        return tuple(
            sorted(
                chain
                for chain, resnames in self.resnames_by_chain.items()
                if any(is_lipid(name) for name in resnames)
            )
        )

    def group(self, chains: tuple[str, ...]) -> ChainTemplate:
        """複数の鎖をまとめて 1 つのテンプレートにする（PPI のリガンド側など）。"""
        if not chains:
            # **黙って molecule=None を返してはいけない。** 一度そうなっていて、
            # 低分子経路で受容体の鎖が空のまま渡り、解析のずっと先で
            # `'NoneType' object has no attribute 'GetNumAtoms'` になった。
            # 鎖の決定は呼び出し側の責任なので、ここで名指しして落ちる。
            raise ValueError(
                "鎖が 1 つも指定されていない（ある鎖: "
                f"{', '.join(sorted(self.by_chain)) or 'なし'}）"
            )
        missing = [chain for chain in chains if chain not in self.by_chain]
        if missing:
            raise ValueError(
                f"鎖 {', '.join(missing)} がトポロジに無い"
                f"（ある鎖: {', '.join(sorted(self.by_chain))}）"
            )
        if len(chains) == 1:
            return self.by_chain[chains[0]]
        from rdkit import Chem

        combined: Any = None
        indices: list[int] = []
        for chain in chains:
            template = self.by_chain[chain]
            combined = (
                template.molecule
                if combined is None
                else Chem.CombineMols(combined, template.molecule)
            )
            indices.extend(template.parent_indices.tolist())
        return ChainTemplate(
            chain="+".join(chains),
            molecule=combined,
            parent_indices=np.array(indices, dtype=int),
            n_residues=sum(self.by_chain[chain].n_residues for chain in chains),
            # **まとめても結合は戻らない**（`CombineMols` は結合を足さない）ので、
            # 切られた原子は切られたままである。番号は元のトポロジのものなので
            # 付け替えも要らない。
            severed_atoms=frozenset().union(
                *(self.by_chain[chain].severed_atoms for chain in chains)
            ),
        )


def load_templates(topology_pdb: str | Path) -> TopologyTemplates:
    """トポロジ PDB から鎖ごとの RDKit 分子を作る。

    **`proximityBonding=True` で読む。** 残基テンプレートと距離から結合次数が入る。
    `False` だと結合が 0 本になり、ProLIF が残基の断片化として止まる（実測）。
    """
    from rdkit import Chem, RDLogger

    # RDKit は PDB の細かな不備を標準エラー出力に直接書く。こちらの構造化エラーと
    # 混ざると機械可読性が壊れるので黙らせる。
    RDLogger.DisableLog("rdApp.*")

    # **調製時の結合を隣から読む**（`subset_atoms.json` の `prep_bonds`）。
    #
    # `proximityBonding=True` は距離から結合を推定するので、調製が補った原子の
    # 位置が悪いと**在りもしない結合が生える**（レビュー指摘 4 巡目 [P1]。実測:
    # MDM2–p53 で PDBFixer が足した A:VAL109 の OXT が CA から 1.827 Å に置かれ、
    # CA–OXT が結合と推定されて **CA の価が 5**（N・HA・C・CB・OXT）になり、
    # 価の検査で解析が止まった。MD 経路では最小化で OXT が動くので起きない —
    # **最小化しないスナップショットだけが踏む**）。
    #
    # 逆に**取りこぼしもする**（実測: GLP-1R の R:TYR101 の CB–HB2 が抜けて
    # 水素が孤立し、ProLIF が `FragmentedResidueError` で止まった）。
    #
    # CONECT は書けない（残基テンプレートと衝突する。この関数の docstring）。
    # 代わりに調製のトポロジが持つ結合を隣に置いてあるので、**推定をそれに
    # 合わせる**（余った分を落とし、足りない分を足す）。記録が無い古い run では
    # 推定をそのまま使う（従来の挙動）。
    recorded_bonds = prep_bonds(Path(topology_pdb).parent)

    # **先に sanitize しない。** 価の検査は読み込みの中で走るので、余った結合を
    # 落とす前に落ちる。読んでから落として、それから sanitize する。
    whole = Chem.MolFromPDBFile(
        str(topology_pdb), removeHs=False, sanitize=False, proximityBonding=True
    )
    if whole is None:
        raise ValueError(
            f"{topology_pdb} を RDKit で読めない。CONECT 行があると"
            "テンプレートと衝突するので、トポロジには書かないこと"
        )
    whole, dropped, added = _match_recorded_bonds(whole, recorded_bonds)
    repaired = _repair_overfull_nitrogen(whole)
    try:
        Chem.SanitizeMol(whole)
    except Exception as error:  # pragma: no cover - 読めない構造は頭部が先に落ちる
        raise ValueError(
            f"{topology_pdb} を RDKit で読めない（{error}）。"
            "距離から推定した結合が調製の結合と合わない可能性がある"
            f"（調製の記録{'あり' if recorded_bonds is not None else 'なし'}、"
            f"落とした結合 {dropped} 本・足した結合 {added} 本、"
            f"直した窒素 {len(repaired)} 個）"
        ) from error

    by_chain_atoms: dict[str, list[int]] = {}
    resnames: dict[str, set[str]] = {}
    for atom in whole.GetAtoms():
        info = atom.GetPDBResidueInfo()
        chain = (info.GetChainId() if info else "") or "A"
        by_chain_atoms.setdefault(chain, []).append(atom.GetIdx())
        if info is not None:
            resnames.setdefault(chain, set()).add(str(info.GetResidueName()).strip().upper())

    # **鎖をまたぐ共有結合は、切り分ける前に数えておかなければ分からない。**
    # 下の `_submol` が鎖ごとに切るので、そこでは失われている（下記）。
    cross_chain = _cross_chain_partners(whole)

    templates: dict[str, ChainTemplate] = {}
    charges: dict[str, dict[str, int]] = {}
    for chain, atom_indices in by_chain_atoms.items():
        molecule = _submol(whole, atom_indices)
        # **イオン化する側鎖に形式電荷を付ける。** PDB は電荷を持たないので、
        # RDKit が暗黙の水素を足して中性の酸にしてしまう。そのままでは
        # ProLIF の `Anionic` / `Cationic` が成立せず、**塩橋が検出されない**
        # （`analysis/charges.py` に実測の経緯）。
        #
        # 鎖をまたぐ結合で切られた原子は、その規則から外す。切り分けで
        # 結合相手を失っただけなのに「プロトンが無い酸」として読まれる
        # （実測: インスリンの鎖間ジスルフィド 4 本の SG が全部 −1 になった）。
        severed = {
            position: cross_chain[parent]
            for position, parent in enumerate(atom_indices)
            if parent in cross_chain
        }
        charges[chain] = fix_formal_charges(molecule, severed=severed)
        templates[chain] = ChainTemplate(
            chain=chain,
            molecule=molecule,
            parent_indices=np.array(atom_indices, dtype=int),
            n_residues=_count_residues(molecule),
            # 元のトポロジの番号で持つ（`group` でまとめても付け替えが要らない）。
            severed_atoms=frozenset(
                int(parent) for position, parent in enumerate(atom_indices) if position in severed
            ),
        )

    return TopologyTemplates(
        by_chain=templates,
        n_atoms=whole.GetNumAtoms(),
        note=(
            "RDKit が残基テンプレートから結合次数を入れた"
            "（MDAnalysis の推測は実在のタンパク質で破綻するため使わない）。"
            "イオン化する側鎖には明示的な水素の数から形式電荷を付けた"
        ),
        charges=charges,
        resnames_by_chain={chain: frozenset(found) for chain, found in sorted(resnames.items())},
    )


def _match_recorded_bonds(
    whole: Any, recorded: frozenset[tuple[int, int]] | None
) -> tuple[Any, int, int]:
    """推定した結合を調製の記録に**合わせる**。返すのは (分子, 落とした本数, 足した本数)。

    記録が `None`（古い run）なら何もしない。

    **落とすだけでは足りなかった**（レビュー指摘 6 巡目 [P1]）。はじめは
    「調製のトポロジは正しい結合を持っているので、推定が余分に付けたぶんだけが
    問題である」と書いたが、**推定は取りこぼしもする**。実測（GLP-1R–
    チルゼパチド）— `subset_atoms.json` に R:TYR101 の CB–HB2（部分集合番号
    1560–1561、距離 1.246 Å）が記録されているのに距離推定ではこの 1 本が抜け、
    **水素が孤立したまま ProLIF に渡って `FragmentedResidueError`** で解析 0 件に
    なった。その 1 本を戻すだけで 78 行・検索 4 点まで完走する。

    だから両方向に合わせる。**記録が化学の出所**であって、距離の推定はその
    近似にすぎない。足す結合は単結合にする — 調製のトポロジは結合次数を持たない
    ので、次数は読み手のテンプレートが入れたものだけを信じる（足りない 1 本は
    水素や切り詰めの端で、ほぼ単結合である）。
    """
    if recorded is None:
        return whole, 0, 0
    guessed: set[tuple[int, int]] = set()
    for bond in whole.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        guessed.add((left, right) if left < right else (right, left))
    extra = sorted(guessed - recorded)
    # **記録にあって推定に無いものを足す。** 番号は部分集合の中のものなので、
    # 原子数が合わないときは何もしない（記録が別の構造のもの）。
    missing = (
        sorted(recorded - guessed)
        if max((right for _left, right in recorded), default=-1) < whole.GetNumAtoms()
        else []
    )
    if not extra and not missing:
        return whole, 0, 0

    from rdkit import Chem

    editable = Chem.RWMol(whole)
    for left, right in extra:
        editable.RemoveBond(left, right)
    for left, right in missing:
        editable.AddBond(left, right, Chem.BondType.SINGLE)
    return editable.GetMol(), len(extra), len(missing)


def _repair_overfull_nitrogen(whole: Any) -> list[str]:
    """価が 4 なのに電荷 0 の窒素に **+1** を付ける。返すのは直した原子の名前。

    PDB の読み手は残基テンプレートから結合次数と電荷を付けるが、**余分な結合が
    付いていると電荷の付与を外す**ことがある。その結合を落としたあと、次数だけが
    残って電荷が 0 のままになる（レビュー指摘 5 巡目 [P1]。実測: GLP-1R–
    チルゼパチドで R:ARG64・ARG102 の NH2 が CZ への二重結合と水素 2 本を持つのに
    電荷 0 で、`Explicit valence for atom N, 4, is greater than permitted` で
    解析が止まった）。

    **窒素だけに限る。** 価 4 の中性窒素は存在しないので、+1 が唯一の整合する
    答えである（グアニジニウム・アミジニウム・アンモニウム）。他の元素では
    「次数が違う」のか「電荷が違う」のか決められないので触らない
    （`analysis/charges` の「推測せず拒む」と同じ方針）。
    """
    fixed: list[str] = []
    for atom in whole.GetAtoms():
        if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 0:
            continue
        order = sum(int(bond.GetBondTypeAsDouble()) for bond in atom.GetBonds())
        if order != 4:
            continue
        atom.SetFormalCharge(1)
        # **暗黙の水素を禁じる。** 許すと RDKit が 5 本目を足して価が合わなくなる。
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        fixed.append(_atom_label(atom))
    return fixed


def _chain_of(atom: Any) -> str:
    info = atom.GetPDBResidueInfo()
    return (info.GetChainId() if info else "") or "A"


def _atom_label(atom: Any) -> str:
    """`CYS7.B:SG` のような人が読める名前。"""
    info = atom.GetPDBResidueInfo()
    if info is None:
        return f"atom{atom.GetIdx()}"
    return (
        f"{info.GetResidueName().strip()}{info.GetResidueNumber()}"
        f".{_chain_of(atom)}:{info.GetName().strip()}"
    )


def _cross_chain_partners(whole: Any) -> dict[int, str]:
    """別の鎖と共有結合している原子 → 相手の名前。

    **鎖ごとに切り分けると、この結合は失われる。** 残った側の原子は結合相手を
    1 つ失った形になるので、電荷の規則がそれを「プロトンが無い酸」と読む。
    インスリンのように鎖間ジスルフィドを持つ系では実際に誤り、この一覧が
    それを止める唯一の情報である（切ったあとの分子からは分からない）。
    """
    partners: dict[int, str] = {}
    for bond in whole.GetBonds():
        begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
        if _chain_of(begin) == _chain_of(end):
            continue
        partners[begin.GetIdx()] = _atom_label(end)
        partners[end.GetIdx()] = _atom_label(begin)
    return partners


def _submol(whole: Any, atom_indices: list[int]) -> Any:
    """指定原子だけの部分分子。原子の順序は `atom_indices` の順になる。"""
    from rdkit import Chem

    keep = set(atom_indices)
    editable = Chem.RWMol(whole)
    for index in sorted(set(range(whole.GetNumAtoms())) - keep, reverse=True):
        editable.RemoveAtom(index)
    molecule = editable.GetMol()
    Chem.SanitizeMol(molecule)
    return molecule


def _count_residues(molecule: Any) -> int:
    seen: set[tuple[str, int]] = set()
    for atom in molecule.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is not None:
            seen.add((info.GetResidueName(), info.GetResidueNumber()))
    return len(seen)


def to_prolif(template: ChainTemplate, coordinates: np.ndarray) -> Any:
    """この鎖を 1 フレームの座標で `prolif.Molecule` にする。"""
    import prolif

    return prolif.Molecule.from_rdkit(template.with_coordinates(coordinates))


__all__ = [
    "ChainTemplate",
    "TopologyTemplates",
    "load_templates",
    "to_prolif",
]
