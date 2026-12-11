"""脱プロトン化した酸に形式電荷を付ける。**塩橋とイオン性接触の検出を決める。**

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

## 非対称性が本質（実測）

**陽イオンは RDKit が自分で正しく推論する。** 窒素に水素が 3〜4 本付くと価が過剰に
なるので、電荷を置くしか価が合わせられない。実測:

    ARG グアニジニウム  NH2 に +1   → 全体 +1   正しい
    HIS プロトン化      ND1 に +1   → 全体 +1   正しい
    N 末端アンモニウム   N   に +1   → 全体 +1   正しい
    LYS NZ              H 3 本から +1          正しい

**陰イオンは逆で、価が不足する。** RDKit は電荷ではなく暗黙の水素で埋めるので、
**脱プロトン化した酸はすべて中性に戻る**。カルボキシラートだけの話ではない。
1BNA（DNA 二重らせん）を製品と同じ経路（PDBFixer → OpenMM PDB → RDKit）で通した実測:

    鎖 A  379 原子、リン 11 個、全体電荷 **+0**（正解 −11）
          RDKit が足した暗黙 H: 11 原子、すべて `OP2`

ASP189 OD2 と同じパターンが、11 残基すべてで起きていた。

## 何を根拠に電荷を決めるか

**明示的な水素の数が真を語る。** 構造は PDBFixer が `prep.ph`（既定 7.4）で
プロトン化したものなので、「酸素に H が無い」は観測であって欠落ではない。したがって
**「RDKit が足した暗黙の水素は、常に誤り」**である。残基名の表ではなく、この規則を
化学として適用する:

    O または S で、明示的な H が無く、RDKit が暗黙の H を足し、
    C/N/P/S に結合しているもの → 電荷 −（暗黙 H の数）、暗黙 H を禁じる

この 1 つの規則が、カルボキシラート（Asp/Glu/C 末端）・リン酸ジエステル（核酸骨格）・
リン酸エステル・スルホン酸・チオラート（Cys、亜鉛配位）・フェノラート（Tyr）を
すべて覆う。側鎖ヒドロキシル（Ser OG, Thr OG1, Tyr OH）と主鎖カルボニルは、前者は
明示 H を持ち後者は二重結合なので、どちらも触らない。

## 結合次数が知覚されていない残基は、推測せず拒む

上の規則は**結合次数が正しいことに依存する**。RDKit は残基テンプレートを持つ残基
（標準アミノ酸・標準核酸）には正しい次数を入れるが、テンプレートの無い残基では
`proximityBonding` が**全部を単結合にする**。実測で遊離リン酸 `PO4` は 4 本すべてが
単結合になり、上の規則をそのまま当てると **−4**（正解 −2）になる。POPC 脂質
（残基名 `POP`）では実測で **1 残基 133 本すべてが単結合**で、エステルのカルボニル
酸素 `O22`・`O32` が各 −1 に帯電していた（正解 0。本来は C=O の二重結合）。

**判定は残基単位で行う。** 残基内に二重・芳香結合が 1 本も無く、酸素または硫黄が
重原子に結合しているなら、本来あるべきカルボニルやリン酸の二重結合が入っていない。
その残基の原子には電荷を付けず、名前で記録する。黙って間違えるよりも、
間違えないで見えるようにする。

標準アミノ酸は必ず主鎖カルボニル C=O を持ち、標準核酸は塩基の芳香環を持つので、
この判定には掛からない。RDKit のテンプレートの有無を実測した:

    CYS  ['DOUBLE', 'SINGLE']   テンプレートあり
    ASP  ['DOUBLE', 'SINGLE']   テンプレートあり
    ALA  ['DOUBLE', 'SINGLE']   テンプレートあり
    CYM  ['SINGLE']             **テンプレートが無い**

**`CYM`（チオラート Cys）が境界例で、しかも実在する。** 既定力場 `amber14-all.xml`
にはテンプレートがあるので系の構築は通る（亜鉛配位サイトで普通に現れる）のに、
RDKit 側にテンプレートが無いので次数が入らない。したがって `CYM` は電荷を
付けずに記録する側に落ちる。チオラートを電荷付きで扱いたい場合は、残基名を
`CYS` にして SG の水素を外しておくと、主鎖が知覚されるので −1 が付く。

他の経路に到達する入力は限られる。既定力場のテンプレートを実測で数えたところ、
`PO4`・`ATP`・`HEM`・`SEP`・`TPO`・`PTR`・`TYM` は**無い**ので、系の構築
（`createSystem`）が先に失敗する。残るのは専用力場で入る脂質（`POP`）で、
これは `exclude_lipid_interactions` が既定で出力から除いている。

**プロトン化状態は結果ではなく仮定である**（`docs/protocol.md`）。ここで推定を
足すのではなく、調製が決めた状態を**失わないようにする**のが役目である。
"""

from __future__ import annotations

from typing import Any

#: 電荷を置きうる元素。酸素と硫黄だけに限る。
#:
#: **炭素を入れてはいけない。** 切り詰められた残基の炭素は水素が足りないので、
#: 同じ規則を当てるとカルバニオン（C−）が出る。実測で断片の `CB` に暗黙 H 1 が
#: 付いていた。酸素・硫黄に限れば、不足はプロトンの不在として読める。
ANIONIC_ELEMENTS = ("O", "S")

#: 酸の基として認める結合相手。これに結合していない O/S は触らない。
ACID_NEIGHBOURS = ("C", "N", "P", "S")

#: 「次数が知覚されていない残基」を疑う条件に使う元素。
#:
#: 残基の中にこれらが重原子と結合した形で存在し、かつ残基内に二重・芳香結合が
#: 1 本も無ければ、次数が入っていない。酸素 2 つの中心（カルボン酸・リン酸）だけを
#: 見ていたときは**アミド主鎖が漏れた**（実測: `CYM` の主鎖 O が誤って −1 になった）。
UNPERCEIVED_PROBE_ELEMENTS = ("O", "S")

#: 正に帯電する側鎖の窒素。**RDKit が価から正しく推論する**ので書き換えない。
#: 実測の確認用に残す（上の docstring の表がその測定）。
CATIONIC_NITROGENS: dict[str, tuple[str, ...]] = {
    "LYS": ("NZ",),
    "ARG": ("NE", "NH1", "NH2"),
    "HIS": ("ND1", "NE2"),
    "HIP": ("ND1", "NE2"),
}


def _explicit_hydrogens(atom: Any) -> int:
    return sum(1 for neighbour in atom.GetNeighbors() if neighbour.GetSymbol() == "H")


def _label(atom: Any) -> str:
    """`ASP189.A:OD2` のような人が読める名前。エラーと記録に使う。"""
    info = atom.GetPDBResidueInfo()
    if info is None:
        return f"atom{atom.GetIdx()}"
    chain = (info.GetChainId() or "A").strip()
    return (
        f"{info.GetResidueName().strip()}{info.GetResidueNumber()}.{chain}:{info.GetName().strip()}"
    )


def _residue_key(atom: Any) -> tuple[str, int, str]:
    info = atom.GetPDBResidueInfo()
    if info is None:
        return ("", -1, "")
    return (
        (info.GetChainId() or "A").strip(),
        info.GetResidueNumber(),
        info.GetResidueName().strip(),
    )


def _unperceived_residues(molecule: Any) -> tuple[set[int], list[str]]:
    """結合次数が知覚されていないと疑われる残基を探す。

    **残基単位で判定する。** 残基内に二重・芳香結合が 1 本も無く、酸素または硫黄が
    重原子に結合している残基は、`proximityBonding` が全部を単結合にしたものである
    （本来あるべきカルボニルやリン酸の二重結合が入っていない）。

    返すのは (触ってはいけない原子の index, 人が読める残基名)。
    """
    by_residue: dict[tuple[str, int, str], list[Any]] = {}
    for atom in molecule.GetAtoms():
        by_residue.setdefault(_residue_key(atom), []).append(atom)

    blocked: set[int] = set()
    names: list[str] = []
    for key, atoms in by_residue.items():
        indices = {atom.GetIdx() for atom in atoms}
        # この残基の中に二重・芳香結合が 1 本でもあれば、次数は入っている。
        perceived = any(
            str(bond.GetBondType()) != "SINGLE"
            for atom in atoms
            for bond in atom.GetBonds()
            # 残基をまたぐ結合は主鎖の単結合なので、どちらでも結論は変わらない。
            if bond.GetBeginAtomIdx() in indices and bond.GetEndAtomIdx() in indices
        )
        if perceived:
            continue
        # 二重結合が 1 本も無い。酸素・硫黄が重原子に結合しているなら、本来あるべき
        # カルボニルやリン酸の二重結合が入っていないということ。
        #
        # **単原子のイオン（Na+, Cl−, Zn2+）を巻き込まないために条件を付ける。**
        # あれらは結合を持たないので「二重結合が無い」に当てはまるが、電荷の対象でも
        # ないので、記録に出すと雑音になる。
        has_probe = any(
            atom.GetSymbol() in UNPERCEIVED_PROBE_ELEMENTS
            and any(neighbour.GetSymbol() != "H" for neighbour in atom.GetNeighbors())
            for atom in atoms
        )
        if not has_probe:
            continue
        chain, resseq, resname = key
        names.append(f"{resname}{resseq}.{chain}")
        blocked.update(indices)
    return blocked, names


def fix_formal_charges(molecule: Any, *, severed: dict[int, str] | None = None) -> dict[str, Any]:
    """脱プロトン化した酸に形式電荷を付ける。付けた数と疑った基を返す。

    **その場で書き換える。** 返すのは記録用の集計で、provenance に入れる。

    `severed` は「価が、切り落とされた結合で満たされている原子」の
    index → 相手の名前。鎖ごとに分子を切り出すと**鎖をまたぐ共有結合が失われる**
    ので、残った側の原子は結合相手を 1 つ失ったように見える。そのままでは
    上の規則が「プロトンが無い酸」と読んで電荷を付けてしまう
    （実測: インスリン A+B の鎖間ジスルフィド 4 本の SG が全部 −1 になり、
    鎖内の A:CYS6–A:CYS11 だけが正しく無電荷だった）。

    そういう原子は**電荷 0 のまま、暗黙の水素を禁じる**。水素を足せば
    在りもしない供与体ができ、電荷を付ければ在りもしないチオラートになる。
    価が足りないのは事実であり、それが「切った結合がそこにある」の表現である。
    """
    from rdkit import Chem

    blocked, unperceived = _unperceived_residues(molecule)
    assigned: dict[str, Any] = {
        "anionic": 0,
        "already_charged": 0,
        # **次数が知覚されていない残基は電荷を付けずに名前で記録する。**
        # 黙って間違えるより、間違えないで見えるようにする。
        "unperceived_residues": unperceived,
        "atoms": [],
        # 鎖をまたぐ結合で切られた原子。**来歴に出す** — 価が足りない原子が
        # 居ることは、読み手が知っておくべき構造の状態である。
        "severed_bonds": [],
    }

    severed_atoms = dict(severed or {})
    for index, partner in sorted(severed_atoms.items()):
        atom = molecule.GetAtomWithIdx(index)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        blocked.add(index)
        assigned["severed_bonds"].append({"atom": _label(atom), "partner": partner})

    for atom in molecule.GetAtoms():
        if atom.GetSymbol() not in ANIONIC_ELEMENTS:
            continue
        if atom.GetIdx() in blocked:
            continue
        if atom.GetFormalCharge() != 0:
            assigned["already_charged"] += 1
            continue
        # 明示的な H があれば、そこはプロトン化されている（中性の酸・ヒドロキシル）。
        if _explicit_hydrogens(atom) > 0:
            continue
        implicit = atom.GetNumImplicitHs()
        if implicit <= 0:
            continue
        # 酸の基に限る。孤立した酸素（イオンなど）は触らない。
        if not any(neighbour.GetSymbol() in ACID_NEIGHBOURS for neighbour in atom.GetNeighbors()):
            continue
        atom.SetFormalCharge(-implicit)
        # **暗黙の水素を禁じる。** これを忘れると RDKit が H を足し直して
        # 価が合わなくなる（これが元の症状の原因そのもの）。
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        assigned["anionic"] += 1
        assigned["atoms"].append(_label(atom))

    if assigned["anionic"] or assigned["severed_bonds"]:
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
            "陰イオンは明示的な水素の数から決めた（構造は prep.ph でプロトン化されて"
            "いるので、酸に H が無いのは観測であって欠落ではない）。陽イオンは RDKit が"
            "価から推論したものをそのまま使っている"
        ),
    }


__all__ = [
    "ACID_NEIGHBOURS",
    "ANIONIC_ELEMENTS",
    "CATIONIC_NITROGENS",
    "UNPERCEIVED_PROBE_ELEMENTS",
    "charge_summary",
    "fix_formal_charges",
]
