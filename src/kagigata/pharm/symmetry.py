"""対称等価原子の畳み込み。

**畳まないと、1 つのファーマコフォアが占有率半分の 2 行に割れ、どちらも報告ティアを
下回って消える。** カルボキシラートの 2 つの酸素は、フレームごとにどちらが H 結合に
参加するか変わるので、別フィーチャとして数えてはいけない。

**グラフ対称だけでは足りない。** RDKit の `CanonicalRankAtoms(breakTies=False)` は
グラフの自己同型で等価な原子に同じ順位を付けるが、カルボキシラートは `=O` と `[O-]`
でグラフ上は**非等価**である（実際に順位が違うことを確認した）。化学的に等価なのは
共鳴によるもので、グラフには現れない。

だから 2 つを合わせる:

1. **グラフ対称** — `CanonicalRankAtoms(breakTies=False)`。フェニル環の等価炭素、
   メチルの水素、イソプロピルの 2 つのメチルなどを畳む。
2. **共鳴等価** — 既知の官能基を SMARTS で拾い、その中の等価原子を明示的に併合する。
   推測ではなく表にするのは、共鳴の扱いを RDKit の微妙な振る舞いに依存させないため。

両者を Union-Find で併合して等価クラスを作る。
"""

from __future__ import annotations

from typing import Any, Final

#: 共鳴で等価になる官能基。(SMARTS, 併合する一致位置の組) の並び。
#:
#: 位置は SMARTS 内の原子の並び順（0 始まり）。たとえばカルボキシラート
#: `[CX3](=[OX1])[OX1H0-]` では 1 と 2 が 2 つの酸素なので (1, 2) を併合する。
RESONANCE_GROUPS: Final[tuple[tuple[str, tuple[int, ...]], ...]] = (
    # カルボキシラート。**これが看板の例。**
    ("[CX3](=[OX1])[OX1H0-]", (1, 2)),
    #
    # **中性のカルボン酸は畳まない**（レビュー指摘で外した）。
    #
    # 以前は `[CX3](=[OX1])[OX2H1]` も畳んでいた。理由は「OH と =O は厳密には
    # 非等価だが、H 結合の相手としては入れ替わる」。これは誤りだった — 中性酸の
    # 2 つの酸素は**化学的に別物**である（OH は供与も受容もできるが、=O は受容
    # だけ）。畳むと位置の保持が**クラスタ分割の標本数と割合に依存する**。
    #
    # 実測（固定配座の中性酢酸、O–O 間 2.297 Å、同じ相手が交互に H 結合）—
    #
    #     2 対 2  → 2 行・各酸素の上（サブサイトが割れる）
    #     3 対 1  → **1 行**・中心はカルボニル O から 0.574 Å、OH の O から 1.723 Å
    #     9 対 2  → **1 行**・中心はカルボニル O から 0.418 Å、OH の O から 1.879 Å
    #
    # 畳まなければ接触した酸素ごとに集計され、3 対 1 なら 2 つの特徴 ID・
    # 各酸素の上の座標・占有率 0.75 と 0.25 になる。
    #
    # 共鳴で本当に等価なのは**脱プロトンしたカルボキシラート**だけなので、
    # そちらだけを残す。
    # ニトロ基（両方の書き方）
    ("[NX3](=[OX1])=[OX1]", (1, 2)),
    ("[NX3+](=[OX1])[OX1-]", (1, 2)),
    # スルホニル・スルホンアミドの酸素
    ("[SX4](=[OX1])(=[OX1])", (1, 2)),
    # スルホナート（3 つの酸素）
    ("[SX4](=[OX1])(=[OX1])[OX1H0-]", (1, 2, 3)),
    # リン酸エステル・ホスホナート
    ("[PX4](=[OX1])([OX1H0-])", (1, 2)),
    ("[PX4](=[OX1])([OX1H0-])[OX1H0-]", (1, 2, 3)),
    # グアニジニウム（アルギニン側鎖の形）。末端の窒素だけが等価。
    ("[NX3][CX3](=[NX2,NX3+;D1,D3;H2])[NX3;H2]", (2, 3)),
    # アミジニウム
    ("[NX3;H2][CX3]=[NX2,NX3+;H2]", (0, 2)),
    # テトラゾラート
    ("c1nnn[n-]1", (1, 2, 3, 4)),
)


class _UnionFind:
    """素集合データ構造。等価クラスを作るのに使う。"""

    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, item: int) -> int:
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self._parent[b] = a


def equivalence_classes(mol: Any) -> list[int]:
    """原子番号 → 等価クラス番号。等価な原子は同じ番号になる。

    グラフ対称（canonical rank）と共鳴等価（SMARTS）の両方を併合した結果。
    """
    from rdkit import Chem

    n_atoms = mol.GetNumAtoms()
    union = _UnionFind(n_atoms)

    # 1. グラフ対称。同じ canonical rank の原子を併合する。
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    by_rank: dict[int, int] = {}
    for index, rank in enumerate(ranks):
        if rank in by_rank:
            union.union(by_rank[rank], index)
        else:
            by_rank[rank] = index

    # 2. 共鳴等価。既知の官能基の中で併合する。
    for smarts, positions in RESONANCE_GROUPS:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:  # pragma: no cover - 表の綴り間違いを黙って通さない
            raise ValueError(f"SMARTS を解釈できない: {smarts}")
        for match in mol.GetSubstructMatches(pattern, uniquify=True):
            members = [match[position] for position in positions if position < len(match)]
            for other in members[1:]:
                union.union(members[0], other)

    # クラス番号を 0 から詰める（出力が安定するように）。
    roots = sorted({union.find(index) for index in range(n_atoms)})
    renumber = {root: number for number, root in enumerate(roots)}
    return [renumber[union.find(index)] for index in range(n_atoms)]


def fold(mol: Any, atom_indices: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    """与えた原子と等価な原子をすべて集める。

    カルボキシラートの片方の酸素を渡すと、両方の酸素が返る。
    """
    classes = equivalence_classes(mol)
    wanted = {classes[int(index)] for index in atom_indices}
    return tuple(sorted(index for index, number in enumerate(classes) if number in wanted))


def key_for(mol: Any, atom_indices: list[int] | tuple[int, ...]) -> str:
    """対称を畳んだ安定キー。

    等価クラス番号の多重集合を使うので、**どの等価原子が参加したかに依らず同じ
    文字列**になる。これが「占有率半分の 2 行に割れる」のを防いでいる実体。
    """
    classes = equivalence_classes(mol)
    used = sorted(classes[int(index)] for index in atom_indices)
    return "c" + "-".join(str(number) for number in used)


__all__ = ["RESONANCE_GROUPS", "equivalence_classes", "fold", "key_for"]
