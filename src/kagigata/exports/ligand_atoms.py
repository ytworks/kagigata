"""2D 図に出す**リガンド原子を決める**。`lignetwork.py` から切り出し（600 行の上限）。

あちらは「どんな辺を何本引くか」、ここは「その辺がリガンドのどの原子に付くか」。
分けてあるのは、辺の原子を決める規則がレビューで 3 巡したところで、
あちらの関心（占有率・重複・HTML）と混ざると読めなくなったため。

## 描く原子は prolif 自身に聞く

**元素の一覧を手で持ってはいけない。** 最初は「受容原子は N/O/S/Se」と書いたが、
prolif 2.2.3 の `HBAcceptor` の SMARTS は

    [$([N&!$(...)]),$([n+0...]),$([O&!$(...)]),$([o+0]),$([F&$(F-[#6])&...])]

で、**有機フッ素を含み硫黄を含まない**。実測でフルオロメタンの F が
`HBAcceptor` として検出されるのに、こちらの一覧に F が無くて辺が 0 本になった
（レビュー指摘 [P2]）。検出側と描画側で定義が 2 つあると、片方だけが知っている
化学で静かに食い違う。

だから**その種のリガンド側パターンを prolif から取り、一致した原子組をその
並びのまま使う**。並びまで prolif のものを使うのが要点で、`_DISPLAYED_ATOM`
（`HBDonor` と `XBDonor` は `atoms[1]` が描かれる）とそのまま噛み合う:

| 種 | prolif のリガンド側パターン | 一致の並び | 描かれる原子 |
|---|---|---|---|
| `HBAcceptor` | 1 原子（N/n/O/o/F） | `(受容原子,)` | `atoms[0]` = 受容原子 |
| `XBAcceptor` | 2 原子 `[N,O,P,S,Se,Te,a]!#*` | `(受容原子, 隣)` | `atoms[0]` = 受容原子 |
| `HBDonor` | 2 原子 `[donor]-[#1]` | `(重原子, H)` | `atoms[1]` = H |
| `XBDonor` | 2 原子 `[C,N,Si,X]-[Cl,Br,I,At]` | `(炭素など, ハロゲン)` | `atoms[1]` = ハロゲン |

実測で確かめた（`BrC` → `((1, 0),)` = `(C, Br)`、ベンザミジン → `(0, 9)` =
`(N, H)`、`CF` → `((1,),)` = `(F,)`）。
"""

from __future__ import annotations

from functools import cache
from math import isfinite
from pathlib import Path
from typing import Any

#: 環の重心を描く種（prolif の `LigNetwork._LIG_PI_INTERACTIONS` と同じ）。
#: ここが食い違うと環の原子を渡さずに重心を計算させて落ちる。
PI_INTERACTIONS: frozenset[str] = frozenset({"EdgeToFace", "FaceToFace", "PiStacking", "PiCation"})

#: `atoms[1]` が描画される種（prolif の `LigNetwork._DISPLAYED_ATOM`）。
DONOR_INTERACTIONS: frozenset[str] = frozenset({"HBDonor", "XBDonor"})

#: **リガンド側のパターンが `prot_pattern` にある種。**
#:
#: prolif は「リガンドが受容側」を基本クラスにし、供与側は役を入れ替えた派生
#: クラスで表す。そのため `HBDonor().lig_pattern` は**受容体の** SMARTS になる
#: （実測: `HBAcceptor` と同一で、ベンザミジンに 1 件も当たらない）。
#: リガンド側は `prot_pattern` のほう。
_INVERTED: frozenset[str] = frozenset({"HBDonor", "XBDonor"})

#: 環の重心を出すのに要る最小の原子数。
MIN_RING_ATOMS = 3

#: **パターンで描画原子を決める種。** H 結合とハロゲン結合の 4 つだけ。
#:
#: `Hydrophobic` / `Cationic` / π 系のパターンは「資格のある原子すべて」に当たる
#: ので、**どの原子が触ったかを何も教えない**。そこに当てると CSV の接触原子を
#: 捨てて任意の 1 原子に潰れる（実測で、同じ環に触った 2 行が 1 本の辺になった）。
#: この 4 種は「受容原子でなければならない」「ハロゲンでなければならない」という
#: 制約が描画位置に効くので、パターンに聞く価値がある。
PATTERN_INTERACTIONS: frozenset[str] = frozenset({"HBAcceptor", "HBDonor", "XBAcceptor", "XBDonor"})


def text_of(value: Any) -> str:
    """セルの値を文字列にする。**空欄はどの綴りで来ても空文字になる。**

    **これが無いと読み手によって結果が変わる。** `run` と `report` は
    `csv.DictReader` で読むので空欄は `""` だが、**ページを作る側が pandas で
    読むと空欄は `NaN`** になる。`str(nan or "")` は `"nan"` なので:

    - `candidate_of` が `"nan"` になり、**全ての行が候補として落ちた**
      （実測で 2D 図の辺が 0 本になった）
    - `protein_icode` が `"nan"` になり、ラベルが `ASP113nan.A` になる

    同じ関数が呼び手によって違う答えを出すのは、このリポジトリが何度も
    直してきた壊れ方である。だから入口で揃える。
    """
    if value is None:
        return ""
    # NaN は自分と等しくない（pandas の空欄がこれで来る）。
    if isinstance(value, float) and value != value:
        return ""
    text = str(value).strip()
    # pandas の `NA` / `NaT` は `str()` でこの綴りになる。原子名も残基名も
    # 挿入コードもこの値を取らないので、空欄として扱って安全である。
    return "" if text in ("nan", "NaN", "<NA>", "None", "NaT") else text


def float_of(value: Any) -> float | None:
    """CSV 由来の文字列と `run` 由来の float の両方を受ける。空欄は `None`。"""
    text = text_of(value)
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if isfinite(number) else None


def normalise_pdb_chain(chain: Any) -> str:
    """**参照 PDB の**鎖欄を解析と同じ規則で正規化する。空欄は `A`。

    `frame/inputframe.atom_identities_of_pdb` は `line[21:22].strip() or "A"` で
    空欄を `A` にする。こちらが生の桁を使うと、鎖欄が空の単鎖 PDB で
    **解析側は `ASP113.A`、こちらは `ASP113`** になり、同じファイルを渡したのに
    「参照 PDB に無い残基」として棒が出なかった（レビュー指摘 [P2]）。

    **これは PDB の桁にだけ当てる規則である。** 出力 CSV の `protein_chain` が
    空のときに `A` を当ててはいけない — レビュー指摘 [P2] 2 巡目: `ASP113` が
    鎖 A と B の両方にある参照構造に鎖欄が空の旧 CSV を渡すと、**警告なしで
    鎖 A に棒が付いた**。CSV 側の空欄は「帰属が記録されていない」であって
    「鎖 A」ではない。
    """
    return text_of(chain) or "A"


def residue_label(resname: Any, resseq: Any, icode: Any, chain: Any) -> str:
    """残基のラベル。**2D 図と 3D ビューアが同じ綴りを使う。**

    綴りが 2 通りあると、2D 図の `ASP113A.A` とビューアの照合表の鍵が食い違い、
    **3D で接触残基の棒が静かに出なくなる**。

    **鎖が空なら鎖を付けない**（`ASP113`）。空欄に `A` を当てるのは参照 PDB の
    桁を読むときだけ（`normalise_pdb_chain`）。
    """
    name = text_of(resname) or "UNK"
    number = text_of(resseq)
    insertion = text_of(icode)
    chain_id = text_of(chain)
    label = f"{name}{number}{insertion}"
    return f"{label}.{chain_id}" if chain_id else label


def protein_label(row: dict[str, Any]) -> str:
    """protein ノードのラベル。**挿入コードと負の残基番号を保つ。**

    prolif の `ResidueId` は挿入コードの場所を持たず、`from_string` は
    `"ASP113A.A"` を `ASP113.A` に、`"LEU-1.A"` を `LEU0`（鎖も落ちる）に潰す。
    だが `_make_interactions` は**渡した文字列をラベルにそのまま使う**ので、
    自分で組めば保たれる。
    """
    return residue_label(
        row.get("protein_resname"),
        row.get("protein_resseq"),
        row.get("protein_icode"),
        row.get("protein_chain"),
    )


def read_ligand(sdf: str | Path) -> Any:
    """`pose_<n>/system/ligand.sdf` を RDKit の分子として読む。

    **`removeHs=False`。** 原子の並びが `prep/ligand_topology.add_ligand` が
    付けた原子名（`<元素記号><番号+1>`）と 1 対 1 なので、水素を落とすと
    その対応が全部ずれる。
    """
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
    molecule = next(iter(supplier), None)
    if molecule is None:
        raise ValueError(f"{sdf} から配位子を読めない")
    return molecule


def atom_indices_by_name(molecule: Any) -> dict[str, int]:
    """原子名 → RDKit の原子番号。**規則を 1 か所に閉じる。**

    `prep/ligand_topology.add_ligand` が `f"{atom.GetSymbol()}{index + 1}"` で
    名前を付け、その `index` が `ligand.sdf` に書いた分子の原子番号そのもので
    ある（実測、`runs/gaff2-check`: SDF が `N C N C C C C C C H×9`、部分集合
    トポロジが `N1 C2 N3 C4 … H18`）。

    **名前を解析せず、分子から名前を作る。** 解析すると「元素記号が合わない名前」を
    自分で検査しなければならないが、作る側に寄せれば**存在しない名前は単に
    辞書を外す**ので、呼び出し側が理由を記録して落とせる。

    鍵は大文字にする（PDB の綴りは大文字で、`Cl1` と `CL1` を同じものとして扱う）。
    """
    found: dict[str, int] = {}
    for index, atom in enumerate(molecule.GetAtoms()):
        found[f"{atom.GetSymbol()}{index + 1}".upper()] = index
    return found


def names_of(label: Any, separator: str) -> list[str]:
    """`;` または `+` 区切りの原子名ラベルを名前の並びにする。"""
    return [piece.strip() for piece in text_of(label).split(separator) if piece.strip()]


def definition_atoms(row: dict[str, Any]) -> list[str]:
    """`point_atoms` が挙げる定義原子。**定義が複数あれば原子数が最大のもの。**

    `point_atoms` は 1 つの定義の中を `+`、定義の間を `|` で区切る
    （`io/schema.py`）。環の重心が要る種では**環の全原子**が欲しいので、
    いちばん大きい定義を取る（同数なら綴り順。並びで結果が変わらないように）。
    """
    groups = [names_of(piece, "+") for piece in text_of(row.get("point_atoms")).split("|")]
    groups = [group for group in groups if group]
    if not groups:
        return []
    return max(groups, key=lambda group: (len(group), sorted(group)))


@cache
def ligand_pattern(interaction: str) -> Any | None:
    """その種の**リガンド側**のパターン（prolif 自身の定義）。無い種は `None`。

    反転クラス（`HBDonor` / `XBDonor`）はリガンド側が `prot_pattern` にある
    （`_INVERTED` の説明）。`Hydrophobic` のように原子を選ぶ規則が無い種は
    `None` を返し、呼び出し側は CSV の原子をそのまま使う。
    """
    import prolif

    if interaction not in PATTERN_INTERACTIONS:
        return None
    cls = getattr(prolif.interactions, interaction, None)
    if cls is None:
        return None
    try:
        instance = cls()
    except Exception:  # pragma: no cover - 引数が要る種は対象外
        return None
    attribute = "prot_pattern" if interaction in _INVERTED else "lig_pattern"
    pattern = getattr(instance, attribute, None)
    return pattern if pattern is not None and hasattr(pattern, "GetNumAtoms") else None


def displayed_atom(interaction: str, atoms: tuple[int, ...]) -> int | None:
    """prolif が**実際に辺を引く原子**。`_DISPLAYED_ATOM` と同じ規則。

    `HBDonor` と `XBDonor` は `atoms[1]`、それ以外は `atoms[0]`（実測で
    `LigNetwork._make_interactions` を確認）。

    **占有率を集計する鍵はこれでなければならない**（レビュー指摘 [P1]）。
    実測の壊れ方: ジメチルエーテルの O2 とのハロゲン結合は 12/12 フレーム
    成立するが、角度に使う隣接炭素が 6 フレームずつ C1 と C3 に替わると
    prolif の一致が `(1, 0)` と `(1, 2)` に分かれる。**描かれる端点はどちらも
    O2 なのに**、組を鍵にすると 50% の辺が 2 本でき、閾値 0.6 で両方消えた。
    """
    if not atoms:
        return None
    index = 1 if interaction in DONOR_INTERACTIONS else 0
    return atoms[index] if index < len(atoms) else atoms[0]


def key_atoms(
    interaction: str, candidates: list[int], definition: set[int], molecule: Any
) -> tuple[int, ...] | None:
    """prolif のパターンに一致する原子組。**並びも prolif のもの。**

    `candidates` は CSV がその行に挙げた原子（接触原子 ＋ 定義原子）。その中の
    原子を含む一致だけを採り、**定義原子を含む一致を優先する**（サブサイトに
    分かれた行が別々の辺になるように）。同点なら候補との重なりが多いほうを採る。

    一致が無ければ `None`（呼び出し側が CSV の原子をそのまま使い、記録に残す）。
    """
    pattern = ligand_pattern(interaction)
    if pattern is None:
        return None
    wanted = set(candidates)
    best: tuple[int, int, tuple[int, ...]] | None = None
    for match in molecule.GetSubstructMatches(pattern):
        overlap = wanted & set(match)
        if not overlap:
            continue
        rank = (1 if set(match) & definition else 0, len(overlap))
        if best is None or rank > best[:2]:
            best = (rank[0], rank[1], tuple(int(index) for index in match))
    return best[2] if best is not None else None


__all__ = [
    "DONOR_INTERACTIONS",
    "MIN_RING_ATOMS",
    "PATTERN_INTERACTIONS",
    "PI_INTERACTIONS",
    "atom_indices_by_name",
    "definition_atoms",
    "displayed_atom",
    "float_of",
    "key_atoms",
    "ligand_pattern",
    "names_of",
    "normalise_pdb_chain",
    "protein_label",
    "read_ligand",
    "residue_label",
    "text_of",
]
