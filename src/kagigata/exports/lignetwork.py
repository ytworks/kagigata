"""低分子の 2D 相互作用図（ProLIF の `LigNetwork`）。**占有率が辺の太さになる。**

LigPlot 風の図で、「どの残基がリガンドのどの原子と話しているか」を平面で見せる。
3D のノートブックが「点がポケットの中にあるか」を見るためのものに対し、こちらは
**どの残基が相手か**を一覧するためのもの。

## 何が画像で、何が画像でないか（実測、prolif 2.2.3）

- `LigNetwork.save(path)` が書くのは **HTML**。表示時に
  `https://unpkg.com/vis-network@9.0.4/...` を読むので、**見るときにネットワークが要る**。
- `LigNetwork.save_png()` は**サーバ側で PNG を書かない**。docstring に
  "Not available outside of a notebook" とあり、実体は `canvas.toDataURL()` を
  `link.click()` でブラウザにダウンロードさせる JavaScript である。

つまり **PNG はノートブックの中で 1 セル実行して保存する**形になる。だからこの
モジュールは HTML を書き、同じ図を `exports/notebook.py` がノートブックのセルにも
埋める（その下に `save_png()` のセルがある）。

## `from_fingerprint` を使わない理由

`LigNetwork.from_fingerprint(fp, mol)` は使えない。2 つあり、**2 つめが決定的**:

1. `analysis/fingerprint.py` は `fp.generate()` をフレームごとに呼ぶだけで
   `fp.ifp` を埋めない。`from_fingerprint` はそれを要求する。
2. **あの経路の残基ラベルは部分集合トポロジ由来**で、そこは挿入コードが落ち、
   負の残基番号が 9999 になる場所である（`PROGRESS.md`: `R:LEU113` と
   `L:TYR113A` が 1 行に混ざった [P1]）。`identity_of` で直した帰属を捨てて、
   壊れたラベルを**利用者が見る図に**戻すことになる。

代わりに `LigNetwork(df, mol)` に DataFrame を直接渡す。実測で確かめた要点
（`_make_interactions`）:

- protein ノードの `label` は**渡した文字列そのまま**で、`ResidueId.from_string` は
  残基型の色を引くためだけ（`.name` のみ）に使われる。だから自分で作った
  `"ASP113A.A"` や `"LEU-1.A"` はそのまま出る。**`str(ResidueId(...))` を経由
  させてはいけない** — あれは `ASP113.A` と `LEU0` に潰す。
- 辺の太さは `weight * 6`。**占有率をそこに入れると「MD の結果に基づいた図」**になる。
- `_LIG_PI_INTERACTIONS` の種は `atoms` から環の重心を計算するので、環の全原子が要る。
- `_DISPLAYED_ATOM = {"HBDonor": 1, "XBDonor": 1}` なので、この種では `atoms[1]` が
  描画される原子になる。**順序が意味を持つ。**
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..files import atomic_write

#: 環の重心を描く種（prolif の `LigNetwork._LIG_PI_INTERACTIONS` と同じ）。
#: ここが食い違うと環の原子を渡さずに重心を計算させて落ちる。
PI_INTERACTIONS: frozenset[str] = frozenset({"EdgeToFace", "FaceToFace", "PiStacking", "PiCation"})

#: `atoms[1]` が描画される種（prolif の `LigNetwork._DISPLAYED_ATOM`）。
#: **重原子を先、水素を後**に並べる必要がある。
DONOR_INTERACTIONS: frozenset[str] = frozenset({"HBDonor", "XBDonor"})

#: 環の重心を出すのに要る最小の原子数。
_MIN_RING_ATOMS = 3


@dataclass
class Drawn:
    """2D 図に何を出して、何を落としたか。**落とした理由を必ず残す。**

    黙って消さないのはこのリポジトリの規約（オーナーの要求仕様 2026-12-01）。
    残基が 1 つ消えた図は、消えたことが分からないと「相互作用が無かった」と読める。
    """

    #: 出した辺（残基ラベル・種・リガンド原子・占有率・距離）。
    edges: list[dict[str, Any]] = field(default_factory=list)
    #: 落とした行。`{"reason": ..., "what": ...}`。
    dropped: list[dict[str, Any]] = field(default_factory=list)
    #: 2D 座標をポーズの立体配座に合わせられたか。
    used_pose_coordinates: bool = False

    def payload(self) -> dict[str, Any]:
        """記録に書ける形。"""
        residues = sorted({str(edge["protein"]) for edge in self.edges})
        reasons: dict[str, int] = {}
        for item in self.dropped:
            reasons[str(item["reason"])] = reasons.get(str(item["reason"]), 0) + 1
        return {
            "n_edges": len(self.edges),
            "n_residues": len(residues),
            "residues": residues,
            "interactions": sorted({str(edge["interaction"]) for edge in self.edges}),
            "edges": self.edges,
            "used_pose_coordinates": self.used_pose_coordinates,
            "n_dropped": len(self.dropped),
            "dropped_by_reason": reasons,
            "dropped": self.dropped,
        }


def read_ligand(sdf: str | Path) -> Any:
    """`pose_<n>/system/ligand.sdf` を RDKit の分子として読む。

    **`removeHs=False`。** 原子の並びが `stages/prep_smallmol._add_ligand` が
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

    `stages/prep_smallmol._add_ligand` が `f"{atom.GetSymbol()}{index + 1}"` で
    名前を付け、その `index` が `ligand.sdf` に書いた分子の原子番号そのものである
    （実測、`runs/gaff2-check`: SDF が `N C N C C C C C C H×9`、部分集合トポロジが
    `N1 C2 N3 C4 … H18`）。

    **名前を解析せず、分子から名前を作る。** 解析すると「元素記号が合わない名前」を
    自分で検査しなければならないが、作る側に寄せれば**存在しない名前は単に
    辞書を外す**ので、呼び出し側が理由を記録して落とせる。

    鍵は大文字にする（PDB の綴りは大文字で、`Cl1` と `CL1` を同じものとして扱う）。
    """
    found: dict[str, int] = {}
    for index, atom in enumerate(molecule.GetAtoms()):
        found[f"{atom.GetSymbol()}{index + 1}".upper()] = index
    return found


def text_of(value: Any) -> str:
    """セルの値を文字列にする。**空欄はどの綴りで来ても空文字になる。**

    **これが無いと読み手によって結果が変わる。** `run` と `report` は
    `csv.DictReader` で読むので空欄は `""` だが、**ノートブックは pandas で
    読むので空欄は `NaN`** になる。`str(nan or "")` は `"nan"` なので:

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


def _names_of(label: Any, separator: str) -> list[str]:
    """`;` または `+` 区切りの原子名ラベルを名前の並びにする。"""
    return [piece.strip() for piece in text_of(label).split(separator) if piece.strip()]


def _definition_atoms(row: dict[str, Any]) -> list[str]:
    """`point_atoms` が挙げる定義原子。**定義が複数あれば原子数が最大のもの。**

    `point_atoms` は 1 つの定義の中を `+`、定義の間を `|` で区切る
    （`io/schema.py`）。環の重心が要る種では**環の全原子**が欲しいので、
    いちばん大きい定義を取る（同数なら綴り順。並びで結果が変わらないように）。
    """
    groups = [_names_of(piece, "+") for piece in text_of(row.get("point_atoms")).split("|")]
    groups = [group for group in groups if group]
    if not groups:
        return []
    return max(groups, key=lambda group: (len(group), sorted(group)))


def _float_or_none(value: Any) -> float | None:
    """CSV 由来の文字列と `run` 由来の float の両方を受ける。空欄は `None`。"""
    if value in ("", None):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number  # NaN は「測っていない」


def protein_label(row: dict[str, Any]) -> str:
    """protein ノードのラベル。**挿入コードと負の残基番号を保つ。**

    `<残基名><残基番号><挿入コード>.<鎖>` の形。prolif の `ResidueId` は挿入
    コードの場所を持たず、`from_string` は `"ASP113A.A"` を `ASP113.A` に、
    `"LEU-1.A"` を `LEU0`（鎖も落ちる）に潰す。だが `_make_interactions` は
    **渡した文字列をラベルにそのまま使う**ので、自分で組めば保たれる。
    """
    return residue_label(
        row.get("protein_resname"),
        row.get("protein_resseq"),
        row.get("protein_icode"),
        row.get("protein_chain"),
    )


def normalise_chain(chain: Any) -> str:
    """鎖 ID を**解析と同じ規則**で正規化する。空欄は `A`。

    レビュー指摘 [P2]: `frame/inputframe.atom_identities_of_pdb` は
    `line[21:22].strip() or "A"` で空欄を `A` にする。こちらが生の桁を使うと、
    鎖欄が空の単鎖 PDB で**解析側は `ASP113.A`、こちらは `ASP113`** になり、
    同じファイルを渡したのに「参照 PDB に無い残基」として棒が出なかった。
    規則は 1 つにする。
    """
    return text_of(chain) or "A"


def residue_label(resname: Any, resseq: Any, icode: Any, chain: Any) -> str:
    """残基のラベル。**2D 図と 3D ビューアが同じ綴りを使う。**

    `viewer_html.py` もこれを呼ぶ。綴りが 2 通りあると、2D 図の `ASP113A.A` と
    ビューアの照合表の鍵が食い違い、**3D で接触残基の棒が静かに出なくなる**。
    """
    name = text_of(resname) or "UNK"
    number = text_of(resseq)
    insertion = text_of(icode)
    label = f"{name}{number}{insertion}"
    return f"{label}.{normalise_chain(chain)}"


def ligand_label(molecule: Any) -> str:
    """ligand ノードの残基ラベル。**分子から取る。**

    `LigNetwork` は `ResidueId.from_atom` で分子の残基を集め、df の `ligand` 段が
    **その集合に無いとタンパク質側のノードとして描く**。SDF は残基情報を持たない
    ので実測では `UNK0` になる。値は表示されないので、**分子と df で一致すること
    だけ**が要件である（だから分子から読む。固定文字列を置くと、将来 SDF に
    残基情報が入った日に配位子が受容体の残基として描かれる）。
    """
    from prolif.residue import ResidueId

    labels = [str(ResidueId.from_atom(atom)) for atom in molecule.GetAtoms()]
    if not labels:
        raise ValueError("配位子に原子が無い")
    # 1 残基なので全部同じになる。違ったら最頻値（決定的に選ぶ）。
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(sorted(counts), key=lambda label: counts[label])


#: ハロゲン（`XBDonor` の供与原子）。
_HALOGENS = frozenset({9, 17, 35, 53, 85})

#: H 結合・ハロゲン結合の受容原子になる元素（N・O・S・Se）。
_ACCEPTORS = frozenset({7, 8, 16, 34})

#: `atoms[0]` が**その種の鍵になる原子**でなければならない種 → 元素の集合。
#: `_DISPLAYED_ATOM` に無い種は `atoms[0]` が描かれるので、ここで先頭を決める。
#:
#: レビュー指摘 [P2]: `ligand_atom_names` は名前順なので、C=O の `XBAcceptor` は
#: `C1;O2` の順で保存され、**先頭の C1 に辺が付いた**。受容原子は O である。
_KEY_ELEMENTS_FIRST: dict[str, frozenset[int]] = {
    "XBAcceptor": _ACCEPTORS,
    "HBAcceptor": _ACCEPTORS,
}

#: `atoms[1]` が描かれる種（prolif の `_DISPLAYED_ATOM`）→ そこに来るべき元素。
#:
#: レビュー指摘 [P2]: C–Br の `XBDonor` は `Br2;C1` の順で保存され、**両方が
#: 重原子なので並べ替えが起きず、2 番目の C1 が描かれた**。供与原子はハロゲンである。
_KEY_ELEMENTS_SECOND: dict[str, frozenset[int]] = {
    "XBDonor": _HALOGENS,
    "HBDonor": frozenset({1}),  # 供与体に付いた水素
}


def _ordered_for_display(
    interaction: str, indices: list[int], molecule: Any
) -> tuple[tuple[int, ...], str | None]:
    """prolif が描く原子が**その種の鍵になる原子**になるように並べる。

    `_DISPLAYED_ATOM` が `{"HBDonor": 1, "XBDonor": 1}` なので、この 2 種では
    `atoms[1]`、それ以外では `atoms[0]` が描かれる（実測で確認）。
    `ligand_atom_names` は綴り順に潰れていて元の順序が無いので、**順序は
    化学から決め直す**（原子名では決められない。単独の Hg イオンは原子名が `HG1`）。
    """

    def element(index: int) -> int:
        return int(molecule.GetAtomWithIdx(index).GetAtomicNum())

    wanted_second = _KEY_ELEMENTS_SECOND.get(interaction)
    if wanted_second is not None:
        key = [index for index in indices if element(index) in wanted_second]
        rest = [index for index in indices if element(index) not in wanted_second]
        if not key and wanted_second == frozenset({1}):
            # **供与体の水素を分子から補う。** `point_atoms` は重原子しか
            # 挙げないことがあり、そのまま渡すと prolif が `atoms[1]` を引いて
            # IndexError になる。
            for index in rest:
                for neighbour in molecule.GetAtomWithIdx(index).GetNeighbors():
                    if neighbour.GetAtomicNum() == 1:
                        key = [int(neighbour.GetIdx())]
                        break
                if key:
                    break
        if not key:
            return (), f"{interaction} の鍵になる原子が無い（描画原子を決められない）"
        return (*rest, key[0]), None

    wanted_first = _KEY_ELEMENTS_FIRST.get(interaction)
    if wanted_first is not None:
        key = [index for index in indices if element(index) in wanted_first]
        rest = [index for index in indices if element(index) not in wanted_first]
        if not key:
            return (), f"{interaction} の受容原子が無い（描画原子を決められない）"
        return (key[0], *rest), None

    return tuple(indices), None


def _ligand_atoms_for(
    row: dict[str, Any], interaction: str, molecule: Any, by_name: dict[str, int]
) -> tuple[tuple[int, ...], str | None]:
    """その行のリガンド原子番号の並び。駄目なときは `(空, 理由)`。

    **どの原子名を使うかは 3 通りある。**

    | 種 / 定義 | 使う名前 | 理由 |
    |---|---|---|
    | π 系 | `point_atoms`（環の全原子） | prolif が重心を計算するので環が要る |
    | `point_atoms` が**単原子** | `point_atoms` | その行の点はその 1 原子。行ごとに分かれる |
    | それ以外 | `ligand_atom_names` | 実際に触った原子に辺を引く |

    レビュー指摘 [P1]: 接触原子（`ligand_atom_names`）は**群の全ての観測を
    合わせた集合**なので、サブサイトに分かれた行でも同じ値になる。実測 —
    同じ Asp に O1 と O6 が 12 フレーム中 6 回ずつ交互に接触する入力では、CSV は
    `point_atoms` が O1 と O6 の 2 行を出すのに `ligand_atom_names` はどちらも
    `O1;O6` で、そのまま渡すと 2 行が同じ鍵に潰れて **O1 に占有率 100% の辺が
    1 本**描かれた。**単原子の定義ならそれを使えば行ごとに分かれる。**

    **単原子に限るのは、群の定義で辺の相手を見失わないため。** `LumpedHydrophobe`
    の `point_atoms` は環や鎖の全原子なので、それを渡すと `atoms[0]`（prolif が
    描く原子）が綴り順で決まる環の 1 原子になり、**実際に触った原子と無関係の
    場所に辺が付く**。実測で `runs/ff-verify` の辺が 10 本から 4 本に減り、
    接触していない環原子に寄った（この指摘の修正中に出した退行）。
    """
    definition = _definition_atoms(row)
    if interaction in PI_INTERACTIONS or len(definition) == 1:
        names = definition or _names_of(row.get("ligand_atom_names"), ";")
    else:
        names = _names_of(row.get("ligand_atom_names"), ";") or definition
    if not names:
        return (), "リガンド側の原子名が空"

    indices: list[int] = []
    unknown: list[str] = []
    for name in names:
        index = by_name.get(name.upper())
        if index is None:
            unknown.append(name)
        elif index not in indices:
            indices.append(index)
    if unknown:
        # **推測で埋めない。** 名前が分子に無いなら、原子の並びか命名規則が
        # 変わったということで、別の原子を指すより落ちるほうがよい。
        return (), f"分子に無い原子名: {','.join(sorted(unknown))}"

    if interaction in PI_INTERACTIONS and len(indices) < _MIN_RING_ATOMS:
        return (), f"環の重心に要る原子が足りない（{len(indices)} < {_MIN_RING_ATOMS}）"

    return _ordered_for_display(interaction, indices, molecule)


def _without_colliding_centroids(edges: list[dict[str, Any]], drawn: Drawn) -> list[dict[str, Any]]:
    """同じ `(残基, 種)` に向かう π の辺を 1 本に絞る。**絵が嘘をつくのを防ぐ。**

    レビュー指摘 [P2]: prolif 2.2.3 の `_make_interactions` は環の重心ノードの
    ID を `f"centroid({リガンド}, {残基}, {種})"` で作り、**原子集合を含めない**。
    ビフェニルの 2 環がそれぞれ同じ `PHE10.A` と `FaceToFace` 接触する入力では、
    2 行目の座標が 1 行目を上書きし、**両方の辺が同じ環を指した**。

    **固定した版ではこれを正しく描けない。** ID を分ける手段が無く（ラベルも色も
    凡例もあの文字列から引かれる）、内部を書き換えるのは版が動いた日に壊れる。
    だから**間違った絵を出す代わりに、占有率が高い環だけを描いて落とした環を
    記録に残す**。落ちた環は記録を読めば分かるが、間違った環は絵から分からない。
    """
    kept: list[dict[str, Any]] = []
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for edge in edges:
        if edge["interaction"] not in PI_INTERACTIONS:
            kept.append(edge)
            continue
        key = (str(edge["protein"]), str(edge["interaction"]))
        rival = best.get(key)
        if rival is None:
            best[key] = edge
            continue
        loser, winner = (
            (rival, edge) if float(edge["weight"]) > float(rival["weight"]) else (edge, rival)
        )
        best[key] = winner
        drawn.dropped.append(
            {
                "reason": "同じ残基・同じ種に向かう別の環（prolif 2.2.3 は重心ノードを"
                "(リガンド, 残基, 種) で作るので区別できない。占有率の高い環を描いた）",
                "what": f"{key[0]} {key[1]} 原子 {loser['atoms']}",
                "occupancy": loser["weight"],
            }
        )
    kept.extend(best[key] for key in sorted(best))
    return sorted(kept, key=lambda edge: (str(edge["protein"]), str(edge["interaction"])))


def _atom_occupancy(row: dict[str, Any]) -> float | None:
    """その行（＝その原子群）に帰属する占有率。

    レビュー指摘 [P1]: `occupancy` は**群全体**の値である。群がサブサイトに
    分かれた行にそれを付けると、原子ごとの辺に群の占有率が乗る。実測 — 同じ Asp に
    O1 と O6 が 12 フレーム中 6 回ずつ交互に接触する入力で、各行は
    `subsite_occupancy=0.5` なのに辺は**占有率 100%** で描かれた。

    `subsite_occupancy` は「全点に対するその塊の割合」（`stats/cluster.Subsite`
    の `fraction`）なので、積がその塊に帰属する占有率になる。サブサイトが
    1 つの行では `subsite_occupancy` が 1.0 なので、積は `occupancy` のままである。
    """
    occupancy = _float_or_none(row.get("occupancy"))
    if occupancy is None:
        return None
    fraction = _float_or_none(row.get("subsite_occupancy"))
    subsites = _float_or_none(row.get("n_subsites"))
    if fraction is None or subsites is None or subsites <= 1:
        return occupancy
    return occupancy * fraction


def records_for(
    rows: list[dict[str, Any]],
    molecule: Any,
    *,
    min_occupancy: float = 0.1,
) -> Drawn:
    """出力 CSV の行から `LigNetwork` の DataFrame の素を作る。

    **主の行だけを使う**（`candidate_of` が空）。候補の行は同じ接触の別の座標
    定義で、2D 図では同じ辺になるので重ねる意味が無い（実測で、低分子の run は
    80 行中 70 行が候補）。
    """
    by_name = atom_indices_by_name(molecule)
    ligand = ligand_label(molecule)
    drawn = Drawn()
    seen: dict[tuple[str, str, tuple[int, ...]], dict[str, Any]] = {}
    n_candidates = 0

    for row in rows:
        if text_of(row.get("candidate_of")):
            n_candidates += 1
            continue
        interaction = text_of(row.get("interaction_type"))
        label = protein_label(row)
        occupancy = _atom_occupancy(row)
        if occupancy is None or occupancy < min_occupancy:
            drawn.dropped.append(
                {
                    "reason": f"占有率が {min_occupancy} 未満（または未測定）",
                    "what": f"{label} {interaction}",
                    "occupancy": occupancy,
                }
            )
            continue
        indices, problem = _ligand_atoms_for(row, interaction, molecule, by_name)
        if problem is not None:
            drawn.dropped.append(
                {"reason": problem, "what": f"{label} {interaction}", "occupancy": occupancy}
            )
            continue

        key = (label, interaction, indices)
        entry = {
            "ligand": ligand,
            "protein": label,
            "interaction": interaction,
            "components": "ligand_protein",
            "atoms": indices,
            "distance": _float_or_none(row.get("mean_distance_a")) or 0.0,
            "weight": occupancy,
        }
        existing = seen.get(key)
        if existing is None:
            seen[key] = entry
            continue
        # 同じ (残基, 種, 原子) の行が複数（サブサイトに分かれた行など）。
        # **1 本の辺に畳み、占有率の大きい方を残す。** サブサイトは 3D の概念で、
        # 2D では同じ辺になる。
        drawn.dropped.append(
            {
                "reason": "同じ (残基, 種, 原子) の 2 行目（1 本の辺に畳んだ）",
                "what": f"{label} {interaction}",
                "occupancy": occupancy,
            }
        )
        if occupancy > float(existing["weight"]):
            seen[key] = entry

    if n_candidates:
        drawn.dropped.append(
            {
                "reason": "候補の行（同じ接触の別の座標定義。2D では同じ辺になる）",
                "what": f"{n_candidates} 行",
                "occupancy": None,
            }
        )
    # **並びを鍵から決める。** 入力の行順に依らせると、同じ成果物から作った図の
    # 辺の順序が経路（`run` と `report`）で変わり得る。
    drawn.edges = _without_colliding_centroids([seen[key] for key in sorted(seen)], drawn)
    return drawn


def build_network(drawn: Drawn, molecule: Any) -> Any:
    """`LigNetwork` を組む。**ポーズの立体配座に 2D を合わせる**（できれば）。

    合わせると 2D 図の左右が 3D の見え方と揃うので、2 つの出力を並べて読める。
    `GenerateDepictionMatching3DStructure` は分子によっては失敗するので、
    失敗したら素の 2D 座標に落として**どちらを使ったかを記録に残す**。
    """
    import pandas as pd
    from prolif.plotting.network import LigNetwork

    if not drawn.edges:
        # **名指しで落ちる。** 空の表を `set_index` に渡すと pandas の
        # `KeyError: "None of [...] are in the columns"` になり、ノートブックを
        # 開いた人には何が起きたか分からない（実測で踏んだ）。出す辺が無いのは
        # 設定で起こり得る状態なので、理由を言う。
        raise ValueError(
            "出す辺が 1 本も無いので 2D 図を組めない。"
            f"落とした行: {len(drawn.dropped)} 件（理由は `Drawn.dropped`）。"
            "占有率の閾値を下げるか、候補でない行があるかを確かめること"
        )

    frame = (
        pd.DataFrame(drawn.edges)
        .set_index(["ligand", "protein", "interaction", "atoms"])
        .reindex(columns=["weight", "distance", "components"])
    )
    try:
        network = LigNetwork(frame, molecule, use_coordinates=True, flatten_coordinates=True)
    except Exception:  # pragma: no cover - 分子によっては整列が通らない
        network = LigNetwork(frame, molecule, use_coordinates=False)
        drawn.used_pose_coordinates = False
    else:
        drawn.used_pose_coordinates = True
    return network


def write_lignetwork(
    path: str | Path,
    rows: list[dict[str, Any]],
    ligand_sdf: str | Path,
    *,
    min_occupancy: float = 0.1,
) -> tuple[Path | None, dict[str, Any]]:
    """2D 相互作用図の HTML を書く。**出す辺が無ければ書かず、古い図を消す。**

    返すのは `(書いたパス or None, 記録)`。空の図を書かないのは、
    「相互作用が無い」と「閾値で全部落ちた」を見分けられなくするため —
    記録には落とした理由が残る。

    **前回の図が残っていたら消す。** レビュー指摘 [P2]: 占有率 0.4 の 1 行を
    `--min-occupancy 0.1` で出し、同じ run に `0.9` を指定すると `n_edges=0` でも
    `lignetwork.pose_0.html` が前回の内容で残り、**新しい条件で除外した接触が
    `exports/` から開けた**。書かない判断をしたなら、古い答えも残してはいけない。
    """
    molecule = read_ligand(ligand_sdf)
    drawn = records_for(rows, molecule, min_occupancy=min_occupancy)
    target = Path(path)
    if not drawn.edges:
        payload = drawn.payload()
        payload["note"] = "出す辺が 1 本も無いので HTML を書いていない"
        if target.exists():
            target.unlink()
            payload["note"] += "。**前回の図は消した**（古い条件の答えを残さない）"
            payload["removed_stale"] = str(target)
        return None, payload

    network = build_network(drawn, molecule)
    # **`save` に書き込みハンドルを渡す**（file-like を受ける）。公開 API を
    # 使いながら、書き込みは `atomic_write` に通す。
    with atomic_write(target) as handle:
        network.save(handle)
    payload = drawn.payload()
    payload["path"] = str(target)
    payload["note"] = (
        "辺の太さは占有率。**表示時に unpkg から vis-network を読む**ので"
        "ネットワークが要る（3D のページとは依存先が別）。画像で要るときは"
        "図を右クリックして保存する"
    )
    return target, payload


__all__ = [
    "DONOR_INTERACTIONS",
    "PI_INTERACTIONS",
    "Drawn",
    "atom_indices_by_name",
    "build_network",
    "ligand_label",
    "normalise_chain",
    "protein_label",
    "read_ligand",
    "records_for",
    "residue_label",
    "text_of",
    "write_lignetwork",
]
