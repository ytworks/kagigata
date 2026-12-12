"""配置済み配位子の SDF を読む。**化学と座標の両方をこのファイルが決める。**

スナップショットの低分子の形では、配位子は入力 PDB の**外**にある。SDF が持つのは:

- **結合次数と形式電荷** — PDB はどちらも持たない。無いと `LIG` は距離だけの単結合で
  組まれ、実測でベンザミジンが `NC(N)C1CCCCC1`（電荷なし・芳香性なし・二重結合なし）
  になり、`Cationic` / `Aromatic` / `PosIonizable` が**原理的に検出されない**。
- **座標** — 入力 PDB と同じ座標系であることを要求する（オーナー判断）。

**なぜ `inputs/` に在るか。** これは入力ファイルの読み取りと検証であり、
層の順序（`(io,inputs) < (frame,pharm,stats) < (engines,prep) < … < (stages)`）から
`inputs` は `prep` を import できない。逆向き（`prep` や `stages` がここを使う）は
できるので、**検証と頭部が同じ読み取りを共有できる**のはこの置き場だけである。
同じファイルを 2 か所で別々に読むと、検証が通した入力で頭部が落ちる。

## 水素は足すが、プロトン化状態は直さない

**暗黙の水素が残っていれば** `AddHs(addCoords=True)` で足す。「水素が 1 つでも
あるなら足さない」ではない — 環の水素だけを明示して供与体の N–H を暗黙のまま
残す SDF は現実にあり、そのとき**供与体の水素だけが原子として存在しない**まま
下流に行って H 結合が検出されなくなる。

足した**位置は結合の幾何から理想化したもの**で、測ったものではない。だから
記録は数で持つ（`n_hydrogens_in_file` / `n_hydrogens_added` /
`hydrogens_were_partial`）。真偽値 1 つだと「ファイルに水素が在った」と
「全ての水素が在った」が同じに見える。

そして**プロトン化状態は SDF の形式電荷が決める** — 受容体は `prep.ph` で
PDBFixer が決めるのに対し、配位子はこのファイルが決めるという非対称があるので、
記録に残して利用者に見せる。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ErrorCode, KagigataError


class LigandFileError(KagigataError):
    """配置済み配位子の SDF を使えない。"""

    def __init__(self, message: str, hint: str) -> None:
        super().__init__(ErrorCode.INVALID_LIGAND_SDF, message, hint)


@dataclass(frozen=True)
class PosedLigand:
    """読み終わった配置済み配位子。

    `molecule` の**原子の順序がそのまま下流の契約**になる
    （`prep/ligand_topology.add_ligand` が `<元素記号><番号+1>` で名前を付け、
    同じ分子から `ligand.sdf` を書く）。別の分子から書き直してはいけない。
    """

    molecule: Any
    heavy_coordinates: np.ndarray
    record: dict[str, Any]


def _after_first_record(path: Path) -> int:
    """最初の `$$$$` 行より後ろにある**空白以外**の文字数。無ければ 0。

    `$$$$` を含む行が無ければ 0（終端を書かない書き手もいる。そのときは
    レコード数の検査が受け持つ）。
    """
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:  # pragma: no cover - 直前に is_file() を見ている
        return 0
    for position, line in enumerate(lines):
        if line.strip() == "$$$$":
            return len("".join(lines[position + 1 :]).strip())
    return 0


def _implicit_hydrogens(molecule: Any) -> int:
    """原子として存在しない水素の数（暗黙 ＋ 明示個数プロパティ）。

    `includeNeighbors=False` が要点で、**既に原子として在る水素は数えない**。
    これが 0 なら足すものは無い。
    """
    return sum(atom.GetTotalNumHs(includeNeighbors=False) for atom in molecule.GetAtoms())


def _coordinates(molecule: Any) -> np.ndarray:
    conformer = molecule.GetConformer()
    return np.array(
        [list(conformer.GetAtomPosition(index)) for index in range(molecule.GetNumAtoms())],
        dtype=float,
    )


def read_posed_ligand(path: str | Path, *, add_hydrogens: bool = True) -> PosedLigand:
    """SDF を読んで検証する。使えなければ `LigandFileError` を上げる。

    **分子が 2 つ以上ある SDF は拒否する。** 先頭を黙って採ると、どのポーズを
    解析したのかが成果物から分からなくなる（家の規則: 黙って解決せず拒否）。
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    from ..files import sha256_of

    resolved = Path(path)
    if not resolved.is_file():
        raise LigandFileError(
            f"{resolved} が無い",
            "LIGAND_SDF のパスを確かめること（CSV からの相対パスではなく、"
            "実行時の作業ディレクトリから解決される）",
        )
    try:
        supplier = Chem.SDMolSupplier(str(resolved), removeHs=False, sanitize=True)
        # **数えるのを列挙より先にする。** `len()` は列挙で値が変わる
        # （レビュー指摘 [P2] 2 巡目。実測: 正常な 1 件の後ろに `junk` と `$$$$` の
        # 2 行を足した SDF で、**列挙前は 2、列挙後は 1**。読めない短いレコードに
        # 当たった時点で RDKit が数え直すため）。列挙してから数えていたので、
        # 1 件と読めて検査を素通りし、**先頭を黙って採っていた。**
        n_entries = len(supplier)
        molecules = [molecule for molecule in supplier if molecule is not None]
    except OSError as error:
        raise LigandFileError(
            f"{resolved} を読めない（{error}）",
            "パスとファイルの中身を確かめること",
        ) from error

    # **読めた数ではなくレコードの数を見る。** 読めた数だけを見ていると、
    # 末尾に sanitize で落ちるレコードがある SDF（実測で 5 価の炭素を足すと
    # `len(supplier)=2` / 読めたのは 1 件）が `len(molecules) > 1` を通り抜け、
    # **先頭を黙って採る**ことになる。家の規則は「黙って解決せず拒否」である。
    #
    # 限界を正直に: 冒頭に `$$$$` の無いごみを足しても数に現れないことがある。
    # 数えられるのは RDKit がレコードの始まりと見なせるものだけである。
    if n_entries > 1:
        raise LigandFileError(
            f"{resolved} に {n_entries} 件のレコードがある（RDKit が読めたのは {len(molecules)} 件）",
            "1 レコードだけを含む SDF に分けること。複数のポーズを 1 ファイルに入れると、"
            "どのポーズを解析したのかが成果物から分からない",
        )
    # **RDKit が数え切れない分も、テキストで見る。**
    #
    # **第 1 レコードの終端より後ろに、空白以外の内容があれば拒否する。**
    #
    # RDKit の数え方では捕まらない 2 レコード目がある（レビュー指摘 3 巡目 [P2]）。
    # 実測: 正常な SDF を 2 つ連結し、最初の `$$$$` と 2 つ目のブロックのあいだに
    # 空行を 3 行挟むと、**分子ブロックと `$$$$` が各 2 個あるのに
    # `len(supplier)` は列挙前も後も 1** になり、`validate` が `valid: true` を
    # 返していた。2 つ目のポーズを黙って捨てることになる。
    #
    # 判定はテキストで行う（RDKit の数え方に依らない唯一の手がある場所）。
    # 末尾の空行は許す — 書き手によって付くし、情報を運ばない。
    trailing = _after_first_record(resolved)
    if trailing:
        raise LigandFileError(
            f"{resolved} の最初の `$$$$` より後ろに内容がある（{trailing} 文字）",
            "1 レコードだけを含む SDF に分けること。**RDKit が数えないレコードもある** — "
            "空行を挟んだ 2 つ目の分子は 1 件として読めてしまうので、"
            "テキストとして見ている（末尾の空行は許す）",
        )
    if not molecules:
        raise LigandFileError(
            f"{resolved} から分子を 1 つも読めない（レコード {n_entries} 件）",
            "RDKit が読める SDF か確かめること。sanitize に失敗する価数や芳香環はここで落ちる",
        )

    molecule = molecules[0]
    if molecule.GetNumConformers() == 0:
        raise LigandFileError(
            f"{resolved} の分子に 3D 配座が無い",
            "配置済みの座標を持つ SDF を渡すこと（この経路は配座を発生させない）",
        )
    if not molecule.GetConformer().Is3D():
        raise LigandFileError(
            f"{resolved} の配座が 2D である",
            "3D の配座を持つ SDF を渡すこと。2D の座標はポケットの中の位置を表さない",
        )

    coordinates = _coordinates(molecule)
    if not np.all(np.isfinite(coordinates)):
        raise LigandFileError(
            f"{resolved} の座標に有限でない値がある",
            "SDF の座標欄を確かめること（NaN や inf は位置を表さない）",
        )

    # **「水素が 1 つでもあるか」ではなく「暗黙の水素が残っているか」を見る。**
    #
    # 部分的に明示された SDF は現実にある（描画ソフトが環の水素だけを書き、
    # アミジンやヒドロキシルの N–H / O–H を暗黙のまま残す）。「1 つでもあれば
    # 足さない」という条件だと、**供与体の水素だけが原子として存在しないまま
    # 下流に行く**。ProLIF は原子としての水素を見るので、その H 結合は
    # 原理的に検出されない（実測で Pro36 との 2.80 Å の H 結合が消えた）。
    #
    # `AddHs(addCoords=True)` は既存の原子を動かさない（実測で最大移動 0 Å）。
    # 足りない分だけを足すので、明示された水素の座標は SDF のものが残る。
    n_hydrogens_in_file = sum(1 for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 1)
    implicit_before = _implicit_hydrogens(molecule)
    n_hydrogens_added = 0
    if add_hydrogens and implicit_before > 0:
        molecule = Chem.AddHs(molecule, addCoords=True)
        coordinates = _coordinates(molecule)
        n_hydrogens_added = (
            sum(1 for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 1) - n_hydrogens_in_file
        )

    heavy = np.array(
        [coordinates[atom.GetIdx()] for atom in molecule.GetAtoms() if atom.GetAtomicNum() != 1],
        dtype=float,
    )
    if heavy.size == 0:
        raise LigandFileError(
            f"{resolved} の分子に重原子が無い",
            "水素だけの分子は配位子にならない",
        )

    record: dict[str, Any] = {
        "path": str(resolved),
        "sha256": sha256_of(resolved),
        "n_atoms": int(molecule.GetNumAtoms()),
        "n_heavy_atoms": int(heavy.shape[0]),
        # **水素を足したかを記録する。** 足した位置は結合の幾何から理想化したもので、
        # 測ったものではない。そしてプロトン化状態は SDF の形式電荷が決めている
        # （受容体は prep.ph で決まるので、ここに非対称がある）。
        #
        # 数で持つのは、**部分的に明示された SDF を区別できるようにする**ため。
        # 真偽値 1 つだと「ファイルに水素が在った」と「全ての水素が在った」が
        # 同じに見え、理想化した供与体の水素が測った座標のふりをする。
        "n_hydrogens_in_file": n_hydrogens_in_file,
        "n_hydrogens_added": int(n_hydrogens_added),
        "hydrogens_added": n_hydrogens_added > 0,
        "hydrogens_were_partial": n_hydrogens_in_file > 0 and n_hydrogens_added > 0,
        "net_charge": int(Chem.GetFormalCharge(molecule)),
        "formula": rdMolDescriptors.CalcMolFormula(molecule),
        "canonical_smiles": Chem.MolToSmiles(Chem.RemoveHs(molecule)),
    }
    return PosedLigand(molecule=molecule, heavy_coordinates=heavy, record=record)


__all__ = ["LigandFileError", "PosedLigand", "read_posed_ligand"]
