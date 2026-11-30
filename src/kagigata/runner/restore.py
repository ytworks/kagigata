"""保存したポーズから**解析の入力を復元する**部品。

`analyze --reanalyze` が「何から復元するか」を決めている場所で、
**どれも欠けると静かに壊れる**ものばかりである。

| 復元するもの | 欠けると |
|---|---|
| ポケットのアンカー | リガンドの参照座標が全 NaN になり、剛直コアの選択が数 Å ずれる |
| ドッキングボックス | `qc.box_margin_a` の検査が効かない（設定にあるのに効かない） |
| 配位子の SDF | PDB は電荷も結合次数も持たないので `Cationic`/`Aromatic` が原理的に出ない |
| 部分集合の原子対応 | 出力座標が MD の箱の座標系になり、`coord_frame` 列が嘘になる |

**取れないときは黙って進まない。** アンカーは低分子で取れなければ落ちる
（レビュー指摘 [P1]: `None` のまま進んでいた）。

`runner/pipeline.py` から切り出してある（1 モジュール 600 行の上限）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..errors import ErrorCode
from ..specs import PoseSpec
from .failure import PipelineError


def _box_of(pose: Any, which: str) -> tuple[float, float, float] | None:
    """ポーズの provenance からドッキングボックスを読む。

    **`pose.json` から読む**ので、`analyze --reanalyze` でも効く（低分子の
    ボックスは入力 CSV にしか無いが、再解析は CSV を読み直さない経路もある）。
    PPI にはボックスが無いので None。
    """
    values = (pose.provenance or {}).get(f"box_{which}")
    if not values or len(values) != 3:
        return None
    try:
        return (float(values[0]), float(values[1]), float(values[2]))
    except (TypeError, ValueError):
        return None


def _anchor_for(pose: PoseSpec) -> Any:
    """ドッキングポーズの座標（入力 PDB の座標系）。無ければ `None`。

    低分子は入力 PDB に存在しないので、これが無いとリガンドの参照座標が全部
    NaN になり、剛直コアの選択が壊れる（レビュー指摘 [P1]）。PPI では
    リガンド鎖が入力 PDB にあるので要らない。
    **低分子で取れなければ落ちる。** レビュー指摘 [P1]: 以前は `None` を返して
    先へ進んでいたので、旧 run の再解析とアンカー破損では**黙ってポケット
    距離によるコア選択が外れた**。壊れ方は「明らかに壊れる」ではなく
    「数 Å ずれる」なので、気付かずに結果を使ってしまう — この製品で最大の
    リスクとして計画 §15 が挙げている形そのものである。

    保存した配座（`ligand.sdf`）から復元できるならそうする。できなければ
    **行とポーズを名指しして止める**。
    """
    import numpy as np

    from ..stages.prep_smallmol import ANCHOR_NPY

    path = pose.frame_dir / ANCHOR_NPY
    if path.exists():
        # **読めること・形・有限値を全部確かめる。**
        #
        # レビュー指摘 [P2]: 実測で 3 つ素通りしていた —
        # 0 バイトの `.npy` は `EOFError`（`OSError`/`ValueError` では
        # 捕まらない）で**復元の前に例外**、NaN 入りの `(1,3)` と列数 6 の
        # `(1,6)` は**そのまま受理**された。アンカーはポケットの位置を距離で
        # 示すものなので、NaN や 6 列が入ると剛直コアの選択が静かに外れる。
        try:
            loaded = np.load(path)
        except Exception:
            loaded = None
        if _is_usable_anchor(loaded):
            return loaded

    if pose.ligand.is_protein:
        # PPI はリガンド鎖が入力 PDB にあるので要らない。
        return None

    recovered = _anchor_from_sdf(pose)
    if recovered is not None:
        jsonio.progress(
            "anchor_recovered_from_sdf",
            row=pose.row_id,
            pose=pose.pose_index,
            n_atoms=len(recovered),
            note=(
                f"{ANCHOR_NPY} が無いか壊れていたので、保存した配座からポケットのアンカーを復元した"
            ),
        )
        return recovered

    raise PipelineError(
        ErrorCode.RESUME_STATE_MISSING,
        f"{pose.row_id} pose {pose.pose_index}: ポケットのアンカーが無い"
        f"（{ANCHOR_NPY} も保存した配座も読めない）。"
        "低分子は入力 PDB に存在しないので、アンカーが無いと参照座標が全部 NaN に"
        "なり、剛直コアの選択が**数 Å ずれる形で**壊れる",
        "`kagigata run` で系を作り直すこと（アンカーを残す前に作られた run は"
        "そのままでは再解析できない）",
        locus={"row": pose.row_id, "pose": pose.pose_index, "dir": str(pose.frame_dir)},
    )


def _is_usable_anchor(array: Any) -> bool:
    """アンカーとして使える配列か。`(N, 3)` で N >= 1、すべて有限。

    **形と有限性を両方見る。** どちらが崩れても「明らかに壊れる」のではなく
    剛直コアの選択が数 Å ずれる形で壊れる（計画 §15）。
    """
    if array is None:
        return False
    try:
        values = np.asarray(array, dtype=float)
    except (TypeError, ValueError):
        return False
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 3:
        return False
    return bool(np.isfinite(values).all())


def _anchor_from_sdf(pose: PoseSpec) -> Any:
    """保存した配座（`ligand.sdf`）からアンカーを復元する。

    アンカーの用途は**ポケットの位置を距離で示すこと**なので、元の
    `anchor_positions.npy`（PDBQT の重原子＋極性水素）と原子数が違っても
    構わない。SDF は全原子を持つので、重原子だけを取る。
    """
    sdf = _ligand_sdf_for(pose)
    if sdf is None:
        return None
    try:
        import numpy as np
        from rdkit import Chem

        supplier = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False)
        molecule = next(iter(supplier), None)
        if molecule is None or molecule.GetNumConformers() == 0:
            return None
        positions = molecule.GetConformer().GetPositions()
        heavy = [index for index, atom in enumerate(molecule.GetAtoms()) if atom.GetAtomicNum() > 1]
        if not heavy:
            return None
        recovered = np.asarray(positions[heavy], dtype=float)
        # 配座から作ったものも同じ検査を通す（埋め込みが失敗した SDF は
        # NaN を持つことがある）。
        return recovered if _is_usable_anchor(recovered) else None
    except Exception:  # pragma: no cover - 読めないことは致命ではない（上で落ちる）
        return None


def _input_conformer_for(pose: PoseSpec) -> Any:
    """低分子の**投入ポーズ**の座標（入力 PDB の座標系、全原子の順）。

    ポーズ品質管理の基準に使う。`anchor_positions.npy` は重原子＋極性水素
    （PDBQT 由来）なので原子数が系と合わないことがある。系と同じ順序・
    同じ原子数を持つのは `ligand.sdf` の配座である
    （`stages/prep_smallmol.py` が `_add_ligand` と同じ分子から書いている）。
    """
    if pose.ligand.is_protein:
        return None  # PPI はリガンド鎖が入力 PDB にあるので参照座標から取れる
    sdf = _ligand_sdf_for(pose)
    if sdf is None:
        return None
    try:
        from rdkit import Chem

        supplier = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=False)
        molecule = next(iter(supplier), None)
        if molecule is None or molecule.GetNumConformers() == 0:
            return None
        positions = np.asarray(molecule.GetConformer().GetPositions(), dtype=float)
        return positions if np.isfinite(positions).all() else None
    except Exception:  # pragma: no cover - 読めないことは致命ではない
        return None


def _ligand_sdf_for(pose: PoseSpec) -> Path | None:
    """低分子の化学を持つ SDF（あれば）。

    PPI では `None`（リガンドはタンパク質鎖で、残基テンプレートから正しく
    復元される）。低分子では**これが無いと電荷と芳香性が失われる**。
    """
    from ..stages.prep_smallmol import LIGAND_SDF

    if pose.ligand.is_protein:
        return None
    candidate = pose.system_dir / LIGAND_SDF
    return candidate if candidate.exists() else None


def _frame_for_subset(frame: Any, subset_topology: Path) -> Any:
    """全系の原子対応を、部分集合トポロジの番号に読み替える。

    MD は**リガンド＋ポケット 10 Å の残基だけ**を軌道に書く（計画 §7）。したがって
    解析が読むトポロジの原子番号は全系の番号ではない。鍵（鎖・残基番号・挿入コード・
    原子名）で引き直せば、同じ入力 PDB の座標に辿り着く。
    """
    from ..frame.inputframe import InputFrame, _atoms_of_pdb, _key_of

    subset_keys, _positions = _atoms_of_pdb(subset_topology)
    # 入力 PDB 側の鍵 → 入力 PDB の原子番号。
    input_keys, _ = _atoms_of_pdb(frame.input_pdb)
    by_key: dict[tuple[str, int, str, str], int] = {}
    for index, key in enumerate(input_keys):
        by_key.setdefault(key, index)

    atom_map: dict[int, int] = {}
    for subset_index, key in enumerate(subset_keys):
        found = by_key.get(_key_of(*key))
        if found is not None:
            atom_map[subset_index] = found

    return InputFrame(
        input_pdb=frame.input_pdb,
        input_pdb_sha256=frame.input_pdb_sha256,
        atom_map=atom_map,
        input_positions=frame.input_positions,
        n_topology_atoms=len(subset_keys),
        provenance={
            **frame.provenance,
            "subset_topology": str(subset_topology),
            "n_subset_atoms": len(subset_keys),
            "n_subset_mapped": len(atom_map),
            "note": "軌道は部分集合なので、全系の番号から鍵で引き直した",
        },
    )
