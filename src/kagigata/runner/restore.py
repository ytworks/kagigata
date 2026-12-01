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
from ..files import read_json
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
    """低分子の化学を持つ SDF。**低分子で無ければ止める。**

    PPI では `None`（リガンドはタンパク質鎖で、残基テンプレートから正しく
    復元される）。

    **低分子でこれが無いなら解析を止める**（レビュー指摘の致命的なバグ）。
    結合次数と形式電荷は部分集合 PDB から復元できないので、黙って進むと
    **化学構造が変わったまま結果が出る**。実測 — 明示水素つきの酢酸イオンを
    トポロジ追加・部分集合 PDB の書き出し・テンプレート読み込みに通すと
    `CC(=O)[O-]`（電荷 −1）が `CC(O)O`（電荷 0）になり、元の `NegIonizable` と
    `ZnBinder` が特徴候補から消え、**元の分子に無い `Donor` が生じた**。
    同じ軌道で ARG22 とのイオン性接触 1 群が **0 群**になった。

    「電荷と芳香性が失われる」ことはこの docstring に以前から書いてあったのに、
    `None` を返して解析を続けていた。**知っていて黙って進むのが最悪である。**
    """
    from ..stages.prep_smallmol import LIGAND_SDF

    if pose.ligand.is_protein:
        return None
    candidate = pose.system_dir / LIGAND_SDF
    if candidate.exists():
        return candidate
    raise PipelineError(
        ErrorCode.RESUME_STATE_MISSING,
        f"{pose.row_id} pose {pose.pose_index}: 低分子の化学を持つ {LIGAND_SDF} が無い"
        f"（{candidate}）。結合次数と形式電荷は部分集合 PDB から復元できないので、"
        "このまま解析すると**別の分子**の結果が出る"
        "（実測: 酢酸イオン `CC(=O)[O-]` が `CC(O)O` になり、"
        "`NegIonizable` と `ZnBinder` が消えて元に無い `Donor` が生じ、"
        "イオン性接触が 1 群から 0 群になった）",
        "`kagigata run` で系を作り直すこと（SDF を残す前に作られた run は"
        "そのままでは再解析できない）",
        locus={"row": pose.row_id, "pose": pose.pose_index, "dir": str(pose.system_dir)},
    )


def _frame_for_subset(frame: Any, subset_topology: Path) -> Any:
    """全系の原子対応を、部分集合トポロジの番号に読み替える。

    MD は**リガンド＋ポケット 10 Å の残基だけ**を軌道に書く（計画 §7）。したがって
    解析が読むトポロジの原子番号は全系の番号ではない。

    ## 鍵で引き直してはいけない

    レビュー指摘 [P1]: 以前は部分集合 PDB を読み直し、
    `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で入力 PDB に当て直していた。
    ところが mdtraj の PDB 書き出しで**挿入コードが落ち、負の残基番号が
    9999 になる**（実測）。`14` と `14A` の鍵が衝突するので、復元が
    **同番号の別残基の座標**を拾う。実測 — ポケットの番号を `13 / 14` から
    `14 / 14A` に変えるだけで、既知のベンゼン環中心が **0.7063 Å** ずれ、
    参照原子が 9 個未対応・12 個が別残基に対応した。局所フィット 1.0425 Å と
    ポーズ QC を通過するので、**出力を見ても気付けない**。

    だから MD が書いた `subset_atoms.json`（XTC 内番号 → 全系の原子番号）と
    調製時の対応（全系 → 入力 PDB）を継ぐ。**複数の部分集合原子が同じ入力
    原子に当たる場合は、その原子の対応を捨てる**（座標を確定しない）。

    その記録が無い古い run では鍵で引き直すしかないが、**衝突した鍵は捨てる**
    （黙って最初の 1 つを採ると、上の 0.7063 Å がそのまま起きる）。
    """
    from ..frame.inputframe import InputFrame, _atoms_of_pdb, _key_of
    from ..frame.subset import SUBSET_ATOMS_JSON

    subset_keys, _positions = _atoms_of_pdb(subset_topology)
    atom_map: dict[int, int] = {}
    how = ""

    table = subset_topology.parent / SUBSET_ATOMS_JSON
    system_indices: list[int] = []
    if table.exists():
        try:
            payload = read_json(table)
            system_indices = [int(value) for value in (payload.get("system_indices") or [])]
        except (OSError, ValueError, TypeError):
            system_indices = []

    if system_indices and len(system_indices) == len(subset_keys):
        # **記録した写像を継ぐ。** 全系 → 入力 PDB は調製時の対応。
        for subset_index, system_index in enumerate(system_indices):
            found = frame.atom_map.get(int(system_index))
            if found is not None:
                atom_map[subset_index] = int(found)
        how = "subset_atoms.json と調製時の対応を継いだ"
    else:
        # **挿入コードを無視して候補を数える。** 部分集合 PDB には挿入コードが
        # 無いので、入力側も `(鎖, 整数番号, 原子名)` で引く。
        #
        # レビュー指摘 [P1]: 挿入コードを**空として**照合していたので、
        # `Cys11` と `Ser11A` のうち **11A だけが保存範囲に入った**配座で、
        # 11A の 9 原子が入力の `11`（Cys）に当たった。剛体運動だけの
        # 40 フレームでも既知の環中心が **0.49677 Å** ずれ、判定は GREEN で
        # その点が必須クエリに入った（対応表があれば 0.00292 Å）。
        #
        # 候補が 2 つ以上あるなら**一意とみなさない**（対応を作らない）。
        input_keys, _ = _atoms_of_pdb(frame.input_pdb)
        candidates: dict[tuple[str, int, str], list[int]] = {}
        for index, (chain, resseq, _icode, name) in enumerate(input_keys):
            candidates.setdefault((chain, resseq, name), []).append(index)
        ambiguous = 0
        for subset_index, key in enumerate(subset_keys):
            chain, resseq, _icode, name = _key_of(*key)
            found = candidates.get((chain, resseq, name)) or []
            if len(found) == 1:
                atom_map[subset_index] = found[0]
            elif len(found) > 1:
                # 挿入コードの違う候補が複数ある。どれかは決まらない。
                ambiguous += 1
        how = "記録が無いので鍵で引き直した"
        if ambiguous:
            how += f"（挿入コードで一意に決まらない {ambiguous} 原子は対応させていない）"
            jsonio.progress(
                "frame_subset_ambiguous",
                n_atoms=int(ambiguous),
                subset_topology=str(subset_topology),
                note=(
                    "この run には原子対応表（subset_atoms.json）が無く、部分集合 PDB は"
                    "挿入コードを持たないので、挿入コードの違う残基を区別できない。"
                    "**座標を確定できない原子があるので、対応表付きで作り直すこと**"
                    "（`--force-rerun md`）"
                ),
            )

    # **同じ入力原子に 2 つ以上が当たったら、その対応は使わない。**
    seen: dict[int, int] = {}
    duplicated: set[int] = set()
    for subset_index, input_index in atom_map.items():
        if input_index in seen:
            duplicated.add(input_index)
        else:
            seen[input_index] = subset_index
    if duplicated:
        atom_map = {
            subset_index: input_index
            for subset_index, input_index in atom_map.items()
            if input_index not in duplicated
        }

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
            "n_subset_ambiguous": len(duplicated),
            "note": f"軌道は部分集合なので番号を読み替えた（{how}）",
        },
    )
