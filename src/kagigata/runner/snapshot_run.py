"""スナップショットの run。**MD も GPU も無い。構造 1 枚を 1 フレームとして渡す。**

MD の経路（`runner/pipeline.py`）との違いは 3 つだけで、尾部（解析 → 順位付け →
出力）は**同じ関数を通る**:

1. 供給者が居ない。`Supervisor` も GPU プールも作らない。
2. 軌道の代わりに、頭部が書いたトポロジ PDB をそのまま 1 フレームの軌道として渡す
   （MDAnalysis は PDB を 1 フレームの軌道として読む）。
3. 行ごとの所要が秒なので、再開の単位は「構造を作り直すか」だけである
   （`prepare_snapshot` の再利用判定）。尾部は毎回走り直す。

**成果物の形は MD の run と同じにする。** 呼び手（AI エージェント）にとって
区別が付かないことが要件なので、行ループと payload は `runner/pipeline.py` の
ものを共有する。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Final

from ..config.schema import Config
from ..errors import ExitCode
from ..inputs.rows import SnapshotRow
from ..specs import PoseSpec
from .rundir import RunDir

#: MD の要約の代わりに置く記録。**`applicable: False` を名乗る。**
#:
#: 空の辞書にすると、`provenance.qc.md` を読んだ人が「MD は走ったが何も記録が
#: 無い」と読む。走っていないことは測定の前提なので、明示的に言う。
SNAPSHOT_MD_SUMMARY: Final[dict[str, Any]] = {
    "applicable": False,
    "n_jobs": 0,
    "n_done": 0,
    "n_failed": 0,
    "n_interrupted": 0,
    "gpu_uuids": [],
    "failed": [],
    "note": (
        "snapshot モードは MD を走らせない。投入した構造そのものを 1 フレームとして"
        "解析している。占有率・寿命・再現性・信頼区間は時間の情報を要求するので、"
        "出力では空になる（空は「測っていない」であって 0 ではない）"
    ),
}


def snapshot_inputs(poses: list[PoseSpec], row: SnapshotRow) -> dict[int, list[Any]]:
    """頭部が書いた構造から 1 フレームの `TrajectoryInput` を作る。

    **ポーズごとに分けて返す**（MD 経路と同じ形）。スナップショットのポーズは
    常に 1 つだが、尾部の署名を変えないために同じ辞書で返す。
    """
    from ..frame.inputframe import InputFrame
    from ..stages.analyze import TrajectoryInput
    from ..stages.snapshot import FRAME_PDB, run_id_of
    from .restore import (
        _anchor_for,
        _frame_for_subset,
        _input_conformer_for,
        _ligand_sdf_for,
    )

    inputs: dict[int, list[Any]] = {}
    for pose in poses:
        topology = Path(pose.system_dir).parent / "rep_0" / FRAME_PDB
        if not topology.exists():  # pragma: no cover - 頭部が必ず書く
            continue
        frame = InputFrame.load(pose.frame_dir)
        inputs.setdefault(pose.pose_index, []).append(
            TrajectoryInput(
                run_id=run_id_of(row.row_id),
                topology=topology,
                # **同じ PDB を軌道として渡す。** MDAnalysis は PDB を 1 フレームの
                # 軌道として読む。**`str` で渡すこと** — `Path` だと形式判定が
                # 壊れる（MD 経路が実測で踏んだ罠と同じ）。
                trajectory=str(topology),  # type: ignore[arg-type]
                ligand_chains=pose.ligand_chains,
                protein_chains=pose.receptor_chains,
                ligand_is_protein=pose.ligand.is_protein,
                ligand_resid_range=pose.ligand.resid_range,
                # **ボックスは無い。** ドッキングしていないので逃げるべき箱が無く、
                # `qc.box_margin_a` は適用されない（`pose_qc` が None で飛ばす）。
                # 配位子自身の広がりから箱を合成すると、**原理的に失敗し得ない
                # 検査**ができてしまい、検査が無いより悪い。
                box_centre=None,
                box_edges=None,
                # **`None` にしない。** 参照がトポロジ自身の座標になると
                # `coord_frame=input_pdb` の主張が検められないまま通る。
                input_frame=_frame_for_subset(frame, topology),
                ligand_sdf=_ligand_sdf_for(pose),
                anchor_positions=_anchor_for(pose),
                input_conformer=_input_conformer_for(pose),
                # **座標は既に入力 PDB の座標系にある。**
                #
                # 頭部は入力 PDB を読んで水素を足しただけで、重原子を 1 つも
                # 動かしていない。だから重ね合わせは恒等変換になる。走らせると
                # 2 つの困り方をする:
                #
                # 1. **落ちる。** 剛直コアは主鎖重原子 12 個以上を要求するので、
                #    小さな受容体（ペプチドなど）は検証を通るのにここで落ちる
                #    （実測 8 個。レビュー指摘 [P2]）。
                # 2. **何も検めていないものに合格証を出す。** 恒等変換の
                #    RMSD 0.0 は `GREEN`（「座標を信じてよい」）になる。
                #
                # `input_frame` は渡し続ける（上のとおり、残基の同定と
                # `coord_frame` の主張の裏づけに使う）。
                coordinates_already_restored=True,
            )
        )
    return inputs


def run_snapshot_row(row: SnapshotRow, config: Config, run_dir: RunDir, *, reuse: bool) -> dict:
    """1 行を端から端まで。**MD の `run_row` と同じ形の結果を返す。**"""
    from .pipeline import analyse_and_export, head_poses

    started = time.perf_counter()
    poses = head_poses(row, config, run_dir, reuse=reuse)
    inputs = snapshot_inputs(poses, row)
    result = analyse_and_export(row, poses, inputs, config, run_dir, SNAPSHOT_MD_SUMMARY)
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def run_snapshot_pipeline(
    rows: list[SnapshotRow],
    config: Config,
    run_dir: RunDir,
    *,
    reuse: bool = True,
) -> tuple[dict[str, Any], ExitCode]:
    """全行。**行ループは MD 経路と共有する**（payload の形を構造で揃える）。"""
    from .rowloop import collect_rows

    return collect_rows(
        rows,
        mode="snapshot",
        run_dir=run_dir,
        gpu_uuids=[],
        run_one=lambda row: run_snapshot_row(row, config, run_dir, reuse=reuse),
    )


__all__ = [
    "SNAPSHOT_MD_SUMMARY",
    "run_snapshot_pipeline",
    "run_snapshot_row",
    "snapshot_inputs",
]
