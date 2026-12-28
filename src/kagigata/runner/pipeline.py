"""ステージを繋いで `kagigata run` の本体を動かす。

**手書きのランナーである**（Snakemake も Nextflow も使わない。計画 §9）。決定的な
理由は、再開を mtime ではなく**科学的設定の内容フィンガープリント**で判定しなければ
ならないこと。「`md.ns` を 20 から 50 に変えました」という対処可能なメッセージを
出すには、設定の差分を名指しで比べる必要があり、それは本質的に手書きになる。

    B(PPI):  prep_complex → split_chains → single_pose ─┐
                                                         ├→ build_systems → md
    A(低分子): prep_receptor → … → select_poses ────────┘   → fingerprint → rank
                                                             → pharmacophore → report

両頭部が `list[PoseSpec]` を出すので、ここから下は**どちらが走ったか知らない**。
低分子の頭部は CPU ワーカーで複数行を同時に調製できる。

**部分失敗は形を変えない。** 行ごとに失敗を抱えても JSON の形は成功時と同一で、
呼び出し側は `n_failed` と `failed[]` を読む（ankyra の規約）。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ExitCode, Interrupted
from ..files import atomic_write_json, read_json
from ..inputs.rows import Mode, PpiRow, SmallMoleculeRow, SnapshotRow
from ..io.vocabulary import SNAPSHOT_MODE
from ..seeds import seed_for
from ..specs import PoseSpec
from .decimation import reuse_decimated
from .docking import DockingBatches
from .failure import PipelineError, _no_inputs_error
from .jobs import md_made_from
from .md_job import SYSTEM_DIRNAME
from .reset import require_dispatched
from .restore import (
    _anchor_for,
    _box_of,
    _frame_for_subset,
    _input_conformer_for,
    _ligand_sdf_for,
)
from .rundir import RunDir
from .seeds_record import seeds_of
from .supervisor import JobState, MDJob, Supervisor

Row = SmallMoleculeRow | PpiRow | SnapshotRow


#: ポーズの仕様を置くファイル名。`pose_<n>/` に入る。
POSE_SPEC_NAME = "pose.json"


def head_poses(row: Row, config: Config, run_dir: RunDir, *, reuse: bool = True) -> list[PoseSpec]:
    """頭部を走らせて `PoseSpec` を出す。モードで分岐するのはここだけ。

    `reuse=False`（`--no-resume`）はスナップショットでだけ効く。MD の 2 モードは
    保存した系の再利用を**設定の照合で**判断していて（`prep/reference.py`）、
    そこは `--force-rerun` が受け持つ。
    """
    if isinstance(row, SnapshotRow):
        from ..stages.snapshot import pose_dir_of, prepare_snapshot

        poses = [
            prepare_snapshot(row, config, pose_dir_of(run_dir.row_dir(row.row_id)), reuse=reuse)
        ]
    elif isinstance(row, PpiRow):
        from ..stages.prep_ppi import POSE_INDEX, prepare_pose

        system_dir = run_dir.row_dir(row.row_id) / "md" / f"pose_{POSE_INDEX}" / SYSTEM_DIRNAME
        poses = [prepare_pose(row, config, system_dir)]
    else:
        # 低分子は `pose_<n>/system/` を `top_n` 個作る（`stages/prep_smallmol.py`）。
        from ..stages.prep_smallmol import prepare_poses

        poses = prepare_poses(row, config, run_dir.row_dir(row.row_id) / "md")

    # **仕様をディスクに残す。** 残さないと `analyze` が結合モードを復元できず、
    # 解析のやり直しがドッキングのやり直しから始まることになる（ポーズの
    # 由来は推測では復元できない。どの鎖がリガンドか、SDF がどれか、
    # ドッキングのスコアが何だったか）。
    for pose in poses:
        save_pose_spec(pose)
    return poses


def save_pose_spec(pose: PoseSpec) -> Path:
    """`PoseSpec` を `pose_<n>/pose.json` に書く。アトミックに置く。"""
    path = pose.system_dir.parent / POSE_SPEC_NAME
    atomic_write_json(path, pose.to_payload())
    return path


def load_pose_specs(row_md_dir: Path) -> list[PoseSpec]:
    """`rows/<ID>/md/pose_*/pose.json` を読んで `PoseSpec` に戻す。

    **無いものは飛ばす。** この仕組みより前に作られた run には `pose.json` が
    無いので、`analyze` 側で「作り直しが要る」と言えるようにする。
    """
    found: list[PoseSpec] = []
    for pose_dir in row_md_dir.glob("pose_*"):
        path = pose_dir / POSE_SPEC_NAME
        if not path.exists():
            continue
        found.append(PoseSpec.from_payload(read_json(path)))
    return sorted(found, key=lambda pose: pose.pose_index)


def md_jobs_of(poses: list[PoseSpec], row: Row, config: Config, run_dir: RunDir) -> list[MDJob]:
    """ポーズ × レプリカのジョブを組み立てる。**何も書かない。**

    `md_jobs_for` から切り出した。`analyze --reanalyze` はジョブの状態を
    読むだけなので、**書く側を呼びたくない**（再解析がジョブ記録を触るのは
    筋が違う。種や目標を書き戻すと、記録が「いつ書かれたか」の意味を失う）。

    **レプリカは独立な種から始める**（共有平衡化から分岐させると再現性の指標が
    同語反復に膨れる。計画 §6）。
    """
    replicas = row.replicas or config.md.replicas
    target_ns = row.md_ns or config.md.ns
    return [
        MDJob(
            row_id=row.row_id,
            pose=pose.pose_index,
            replica=replica,
            target_ns=target_ns,
            seed=seed_for(config.seed, row.row_id, pose.pose_index, replica),
            job_dir=run_dir.md_dir(row.row_id, pose.pose_index, replica),
        )
        for pose in poses
        for replica in range(replicas)
    ]


def md_jobs_for(poses: list[PoseSpec], row: Row, config: Config, run_dir: RunDir) -> list[MDJob]:
    """ポーズ × レプリカのジョブを作り、`job.json` に目標と種を書く。

    **進捗を消さない。** 既に `completed_ns` があるジョブはそれを保つ（再開の経路）。
    """
    jobs = md_jobs_of(poses, row, config, run_dir)
    for job in jobs:
        job.job_dir.mkdir(parents=True, exist_ok=True)
        # 既存記録の種や目標は、実際に投入するまで変更しない。取止め・再利用の
        # 際に、新しい条件で旧試行の記録や heartbeat を塗り替えてはいけない。
        if not job.state_path.exists():
            job.write_state(target_ns=job.target_ns, seed=job.seed, made_from=md_made_from(config))
    return jobs


def trajectory_inputs(
    poses: list[PoseSpec], jobs: list[MDJob], config: Config
) -> dict[int, list[Any]]:
    """完了したレプリカだけを、部分集合トポロジと原子対応が共通のポーズ別に返す。"""
    from ..frame.inputframe import InputFrame
    from ..stages.analyze import TrajectoryInput
    from .decimation import require_originals

    by_pose = {pose.pose_index: pose for pose in poses}
    inputs: dict[int, list[Any]] = {}
    for job in jobs:
        state = job.read_state()
        if str(state.get("state")) != str(JobState.DONE):
            continue
        pose = by_pose.get(job.pose)
        if pose is None:
            continue
        require_originals(job.job_dir)
        segments = sorted(job.job_dir.glob("traj.*.xtc"))
        topology = job.job_dir / "subset_topology.pdb"
        if not segments or not topology.exists():
            continue
        # **部分集合のトポロジに対する原子対応が要る。** 全系の `frame.json` は
        # 番号が合わないので、ここで部分集合に読み替える。
        frame = InputFrame.load(pose.frame_dir)
        inputs.setdefault(job.pose, []).append(
            TrajectoryInput(
                run_id=job.job_id,
                topology=topology,
                # MDAnalysis は軌道のリストを受けるので、セグメントは論理的に連結できる。
                #
                # 複数ファイルのときも MDAnalysis に渡す名前は文字列にする。
                trajectory=(
                    str(segments[0]) if len(segments) == 1 else [str(path) for path in segments]
                ),  # type: ignore[arg-type]
                ligand_chains=pose.ligand_chains,
                protein_chains=pose.receptor_chains,
                ligand_is_protein=pose.ligand.is_protein,
                # **出力をペプチド断片に限る**（`LIGAND_RESID_RANGE`）。
                ligand_resid_range=pose.ligand.resid_range,
                # **ボックスを渡す**（`qc.box_margin_a` の検査に要る）。
                box_centre=_box_of(pose, "center"),
                box_edges=_box_of(pose, "size"),
                input_frame=_frame_for_subset(frame, topology),
                ligand_sdf=_ligand_sdf_for(pose),
                # **低分子はアンカーを渡さないと参照座標が全 NaN になる。**
                anchor_positions=_anchor_for(pose),
                # **投入ポーズの座標**（ポーズ品質管理の基準）。
                input_conformer=_input_conformer_for(pose),
            )
        )
    _ = config
    return inputs


def run_row(
    row: Row,
    config: Config,
    run_dir: RunDir,
    supervisor: Supervisor,
    *,
    made_from: dict[str, Any],
    force: bool = False,
    docking: DockingBatches | None = None,
) -> dict[str, Any]:
    """1 行を端から端まで通す。例外は呼び出し側が行の失敗として扱う。"""
    started = time.perf_counter()
    require_dispatched(run_dir.row_dir(row.row_id))
    if not force:
        previous = reuse_decimated(run_dir.row_dir(row.row_id), config, row)
        if previous is not None:
            return previous
    poses = (
        docking.poses(row)
        if docking and isinstance(row, SmallMoleculeRow)
        else head_poses(row, config, run_dir)
    )
    jobs = md_jobs_for(poses, row, config, run_dir)

    md_summary = supervisor.run(jobs, made_from=made_from, force=force)
    if md_summary.get("stopped") or md_summary.get("n_interrupted"):
        raise Interrupted(
            "interrupted",
            f"{row.row_id}: MD を中断した",
            "強制再実行の指定を外し、同じ出力先で再開すること",
            details={"md": md_summary},
        )

    inputs = trajectory_inputs(poses, jobs, config)
    if not inputs:
        raise _no_inputs_error(row, md_summary)

    result = analyse_and_export(row, poses, inputs, config, run_dir, md_summary)
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def _snapshot_burial(poses: list[PoseSpec], pose_index: int) -> dict[str, float]:
    """頭部が測った「リガンドが覆った受容体残基の面積」を読む。無ければ空。"""
    for pose in poses:
        if pose.pose_index != pose_index:
            continue
        system = (pose.provenance or {}).get("system") or {}
        snapshot = system.get("snapshot") or {}
        found = snapshot.get("receptor_burial_a2")
        if isinstance(found, dict):
            return {str(key): float(value) for key, value in found.items()}
    return {}


def analyse_and_export(
    row: Row,
    poses: list[PoseSpec],
    inputs_by_pose: dict[int, list[Any]],
    config: Config,
    run_dir: RunDir,
    md_summary: dict[str, Any],
) -> dict[str, Any]:
    """尾部（解析 → 順位付け → 出力）を走らせる。

    **ポーズ（結合モード）ごとに解析する。** プールしないのは、収束していない
    ポーズをまたいで平均すると**どの軌道でも真でないキメラのファーマコフォア**が
    出るため（計画 §4.1）。行には `binding_mode_id` が入るので、どのポーズの
    結果かが出力から分かる。

    **順位はモードの中でだけ意味がある。** モードをまたいだ順位は、別の仮説を
    並べて比べることになるので付けない（`rank` は各モード内の値）。
    """
    from ..analysis.snapshot import finalise as snapshot_finalise
    from ..exports.csv_out import rows_for, write_csv
    from ..exports.kagiana_query import write_queries_per_mode
    from ..exports.pymol_out import write_pymol
    from ..exports.sidecar import build_provenance, write_provenance
    from ..io.frames import (
        COVERAGE_NAME,
        FRAMES_NAME,
        frame_rows,
        segment_identity,
        write_coverage,
        write_frames,
    )
    from ..io.versions import ANALYSIS_VERSION, RANKING_VERSION, SNAPSHOT_SCORE_VERSION
    from ..stages.analyze import analyze
    from .viewer import rows_by_mode_of, write_viewer_outputs

    # **スナップショットは軌道長 0。** `row.md_ns or config.md.ns` に任せると
    # `0.0 or 100.0 == 100.0` なので、既定値を falsy にしても直らない。
    # ここで 100.0 が入ると `md_ns_per_run` 列に「MD を流していない run が
    # 100 ns 走った」と書くことになる（ファイル中で最も直接的な嘘）。
    target_ns = 0.0 if row.mode == "snapshot" else (row.md_ns or config.md.ns)
    exports = run_dir.row_dir(row.row_id) / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    reference_pdb = str(row.pdb_path)

    rows: list[dict[str, Any]] = []
    #: ポーズごとの行。**kagiana のクエリはポーズごとに出す。**
    rows_by_pose: dict[int, list[dict[str, Any]]] = {}
    #: フレーム単位の生記録。軌道を捨てても統計を再計算できるようにする。
    frame_records: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    versions: dict[str, str] = {}
    # run ごとに解析したフレーム数と、解析したセグメントの一覧。
    # どちらも `frames_coverage.json` に書き、`gc` が突き合わせる。
    coverage: dict[str, int] = {}
    # **ポーズごとの run とフレーム数。** 共起の照合はポーズごとなので、
    # 分母もポーズごとでなければならない（レビュー指摘 [P2]）。
    coverage_by_mode: dict[str, dict[str, int]] = {}
    segments: dict[str, list[dict[str, Any]]] = {}
    n_ranked = 0
    n_runs_analyzed = 0
    for pose_index in sorted(inputs_by_pose):
        runs = inputs_by_pose[pose_index]
        analysis = analyze(runs, config, md_ns_per_run=target_ns)
        n_ranked += len(analysis.ranked)
        n_runs_analyzed += len(runs)
        versions = analysis.versions or versions
        diagnostics[f"pose_{pose_index}"] = analysis.frame_diagnostics
        for item in analysis.ranked:
            # **どのポーズの結果かを行に残す。** これが無いと、別の結合モードの
            # 行が混ざったまま 1 つの表として読まれる。
            item.metrics["binding_mode_id"] = f"pose_{pose_index}"
        pose_rows = rows_for(
            analysis.ranked,
            source_mode=row.mode,
            reference_pdb=reference_pdb,
            n_poses=len(poses),
            n_replicas=len(runs),
            row_id=row.row_id,
        )
        # **測っていない数値を落とす。** スナップショットの行だけに効く
        # （`analysis/snapshot.py`）。`analyze` をモード無知のまま保つために、
        # 分岐はここに置いてある。
        snapshot_finalise(
            pose_rows,
            analysis.ranked,
            config=config,
            # **覆った面積は頭部が測って `system.json` に残している**
            # （トポロジと座標とリガンドの原子番号が揃っている唯一の場所）。
            burial_a2=_snapshot_burial(poses, pose_index),
        )
        rows_by_pose[pose_index] = pose_rows
        rows.extend(pose_rows)
        frame_records.extend(
            frame_rows([item.group for item in analysis.ranked], f"pose_{pose_index}")
        )
        coverage.update(analysis.frames_by_run)
        coverage_by_mode[f"pose_{pose_index}"] = dict(analysis.frames_by_run)
        # **解析したセグメントを記録する。** あとからセグメントが増えた run の
        # 軌道を `gc` が消さないため（レビュー指摘 [P1]）。
        for run in runs:
            paths = (
                run.trajectory if isinstance(run.trajectory, (list, tuple)) else [run.trajectory]
            )
            segments[run.run_id] = [
                segment_identity(path, run_dir.row_dir(row.row_id)) for path in paths
            ]
    analysis_versions = versions
    # **宣言した許容半径は投入構造 1 つの行にだけ渡す**（レビュー指摘 3 巡目 [P2]）。
    #
    # `snapshot.coord_tolerance_a` は「点群が無いので `r68` が空」という前提の
    # ための値である。MD の行にも渡していたので、**`r68` と `r90` がどちらも 0 の
    # MD の点がこの値を採り**、MD の設定と軌道が同じでも共起判定が変わり得た
    # （実測: 5-HT1B–エルゴタミンの 1 フレームで、1.5 Å なら 4 点共起 1/1、
    # 0.00001 Å なら同じ 4 点で 0/1）。共有の設定ファイルに書いた snapshot の
    # 項目が MD の結果に入ってはいけない。
    #
    # MD では `None` を渡し、受け手側の既定（`DEFAULT_COORD_TOLERANCE_A`）に
    # 委ねる — これが以前の挙動である。
    declared_radius_a = config.snapshot.coord_tolerance_a if row.mode == SNAPSHOT_MODE else None
    csv_path = write_csv(exports / "pharmacophores.csv", rows, source_mode=row.mode)
    # **`output.pymol_script` を実際に読む。** この設定は定義も文書化もされて
    # いたのに `src/` のどこからも読まれておらず、無条件に書いていた。設定に
    # あるのに効かないのは、このリポジトリが [P1] として何度も直してきた
    # 壊れ方である（「設定にあるのに効かない」）。
    #
    # **`report --pymol` はこの設定で止めない。** あちらは利用者が明示的に
    # 「書き直せ」と言う口なので、フラグが設定に勝つ。
    pml_path = (
        write_pymol(
            exports / "pharmacophores.pml",
            rows,
            reference_pdb,
            single_frame=row.mode == SNAPSHOT_MODE,
            coord_tolerance_a=declared_radius_a,
        )
        if config.output.pymol_script
        else None
    )

    # **フレーム単位の生記録を書く。** 書いていなかったので、`gc --level results`
    # が「parquet があるから軌道を捨ててよい」という前提のまま軌道を消していた
    # （レビュー指摘 [P1]）。集計 CSV だけでは共起・寿命・別のブロック長での
    # 信頼区間を復元できない。
    frames_path = write_frames(exports / FRAMES_NAME, frame_records)
    # **何を解析したかを宣言する。** `gc --level results` はこれと記録を
    # 突き合わせてから軌道を消す（レビュー指摘 [P1]: 記録に run ID があるか
    # だけを見ていたので、40 フレームの軌道にフレーム 0 だけの記録でも
    # 消せた）。**解析した全ての run が入る**（棄却は無い）。
    write_coverage(
        exports / COVERAGE_NAME,
        coverage,
        segments,
        runs_by_mode=coverage_by_mode,
        sampling={
            rid: run["sampling"]
            for bundle in diagnostics.values()
            for rid, run in bundle.items()
            if "sampling" in run
        },
    )

    # **kagiana のクエリは結合モードごとに出す。** 1 つにまとめると、
    # ポーズごとに 1 から振り直した順位が混ざり、**実際には共存しなかった点が
    # 同一分子への必須条件になる**（kagiana は全点一致を要求する。
    # レビュー指摘 [P1]）。
    # **共起を確かめてからクエリに入れる。** 同じポーズでも、一度も同時に
    # 成立しなかった点の組は kagiana の全点一致を満たせない（レビュー指摘 [P1]）。
    queries = write_queries_per_mode(
        exports,
        rows_by_pose,
        top_k=config.output.kagiana_top_k,
        records=frame_records,
        # **解析した run ごとのフレーム数は解析側が宣言する。** 記録から
        # 数え直すと、記録が欠けたときに分母も一緒に縮んで欠落が見えない
        # （レビュー指摘 [P2]: `rep1` の 1 フレームを抜くと 23/23 になった）。
        # **ポーズごとに渡す。** 全 run を渡すと別ポーズの run が分母に入る。
        frames_by_mode=coverage_by_mode,
        # 点群が無い成果物で共起の照合に使う許容幅（`r68` が空の行にだけ効く）。
        coord_tolerance_a=declared_radius_a,
    )
    query_path = queries[0]["path"] if queries else ""
    n_points = sum(int(entry["n_points"]) for entry in queries)

    # **視覚出力。** 自己完結の 3D ビューアと、低分子の 2D 相互作用図。
    # `report` と同じ関数を通すので、どの入口から来ても同じものが出る。
    # **低分子のリガンドが映る唯一の出力**（`.pml` は入力 PDB だけを読むので、
    # 入力 PDB に存在しない低分子は受容体しか出ない）。
    viewer = write_viewer_outputs(
        exports,
        rows,
        rows_by_mode_of(rows),
        reference_pdb=reference_pdb,
        ligand_sdfs={
            f"pose_{pose.pose_index}": sdf
            for pose in poses
            if (sdf := _ligand_sdf_for(pose)) is not None
        },
        source_mode=row.mode,
        row_id=row.row_id,
        viewer=config.output.viewer_html,
        lignetwork=config.output.lignetwork,
        min_occupancy=config.output.lignetwork_min_occupancy,
        # **いま書いた版をそのまま渡す**（`write_csv` と同じ値）。
        analysis_version=str(ANALYSIS_VERSION),
        ranking_version=str(RANKING_VERSION),
        snapshot_score_version=str(SNAPSHOT_SCORE_VERSION) if row.mode == SNAPSHOT_MODE else "",
        # 解析時の参照 PDB の sha。`report` でページを作り直すときの照合に使う。
        # **ポーズごとに集める**（矛盾していたら照合できないので、畳まない）。
        expected_sha256=frozenset(
            sha
            for pose in poses
            if (sha := str((pose.provenance or {}).get("input_pdb_sha256") or ""))
        ),
        # 辺ごとの占有率をフレーム記録から数える。
        frame_records=frame_records,
        # 分母を宣言と照合する（記録が短い群は推定に倒す）。
        expected_frames=coverage_by_mode,
        # **設定の宣言半径を渡す**（点群が無い成果物の球の大きさ）。
        coord_tolerance_a=declared_radius_a,
    )
    # **調製で構造に手を入れたことを provenance に出す。** 記録は系と一緒に
    # （`system/system.json`）残っているが、利用者が読むのは行の
    # `exports/provenance.json` である。鎖の切断・置換した非標準残基・落とした
    # 残基・残した/置いたキャップ・ジスルフィドは、**出力をどこまで信じて
    # よいか**を決める情報なので、成果物の側に出す。
    preparation = {
        f"pose_{pose.pose_index}": dict(
            read_json(pose.system_dir / "system.json").get("prep") or {}
        )
        for pose in poses
        if (pose.system_dir / "system.json").exists()
    }
    provenance = build_provenance(
        config,
        mode=row.mode,
        preparation=preparation,
        inputs={"pdb": reference_pdb, "row_id": row.row_id},
        versions=analysis_versions,
        seeds={job.run_id: int(job_seed) for job, job_seed in seeds_of(row, poses, config)},
        gpu_uuids=sorted({str(x) for x in md_summary.get("gpu_uuids", []) if x}),
        frame_diagnostics=diagnostics,
        qc={
            "md": md_summary,
            "n_runs_analyzed": n_runs_analyzed,
            "n_binding_modes": len(inputs_by_pose),
            "note": ("ポーズ（結合モード）ごとに解析している。順位はモードの中でだけ意味がある"),
        },
    )
    provenance_path = write_provenance(exports / "provenance.json", provenance)

    jsonio.progress(
        "row_done",
        row=row.row_id,
        n_binding_modes=len(inputs_by_pose),
        n_ranked=n_ranked,
        n_rows=len(rows),
        n_query_points=n_points,
    )
    return {
        "row_id": row.row_id,
        "mode": row.mode,
        "n_poses": len(poses),
        "n_binding_modes": len(inputs_by_pose),
        "n_runs_analyzed": n_runs_analyzed,
        "n_ranked": n_ranked,
        "n_csv_rows": len(rows),
        "md": md_summary,
        "outputs": {
            "pharmacophores_csv": str(csv_path),
            # **書かなかったときは空文字にする。** 書いていないパスを返すと
            # 呼び出し側が存在しないファイルを開く。
            "pymol": str(pml_path) if pml_path is not None else "",
            "kagiana_query": str(query_path),
            # **結合モードごとのクエリを全部返す。** ポーズが複数あるときは
            # どれを使うかを利用者が決める（こちらが「正しいポーズ」を選んで
            # はいけない。それは利用者の仮説である）。
            "kagiana_queries": queries,
            # フレーム単位の生記録。これがあるから軌道を捨てても統計を再計算できる。
            "frames": str(frames_path),
            "provenance": str(provenance_path),
            "n_query_points": n_points,
            # 視覚出力（3D ビューアと低分子の 2D 図）。
            **viewer,
        },
    }


def run_pipeline(
    rows: list[Row],
    config: Config,
    run_dir: RunDir,
    mode: Mode,
    pool: list[Any],
    *,
    made_from: dict[str, Any],
    force: bool = False,
    max_runtime_s: float | None = None,
) -> tuple[dict[str, Any], ExitCode]:
    """行の成否と中断はスナップショットと同じ collect_rows で集計する。"""
    from .rowloop import collect_rows

    deadline = time.monotonic() + max_runtime_s if max_runtime_s is not None else None
    supervisor = Supervisor(config, pool, run_dir=run_dir.path, deadline=deadline)

    if force:
        supervisor.force_rows = rows
    docking = None
    if mode == "small-molecule":
        docking = DockingBatches(
            [row for row in rows if isinstance(row, SmallMoleculeRow)],
            config,
            run_dir,
            force=force,
            should_stop=supervisor.stop_requested,
        )
    return collect_rows(
        rows,
        mode=mode,
        run_dir=run_dir,
        gpu_uuids=[getattr(gpu, "uuid", str(gpu)) for gpu in pool],
        run_one=lambda row: run_row(
            row, config, run_dir, supervisor, made_from=made_from, force=force, docking=docking
        ),
        should_stop=supervisor.stop_requested,
    )


__all__ = [
    "PipelineError",
    "analyse_and_export",
    "head_poses",
    "md_jobs_for",
    "run_pipeline",
    "run_row",
    "trajectory_inputs",
]
