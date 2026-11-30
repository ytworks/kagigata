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
いま実装されているのは B の頭部で、A（ドッキング）は未実装。

**部分失敗は形を変えない。** 行ごとに失敗を抱えても JSON の形は成功時と同一で、
呼び出し側は `n_failed` と `failed[]` を読む（ankyra の規約）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, ExitCode, KagigataError
from ..files import atomic_write_json, read_json
from ..inputs.rows import Mode, PpiRow, SmallMoleculeRow
from ..seeds import seed_for
from ..specs import PoseSpec
from .md_job import SYSTEM_DIRNAME
from .rundir import RunDir
from .supervisor import JobState, MDJob, Supervisor

Row = SmallMoleculeRow | PpiRow


class PipelineError(KagigataError):
    """ステージの接続で止まった。"""


#: ポーズの仕様を置くファイル名。`pose_<n>/` に入る。
POSE_SPEC_NAME = "pose.json"


def head_poses(row: Row, config: Config, run_dir: RunDir) -> list[PoseSpec]:
    """頭部を走らせて `PoseSpec` を出す。モードで分岐するのはここだけ。"""
    if isinstance(row, PpiRow):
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
    for pose_dir in sorted(row_md_dir.glob("pose_*")):
        path = pose_dir / POSE_SPEC_NAME
        if not path.exists():
            continue
        found.append(PoseSpec.from_payload(read_json(path)))
    return found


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
        existing = job.read_state()
        fields: dict[str, Any] = {"target_ns": job.target_ns, "seed": job.seed}
        if not existing.get("completed_ns"):
            fields |= {
                "state": str(JobState.PENDING),
                "completed_ns": 0.0,
                "attempts": 0,
            }
        job.write_state(**fields)
    return jobs


def trajectory_inputs(
    poses: list[PoseSpec], jobs: list[MDJob], config: Config
) -> dict[int, list[Any]]:
    """完了した MD から解析の入力を作る。**ポーズごとに分けて返す。**

    **ポーズをまたいでプールしない**（計画 §4.1）。理由は 2 つあり、どちらも重い:

    - 収束していないポーズをまたいで平均すると、**どの軌道でも真でない
      キメラのファーマコフォア**が出る。ポーズが違えば結合モードが違う。
    - 剛直コアは全 run で共有するが、**ポーズごとに部分集合トポロジが違う**
      （保存するのはポケット 10 Å 以内の残基なので、ポーズが動けば中身が変わる）。
      原子番号は共有できない。実測で `IndexError: index 416 is out of bounds
      for axis 0 with size 416` になった。

    レプリカ同士は同じ系・同じ部分集合なので、ポーズの中ではプールできる。

    **軌道の部分集合トポロジを読む**（全系ではない）。`frame.json` を渡すのが要点で、
    これが無いと出力座標が入力 PDB の座標系にならない。
    """
    from ..frame.inputframe import InputFrame
    from ..stages.analyze import TrajectoryInput

    by_pose = {pose.pose_index: pose for pose in poses}
    inputs: dict[int, list[Any]] = {}
    for job in jobs:
        state = job.read_state()
        if str(state.get("state")) != str(JobState.DONE):
            continue
        pose = by_pose.get(job.pose)
        if pose is None:
            continue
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
                # **`str` に直して渡す。** `Path` のリストを渡すと MDAnalysis が
                # 形式を判定できず落ちる（実測: `Cannot find an appropriate
                # coordinate reader for file '[PosixPath(...), PosixPath(...)]'`）。
                # 1 本のときは `Path` でも通るので、**再開してセグメントが 2 本に
                # なった run だけが落ちていた** — つまりこの経路は一度も通って
                # いなかった。中断・再開は製品の中核機能なので、そこが解析できない
                # のは致命的だった。
                trajectory=(
                    str(segments[0]) if len(segments) == 1 else [str(path) for path in segments]
                ),  # type: ignore[arg-type]
                ligand_chains=pose.ligand_chains,
                protein_chains=pose.receptor_chains,
                ligand_is_protein=pose.ligand.is_protein,
                input_frame=_frame_for_subset(frame, topology),
                ligand_sdf=_ligand_sdf_for(pose),
            )
        )
    _ = config
    return inputs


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


def _seeds_of(row: Row, poses: list[PoseSpec], config: Config) -> list[tuple[Any, int]]:
    """導出した種を (run_id, 種) で列挙する。**全部 provenance に記録する**
    （種無しの RNG をどこにも置かない、が設計判断。計画 §10）。"""
    replicas = row.replicas or config.md.replicas
    out: list[tuple[Any, int]] = []
    for pose in poses:
        for replica in range(replicas):
            run_id = f"{row.row_id}/pose_{pose.pose_index}/rep_{replica}"
            out.append(
                (_NamedRun(run_id), seed_for(config.seed, row.row_id, pose.pose_index, replica))
            )
    return out


@dataclass(frozen=True)
class _NamedRun:
    """`run_id` だけを持つ入れ物（種の記録に使う）。"""

    run_id: str


def run_row(
    row: Row,
    config: Config,
    run_dir: RunDir,
    supervisor: Supervisor,
    *,
    made_from: dict[str, Any],
) -> dict[str, Any]:
    """1 行を端から端まで通す。例外は呼び出し側が行の失敗として扱う。"""
    started = time.perf_counter()
    poses = head_poses(row, config, run_dir)
    jobs = md_jobs_for(poses, row, config, run_dir)

    md_summary = supervisor.run(jobs, made_from=made_from)

    inputs = trajectory_inputs(poses, jobs, config)
    if not inputs:
        raise _no_inputs_error(row, md_summary)

    result = analyse_and_export(row, poses, inputs, config, run_dir, md_summary)
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


#: ジョブのログに出たら「環境の失敗」と見なす文字列。
#:
#: **全部実測で踏んだ。** barnase の検証中に GPU 7 が使用率 100%・メモリ 0 MiB・
#: プロセス 0 で固まり（`PROGRESS.md` が記録している Xid 後の症状）、
#: cuPotential のカーネルが `unspecified launch failure` で落ちた。
CUDA_FAILURE_SIGNATURES = (
    "unspecified launch failure",
    "CUDA_ERROR_LAUNCH_FAILED",
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "does not support all required kernels",
    "CUDA error",
    "cuStreamSynchronize",
    "no CUDA-capable device",
)


def _job_log_tail(entry: dict[str, Any], limit: int = 4000) -> str:
    """失敗したジョブのログの末尾。分類の根拠にする。"""
    path = entry.get("log")
    if not path:
        return ""
    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _no_inputs_error(row: Row, md_summary: dict[str, Any]) -> PipelineError:
    """解析できる軌道が無いときのエラー。**理由で分類する。**

    計画 §5 が要求しているのはこれである —「全ポーズ棄却時は専用終了コードで
    『安定ポーズなし』を返す。**AI 呼び出し側が「クラッシュ」と「科学的に空」を
    区別できる必要がある**」。

    **実測で踏んだ症状。** GPU が固まって MD が落ちたのに `no_stable_pose` と
    報告された。barnase–barstar は**剛直界面の陽性対照**なので、エージェントが
    読めば「安定な複合体を作らない」と結論する — 真実の逆である。

    したがって:

    - ジョブが CUDA / ドライバの失敗で落ちた → **環境の失敗**（科学的結論ではない）
    - 中断されている → 再開できる（科学的結論ではない）
    - ジョブは完走したが解析できる軌道が無い → **ここで初めて** `no_stable_pose`
    """
    failed = list(md_summary.get("failed") or [])
    n_done = int(md_summary.get("n_done") or 0)
    n_interrupted = int(md_summary.get("n_interrupted") or 0)
    counts = f"（完了 {n_done} / 失敗 {md_summary.get('n_failed')} / 中断 {n_interrupted}）"

    cuda_hits: list[str] = []
    for entry in failed:
        tail = _job_log_tail(entry)
        for signature in CUDA_FAILURE_SIGNATURES:
            if signature in tail:
                cuda_hits.append(f"{entry.get('job_id')}: {signature}")
                break
    if cuda_hits:
        return PipelineError(
            ErrorCode.CUDA_PLATFORM_UNAVAILABLE,
            f"{row.row_id}: MD が CUDA の失敗で落ちた{counts}。"
            f"**これは科学的な結論ではない** — {'; '.join(cuda_hits[:3])}",
            "GPU が壊れている疑いがある。`kagigata doctor --require-cuda` で"
            "実際に積分できるかを確かめ、別の GPU を `--gpu-ids` に指定して再実行すること"
            "（使用率 100% かつメモリ 0 MiB かつプロセス 0 は、固まった GPU の症状）",
            details={"md": md_summary, "cuda_failures": cuda_hits},
        )

    if n_interrupted:
        return PipelineError(
            ErrorCode.RESUME_STATE_MISSING,
            f"{row.row_id}: 解析できる MD が無く、{n_interrupted} 本が中断されている"
            f"{counts}。**これは科学的な結論ではない**",
            "同じコマンドで再開すること（完了した MD は再実行しない）",
            details={"md": md_summary},
        )

    if failed:
        return PipelineError(
            ErrorCode.MD_FAILED,
            f"{row.row_id}: MD が全部失敗した{counts}。**これは科学的な結論ではない**",
            "ジョブのログ（`kagigata status --output DIR` が場所を返す）を見ること",
            details={"md": md_summary},
        )

    # ここまで来たら、ジョブは完走したのに解析できる軌道が無い。**科学的に空**。
    return PipelineError(
        ErrorCode.NO_STABLE_POSE,
        f"{row.row_id}: MD は完走したが、解析できる軌道が 1 本も無い{counts}。"
        "ポーズが品質管理で棄却されたか、軌道が捨てられている",
        "`kagigata status --output DIR` で棄却の理由を見ること。"
        "`gc --level results` で軌道を捨てていないかも確かめること",
        details={"md": md_summary},
    )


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
    from ..exports.csv_out import rows_for, write_csv
    from ..exports.kagiana_query import write_query
    from ..exports.pymol_out import write_pymol
    from ..exports.sidecar import build_provenance, write_provenance
    from ..stages.analyze import analyze

    target_ns = row.md_ns or config.md.ns
    exports = run_dir.row_dir(row.row_id) / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    reference_pdb = str(row.pdb_path)

    rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {}
    versions: dict[str, str] = {}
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
        rows.extend(
            rows_for(
                analysis.ranked,
                source_mode=row.mode,
                reference_pdb=reference_pdb,
                n_poses=len(poses),
                n_replicas=len(runs),
                row_id=row.row_id,
            )
        )
    analysis_versions = versions
    csv_path = write_csv(exports / "pharmacophores.csv", rows)
    pml_path = write_pymol(exports / "pharmacophores.pml", rows, reference_pdb)
    query_path, n_points = write_query(
        exports / "kagiana_query.csv", rows, top_k=config.output.kagiana_top_k
    )
    provenance = build_provenance(
        config,
        mode=row.mode,
        inputs={"pdb": reference_pdb, "row_id": row.row_id},
        versions=analysis_versions,
        seeds={job.run_id: int(job_seed) for job, job_seed in _seeds_of(row, poses, config)},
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
            "pymol": str(pml_path),
            "kagiana_query": str(query_path),
            "provenance": str(provenance_path),
            "n_query_points": n_points,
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
    max_runtime_s: float | None = None,
) -> tuple[dict[str, Any], ExitCode]:
    """全行を通す。**部分失敗でも形は変えない。**

    返すのは (payload, 終了コード)。`ExitCode.PARTIAL` は「一部完了・一部失敗で、
    結果は書かれた」の意味で、`FAILURE` は全滅。呼び出し側がこの 3 つを区別できる
    ことが、AI エージェントにとって最も要る性質（計画 §10）。
    """
    supervisor = Supervisor(config, pool, run_dir=run_dir.path)
    done: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    started = time.monotonic()
    for row in rows:
        # **時間上限。** 超えたら `cancel` と同じ経路で中断を要求する
        # （独自に止めない。走っているジョブに最終状態を書かせる）。
        if max_runtime_s is not None and time.monotonic() - started > max_runtime_s:
            from .control import cancel

            cancel(run_dir.path)
            jsonio.progress(
                "max_runtime_reached",
                elapsed_s=round(time.monotonic() - started, 1),
                limit_s=max_runtime_s,
            )
            failed.append(
                {
                    "row_id": row.row_id,
                    "code": ErrorCode.UNEXPECTED,
                    "message": f"--max-runtime {max_runtime_s} 秒を超えたので投入しなかった",
                    "hint": "同じコマンドで再開できる（完了した MD は再実行しない）",
                }
            )
            continue
        jsonio.progress("row_start", row=row.row_id, mode=mode)
        try:
            done.append(run_row(row, config, run_dir, supervisor, made_from=made_from))
        except KagigataError as error:
            # **`to_payload()` は中身をそのまま返す**（`{"error": ...}` では包まない）。
            # 一度ここで `["error"]` を取ろうとして `KeyError` を出し、
            # **本当の失敗を隠した**。エラーの報告が落ちるのは最悪の壊れ方なので、
            # 以後ここは素直に展開する。
            failed.append({"row_id": row.row_id, **error.to_payload()})
            jsonio.progress("row_failed", row=row.row_id, code=error.code)
        except Exception as error:
            failed.append(
                {
                    "row_id": row.row_id,
                    "code": ErrorCode.UNEXPECTED,
                    "message": f"{type(error).__name__}: {error}",
                    "hint": "--debug を付けて再実行し、トレースバックを添えて報告すること",
                }
            )
            jsonio.progress("row_failed", row=row.row_id, code=ErrorCode.UNEXPECTED)

    payload = {
        "mode": mode,
        "run_dir": str(run_dir.path),
        "n_rows": len(rows),
        "n_done": len(done),
        "n_failed": len(failed),
        "rows": done,
        "failed": failed,
        "gpu_uuids": [getattr(gpu, "uuid", str(gpu)) for gpu in pool],
    }
    if failed and done:
        return payload, ExitCode.PARTIAL
    if failed:
        return payload, ExitCode.FAILURE
    return payload, ExitCode.OK


__all__ = [
    "PipelineError",
    "analyse_and_export",
    "head_poses",
    "md_jobs_for",
    "run_pipeline",
    "run_row",
    "trajectory_inputs",
]
