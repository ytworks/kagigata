"""完全な解析の後だけ XTC を縮小する。縮小版は生軌道の入力にはしない。"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode, ExitCode, RunDirConflict
from ..files import atomic_write_json, read_json, sha256_of
from ..inputs.rows import PpiRow, SmallMoleculeRow, SnapshotRow
from ..io.frames import COVERAGE_NAME, frame_records_path, segment_identity
from ..io.versions import ANALYSIS_VERSION, RANKING_VERSION
from ..prep.reference import docking_identity

REDUCED = "reduced.xtc"
RECORD = "decimation.json"
FACTOR = 10


Row = PpiRow | SmallMoleculeRow | SnapshotRow


def _conditions(config: Config, row: Row | None = None) -> dict[str, Any]:
    data = config.model_dump(mode="json", exclude={"retention", "resources"})
    data["output"].pop("keep")
    data["docking"] = docking_identity(data["docking"])
    if isinstance(row, SmallMoleculeRow) and row.n_poses is not None:
        data["docking"]["top_n"] = row.n_poses
    return {"analysis": ANALYSIS_VERSION, "ranking": RANKING_VERSION, "config": data}


def _jobs(row_dir: Path) -> dict[str, Path]:
    return {
        f"{row_dir.name}/{job.parent.name}/{job.name}": job
        for job in sorted((row_dir / "md").glob("pose_*/rep_*"))
        if job.is_dir()
    }


def _conflict(path: Path, reason: str) -> RunDirConflict:
    return RunDirConflict(
        ErrorCode.MANIFEST_MISMATCH,
        f"{path}: {reason}。間引いた軌道は元の保存間隔で解析できない",
        "同じ解析結果を使うには元の出力と設定を復元すること。"
        "再計算は run --force-rerun md を使い、複数行なら --rows で対象行だけを指定すること",
    )


def _originals(job: Path) -> list[dict[str, Any]]:
    return [segment_identity(p, job.parents[2]) for p in sorted(job.glob("traj.*.xtc"))]


def require_originals(job: Path) -> None:
    """削除の途中でも、残った末尾だけを元の軌道として解析させない。"""
    if not (job / REDUCED).exists() and not (job / RECORD).exists():
        return
    try:
        run = f"{job.parents[2].name}/{job.parent.name}/{job.name}"
        coverage = read_json(job.parents[2] / "exports" / COVERAGE_NAME)
        known = coverage["segments"][run]
        if (job / RECORD).exists() and read_json(job / RECORD)["segments"] != known:
            raise ValueError("元の軌道の記録が違う")
        if known and known == _originals(job):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise _conflict(job, "元の軌道の全区間が揃っていない")


def _verify_record(job: Path, run: str, coverage: dict[str, Any]) -> dict[str, Any]:
    record = read_json(job / RECORD)
    reduced = job / REDUCED
    if (
        record["run_id"] != run
        or record["source_count"] != coverage["runs"][run]
        or record["segments"] != coverage["segments"][run]
        or (reduced.exists() and record["sha256"] != sha256_of(reduced))
    ):
        raise ValueError(f"{run}: 間引きの記録と軌道が一致しない")
    return record


def reduced_problems(row: Path, coverage: dict[str, Any]) -> list[str]:
    """gc results が捨ててよい縮小版か。縮小前のフレーム記録も照合する。"""
    problems = []
    for run, job in _jobs(row).items():
        if not (job / REDUCED).exists():
            continue
        try:
            record = _verify_record(job, run, coverage)
            frames = frame_records_path(row / "exports")
            if frames is None or sha256_of(frames) != record["exports"][frames.name]:
                raise ValueError("解析記録の変更")
            if sha256_of(row / "exports" / COVERAGE_NAME) != record["exports"][COVERAGE_NAME]:
                raise ValueError("フレーム範囲の変更")
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"{run}: 縮小版の裏付けが無い（{error}）")
    return problems


def reuse_decimated(row_dir: Path, config: Config, row: Row | None = None) -> dict[str, Any] | None:
    """同一設定で全成果物を確認できた場合だけ既存の結果を再利用する。"""
    from .jobs import pending_resets
    from .reset import retired_runs

    jobs = _jobs(row_dir)
    reduced = {run for run, p in jobs.items() if (p / RECORD).exists() or (p / REDUCED).exists()}
    if not reduced:
        return None
    try:
        pending = pending_resets(jobs)
        if pending:
            # 強制再計算の途中。新しい軌道はそのまま、待機中の旧試行だけを投入時に退避する。
            # 指示の記録途中で止まった場合、新旧の結果を混ぜず、強制再計算を案内する。
            runs = read_json(row_dir / "exports" / COVERAGE_NAME)["runs"].keys()
            known = jobs.keys() | retired_runs(row_dir, pending, jobs)
            if not reduced <= pending or not runs <= known:
                raise ValueError("間引いたジョブと退避の指示が一致しない")
            for run in reduced:
                job = jobs[run]
                record = None
                if (job / RECORD).exists():
                    record = read_json(job / RECORD)
                    if record["run_id"] != run:
                        raise ValueError(f"{run}: 間引きの記録が別のジョブのもの")
                # 旧版で途中の再解析が完了分だけで coverage を上書きした場合。
                # 新しい軌道の記録があり、退避待ちの縮小版も照合できたときだけ作り直す。
                if run not in runs and (
                    runs <= reduced
                    or record is None
                    or record["sha256"] != sha256_of(job / REDUCED)
                ):
                    raise ValueError(f"{run}: 旧解析の記録から漏れた縮小版を照合できない")
                if row is None:
                    continue
                replica = int(job.name.removeprefix("rep_"))
                if (
                    row.row_id != row_dir.name
                    or job.name != f"rep_{replica}"
                    or not 0 <= replica < (row.replicas or config.md.replicas)
                    or (isinstance(row, PpiRow) and job.parent.name != "pose_0")
                ):
                    raise ValueError("今回の対象外に間引いたジョブがある")
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise _conflict(row_dir, f"退避対象を検証できない（{error}）") from error
    try:
        # 全原本があるなら、公開と原本削除の間で止まっただけ。通常の解析ができる。
        for job in jobs.values():
            require_originals(job)
        return None
    except RunDirConflict:
        pass
    try:
        exports = row_dir / "exports"
        coverage = read_json(exports / COVERAGE_NAME)
        if jobs.keys() != coverage["runs"].keys():
            raise ValueError("解析した run が一致しない")
        expected = _conditions(config, row)
        first = None
        for run, job in jobs.items():
            record = _verify_record(job, run, coverage)
            stored = record["conditions"]
            settings = stored["config"]
            settings["docking"] = docking_identity(settings["docking"])
            if read_json(job / "job.json")["state"] != "done" or stored != expected:
                raise ValueError("ジョブの状態または解析の設定が違う")
            if first is None:
                first = record
                for name, digest in first["exports"].items():
                    if sha256_of(exports / name) != digest:
                        raise ValueError(f"{name} の変更")
            elif record["exports"] != first["exports"] or record["result"] != first["result"]:
                raise ValueError("異なる世代の間引き記録がある")
        if first is None or first["result"]["row_id"] != row_dir.name or not first["exports"]:
            raise ValueError("解析結果の記録が無い")
        return dict(first["result"], reused=True, seconds=0.0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise _conflict(row_dir, f"解析結果を検証できない（{error}）") from error


def _blocks(paths: list[Path]):
    from mdtraj.formats import XTCTrajectoryFile

    for path in paths:
        with XTCTrajectoryFile(str(path), "r") as reader:
            while True:
                xyz, times, steps, box = reader.read(n_frames=100)
                if not len(xyz):
                    break
                yield xyz, times, steps, box


def _shrink(job: Path, paths: list[Path], count: int, interval: float) -> dict[str, Any]:
    """セグメントをまたいで 10 枚ごとに採る。時刻・step・箱を維持する。"""
    import numpy as np
    from mdtraj.formats import XTCTrajectoryFile

    descriptor, temp = tempfile.mkstemp(dir=job, suffix=".xtc", prefix=".reduced.")
    os.close(descriptor)
    dest = job / REDUCED
    seen = 0
    first = None
    selected = []
    try:
        with XTCTrajectoryFile(temp, "w") as writer:
            for xyz, times, steps, box in _blocks(paths):
                if first is None:
                    first = float(times[0])
                expected = first + interval * np.arange(seen, seen + len(times))
                if (
                    not np.allclose(times, expected, atol=interval / 4, rtol=0)
                    or not np.isfinite(xyz).all()
                ):
                    raise ValueError(f"{job}: 保存時刻または座標が不正")
                use = slice(-seen % FACTOR, None, FACTOR)
                seen += len(times)
                if not len(times[use]):
                    continue
                selected.extend(times[use].tolist())
                writer.write(
                    xyz[use],
                    time=times[use],
                    step=steps[use],
                    box=box[use] if box is not None else None,
                )
        actual = [t for _, times, _, _ in _blocks([Path(temp)]) for t in times.tolist()]
        if seen != count or len(actual) != len(range(0, count, FACTOR)) or actual != selected:
            raise ValueError(f"{job}: 縮小版のフレームを検証できない")
        with open(temp, "rb") as handle:
            os.fsync(handle.fileno())
        os.chmod(temp, paths[0].stat().st_mode & 0o777)
        os.replace(temp, dest)
        return {
            "file": REDUCED,
            "sha256": sha256_of(dest),
            "source_count": count,
            "source_interval_ps": interval,
            "stride": FACTOR,
            "effective_interval_ps": interval * FACTOR,
            "count": len(actual),
            "source_indices": list(range(0, count, FACTOR)),
        }
    finally:
        Path(temp).unlink(missing_ok=True)


def _prepare(
    row: Path, result: dict[str, Any], config: Config, request: Row | None
) -> list[tuple[Path, dict[str, Any], list[Path]]]:
    from .retention import _frame_record_problems

    problems = _frame_record_problems(row.parents[1], only=row.name)
    if problems:
        raise ValueError(problems[0])
    exports = row / "exports"
    coverage = read_json(exports / COVERAGE_NAME)
    jobs = _jobs(row)
    if not jobs or jobs.keys() != coverage["runs"].keys() or len(jobs) != result["n_runs_analyzed"]:
        raise ValueError(f"{row}: ジョブと解析の範囲が違う")
    for name in ("provenance", "pharmacophores_csv", "frames"):
        if not Path(result["outputs"][name]).is_file():
            raise ValueError(f"{row}: {name} が無い")
    digests = {str(p.relative_to(exports)): sha256_of(p) for p in exports.rglob("*") if p.is_file()}
    pending = []
    for run, job in jobs.items():
        state = read_json(job / "job.json")
        count = coverage["runs"][run]
        sampling = coverage["sampling"][run]
        interval = config.md.save_interval_ps
        paths = sorted(job.glob("traj.*.xtc"))
        if (
            state["state"] != "done"
            or not paths
            or count <= 0
            or not math.isclose(
                count * interval, float(state["target_ns"]) * 1000, abs_tol=interval / 2
            )
            or not math.isclose(
                count * interval, float(state["completed_ns"]) * 1000, abs_tol=interval / 2
            )
            or sampling["source_count"] != count
            or sampling["stride"] != 1
            or sampling["source_indices"] != list(range(count))
            or sampling["source_interval_ps"] != interval
            or sampling["effective_interval_ps"] != interval
            or (job / REDUCED).exists()
            or (job / RECORD).exists()
        ):
            raise ValueError(f"{run}: 全長・全フレームの解析を確認できない")
        info = _shrink(job, paths, count, interval)
        info.update(
            run_id=run,
            segments=coverage["segments"][run],
            exports=digests,
            result=result,
            conditions=_conditions(config, request),
        )
        pending.append((job, info, paths))
    return pending


def decimate_after_success(
    root: Path,
    config: Config,
    payload: dict[str, Any],
    code: ExitCode,
    *,
    fresh: bool,
    rows: Iterable[Row] = (),
) -> None:
    """新規の明示指定だけで実行する。全縮小版と記録を確定後にだけ原本を消す。"""
    from .retention import PostRunError

    if not config.retention.decimate_after_analysis:
        return
    if (
        not fresh
        or code != ExitCode.OK
        or config.output.keep != "analysis"
        or config.analysis.stride != 1
        or payload.get("mode") == "snapshot"
        or not payload.get("rows")
        or len(payload["rows"]) != payload.get("n_rows")
    ):
        payload["decimation"] = {
            "skipped": True,
            "reason": "新規 MD・全行成功・keep=analysis・解析 stride=1 の場合のみ間引く",
        }
        return
    requests = {row.row_id: row for row in rows}
    pending = []
    try:
        for result in payload["rows"]:
            row_id = result["row_id"]
            pending.extend(_prepare(root / "rows" / row_id, result, config, requests.get(row_id)))
        for job, info, _ in pending:
            if _originals(job) != info["segments"] or sha256_of(job / REDUCED) != info["sha256"]:
                raise ValueError(f"{job}: 間引き中に軌道が変わった")
            atomic_write_json(job / RECORD, info)
        for _, _, paths in pending:
            for path in paths:
                path.unlink()
                for suffix in ("npz", "lock"):
                    path.with_name(f".{path.name}_offsets.{suffix}").unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        raise PostRunError(
            "decimation_failed",
            f"軌道の間引きを中止した（{error}）",
            "元の解析結果を保持し、軌道と decimation.json の整合を確認すること",
        ) from error
    payload["decimation"] = {
        "stride": FACTOR,
        "n_runs": len(pending),
        "effective_interval_ps": config.md.save_interval_ps * FACTOR,
    }
