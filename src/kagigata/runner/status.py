"""`kagigata status --output DIR` が返すもの。**副作用のないポーリング面。**

AI エージェントが run を見張るための口である。したがって:

- **何も書かない。** ロックも取らない。走っている run に並べて何度でも呼べる。
  書くと、見張るだけの呼び出しが run を壊し得る。
- **ジョブごとのログの場所を返す。** 失敗したものだけ取れるようにするため。
  6 並列のマージログは解析不能なので、ログはジョブごとに分かれている
  （`runner/supervisor.py`）。
- **GPU は UUID で返す。** インデックスはコンテナ境界で意味が変わる。
- **ETA を出す。** 「あと何時間か」が分からないと、エージェントは待つか諦めるかを
  決められない。残り ns と実測スループットから出し、**仮定した値も併せて返す**
  ので検算できる。

ジョブの状態は `job.json` から読む。それが唯一の真実で、ここでは解釈しない。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..files import free_disk_gb, read_json
from ..io.vocabulary import SNAPSHOT_MODE
from .control import cancel_request_age_seconds, is_running
from .manifest import Manifest
from .plan import DEFAULT_SYSTEM_ATOMS, EQUILIBRATION_NS, ns_per_day_for
from .rundir import RunDir
from .supervisor import HEARTBEAT_STALE_SECONDS, JobState

#: 「走っている」と見なすジョブの状態。
ACTIVE_STATES = frozenset({str(JobState.CLAIMED), str(JobState.RUNNING)})


def _pid_alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def job_rows(run_dir: RunDir) -> list[dict[str, Any]]:
    """`job.json` を全部読む。**解釈せずそのまま返す**（真実はあちら）。

    `running` と書いてあるのに pid が消えているものには印を付ける。
    `kill -9` されたジョブはそう見えるので、エージェントが「走っている」と
    誤解しないようにする。
    """
    rows: list[dict[str, Any]] = []
    for path in sorted(run_dir.path.glob("rows/*/md/pose_*/rep_*/job.json")):
        try:
            state = read_json(path)
        except (OSError, ValueError):
            rows.append({"job_id": _job_id_of(path), "state": "unreadable", "path": str(path)})
            continue

        job_directory = path.parent
        row: dict[str, Any] = {
            "job_id": state.get("job_id") or _job_id_of(path),
            "state": state.get("state"),
            "completed_ns": state.get("completed_ns"),
            "target_ns": state.get("target_ns"),
            "attempts": state.get("attempts"),
            "gpu_uuid": state.get("gpu_uuid"),
            "backend": state.get("backend"),
            "seconds": state.get("seconds"),
            "log": str(job_directory / "job.log"),
            "segments": [p.name for p in sorted(job_directory.glob("traj.*.xtc"))],
        }
        if str(row["state"]) in ACTIVE_STATES:
            pid = state.get("pid")
            heartbeat = float(state.get("updated_at") or 0.0)
            stale = (time.time() - heartbeat) > HEARTBEAT_STALE_SECONDS
            alive = bool(pid) and _pid_alive(int(pid))
            row["pid"] = pid
            row["pid_alive"] = alive
            if not alive or stale:
                # 次の `run` が見捨てられたジョブとして再投入する対象。
                row["note"] = (
                    "pid が消えている（再開すれば再投入される）"
                    if not alive
                    else "ハートビートが古い"
                )
        rows.append(row)
    return rows


def _job_id_of(job_json: Path) -> str:
    """パスからジョブ id を組み立てる（`job.json` が読めないときの代用）。"""
    replica = job_json.parent.name
    pose = job_json.parent.parent.name
    row_id = job_json.parent.parent.parent.parent.name
    return f"{row_id}/{pose}/{replica}"


def estimate_remaining(rows: list[dict[str, Any]], config: Config, n_gpus: int) -> dict[str, Any]:
    """残り時間の見積り。**仮定した値も返す。**

    返す数字だけでは検算できないので、仮定したバックエンド・原子数・ns/day を
    併せて返す。`--dry-run` と同じ作法。
    """
    remaining_ns = 0.0
    for row in rows:
        if str(row.get("state")) == str(JobState.DONE):
            continue
        target = float(row.get("target_ns") or config.md.ns)
        done = float(row.get("completed_ns") or 0.0)
        # 平衡化は 1 ジョブに 1 回。まだ始まっていないジョブはその分も要る。
        remaining_ns += max(0.0, target - done) + (EQUILIBRATION_NS if done <= 0 else 0.0)

    ns_per_day = ns_per_day_for(DEFAULT_SYSTEM_ATOMS, config.md.backend)
    ns_per_hour = ns_per_day / 24.0 * max(1, n_gpus)
    hours = remaining_ns / ns_per_hour if ns_per_hour > 0 else 0.0
    return {
        "remaining_ns": round(remaining_ns, 2),
        "estimated_hours": round(hours, 2),
        "assumed": {
            "backend": config.md.backend,
            "system_atoms": DEFAULT_SYSTEM_ATOMS,
            "ns_per_day_per_gpu": round(ns_per_day, 1),
            "n_gpus": max(1, n_gpus),
            "equilibration_ns_per_job": EQUILIBRATION_NS,
            "note": "原子数は仮定値。実際の系が分かるまで見積りはこの前提で出る",
        },
    }


def status_report(output_dir: str | Path) -> dict[str, Any]:
    """run の現状をまとめる。**何も書かない。**"""
    run_dir = RunDir(Path(output_dir))
    if not run_dir.path.exists():
        return {
            "run_dir": str(run_dir.path),
            "exists": False,
            "hint": "まだ run が無い。`kagigata run --output` で作られる",
        }

    manifest = Manifest.load(run_dir.path)
    config: Config | None = None
    if run_dir.config_path.exists():
        from ..config.load import load_recorded_config

        try:
            config = load_recorded_config(str(run_dir.config_path), {})
        except Exception:
            # **設定が読めなくても status は返す。** ここで落ちると、壊れた run を
            # 調べる手段そのものが無くなる。ETA だけ省く。
            config = None

    rows = job_rows(run_dir)
    counts: dict[str, int] = {}
    for row in rows:
        key = str(row.get("state"))
        counts[key] = counts.get(key, 0) + 1

    gpu_uuids = sorted({row["gpu_uuid"] for row in rows if row.get("gpu_uuid")})
    report: dict[str, Any] = {
        "run_dir": str(run_dir.path),
        "exists": True,
        # **`flock` が取れるかで見る。** 以前は `.lock` の存在を見ていたが、
        # ロックの名前は `.kagigata.lock` なので**常に false だった**（実測:
        # 2 ジョブが走っている run で `locked: false`）。ファイルの存在でも
        # 足りない — `kill -9` のあとも残るので、持ち主が居るかを見る必要がある。
        "locked": is_running(run_dir.path),
        "mode": manifest.mode if manifest else None,
        "kagigata_version": manifest.kagigata_version if manifest else None,
        "stages": manifest.progress(manifest.mode) if manifest else [],
        "jobs": rows,
        "job_counts": counts,
        "n_jobs": len(rows),
        # **UUID で返す。** インデックスはコンテナ境界で意味が変わる。
        "gpu_uuids_seen": gpu_uuids,
        "disk_free_gb": round(free_disk_gb(run_dir.path), 1),
    }
    # **中断が要求されているかを出す。** 要求してから実際に止まるまでには、
    # 走っているジョブが最終状態を書く時間がかかる（猶予 120 秒）。その間
    # `status` が何も言わないと、呼び側は「効いていない」と判断して
    # SIGKILL に走りうる — それは会計外のフレームを残す経路である。
    age = cancel_request_age_seconds(run_dir.path)
    if age is not None:
        report["cancel_requested_seconds_ago"] = round(age, 1)
        report["cancel_note"] = (
            "中断が要求されている。走っているジョブが最終状態を書いて exit 130 で"
            "終わるのを待つこと（猶予 120 秒）。kill -9 すると会計外のフレームが残る"
        )

    if config is not None:
        report["disk_min_free_gb"] = config.retention.min_free_gb
        if manifest is not None and manifest.mode == SNAPSHOT_MODE:
            # **MD の見積りを出さない。** 数値は 0 でも、`assumed` の中身
            # （バックエンド・ns/day・仮定した原子数）は MD の前提である。
            # それを出すと、ポーリングした側が「MD を待っている run」と読む。
            report["md"] = {
                "applicable": False,
                "note": (
                    "snapshot モードに MD ジョブは無い。投入した構造 1 つを"
                    "1 フレームとして解析するので、jobs が空なのは「まだ無い」の"
                    "ではなく「永遠に無い」である"
                ),
            }
        else:
            report["eta"] = estimate_remaining(rows, config, len(gpu_uuids))
    return report


__all__ = [
    "ACTIVE_STATES",
    "estimate_remaining",
    "job_rows",
    "status_report",
]
