#!/usr/bin/env python3
"""M3 の到達確認: スーパーバイザ → `stage md-run` を実 GPU で端から端まで。

    scripts/in_docker.sh --gpus 6,7 python spikes/m3_supervisor_e2e.py \
        --gpu-ids 0,1 --out spikes/out/m3 --ns 0.02 --replicas 4

**これは調査用スクリプトであり、テストではない。** 実 GPU が要るので CI では
回らない。M3 の完了条件のうち**合成では確かめられないもの**を実測する:

- 明示したプールの GPU にだけジョブが載ること（UUID で確認）
- 1 ジョブ 1 プロセスで、ジョブごとにログが分かれること
- 再開が未完了のジョブだけを再投入すること
- `jobs_per_gpu` を上げたときのスループット（**仮定せず測る**）
- cuPotential と stock でエネルギーが一致すること

`kagigata run` が端から端まで通るのは M4（頭部が要る）。ここでは系を手で置いて
MD の部分だけを駆動する。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kagigata.config.load import load_config
from kagigata.gpu import resolve_pool
from kagigata.prep.store import save_built
from kagigata.prep.system import build_system, prepare_protein
from kagigata.runner.md_job import system_dir_for
from kagigata.runner.rundir import RunDir
from kagigata.runner.supervisor import JobState, MDJob, Supervisor

FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "data" / "complex_touching.pdb"

#: PPI なのでポーズは 1 つ（計画どおり）。
POSE = 0


def stage_system(run_dir: RunDir, row_id: str, config, backend_name: str) -> int:
    """系を 1 回だけ組んで、ポーズ単位のディレクトリに置く。

    **レプリカ間で共有する。** 組み直すと溶媒配置が変わり、レプリカ間の違いに
    それが混ざる（`prep/store.py`）。
    """
    from kagigata.engines.backend import get_backend

    target = system_dir_for(run_dir, row_id, POSE)
    if (target / "system.json").exists():
        print(f"系は既にある: {target}", file=sys.stderr)
        return json.loads((target / "system.json").read_text())["n_atoms"]

    started = time.perf_counter()
    topology, positions, _info = prepare_protein(FIXTURE, config)
    built = build_system(topology, positions, config, get_backend(backend_name))
    # リガンド = 鎖 B（PPI。どちらをリガンドと見るかは入力が決める）。
    ligand = [
        atom.index
        for chain in built.topology.chains()
        if chain.id == "B"
        for residue in chain.residues()
        for atom in residue.atoms()
    ]
    save_built(built, target, ligand_indices=ligand)
    print(
        f"系を組んだ: {built.n_atoms} 原子, 配位子 {len(ligand)} 原子, "
        f"{time.perf_counter() - started:.1f} 秒 -> {target}",
        file=sys.stderr,
    )
    return built.n_atoms


def make_jobs(run_dir: RunDir, row_id: str, replicas: int, ns: float) -> list[MDJob]:
    """レプリカぶんのジョブを作り、`job.json` に目標と種を書く。"""
    from kagigata.runner.plan import seed_for

    jobs: list[MDJob] = []
    for replica in range(replicas):
        job = MDJob(
            row_id=row_id,
            pose=POSE,
            replica=replica,
            target_ns=ns,
            seed=seed_for(1234, row_id, POSE, replica),
            job_dir=run_dir.md_dir(row_id, POSE, replica),
        )
        job.job_dir.mkdir(parents=True, exist_ok=True)
        existing = job.read_state()
        # **進捗を消さない。** ここで completed_ns=0 に書き戻すと、再開の経路を
        # 試せない（最初の版はそうなっていた）。状態は job.json が真実。
        fields: dict[str, object] = {"target_ns": ns, "seed": job.seed}
        if not existing.get("completed_ns"):
            # **レプリカは独立な速度の種から始める。** 共有平衡化から分岐させると
            # 再現性の指標が同語反復に膨れる（計画 §6）。
            fields |= {"state": str(JobState.PENDING), "completed_ns": 0.0, "attempts": 0}
        job.write_state(**fields)
        jobs.append(job)
    return jobs


def report(jobs: list[MDJob]) -> dict:
    """ジョブの状態を集計して出す。"""
    rows = []
    for job in jobs:
        state = job.read_state()
        result_path = job.job_dir / "md_result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        rows.append(
            {
                "job": job.job_id,
                "state": state.get("state"),
                "completed_ns": state.get("completed_ns"),
                "n_frames": result.get("n_frames"),
                "backend": result.get("backend"),
                "seconds": state.get("seconds"),
                "attempts": state.get("attempts"),
                "segments": [p.name for p in sorted(job.job_dir.glob("traj.*.xtc"))],
                "log_bytes": job.log_path.stat().st_size if job.log_path.exists() else 0,
            }
        )
    return {"jobs": rows}


def gpu_uuids_in_logs(jobs: list[MDJob]) -> set[str]:
    """ジョブログに記録された GPU UUID。**プール外に載っていないことの確認。**"""
    seen: set[str] = set()
    for job in jobs:
        if not job.log_path.exists():
            continue
        for line in job.log_path.read_text(errors="replace").splitlines():
            if line.startswith("=== ") and "gpu=" in line:
                seen.add(line.split("gpu=")[1].split()[0])
    return seen


def energy_check(run_dir: RunDir, row_id: str, config) -> dict:
    """**同じ系を両バックエンドで読み、ポテンシャルエネルギーを比べる。**

    これができるのは、保存する系が stock の力だけを持つようにしたから
    （`prep/system.py`）。バックエンド固有の変換は MD の直前にかかるので、
    1 つの系から両方を作れる。M3 の完了条件の 1 つ。
    """
    import openmm
    from openmm import unit

    from kagigata.engines.backend import get_backend
    from kagigata.prep.store import load_built

    results: dict[str, object] = {}
    energies: dict[str, float] = {}
    for name in ("openmm", "cupotential"):
        built, _ligand, _meta = load_built(system_dir_for(run_dir, row_id, POSE))
        backend = get_backend(name)
        usable, reason = backend.available()
        if not usable:
            results[name] = {"ok": False, "reason": reason}
            continue
        system = backend.prepare_system(built.system)
        integrator = backend.make_integrator(
            config.md.temperature_k * unit.kelvin,
            1.0 / unit.picosecond,
            config.md.timestep_fs * unit.femtoseconds,
            seed=1,
        )
        context = openmm.Context(
            system, integrator, openmm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}
        )
        context.setPositions(built.positions)
        energy = (
            context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
        )
        energies[name] = energy
        results[name] = {
            "ok": True,
            "potential_kj_per_mol": round(energy, 1),
            "forces": [type(f).__name__ for f in system.getForces()],
        }
        del context, integrator

    if len(energies) == 2:
        left, right = energies["openmm"], energies["cupotential"]
        results["relative_difference"] = abs(left - right) / max(abs(left), abs(right))
        results["absolute_difference_kj_per_mol"] = round(abs(left - right), 3)
    return {"energy_check": results}


def mps_state(run_dir: Path) -> dict:
    """MPS のデーモンに実際に届くかを見る。

    **要求しただけでは MPS にならない。** pipe ディレクトリにデーモンが居なければ
    CUDA は黙って通常の時分割に落ちる。測った数字がどちらのものかを混同しないよう、
    ここで記録する。
    """
    import os

    pipe = Path(os.environ.get("CUDA_MPS_PIPE_DIRECTORY") or (run_dir / ".mps"))
    control = pipe / "control"
    return {
        "pipe_directory": str(pipe),
        "control_socket_exists": control.exists(),
        "mode": "MPS" if control.exists() else "時分割（デーモンに届いていない）",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-ids", required=True, help="コンテナ内で見える GPU（例 0,1）。")
    parser.add_argument("--out", default="spikes/out/m3", type=Path)
    parser.add_argument("--ns", type=float, default=0.02, help="1 run の長さ（ns）。")
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--mps", action="store_true")
    parser.add_argument("--backend", default="cupotential", choices=["cupotential", "openmm"])
    parser.add_argument("--fresh", action="store_true", help="run ディレクトリを作り直す。")
    parser.add_argument(
        "--energy-check",
        action="store_true",
        help="保存した系を両バックエンドで読み、ポテンシャルエネルギーを比べて終わる。",
    )
    arguments = parser.parse_args()

    if arguments.fresh and arguments.out.exists():
        shutil.rmtree(arguments.out)

    overrides = {
        "resources": {
            "gpu_ids": arguments.gpu_ids,
            "jobs_per_gpu": arguments.jobs_per_gpu,
            "mps": arguments.mps,
        },
        "md": {"backend": arguments.backend, "ns": arguments.ns},
    }
    config = load_config(None, overrides)

    run_dir = RunDir.create(arguments.out)
    run_dir.prepare()
    run_dir.write_resolved_config(config)

    pool = resolve_pool(
        config.resources.gpu_ids,
        min_free_vram_gb=config.resources.min_free_vram_gb,
        max_foreign_utilization_pct=config.resources.max_foreign_utilization_pct,
        mps_enabled=config.resources.mps,
    )
    print(f"プール: {[gpu.uuid for gpu in pool]}", file=sys.stderr)

    row_id = "ppi1"
    n_atoms = stage_system(run_dir, row_id, config, arguments.backend)

    if arguments.energy_check:
        json.dump(
            energy_check(run_dir, row_id, config) | {"n_atoms": n_atoms},
            sys.stdout,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        sys.stdout.write("\n")
        return 0
    jobs = make_jobs(run_dir, row_id, arguments.replicas, arguments.ns)

    supervisor = Supervisor(config, pool, run_dir=arguments.out)
    started = time.perf_counter()
    summary = supervisor.run(jobs, made_from={"spike": "m3", "ns": arguments.ns})
    elapsed = time.perf_counter() - started

    outcome = report(jobs)
    used = gpu_uuids_in_logs(jobs)
    pool_uuids = {gpu.uuid for gpu in pool}
    total_ns = sum(row["completed_ns"] or 0.0 for row in outcome["jobs"])
    payload = {
        "summary": summary,
        **outcome,
        "wall_seconds": round(elapsed, 1),
        "n_atoms": n_atoms,
        "jobs_per_gpu": arguments.jobs_per_gpu,
        "mps_requested": arguments.mps,
        "mps": mps_state(arguments.out),
        "backend": arguments.backend,
        "gpu_uuids_used": sorted(used),
        "gpus_outside_pool": sorted(used - pool_uuids),
        # **本番ぶんだけの ns/day。平衡化（既定で 1.1 ns 相当）を含まない。**
        # 短い run ではここが支配するので、この数字は実効スループットを
        # 大きく下回る。計画用の数字は長い run か、下の jobs_per_hour で見る。
        "production_ns_per_day": round(total_ns * 86400.0 / elapsed, 1) if elapsed else None,
        # `jobs_per_gpu` を比べるときはこれを見る（同じ仕事を並べるので公平）。
        "jobs_per_hour": round(len(jobs) * 3600.0 / elapsed, 2) if elapsed else None,
        "seconds_per_job": round(elapsed / max(1, len(jobs)), 1),
    }
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")

    if payload["gpus_outside_pool"]:
        print("プール外の GPU に載った", file=sys.stderr)
        return 1
    # **ジョブが落ちたら非ゼロで終わる。** 最初の版は 0 を返していたので、
    # 4 ジョブ全部が落ちた run を「成功」として報告しかけた。
    if summary.get("n_failed"):
        print(f"{summary['n_failed']} 件のジョブが失敗した", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
