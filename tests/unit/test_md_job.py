"""MD の 1 ジョブ入口（`kagigata stage md-run`）の契約。

ここで守るものは 3 つで、どれも**実 MD では確かめにくく、合成なら厳密に確かめられる**。

1. **`job_id` の形がスーパーバイザと一致すること。** `MDJob.job_id` が作る文字列を
   `parse_job_id` が戻せなければ、起動された子プロセスが自分のディレクトリを
   見つけられない。両者は別モジュールなので、黙ってずれ得る。
2. **保存した系を読み直せること。** MD は別プロセスで走るので、系はディスクを
   経由する。往復で粒子数・力・配位子の原子番号が保たれること。
3. **中断されたとき、記録するフレーム数が実際に書けた数と一致すること。**
   これが計画のリスク 5（静かに誤った軌道）の実体である。予定の `n_frames` を
   記録すると、再開が既に書いた区間をもう一度書き、解析は `traj.*.xtc` を全部
   読むので**フレームを二重に数える**。壊れ方が目に見えない。

GPU は要らない（CPU プラットフォームで数千ステップ回すだけ）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.runner.md_job import SYSTEM_DIRNAME, parse_job_id, system_dir_for
from kagigata.runner.rundir import RunDir
from kagigata.runner.supervisor import MDJob

openmm = pytest.importorskip("openmm")

DATA = Path(__file__).parent.parent / "data"

#: 合成トポロジ（タンパク質断片、水素付き）。真空で系を組む。
TOPOLOGY = DATA / "synthetic_topology.pdb"


# --------------------------------------------------------------------------
# 1. job_id の形
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("row_id", "pose", "replica"),
    [("row1", 0, 0), ("ABC-123", 4, 2), ("row_with_underscore", 12, 7)],
)
def test_job_id_round_trips_through_the_supervisor_format(
    row_id: str, pose: int, replica: int, tmp_path: Path
) -> None:
    """**スーパーバイザが作る id を、子プロセスが戻せること。**

    ここがずれると、起動されたジョブが別のディレクトリを見る（または落ちる）。
    """
    job = MDJob(row_id=row_id, pose=pose, replica=replica, target_ns=1.0, seed=1, job_dir=tmp_path)
    assert parse_job_id(job.job_id) == (row_id, pose, replica)


def test_parsed_job_id_points_at_the_same_directory(tmp_path: Path) -> None:
    """id から復元したディレクトリが `RunDir.md_dir` と一致すること。"""
    run_dir = RunDir(tmp_path)
    expected = run_dir.md_dir("row1", 2, 1)
    job = MDJob(row_id="row1", pose=2, replica=1, target_ns=1.0, seed=1, job_dir=expected)
    row_id, pose, replica = parse_job_id(job.job_id)
    assert run_dir.md_dir(row_id, pose, replica) == expected


@pytest.mark.parametrize("bad", ["row1", "row1/pose_0", "row1/p_0/rep_0", "row1/pose_x/rep_0"])
def test_bad_job_id_is_refused_with_a_hint(bad: str) -> None:
    """形が違う id は対処法付きで拒否する（黙って別の場所を見ない）。"""
    from kagigata.runner.md_job import JobSpecError

    with pytest.raises(JobSpecError) as caught:
        parse_job_id(bad)
    assert caught.value.hint


def test_system_directory_is_shared_between_replicas(tmp_path: Path) -> None:
    """**系はポーズ単位。** レプリカごとに組み直すと溶媒配置が変わり、
    `sigma_between_run` に「溶媒配置の違い」が混ざる。"""
    run_dir = RunDir(tmp_path)
    first = system_dir_for(run_dir, "row1", 0)
    assert first == system_dir_for(run_dir, "row1", 0)
    assert first != system_dir_for(run_dir, "row1", 1)
    assert first.name == SYSTEM_DIRNAME
    # レプリカのディレクトリの外にあること（レプリカを消しても系は残る）。
    assert run_dir.md_dir("row1", 0, 0).parent == first.parent


# --------------------------------------------------------------------------
# 2. 系の往復
# --------------------------------------------------------------------------
def _vacuum_system() -> tuple:
    """合成トポロジから真空の系を組む。小さく速く、CPU で回る。"""
    from openmm import app

    pdb = app.PDBFile(str(TOPOLOGY))
    field = app.ForceField("amber14-all.xml")
    system = field.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    return system, pdb.topology, pdb.positions


def test_built_system_round_trips_through_disk(tmp_path: Path) -> None:
    """保存して読み直すと、粒子数・力・配位子の原子番号が保たれること。"""
    from kagigata.prep.store import load_built, save_built
    from kagigata.prep.system import BuiltSystem

    system, topology, positions = _vacuum_system()
    built = BuiltSystem(
        system=system,
        topology=topology,
        positions=positions,
        n_atoms=system.getNumParticles(),
        provenance={"note": "テスト"},
    )
    ligand_indices = np.array([3, 4, 5, 6], dtype=int)
    save_built(built, tmp_path, ligand_indices=ligand_indices)

    loaded, loaded_indices, meta = load_built(tmp_path)
    assert loaded.system.getNumParticles() == system.getNumParticles()
    assert [type(f).__name__ for f in loaded.system.getForces()] == [
        type(f).__name__ for f in system.getForces()
    ]
    assert loaded.system.getNumConstraints() == system.getNumConstraints()
    np.testing.assert_array_equal(loaded_indices, ligand_indices)
    assert meta["provenance"]["note"] == "テスト"
    assert loaded.topology.getNumAtoms() == topology.getNumAtoms()


def test_missing_system_says_what_to_do(tmp_path: Path) -> None:
    """系が無いときは「上流を先に走らせよ」と言う（再試行で直るので）。"""
    from kagigata.prep.store import SystemStoreError, load_built

    with pytest.raises(SystemStoreError) as caught:
        load_built(tmp_path)
    assert caught.value.hint
    assert "ステージ" in caught.value.hint or "再開" in caught.value.hint


# --------------------------------------------------------------------------
# 3. 中断時の会計（**退行テスト**）
# --------------------------------------------------------------------------
def test_interrupted_run_records_only_the_frames_it_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**中断されたら、書けたフレーム数だけを記録すること。**

    修正前は本番ループの例外がそのまま抜け、`saveState` と `md_result.json` の
    書き込みが飛んでいた。すると `completed_ns` が据え置かれる一方で軌道には
    フレームが書かれており、再開がその区間をもう一度書く。解析は
    `traj.*.xtc` を全部読むので、フレームが二重に数えられる。
    """
    from openmm import app, unit

    from kagigata.prep.system import BuiltSystem
    from kagigata.stages import md as md_module

    system, topology, positions = _vacuum_system()
    built = BuiltSystem(
        system=system, topology=topology, positions=positions, n_atoms=system.getNumParticles()
    )
    # 1 フレームあたりのステップ数を小さくして速く回す。
    config = Config.model_validate(
        {"md": {"save_interval_ps": 0.04, "timestep_fs": 4.0, "ns": 0.0002}}
    )
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    # 平衡化と最小化を飛ばすために、チェックポイントを置いて再開扱いにする。
    integrator = openmm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 4.0 * unit.femtoseconds
    )
    seed_simulation = app.Simulation(
        topology, system, integrator, openmm.Platform.getPlatformByName("CPU")
    )
    seed_simulation.context.setPositions(positions)
    seed_simulation.saveState(str(job_dir / "state.xml.gz"))
    del seed_simulation

    # 3 回目の `step` で中断させる。2 フレーム書けた状態になる。
    original_step = app.Simulation.step
    calls = {"n": 0}

    def interrupting_step(self: object, steps: int) -> None:
        calls["n"] += 1
        if calls["n"] > 2:
            raise SystemExit(130)
        original_step(self, steps)

    monkeypatch.setattr(app.Simulation, "step", interrupting_step)

    # **バックエンドを明示する。** 真空（NoCutoff）の小さな系なので、既定の
    # cuPotential の要求（PME）には当たらない。ここで見たいのは中断の会計。
    from kagigata.engines.backend import StockOpenMM

    output = md_module.run_md(
        job_dir,
        built,
        config,
        target_ns=0.0002,
        seed=7,
        ligand_indices=np.arange(10),
        resume_from_ns=0.00004,
        backend=StockOpenMM(),
    )

    assert output.interrupted is True, "中断を中断として報告していない"
    assert output.n_frames == 2, f"書けたのは 2 フレームなのに {output.n_frames} と記録した"
    # **チェックポイントが置かれていること。** これが無いと再開できない。
    assert output.checkpoint.exists()

    import json

    recorded = json.loads((job_dir / "md_result.json").read_text(encoding="utf-8"))
    assert recorded["n_frames"] == 2
    assert recorded["interrupted"] is True
    # 予定は別に記録する（どこで止まったかが分かる）。
    assert recorded["n_frames_planned"] > 2
    expected_ns = 0.00004 + 2 * config.md.save_interval_ps / 1000.0
    assert recorded["completed_ns"] == pytest.approx(expected_ns)
