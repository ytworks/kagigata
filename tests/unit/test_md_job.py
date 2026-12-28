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
from typing import Any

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
        {
            "md": {
                "save_interval_ps": 0.04,
                "timestep_fs": 4.0,
                "ns": 0.0002,
                # **平衡化も縮める。** 既定の 1.1 ns は 4 fs 刻みで 275,000 ステップ。
                # 本番 30 ステップのこの検査が平衡化の全額を払うと、単体スイートの
                # ほぼ全部をこの 1 件が占める（実測: 1,119 秒のうち 1,089 秒 = 97%）。
                # 検査したいのはセグメントの会計であって平衡化の長さではない。
                "equilibration_ns": 0.0004,
            }
        }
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


# --------------------------------------------------------------------------
# 4. 会計に入っていないセグメントを捨てる（**退行テスト**）
# --------------------------------------------------------------------------
def test_segments_not_counted_in_completed_ns_are_discarded(tmp_path: Path) -> None:
    """**`kill -9` された試行の残りを消すこと。**

    実測で踏んだ: スーパーバイザを殺したジョブは `completed_ns=0` のまま
    128 フレーム入りの `traj.000.xtc` を残した。チェックポイントが無いので
    再開は 0 からやり直して `traj.001.xtc` を書く。解析は `traj.*.xtc` を全部
    読むので、同じ時間帯のフレームが 2 回入る。目に見えない壊れ方。
    """
    import mdtraj
    import numpy as np

    from kagigata.stages.md import discard_unaccounted_segments

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    save_interval_ps = 10.0

    def write_segment(name: str, n_frames: int) -> Path:
        path = job_dir / name
        coordinates = np.zeros((n_frames, 3, 3), dtype=np.float32)
        with mdtraj.formats.XTCTrajectoryFile(str(path), "w") as handle:
            handle.write(coordinates)
        return path

    first = write_segment("traj.000.xtc", 5)  # 0.05 ns ぶん
    second = write_segment("traj.001.xtc", 3)  # 会計に入っていない
    third = write_segment("traj.002.xtc", 2)  # 同上

    # completed_ns = 0.05 → 最初のセグメントだけが会計に入っている。
    removed = discard_unaccounted_segments(job_dir, 0.05, save_interval_ps)

    assert first.exists(), "会計に入っているセグメントを消した"
    assert not second.exists()
    assert not third.exists()
    assert {path.name for path in removed} == {"traj.001.xtc", "traj.002.xtc"}


def test_nothing_is_discarded_when_everything_is_accounted(tmp_path: Path) -> None:
    """全部が会計に入っているなら何も消さないこと（正常な再開を壊さない）。"""
    import mdtraj
    import numpy as np

    from kagigata.stages.md import discard_unaccounted_segments

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    for index, n_frames in enumerate((5, 3)):
        with mdtraj.formats.XTCTrajectoryFile(str(job_dir / f"traj.{index:03d}.xtc"), "w") as h:
            h.write(np.zeros((n_frames, 3, 3), dtype=np.float32))

    # 8 フレーム × 10 ps = 0.08 ns
    removed = discard_unaccounted_segments(job_dir, 0.08, 10.0)
    assert removed == []
    assert len(list(job_dir.glob("traj.*.xtc"))) == 2


def test_a_truncated_segment_is_discarded(tmp_path: Path) -> None:
    """読めない（切り詰められた）セグメントは捨てること。

    中断で切り詰められた XTC を信用すると、フレーム数が合わなくなる。
    """
    from kagigata.stages.md import discard_unaccounted_segments, frames_in

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    broken = job_dir / "traj.000.xtc"
    broken.write_bytes(b"\x00\x01\x02not an xtc")

    assert frames_in(broken) == 0
    removed = discard_unaccounted_segments(job_dir, 0.0, 10.0)
    assert removed == [broken]
    assert not broken.exists()


def test_run_md_discards_unaccounted_segments_before_writing(tmp_path: Path) -> None:
    """**配線を守る。** `run_md` が実際に会計外セグメントを消すこと。

    上の 3 件はヘルパを直接見ているので、`run_md` が呼ばなくなっても通る。
    ここは `run_md` 経由で確かめる。
    """
    import mdtraj
    import numpy as np
    from openmm import app, unit

    from kagigata.engines.backend import StockOpenMM
    from kagigata.prep.system import BuiltSystem
    from kagigata.stages import md as md_module
    from kagigata.stages.md import frames_in

    system, topology, positions = _vacuum_system()
    built = BuiltSystem(
        system=system, topology=topology, positions=positions, n_atoms=system.getNumParticles()
    )
    config = Config.model_validate(
        {
            "md": {
                "save_interval_ps": 0.04,
                "timestep_fs": 4.0,
                "ns": 0.0002,
                # **平衡化も縮める。** 既定の 1.1 ns は 4 fs 刻みで 275,000 ステップ。
                # 本番 30 ステップのこの検査が平衡化の全額を払うと、単体スイートの
                # ほぼ全部をこの 1 件が占める（実測: 1,119 秒のうち 1,089 秒 = 97%）。
                # 検査したいのはセグメントの会計であって平衡化の長さではない。
                "equilibration_ns": 0.0004,
            }
        }
    )
    job_dir = tmp_path / "job"
    job_dir.mkdir()

    # 殺された試行の残り: completed_ns に入っていないフレーム。
    stale = job_dir / "traj.000.xtc"
    with mdtraj.formats.XTCTrajectoryFile(str(stale), "w") as handle:
        handle.write(np.zeros((7, 3, 3), dtype=np.float32))

    integrator = openmm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 4.0 * unit.femtoseconds
    )
    seed_simulation = app.Simulation(
        topology, system, integrator, openmm.Platform.getPlatformByName("CPU")
    )
    seed_simulation.context.setPositions(positions)
    seed_simulation.saveState(str(job_dir / "state.xml.gz"))
    del seed_simulation

    output = md_module.run_md(
        job_dir,
        built,
        config,
        target_ns=0.00012,
        seed=7,
        ligand_indices=np.arange(10),
        # **0 から再開する**（チェックポイントはあるが進捗は会計されていない）。
        resume_from_ns=0.0,
        backend=StockOpenMM(),
    )

    # **消したあと新しいセグメントが同じ名前になる**（0 本から数え直すので
    # `traj.000.xtc`）。したがって名前の有無では見ない。見るのはフレーム数で、
    # これが二重計上そのものの検査になる。
    assert [path.name for path in output.segments] == ["traj.000.xtc"]
    assert output.n_frames == 3
    total = sum(frames_in(path) for path in output.segments)
    assert total == 3, (
        f"ディスク上のフレームが {total} 個ある。会計外の 7 個が残っていると "
        f"解析がそれも読んで二重に数える"
    )


# --------------------------------------------------------------------------
# 平衡化の位置拘束が実際に掛かること
# --------------------------------------------------------------------------
def test_the_staged_restraints_are_actually_applied(tmp_path: Path) -> None:
    """**退行テスト。拘束が進捗ログにだけ出ていて、実際には掛かっていなかった。**

    `EQUILIBRATION_STAGES` の 10 / 2 / 0 kcal/mol/Å² は `jsonio.progress` に
    渡されるだけで、3 段とも拘束なしで `simulation.step()` が走っていた。
    **記録どおりの平衡化をしたと読めるのに、その条件で作った軌道ではなかった。**
    ドッキング直後のポーズや膜系では、ここが効くかどうかで結果が変わる。

    同じ変位（全原子を 1 Å ずらす）に対する**拘束エネルギーの比**で確かめる。
    調和拘束なので 10 : 2 : 0 = 5 : 1 : 0 になるはず。専用の力の群に入れて
    あるので、他の力と混ざらずに取り出せる。
    """
    import numpy as np
    from openmm import app, unit

    from kagigata.prep.system import BuiltSystem
    from kagigata.stages.md import (
        RESTRAINT_FORCE_GROUP,
        _add_position_restraint,
        _set_restraint_strength,
    )

    system, topology, positions = _vacuum_system()
    built = BuiltSystem(
        system=system, topology=topology, positions=positions, n_atoms=system.getNumParticles()
    )
    # **拘束は Context を作る前に系へ足す**（再開経路と同じ系にするため）。
    restraint = _add_position_restraint(system, built)
    assert restraint is not None and restraint.getNumParticles() > 0, "拘束する原子が無い"

    integrator = openmm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtoseconds
    )
    simulation = app.Simulation(
        topology, system, integrator, openmm.Platform.getPlatformByName("CPU")
    )
    simulation.context.setPositions(positions)

    shifted = np.array(positions.value_in_unit(unit.nanometer)) + 0.1
    energies = []
    for strength in (10.0, 2.0, 0.0):
        _set_restraint_strength(simulation, restraint, strength)
        simulation.context.setPositions(shifted * unit.nanometer)
        state = simulation.context.getState(getEnergy=True, groups={RESTRAINT_FORCE_GROUP})
        energies.append(float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)))

    strong, weak, free = energies
    assert strong > 0.0, "10 kcal/mol/Å² で拘束エネルギーが 0（掛かっていない）"
    assert weak == pytest.approx(strong / 5.0, rel=1e-6), (
        f"10 : 2 の比が 5 : 1 になっていない（{strong} / {weak}）"
    )
    assert free == pytest.approx(0.0, abs=1e-9), f"0 kcal/mol/Å² なのに {free} kJ/mol 残っている"


def test_water_and_lipids_are_not_restrained() -> None:
    """**水と脂質は拘束しない。**

    水を拘束すると溶媒が緩和できず、平衡化の意味が無くなる。脂質も同じで、
    膜の面積が落ち着かないまま本番に入る（膜の平衡化を水系より長く取って
    いるのと同じ理由）。
    """
    from kagigata.stages.md import _restrained_indices

    class _Element:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol

    class _Residue:
        def __init__(self, name: str) -> None:
            self.name = name

    class _Atom:
        def __init__(self, index: int, symbol: str, residue: str) -> None:
            self.index = index
            self.element = _Element(symbol)
            self.residue = _Residue(residue)

    class _Topology:
        def __init__(self, atoms: list[_Atom]) -> None:
            self._atoms = atoms

        def atoms(self) -> list[_Atom]:
            return self._atoms

    class _Built:
        def __init__(self, topology: _Topology) -> None:
            self.topology = topology

    atoms = [
        _Atom(0, "C", "ALA"),  # 溶質の重原子 → 拘束する
        _Atom(1, "H", "ALA"),  # 水素 → しない
        _Atom(2, "O", "HOH"),  # 水 → しない
        _Atom(3, "P", "POP"),  # 脂質 → しない
        _Atom(4, "NA", "NA"),  # イオン → しない
    ]
    assert _restrained_indices(_Built(_Topology(atoms))) == [0]


def test_a_saved_state_can_be_loaded_into_a_fresh_simulation(tmp_path: Path) -> None:
    """**退行テスト。中断した run が二度と再開できなかった。**

    レビュー指摘 [P1] `stages/md.py:276`: 拘束を `_equilibrate` の中で足して
    いたので、**再開経路の系には `k_restraint` が無かった**。平衡化を終えた
    state には `k_restraint=0.0` が保存されているため、`loadState` がそれを
    適用しようとして止まる:

        Called setParameter() with invalid parameter name: k_restraint

    中断・再開は製品の中核機能（SIGINT で exit 130、`completed_ns` から継続）
    なので、ここが落ちるのは致命的だった。

    **別の `Simulation` に読み込んで積分できること**を検査する。同じ
    `Simulation` に読み戻すだけでは、系に力がある状態しか試していない。
    """
    import numpy as np
    from openmm import app, unit

    from kagigata.prep.system import BuiltSystem
    from kagigata.stages.md import _add_position_restraint, _set_restraint_strength

    def fresh() -> tuple:
        system, topology, positions = _vacuum_system()
        built = BuiltSystem(
            system=system,
            topology=topology,
            positions=positions,
            n_atoms=system.getNumParticles(),
        )
        # `run_md` と同じ順序: 拘束 → Simulation。
        restraint = _add_position_restraint(system, built)
        integrator = openmm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtoseconds
        )
        simulation = app.Simulation(
            topology, system, integrator, openmm.Platform.getPlatformByName("CPU")
        )
        return simulation, restraint, positions

    # 1 本目: 平衡化相当（拘束を掛けて抜く）→ 保存。
    first, restraint, positions = fresh()
    first.context.setPositions(positions)
    first.context.setVelocitiesToTemperature(300 * unit.kelvin, 7)
    for strength in (10.0, 2.0, 0.0):
        _set_restraint_strength(first, restraint, strength)
        first.step(2)
    checkpoint = tmp_path / "state.xml"
    first.saveState(str(checkpoint))
    assert "k_restraint" in checkpoint.read_text(encoding="utf-8"), (
        "state に k_restraint が入っていない（この退行テストの前提が崩れている）"
    )

    # 2 本目: **別の Simulation** に読み込んで続ける。
    second, second_restraint, _ = fresh()
    second.loadState(str(checkpoint))  # 修正前はここで OpenMMException
    _set_restraint_strength(second, second_restraint, 0.0)
    second.step(5)

    state = second.context.getState(getPositions=True, getEnergy=True)
    energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    assert np.isfinite(energy), f"再開後のエネルギーが有限でない: {energy}"


def test_progress_without_a_resume_point_recomputes_the_full_length(tmp_path: Path) -> None:
    """**退行テスト。やっていない区間を完了として計上していた。**

    レビュー指摘 [P1] `stages/md.py:288`: `completed_ns > 0` と
    `state.xml.gz` が無いの組では、**新しい座標から平衡化して
    `target_ns - resume_from_ns` だけ積分し、やっていない分を完了として
    計上していた**。実測 — 進捗 5 ns・目標 5.00004 ns・再開状態なしで走らせると、
    新規座標から 1 フレーム書いて「5.00004 ns 完了」と報告した。

    旧版の `gc` がチェックポイントを消した run がこの状態になる。黙って続けると
    **軌道の 5 ns ぶんが存在しないまま結果が出る**。
    """
    import json

    from openmm import unit

    from kagigata.prep.system import BuiltSystem
    from kagigata.stages import md as md_module

    system, topology, positions = _vacuum_system()
    built = BuiltSystem(
        system=system, topology=topology, positions=positions, n_atoms=system.getNumParticles()
    )
    config = Config.model_validate(
        {
            "md": {
                "save_interval_ps": 0.04,
                "timestep_fs": 4.0,
                "ns": 0.00012,
                "equilibration_ns": 0.0004,
            }
        }
    )
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    # 「5 ns 進んだ」ことになっているが、再開状態は無い。
    # 代わりに古い軌道だけが残っている状況を作る。
    (job_dir / "traj.000.xtc").write_bytes(b"old")
    assert not (job_dir / "state.xml.gz").exists()

    from kagigata.engines.backend import StockOpenMM

    output = md_module.run_md(
        job_dir,
        built,
        config,
        target_ns=0.00012,
        seed=7,
        ligand_indices=np.arange(10),
        resume_from_ns=0.00008,  # 「ここまで進んだ」という記録だけがある
        backend=StockOpenMM(),
    )

    # **全長を計算し直すこと。** 残り 1 フレームではなく 3 フレーム。
    expected_frames = round(0.00012 * 1e6 / (config.md.save_interval_ps * 1000.0))
    assert output.n_frames == expected_frames, (
        f"全長 {expected_frames} フレームのはずが {output.n_frames} フレームしか走っていない"
        "（やっていない区間を完了として計上している）"
    )
    recorded = json.loads((job_dir / "md_result.json").read_text(encoding="utf-8"))
    assert recorded["completed_ns"] == pytest.approx(0.00012), recorded["completed_ns"]

    # **古い試行は消さずに退避する**（何が起きたか後から追えるように）。
    previous = sorted(job_dir.glob("previous.*"))
    assert previous, "古い軌道を退避していない"
    assert (previous[0] / "traj.000.xtc").exists()
    _ = unit


def _job_with_segments(
    root: Path,
    segments: list[tuple[str, float, int]],
    *,
    save_interval_ps: float = 10.0,
) -> Path:
    """`(名前, 開始 ps, フレーム数)` の軌道を**時刻付きで**書いたジョブを作る。

    時刻を入れるのが要点。XTC は絶対時刻を持つ（実測: 100 ns の run は
    1110.0 → 101100.0 ps、間隔 10.0 ps）ので、完了判定はそれで測る。
    """
    import mdtraj

    job_dir = root / "rows" / "r1" / "md" / "pose_0" / "rep_0"
    job_dir.mkdir(parents=True)
    topology = mdtraj.Topology()
    chain = topology.add_chain()
    residue = topology.add_residue("ALA", chain)
    for name in ("N", "CA"):
        topology.add_atom(name, mdtraj.element.carbon, residue)
    mdtraj.Trajectory(np.zeros((1, 2, 3)), topology).save_pdb(str(job_dir / "subset_topology.pdb"))
    for name, start_ps, n_frames in segments:
        times = start_ps + save_interval_ps * np.arange(n_frames)
        mdtraj.Trajectory(
            np.zeros((n_frames, 2, 3), dtype=np.float32), topology, time=times
        ).save_xtc(str(job_dir / name))
    return job_dir


def test_duplicated_and_gapped_segments_are_not_completion_evidence(tmp_path: Path) -> None:
    """**退行テスト。フレーム数の合計で完了を判定し、別名複製を見逃した。**

    レビュー指摘 [P1]: 10〜2,500 ps の 250 フレームを**別名で複製**すると、
    合計 500 フレームで予定ぶん揃って見え、`done / 5.0 ns (500/500)` を返した。
    実際は**同じ期間を二重に数えている**だけで、後半 2.5 ns は計算されていない。
    一般化して測ると、**間に穴があるセグメント**も同じように通っていた。

    要件は「本番開始時刻と保存間隔を基準に、各区間が重複せず目標まで連続して
    いること」。だから時刻軸で測る。
    """
    from kagigata.runner.md_job import _completion_evidence

    target_ns, save_ps = 5.0, 10.0
    start = 1110.0  # 平衡化のぶん（実測と同じ形）

    # 1 本で連続、および再開で 2 本に分かれて連続 → 裏づけになる。
    one = _job_with_segments(tmp_path / "one", [("traj.000.xtc", start, 500)])
    assert _completion_evidence(one, target_ns, save_ps)
    two = _job_with_segments(
        tmp_path / "two",
        [("traj.000.xtc", start, 250), ("traj.001.xtc", start + 2500, 250)],
    )
    assert _completion_evidence(two, target_ns, save_ps)

    # **同じ期間を二重に数える**（別名複製）→ 裏づけにならない。
    duplicated = _job_with_segments(
        tmp_path / "dup", [("traj.000.xtc", start, 250), ("traj.001.xtc", start, 250)]
    )
    assert not _completion_evidence(duplicated, target_ns, save_ps)

    # 間に穴がある → 裏づけにならない。
    gapped = _job_with_segments(
        tmp_path / "gap",
        [("traj.000.xtc", start, 250), ("traj.001.xtc", start + 5000, 250)],
    )
    assert not _completion_evidence(gapped, target_ns, save_ps)


def test_the_md_result_alone_is_not_completion_evidence(tmp_path: Path) -> None:
    """**退行テスト。`md_result.json` 単独で完了に戻していた。**

    レビュー指摘 [P1]: `md_result.json` は**解析の前に**書かれるので、
    単独では解析完了を裏づけない。実測の反例 — 軌道も解析成果も無いのに
    `interrupted=false, n_frames=500, completed_ns=0.4` だけで 5 ns 完了に
    なっていた（フレーム数は予定ぶんあるが、記録自身が 0.4 ns と言っている）。

    軌道を捨てたあと（`gc --level results`）に完了へ戻すには、記録自身が
    目標到達を言っていることと、**確定した解析記録が覆っていること**の両方。

    **申告だけでは足りない。** レビュー指摘 [P1]（8 巡目）: `coverage` が
    500 フレームと言っていれば、**実際の `frames.parquet` が無い場合も
    1 フレームだけの場合も**完了になった。coverage は解析が自分で書いた申告で
    あって成果物ではない。だから「欠損・部分記録・別試行・完全記録」の 4 対で
    検査する。
    """
    import json

    from kagigata.io.frames import COVERAGE_NAME, FRAMES_NAME, write_frames
    from kagigata.runner.md_job import _completion_evidence

    target_ns, save_ps, planned = 5.0, 10.0, 500
    run_id = "r1/pose_0/rep_0"

    def job_with_result(
        name: str,
        record: dict[str, object],
        covered: int | None,
        *,
        parquet_frames: int | None = None,
        parquet_run: str = run_id,
    ) -> Path:
        root = tmp_path / name
        job_dir = root / "rows" / "r1" / "md" / "pose_0" / "rep_0"
        job_dir.mkdir(parents=True)
        (job_dir / "md_result.json").write_text(json.dumps(record), encoding="utf-8")
        exports = root / "rows" / "r1" / "exports"
        if covered is not None:
            exports.mkdir(parents=True, exist_ok=True)
            (exports / COVERAGE_NAME).write_text(
                json.dumps({"runs": {run_id: covered}, "segments": {}}),
                encoding="utf-8",
            )
        if parquet_frames is not None:
            exports.mkdir(parents=True, exist_ok=True)
            write_frames(
                exports / FRAMES_NAME,
                [
                    {
                        "run_id": parquet_run,
                        "frame": frame,
                        "binding_mode_id": "pose_0",
                        "protein_chain": "A",
                        "protein_resseq": 189,
                        "protein_resname": "ASP",
                        "interaction_type": "HBDonor",
                        "ligand_feature_id": "c0",
                        "present": True,
                        "strict": False,
                        "distance_a": 2.9,
                        "angle_deg": 160.0,
                        "protein_atoms": "OD1",
                        "ligand_atoms": "N1",
                        "x": 1.0,
                        "y": 2.0,
                        "z": 3.0,
                    }
                    for frame in range(parquet_frames)
                ],
            )
        return job_dir

    done = {"interrupted": False, "n_frames": planned, "completed_ns": target_ns}

    # 記録が自分と矛盾している（n_frames は予定ぶん、completed_ns は 0.4 ns）。
    inconsistent = job_with_result(
        "bad",
        {"interrupted": False, "n_frames": planned, "completed_ns": 0.4},
        planned,
        parquet_frames=planned,
    )
    assert not _completion_evidence(inconsistent, target_ns, save_ps)

    # 整合しているが解析記録が無い。
    lonely = job_with_result("lonely", done, None)
    assert not _completion_evidence(lonely, target_ns, save_ps)

    # **申告はあるが成果物が無い / 足りない / 別の試行のもの。**
    missing = job_with_result("missing", done, planned)
    assert not _completion_evidence(missing, target_ns, save_ps), (
        "coverage の申告だけで完了にしている"
    )
    partial = job_with_result("partial", done, planned, parquet_frames=1)
    assert not _completion_evidence(partial, target_ns, save_ps), (
        "1 フレームの記録で 500 フレームを完了にしている"
    )
    other_run = job_with_result(
        "other", done, planned, parquet_frames=planned, parquet_run="r1/pose_0/rep_1"
    )
    assert not _completion_evidence(other_run, target_ns, save_ps), "別の試行の記録で完了にしている"

    # 整合していて解析記録も実在する（軌道を捨てたあとの正当な復元）。
    restored = job_with_result("good", done, planned, parquet_frames=planned)
    assert _completion_evidence(restored, target_ns, save_ps)


def test_completion_needs_every_planned_frame(tmp_path: Path) -> None:
    """**退行テスト。フレームの個数と最大番号だけで完了にしていた。**

    レビュー指摘 [P1]（9 巡目）: 5 ns・500 フレームの失敗ジョブで、
    **250 番を落として 500 番を足した 500 件**の記録が `done / 5.0 ns` に
    なった。個数と端だけでは、途中の欠落を埋める別のフレームと区別できない。
    併せて、**正しい 0〜499 の CSV フォールバック**が再計算へ戻されていた
    （`gc` は CSV も読むのに、完了判定は parquet しか見ていなかった）。

    `0..planned-1` をすべて含むことを要求し、読み分けは `gc` と共通にする。
    """
    import json

    from kagigata.io.frames import (
        COVERAGE_NAME,
        FRAMES_NAME,
        _write_csv_fallback,
        write_coverage,
        write_frames,
    )
    from kagigata.runner.md_job import _completion_evidence

    target_ns, save_ps, planned = 5.0, 10.0, 500
    run_id = "r1/pose_0/rep_0"

    def record(frame: int) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "frame": frame,
            "binding_mode_id": "pose_0",
            "protein_chain": "A",
            "protein_resseq": 189,
            "protein_icode": "",
            "protein_resname": "ASP",
            "interaction_type": "HBDonor",
            "ligand_feature_id": "c0",
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "OD1",
            "ligand_atoms": "N1",
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
        }

    def build(name: str, frames: list[int], *, as_csv: bool) -> Path:
        root = tmp_path / name
        job_dir = root / "rows" / "r1" / "md" / "pose_0" / "rep_0"
        job_dir.mkdir(parents=True)
        (job_dir / "md_result.json").write_text(
            json.dumps({"interrupted": False, "n_frames": planned, "completed_ns": target_ns}),
            encoding="utf-8",
        )
        exports = root / "rows" / "r1" / "exports"
        exports.mkdir(parents=True)
        write_coverage(exports / COVERAGE_NAME, {run_id: planned}, {run_id: []})
        rows = [record(frame) for frame in frames]
        if as_csv:
            _write_csv_fallback(exports / "frames.csv", rows)
        else:
            write_frames(exports / FRAMES_NAME, rows)
        return job_dir

    complete = list(range(planned))
    # 250 番を落として 500 番を足す（個数も最大番号も「足りている」）。
    swapped = [frame for frame in complete if frame != 250] + [500]

    assert _completion_evidence(build("ok", complete, as_csv=False), target_ns, save_ps)
    assert not _completion_evidence(build("gap", swapped, as_csv=False), target_ns, save_ps), (
        "途中が欠けた記録を完了にしている"
    )
    # CSV フォールバックも同じに扱うこと。
    assert _completion_evidence(build("csv", complete, as_csv=True), target_ns, save_ps), (
        "正しい CSV の記録を再計算へ戻している"
    )
    assert not _completion_evidence(build("csvgap", swapped, as_csv=True), target_ns, save_ps)


def test_an_interrupted_and_resumed_job_stays_complete_after_gc(tmp_path: Path) -> None:
    """**退行テスト。正しく中断・再開したジョブが GC 後に全長再計算になった。**

    レビュー指摘 [P2]（10 巡目）: 5 フレーム目標を 2 フレームで中断し、残り
    3 フレームを正規の入口から再開すると、最後の `md_result.json` は
    `n_frames=3`（**今回の呼び出しで書いた数**）になる。それを目標の 5 と
    比べていたので、全長を解析済みでも完了と認められなかった。

    累計を言っているのは `completed_ns` と解析記録なので、判定はその 2 つで
    行う（`n_frames` は診断として出す）。
    """
    import json

    from kagigata.io.frames import COVERAGE_NAME, FRAMES_NAME, write_coverage, write_frames
    from kagigata.runner.md_job import _completion_evidence

    target_ns, save_ps, planned = 0.05, 10.0, 5
    run_id = "r1/pose_0/rep_0"

    def build(name: str, written_frames: int, analysed: list[int]) -> Path:
        root = tmp_path / name
        job_dir = root / "rows" / "r1" / "md" / "pose_0" / "rep_0"
        job_dir.mkdir(parents=True)
        (job_dir / "md_result.json").write_text(
            json.dumps(
                {
                    "interrupted": False,
                    # 最後の呼び出しで書いたフレーム数（累計ではない）。
                    "n_frames": written_frames,
                    "completed_ns": target_ns,
                },
            ),
            encoding="utf-8",
        )
        exports = root / "rows" / "r1" / "exports"
        exports.mkdir(parents=True)
        write_coverage(exports / COVERAGE_NAME, {run_id: planned}, {run_id: []})
        write_frames(
            exports / FRAMES_NAME,
            [
                {
                    "run_id": run_id,
                    "frame": frame,
                    "binding_mode_id": "pose_0",
                    "protein_chain": "A",
                    "protein_resseq": 189,
                    "protein_icode": "",
                    "protein_resname": "ASP",
                    "interaction_type": "HBDonor",
                    "ligand_feature_id": "c0",
                    "present": True,
                    "strict": False,
                    "distance_a": 2.9,
                    "angle_deg": 160.0,
                    "protein_atoms": "OD1",
                    "ligand_atoms": "N1",
                    "x": 1.0,
                    "y": 2.0,
                    "z": 3.0,
                }
                for frame in analysed
            ],
        )
        return job_dir

    # 中断・再開（最後の試行は 3 フレーム）でも、累計と記録が揃えば完了。
    assert _completion_evidence(build("resumed", 3, list(range(planned))), target_ns, save_ps)
    # 中断なしで 5 フレーム書いた対照も完了（偽の拒否をしない）。
    assert _completion_evidence(build("straight", 5, list(range(planned))), target_ns, save_ps)
    # 記録が欠けていれば、累計が足りていても完了にしない。
    assert not _completion_evidence(build("gap", 5, [0, 1, 3, 4, 5]), target_ns, save_ps), (
        "記録に欠番があるのに完了にしている"
    )


def test_resuming_an_old_trajectory_checks_the_selection(tmp_path: Path) -> None:
    """**退行テスト。対応表の無い旧軌道に別の原子集合を足していた。**

    レビュー指摘 [P1]（10 巡目）: 2 フレームで中断した 325 原子の旧軌道から
    別の原子集合で継続すると、先頭 XTC は 2×325 原子・後続は 3×642 原子・
    PDB は 325・対応表は 642 原子になり、ジョブは `done` なのに MDTraj が
    トポロジ不一致で読めなかった。**保存範囲を距離で切っていた頃の軌道**から
    継続する経路が実際にこれに当たる。

    対応表が無いなら、**部分集合 PDB の原子の並び**で選択の一致を裏づける。
    裏づけられなければ退避して全長を計算し直す。
    """
    import mdtraj
    from openmm import app, unit

    from kagigata.stages.md import _subset_matches_topology, subset_selection

    topology = app.Topology()
    chain = topology.addChain()

    def add(resname: str, names: tuple[str, ...]) -> None:
        residue = topology.addResidue(resname, chain)
        for name in names:
            topology.addAtom(name, app.element.carbon, residue)

    add("LIG", ("C1", "C2"))
    add("LEU", ("N", "CA", "CB"))
    add("ASP", ("N", "CA", "OD1"))
    coordinates = np.array(
        [[0, 0, 0], [1, 0, 0], [5, 0, 0], [6, 0, 0], [7, 0, 0], [12, 0, 0], [13, 0, 0], [14, 0, 0]],
        dtype=float,
    )
    positions = unit.Quantity(coordinates, unit.angstrom)
    ligand = np.array([0, 1])
    everything = subset_selection(topology, ligand)
    # 旧版が距離で切っていた選択（リガンド＋近傍の残基だけ）。
    narrow = np.array([0, 1, 2, 3, 4], dtype=int)
    assert len(narrow) < len(everything)
    _ = positions

    # 旧 run が書いた PDB（10 Å 選択）を用意する。
    job = tmp_path / "job"
    job.mkdir()
    sliced = mdtraj.Topology.from_openmm(topology).subset(narrow.tolist())
    mdtraj.Trajectory(np.zeros((1, len(narrow), 3)), sliced).save_pdb(
        str(job / "subset_topology.pdb")
    )

    # 同じ選択なら裏づけられる。全溶質保存に変えたら裏づけられない。
    assert _subset_matches_topology(job / "subset_topology.pdb", topology, narrow)
    assert not _subset_matches_topology(job / "subset_topology.pdb", topology, everything), (
        "原子集合が違うのに同じ選択だと判定している"
    )
    # PDB が無い（何も裏づけられない）なら False に倒す。
    assert not _subset_matches_topology(job / "missing.pdb", topology, narrow)


def test_rounding_does_not_force_a_full_recompute(tmp_path: Path) -> None:
    """**退行テスト。浮動小数の丸めで完了照合に入らず全長を再計算した。**

    レビュー指摘 [P2]（11 巡目）: 0.04 ps 間隔の 5 フレームを 2+3 に分けて
    完走したジョブは `completed_ns=0.00019999999999999998`、目標 `0.0002` に
    なる。素の `>=` ではこの分岐に入らないので、確定した解析記録があっても
    **全長をもう一度計算した**。保存間隔の半分を許容幅に取る。

    1 フレーム欠けた記録は引き続き拒否されること（許容幅で緩めない）も見る。
    """
    import json

    from kagigata.io.frames import COVERAGE_NAME, FRAMES_NAME, write_coverage, write_frames
    from kagigata.runner.md_job import _completion_evidence

    save_ps, planned = 0.04, 5
    target_ns = planned * save_ps / 1000.0
    # 2+3 に分けて完走したときの累計（丸め誤差が入る）。
    completed_ns = 2 * save_ps / 1000.0 + 3 * save_ps / 1000.0
    assert completed_ns < target_ns, "この検査の前提（丸めで下回る）が崩れている"
    run_id = "r1/pose_0/rep_0"

    def build(name: str, analysed: list[int]) -> Path:
        root = tmp_path / name
        job_dir = root / "rows" / "r1" / "md" / "pose_0" / "rep_0"
        job_dir.mkdir(parents=True)
        (job_dir / "md_result.json").write_text(
            json.dumps({"interrupted": False, "n_frames": 3, "completed_ns": completed_ns}),
            encoding="utf-8",
        )
        exports = root / "rows" / "r1" / "exports"
        exports.mkdir(parents=True)
        write_coverage(exports / COVERAGE_NAME, {run_id: planned}, {run_id: []})
        write_frames(
            exports / FRAMES_NAME,
            [
                {
                    "run_id": run_id,
                    "frame": frame,
                    "binding_mode_id": "pose_0",
                    "protein_chain": "A",
                    "protein_resseq": 189,
                    "protein_icode": "",
                    "protein_resname": "ASP",
                    "interaction_type": "HBDonor",
                    "ligand_feature_id": "c0",
                    "present": True,
                    "strict": False,
                    "distance_a": 2.9,
                    "angle_deg": 160.0,
                    "protein_atoms": "OD1",
                    "ligand_atoms": "N1",
                    "x": 1.0,
                    "y": 2.0,
                    "z": 3.0,
                }
                for frame in analysed
            ],
        )
        return job_dir

    # 丸めで下回っていても、記録が 0〜4 を覆っていれば完了。
    assert _completion_evidence(build("ok", list(range(planned))), target_ns, save_ps)
    # 1 フレーム欠けていれば拒否（許容幅で緩めない）。
    assert not _completion_evidence(build("gap", [0, 1, 2, 3]), target_ns, save_ps)


def test_the_restraint_reference_moves_to_the_minimised_positions() -> None:
    """平衡化の位置拘束は**最小化後**の座標を参照する。

    最小化前を参照すると、最小化が解いた重なりを拘束が引き戻して
    `Particle coordinate is NaN` で落ちる。実測（GLP-1R + チルゼパチド、
    222,039 原子）: PDBFixer が補った側鎖が同一残基内で 0.90 Å まで重なり、
    最小化で拘束対象が中央 1.22 Å・最大 5.23 Å 動く。最小化前を参照にすると
    拘束エネルギーが 3.17e+05 kJ/mol になって落ちた（再現済み）。

    ここでは「動いた分だけ参照が追従し、拘束エネルギーがゼロに戻る」ことを
    合成系で厳密に見る（実 MD では確かめにくい）。
    """
    from types import SimpleNamespace

    import openmm
    from openmm import app, unit

    from kagigata.stages.md import RESTRAINT_FORCE_GROUP, _retarget_restraint

    system = openmm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(
        openmm.Vec3(5, 0, 0) * unit.nanometer,
        openmm.Vec3(0, 5, 0) * unit.nanometer,
        openmm.Vec3(0, 0, 5) * unit.nanometer,
    )
    force = openmm.CustomExternalForce("k_restraint*periodicdistance(x, y, z, x0, y0, z0)^2")
    force.setForceGroup(RESTRAINT_FORCE_GROUP)
    force.addGlobalParameter("k_restraint", 0.0)
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)
    force.addParticle(0, [0.0, 0.0, 0.0])
    force.addParticle(1, [1.0, 0.0, 0.0])
    system.addForce(force)

    context = openmm.Context(
        system,
        openmm.VerletIntegrator(1e-6 * unit.picoseconds),
        openmm.Platform.getPlatformByName("Reference"),
    )
    # 最小化が 1 原子を 3 Å 動かした状態（参照は元の位置のまま）。
    context.setPositions([[0.3, 0.0, 0.0], [1.0, 0.0, 0.0]] * unit.nanometer)
    context.setParameter("k_restraint", 10.0 * 418.4)

    def restraint_energy() -> float:
        state = context.getState(getEnergy=True, groups={RESTRAINT_FORCE_GROUP})
        return float(state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

    assert restraint_energy() > 100.0, "引き戻す力が掛かっている状態を作れていない"

    # `simulation` は `context` と `topology` を持つ（進捗にどの残基が動いたかを出す）。
    topology = app.Topology()
    chain = topology.addChain("A")
    residue = topology.addResidue("ALA", chain, id="7")
    for name in ("CA", "CB"):
        topology.addAtom(name, app.element.carbon, residue)
    simulation = SimpleNamespace(context=context, topology=topology)
    moved = _retarget_restraint(simulation, force)
    assert moved == pytest.approx(3.0, abs=0.01)
    # どの残基が動いたかも出す（大きさだけでは利用者が何もできない）。
    from kagigata.stages.md import _atom_label

    assert _atom_label(topology, 0) == "A:ALA7.CA"
    assert _atom_label(topology, -1) == ""
    assert restraint_energy() == pytest.approx(0.0, abs=1e-6)
    # 参照が無いとき（拘束する原子が無い系）は何もしない。
    assert _retarget_restraint(simulation, None) == 0.0


def test_frame_boundary_resume_keeps_nondivisible_equilibration_and_state(tmp_path: Path) -> None:
    """平衡化 11 ステップ、保存間隔 10 ステップ。本番の 2+3 フレームを時刻で確認。"""
    import gzip

    import mdtraj

    from kagigata.engines.backend import StockOpenMM
    from kagigata.engines.md_state import restore_committed
    from kagigata.files import sha256_of
    from kagigata.prep.system import BuiltSystem
    from kagigata.stages.md import run_md

    config = Config.model_validate({"md": {"equilibration_ns": 0.000044, "save_interval_ps": 0.04}})

    def run(start: float, stop):
        system, topology, positions = _vacuum_system()
        built = BuiltSystem(
            system=system, topology=topology, positions=positions, n_atoms=system.getNumParticles()
        )
        return run_md(
            tmp_path,
            built,
            config,
            target_ns=0.0002,
            seed=7,
            ligand_indices=np.arange(10),
            resume_from_ns=start,
            backend=StockOpenMM(),
            stop_requested=stop,
        )

    stop = iter([False, False, True])
    first = run(0.0, lambda: next(stop))
    assert first.interrupted and first.n_frames == 2
    state = gzip.decompress(first.checkpoint.read_bytes()).decode()
    assert openmm.XmlSerializer.deserialize(state).getStepCount() == 20
    digest = sha256_of(first.checkpoint)
    second = run(first.completed_ns, None)
    assert not second.interrupted and second.n_frames == 3
    times = np.concatenate(
        [mdtraj.load(str(path), top=str(second.subset_topology)).time for path in second.segments]
    )
    np.testing.assert_allclose(times, 0.044 + np.arange(1, 6) * 0.04, atol=1e-6)
    # 新しい状態で job.json の確定前に中断したときは前世代に戻す。
    restore_committed(first.checkpoint, digest)
    assert sha256_of(first.checkpoint) == digest
    retried = run(first.completed_ns, None)
    assert len(retried.segments) == 2 and retried.n_frames == 3


def test_cuda_precision_is_passed_and_checked(monkeypatch):
    from types import SimpleNamespace

    from openmm import app

    from kagigata.engines.md_state import simulation_for

    properties = []
    platform = SimpleNamespace(getPropertyValue=lambda context, name: context[name])

    def create(topology, system, integrator, selected, props):
        assert selected is platform
        properties.append(dict(props))
        return SimpleNamespace(context=props)

    def lookup(name):
        assert name == "CUDA"
        return platform

    monkeypatch.setattr(openmm.Platform, "getPlatformByName", lookup)
    monkeypatch.setattr(app, "Simulation", create)
    simulation_for(None, None, None, "mixed")
    assert properties == [{"Precision": "mixed"}]
    platform.getPropertyValue = lambda *a: "single"
    with pytest.raises(RuntimeError, match="精度"):
        simulation_for(None, None, None, "mixed")


def test_barostat_seeds_are_replaced_per_replica():
    from kagigata.engines.backend import StockOpenMM
    from kagigata.engines.md_state import seed_barostats
    from kagigata.seeds import seed_for

    system = openmm.System()
    for factory in (StockOpenMM().make_isotropic_barostat, StockOpenMM().make_membrane_barostat):
        system.addForce(factory(1.0, 300.0))
    seen = []
    for replica in (0, 1):
        seed = seed_for(0, "r", 0, replica)
        expected = seed_for(seed, "barostat", 0, 0, stage="barostat")
        seed_barostats(system, expected)
        assert {force.getRandomNumberSeed() for force in system.getForces()} == {expected}
        seen.append(expected)
    assert seen[0] != seen[1] and min(seen) > 0


def test_resume_prefix_must_end_at_segment_boundary(tmp_path):
    import mdtraj

    from kagigata.runner.md_job import _trajectory_time_span

    topology = mdtraj.Topology()
    chain = topology.add_chain()
    residue = topology.add_residue("ALA", chain)
    topology.add_atom("CA", mdtraj.element.carbon, residue)
    mdtraj.Trajectory(np.zeros((1, 1, 3)), topology).save_pdb(str(tmp_path / "subset_topology.pdb"))
    mdtraj.Trajectory(np.zeros((2, 1, 3)), topology, time=[10, 20]).save_xtc(
        str(tmp_path / "traj.000.xtc")
    )
    (tmp_path / "traj.001.xtc").write_bytes(b"uncommitted")
    assert _trajectory_time_span(tmp_path, 10, through=2)[0] == pytest.approx(0.02)
    assert _trajectory_time_span(tmp_path, 10, through=1)[0] == 0
    assert _trajectory_time_span(tmp_path, 10, through=3)[0] == 0
