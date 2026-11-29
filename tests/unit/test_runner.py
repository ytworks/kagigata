"""run ディレクトリ・マニフェスト・計画。

ここで守っているのは、**ワークフローエンジンを使わない判断の中身**である。
再開の判定を mtime ではなく設定の内容比較で行い、違いを名指しで報告し、
下流だけを無効にする。それが成り立っていなければ、手書きにした意味が無い。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from kagigata.config.schema import Config
from kagigata.errors import ExitCode, RunDirConflict
from kagigata.inputs.rows import Box, PpiRow, SmallMoleculeRow
from kagigata.runner import Manifest, RunDir, StageState, build_plan, stages_for
from kagigata.runner.dag import STAGES, TAIL_STAGE_NAMES, downstream_of
from kagigata.runner.manifest import settings_differences, settings_for
from kagigata.seeds import MAX_SEED, seed_for


def smallmol(row_id: str = "L1", **kwargs: object) -> SmallMoleculeRow:
    return SmallMoleculeRow(
        row_number=2,
        row_id=row_id,
        pdb_path=Path("x.pdb"),
        smiles="CCO",
        box=Box(0, 0, 0, 20, 20, 20),
        **kwargs,  # type: ignore[arg-type]
    )


def ppi(row_id: str = "P1") -> PpiRow:
    return PpiRow(
        row_number=2,
        row_id=row_id,
        pdb_path=Path("x.pdb"),
        ligand_chains=("B",),
        receptor_chains=("A",),
    )


# --------------------------------------------------------------------------
# DAG
# --------------------------------------------------------------------------
def test_both_modes_share_the_tail() -> None:
    """**これが設計の要点。** 未証明の設計は尾部に集まっていて、両モードが共有する。"""
    small = [stage.name for stage in stages_for("small-molecule")]
    protein = [stage.name for stage in stages_for("ppi")]
    assert small[-len(TAIL_STAGE_NAMES) :] == list(TAIL_STAGE_NAMES)
    assert protein[-len(TAIL_STAGE_NAMES) :] == list(TAIL_STAGE_NAMES)


def test_ppi_skips_docking() -> None:
    """PPI はポーズが1つなので MD から始まる。"""
    names = [stage.name for stage in stages_for("ppi")]
    assert "dock" not in names
    assert "single_pose" in names


def test_only_md_uses_the_gpu() -> None:
    """GPU を使うステージだけがスケジューラのキューに乗る。"""
    assert [name for name, stage in STAGES.items() if stage.uses_gpu] == ["md"]


def test_resources_never_invalidate_a_stage() -> None:
    """**使う GPU を変えても結果は無効にならない。**

    同じ計算を別のカードで走らせただけで全部やり直すのは馬鹿げている。
    """
    for name, stage in STAGES.items():
        assert "resources" not in stage.config_blocks, f"{name} が resources に依存している"
        assert "retention" not in stage.config_blocks, f"{name} が retention に依存している"


def test_every_stage_declares_its_config_blocks() -> None:
    for name, stage in STAGES.items():
        assert stage.config_blocks, f"{name} が依存する設定ブロックを宣言していない"
        assert stage.description, f"{name} に説明が無い"


def test_downstream_is_strictly_after() -> None:
    after = downstream_of("small-molecule", "md")
    assert after == ("fingerprint", "rank", "pharmacophore", "report")
    assert downstream_of("small-molecule", "report") == ()
    assert downstream_of("ppi", "dock") == (), "そのモードに無いステージは空"


# --------------------------------------------------------------------------
# 設定の違いを名指しする
# --------------------------------------------------------------------------
def test_settings_differences_names_the_key() -> None:
    """**「設定が変わりました」では次の手を決められない。** どの鍵がどう変わったか。"""
    differences = settings_differences({"md": {"ns": 20.0}}, {"md": {"ns": 50.0}})
    assert differences == ["md.ns: 20.0 -> 50.0"]


def test_settings_differences_handles_added_and_removed() -> None:
    assert settings_differences({}, {"a": 1}) == ["a: （無し）-> 1"]
    assert settings_differences({"a": 1}, {}) == ["a: 1 -> （無し）"]


def test_settings_differences_is_empty_when_equal() -> None:
    config = Config()
    assert settings_differences(settings_for("md", config), settings_for("md", config)) == []


def test_settings_for_takes_only_the_declared_blocks() -> None:
    picked = settings_for("rank", Config())
    assert set(picked) == {"analysis", "ranking", "qc"}
    assert "md" not in picked, "MD の設定が変わっても順位付けはやり直さない"


# --------------------------------------------------------------------------
# マニフェストと再開
# --------------------------------------------------------------------------
def test_manifest_round_trip(tmp_path: Path) -> None:
    manifest = Manifest(mode="ppi", input_path="in.csv", config=Config().dump())
    manifest.begin("md", Config())
    manifest.finish("md", {"traj.000.xtc": "abc"})
    manifest.save(tmp_path)

    loaded = Manifest.load(tmp_path)
    assert loaded is not None
    assert loaded.mode == "ppi"
    assert loaded.stages["md"].state is StageState.DONE
    assert loaded.stages["md"].outputs == {"traj.000.xtc": "abc"}


def test_load_returns_none_without_a_manifest(tmp_path: Path) -> None:
    assert Manifest.load(tmp_path) is None


def test_a_done_stage_with_the_same_settings_is_skipped() -> None:
    config = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=config.dump())
    manifest.begin("md", config)
    manifest.finish("md")

    skip, differences = manifest.can_skip("md", config)
    assert skip
    assert differences == []


def test_changing_a_setting_reports_which_one() -> None:
    """**ワークフローエンジンを使わない理由そのもの。**

    mtime 駆動だと、設定ファイルに触っただけで全部やり直すか何も起きないかになる。
    欲しいのは「md.ns を 20 から 50 に変えました」という対処可能なメッセージ。
    """
    before = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=before.dump())
    manifest.begin("md", before)
    manifest.finish("md")

    after = Config(md={"ns": 50.0})  # type: ignore[arg-type]
    skip, differences = manifest.can_skip("md", after)
    assert not skip
    assert differences == ["md.ns: 20.0 -> 50.0"]


def test_changing_an_unrelated_setting_does_not_invalidate() -> None:
    """順位付けの重みを変えても MD はやり直さない。"""
    before = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=before.dump())
    manifest.begin("md", before)
    manifest.finish("md")

    after = Config(ranking={"w_occupancy": 0.6})  # type: ignore[arg-type]
    skip, _ = manifest.can_skip("md", after)
    assert skip, "MD は ranking に依存していないので、やり直す必要が無い"


def test_changing_the_gpu_pool_does_not_invalidate() -> None:
    before = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    manifest = Manifest(mode="ppi", input_path="in.csv", config=before.dump())
    manifest.begin("md", before)
    manifest.finish("md")

    after = Config(resources={"gpu_ids": "0,1"})  # type: ignore[arg-type]
    skip, _ = manifest.can_skip("md", after)
    assert skip, "別のカードで走らせただけで MD をやり直さない"


def test_an_unfinished_stage_is_never_skipped() -> None:
    config = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=config.dump())
    for state in (
        StageState.PENDING,
        StageState.RUNNING,
        StageState.FAILED,
        StageState.INTERRUPTED,
    ):
        manifest.record("md").state = state
        skip, _ = manifest.can_skip("md", config)
        assert not skip, f"{state} を飛ばしてはいけない"


def test_invalidating_touches_only_the_downstream() -> None:
    """**上流をやり直さないのが肝。** MD を保ったまま順位付けだけ変えられる。"""
    config = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=config.dump())
    for name in [stage.name for stage in stages_for("ppi")]:
        manifest.begin(name, config)
        manifest.finish(name)

    touched = manifest.invalidate_downstream("rank", "ppi", "重みを変えた")
    assert touched == ["rank", "pharmacophore", "report"]
    assert manifest.stages["md"].state is StageState.DONE, "MD は保たれる"
    assert manifest.stages["fingerprint"].state is StageState.DONE
    assert manifest.stages["rank"].state is StageState.PENDING
    assert manifest.stages["rank"].reason == "重みを変えた"


def test_failing_records_the_reason() -> None:
    config = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=config.dump())
    manifest.begin("md", config)
    manifest.fail("md", "CUDA OOM")
    assert manifest.stages["md"].state is StageState.FAILED
    assert manifest.stages["md"].reason == "CUDA OOM"


def test_attempts_are_counted() -> None:
    config = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=config.dump())
    manifest.begin("md", config)
    manifest.fail("md", "一度目")
    manifest.begin("md", config)
    assert manifest.stages["md"].attempts == 2


def test_progress_lists_every_stage_of_the_mode() -> None:
    manifest = Manifest(mode="ppi", input_path="in.csv", config=Config().dump())
    rows = manifest.progress("ppi")
    assert [row["name"] for row in rows] == [s.name for s in stages_for("ppi")]
    assert all(row["state"] == "pending" for row in rows)
    assert all(row["description"] for row in rows)


# --------------------------------------------------------------------------
# run ディレクトリとロック
# --------------------------------------------------------------------------
def test_create_makes_only_the_directory(tmp_path: Path) -> None:
    """`--dry-run` が run の状態を作らないための分離。"""
    directory = RunDir.create(tmp_path / "out")
    assert directory.path.is_dir()
    assert list(directory.path.iterdir()) == []
    directory.prepare()
    assert directory.inputs_dir.is_dir()


def test_lock_excludes_a_second_run(tmp_path: Path) -> None:
    """2つの run が1つのディレクトリに書くと、どちらの状態も信じられなくなる。"""
    first = RunDir.create(tmp_path / "out")
    with first:
        second = RunDir.create(tmp_path / "out")
        with pytest.raises(RunDirConflict) as caught:
            second.acquire()
        assert caught.value.exit_code == ExitCode.CONFLICT
        assert str(os.getpid()) in caught.value.message, "誰が持っているかを言う"
        assert caught.value.hint


def test_lock_is_released_on_exit(tmp_path: Path) -> None:
    directory = RunDir.create(tmp_path / "out")
    with directory:
        pass
    again = RunDir.create(tmp_path / "out")
    again.acquire()
    again.release()


def test_mode_mismatch_is_refused(tmp_path: Path) -> None:
    directory = RunDir.create(tmp_path / "out")
    Manifest(mode="ppi", input_path=str((tmp_path / "in.csv").resolve()), config={}).save(
        directory.path
    )
    with pytest.raises(RunDirConflict, match="--mode ppi で作られている"):
        directory.check_compatible("small-molecule", tmp_path / "in.csv")


def test_different_input_is_refused(tmp_path: Path) -> None:
    """入力を混ぜると、どの行がどの入力から来たか追えなくなる。"""
    directory = RunDir.create(tmp_path / "out")
    Manifest(mode="ppi", input_path=str((tmp_path / "a.csv").resolve()), config={}).save(
        directory.path
    )
    with pytest.raises(RunDirConflict, match="別の入力"):
        directory.check_compatible("ppi", tmp_path / "b.csv")


def test_resolved_config_is_written_in_full(tmp_path: Path) -> None:
    """既定値も含めて全部書く。省くと、後から既定値が変わったとき何が使われたか
    分からなくなる。"""
    import yaml

    directory = RunDir.create(tmp_path / "out")
    directory.write_resolved_config(Config())
    loaded = yaml.safe_load(directory.config_path.read_text(encoding="utf-8"))
    assert loaded["md"]["ns"] == 20.0
    assert "qc" in loaded and "retention" in loaded


# --------------------------------------------------------------------------
# 計画と見積り
# --------------------------------------------------------------------------
def test_job_count_is_rows_times_poses_times_replicas() -> None:
    plan = build_plan(
        [smallmol(f"L{i}") for i in range(10)], Config(), "small-molecule", ["GPU-a", "GPU-b"]
    )
    assert len(plan.jobs) == 10 * 5 * 3


def test_ppi_has_one_pose() -> None:
    """ポーズは1つしか無いので、ジョブ数はレプリカ数だけ。"""
    plan = build_plan([ppi()], Config(), "ppi", ["GPU-a", "GPU-b"])
    assert len(plan.jobs) == 3
    assert {job.pose for job in plan.jobs} == {0}


def test_per_row_overrides_are_honoured() -> None:
    plan = build_plan(
        [smallmol("L1", n_poses=2, replicas=1, md_ns=5.0)],
        Config(),
        "small-molecule",
        ["GPU-a"],
    )
    assert len(plan.jobs) == 2
    assert all(job.ns == 5.0 for job in plan.jobs)


def test_the_estimate_warns_when_the_run_is_long() -> None:
    """**着手前にコストを知るための口。** 数字だけでなく、何を下げれば効くかも出す。

    cuPotential（既定）では 10 行でも約 12 時間に収まるので、ここは stock の
    バックエンドで 1 日を超える規模を作って助言の経路を見る。
    """
    plan = build_plan(
        [smallmol(f"L{i}") for i in range(10)],
        Config(md={"backend": "openmm"}),  # type: ignore[arg-type]
        "small-molecule",
        ["GPU-a", "GPU-b"],
    )
    assert plan.hours > 24
    assert plan.advice, "長い計画には対策を添える"
    assert any("top_n" in line for line in plan.advice)
    assert any("jobs_per_gpu" in line for line in plan.advice)


def test_the_estimate_records_its_assumptions() -> None:
    """**仮定を見えるようにしておく。** どのバックエンドで、どの原子数を仮定したか。

    実測値に基づく数字でも、仮定が隠れていると利用者が検算できない。
    """
    payload = build_plan([smallmol()], Config(), "small-molecule", ["GPU-a"]).to_payload()
    assert payload["backend"] == "cupotential"
    assert payload["ns_per_day_per_gpu"] > 0
    assert payload["assumed_system_atoms"] > 0


def test_cupotential_is_faster_than_stock_in_the_estimate() -> None:
    """実測で約 2.9 倍だったので、見積りもそう振る舞うこと。"""
    rows = [smallmol(f"L{i}") for i in range(4)]
    stock = build_plan(
        rows,
        Config(md={"backend": "openmm"}),
        "small-molecule",
        ["GPU-a"],  # type: ignore[arg-type]
    )
    cupo = build_plan(
        rows,
        Config(md={"backend": "cupotential"}),
        "small-molecule",
        ["GPU-a"],  # type: ignore[arg-type]
    )
    assert cupo.hours < stock.hours
    assert stock.hours / cupo.hours == pytest.approx(2.94, rel=0.05)


def test_throughput_falls_with_system_size() -> None:
    """実測の傾き（大きい系ほど遅い）が保たれていること。"""
    from kagigata.runner.plan import ns_per_day_for

    for backend in ("openmm", "cupotential"):
        small = ns_per_day_for(25_000, backend)
        large = ns_per_day_for(100_000, backend)
        assert small > large
        # 25k と 100k で約 2.3 倍の差（実測 1599 対 707）
        assert small / large == pytest.approx(2.26, rel=0.1)


def test_a_short_run_gets_no_advice() -> None:
    plan = build_plan([ppi()], Config(), "ppi", ["GPU-a", "GPU-b"])
    assert plan.hours < 24
    assert plan.advice == []


def test_more_gpus_means_fewer_hours() -> None:
    rows = [smallmol(f"L{i}") for i in range(4)]
    two = build_plan(rows, Config(), "small-molecule", ["GPU-a", "GPU-b"])
    four = build_plan(rows, Config(), "small-molecule", ["a", "b", "c", "d"])
    assert four.hours < two.hours
    assert four.slots == 4


def test_disk_estimate_scales_with_jobs() -> None:
    one = build_plan([ppi()], Config(), "ppi", ["GPU-a"])
    ten = build_plan([ppi(f"P{i}") for i in range(10)], Config(), "ppi", ["GPU-a"])
    assert ten.disk_gb == pytest.approx(one.disk_gb * 10)


def test_sharing_a_gpu_without_mps_buys_nothing() -> None:
    """MPS 無しでは並行コンテキストがタイムスライスする。見積りもそう扱う。

    設定の検証が jobs_per_gpu>1 に mps=true を要求するので、ここでは MPS 有りと
    1枚1ジョブを比べる。
    """
    rows = [smallmol(f"L{i}") for i in range(4)]
    plain = build_plan(rows, Config(), "small-molecule", ["GPU-a"])
    shared = build_plan(
        rows,
        Config(resources={"jobs_per_gpu": 2, "mps": True}),  # type: ignore[arg-type]
        "small-molecule",
        ["GPU-a"],
    )
    assert shared.hours < plain.hours
    assert shared.slots == 2


# --------------------------------------------------------------------------
# 種
# --------------------------------------------------------------------------
def test_seeds_are_deterministic() -> None:
    """同じ `--seed` なら同じ種。run を再現できる条件。"""
    assert seed_for(42, "L1", 0, 0) == seed_for(42, "L1", 0, 0)


def test_seeds_differ_per_job() -> None:
    """レプリカが同じ種で走ると、独立なサンプルにならず再現性指標が無意味になる。"""
    seeds = {seed_for(42, "L1", pose, rep) for pose in range(3) for rep in range(3)}
    assert len(seeds) == 9


def test_seeds_depend_on_the_run_seed() -> None:
    assert seed_for(1, "L1", 0, 0) != seed_for(2, "L1", 0, 0)


def test_seeds_fit_in_openmm_signed_32_bit_range() -> None:
    """**OpenMM の `setRandomNumberSeed` は符号付き 32 ビットを取る。**

    退行テスト。符号なし 32 ビットをそのまま返していたので、値が 2^31 を超えた
    ジョブだけが `OverflowError` で落ちた。実 GPU で 4 レプリカを流したら 3 本が
    落ち（残り 1 本は偶然 2^31 未満）、**run ごとに落ちる本数が変わる**ため
    原因が見えにくかった。

    0 を除くのは、OpenMM が種 0 を「毎回ランダムに選べ」の意味に使うため。
    0 を渡すと、そのジョブだけ静かに再現しなくなる。
    """
    seeds = [
        seed_for(run_seed, row, pose, replica)
        for run_seed in (0, 1, 42, 1234, 2**31, 2**63 - 1)
        for row in ("L1", "ppi1", "row-with-dashes", "日本語の行 ID")
        for pose in range(4)
        for replica in range(4)
    ]
    assert len(seeds) == 6 * 4 * 4 * 4
    assert all(1 <= value <= MAX_SEED for value in seeds), [
        value for value in seeds if not (1 <= value <= MAX_SEED)
    ]
    # 修正前に実際に溢れた組み合わせ（spikes/out の run より）。
    assert 1 <= seed_for(1234, "ppi1", 0, 0) <= MAX_SEED


def test_derived_seeds_are_accepted_by_openmm() -> None:
    """**OpenMM に実際に渡して確かめる。** 範囲の自作チェックでは、
    上流の型が変わったときに気付けない。GPU は要らない。"""
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    integrator = openmm.LangevinMiddleIntegrator(
        300 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picoseconds
    )
    for replica in range(8):
        value = seed_for(1234, "ppi1", 0, replica)
        integrator.setRandomNumberSeed(value)
        assert integrator.getRandomNumberSeed() == value


def test_plan_records_every_seed() -> None:
    plan = build_plan([smallmol()], Config(), "small-molecule", ["GPU-a"])
    payload = plan.to_payload()
    assert all("seed" in job for job in payload["jobs"])


def test_row_failures_are_reported_without_crashing(tmp_path: Path) -> None:
    """**エラーの報告が落ちないこと。**

    退行テスト。`KagigataError.to_payload()` は中身をそのまま返すのに、
    `payload["error"]` を取ろうとして `KeyError: 'error'` を出し、**行の本当の
    失敗を隠した**。エラーを報告するコードが落ちるのは最悪の壊れ方で、
    その run では何が起きたか分からなくなる。
    """
    from kagigata.config.schema import Config
    from kagigata.errors import ErrorCode, ExitCode
    from kagigata.inputs.rows import PpiRow
    from kagigata.runner import pipeline as pipeline_module
    from kagigata.runner.pipeline import PipelineError, run_pipeline
    from kagigata.runner.rundir import RunDir

    run_dir = RunDir.create(tmp_path / "run")
    run_dir.prepare()
    row = PpiRow(row_number=2, row_id="r1", pdb_path=tmp_path / "x.pdb", ligand_chains=("B",))

    def explode(*_args: object, **_kwargs: object) -> list:
        raise PipelineError(ErrorCode.NO_INTERFACE, "界面が無い", "鎖の選択を確かめること")

    original = pipeline_module.head_poses
    pipeline_module.head_poses = explode  # type: ignore[assignment]
    try:
        payload, code = run_pipeline([row], Config(), run_dir, "ppi", [], made_from={})
    finally:
        pipeline_module.head_poses = original  # type: ignore[assignment]

    assert code == ExitCode.FAILURE
    assert payload["n_failed"] == 1 and payload["n_done"] == 0
    (failure,) = payload["failed"]
    # **形が成功時と同じこと**（呼び出し側は `n_failed` と `failed[]` を読む）。
    assert failure["row_id"] == "r1"
    assert failure["code"] == ErrorCode.NO_INTERFACE
    assert failure["message"] and failure["hint"]
