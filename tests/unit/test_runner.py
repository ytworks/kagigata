"""run ディレクトリ・マニフェスト・計画。

ここで守っているのは、**ワークフローエンジンを使わない判断の中身**である。
再開の判定を mtime ではなく設定の内容比較で行い、違いを名指しで報告し、
下流だけを無効にする。それが成り立っていなければ、手書きにした意味が無い。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from kagigata.config.schema import Config
from kagigata.errors import ExitCode, RunDirConflict
from kagigata.inputs.rows import Box, PpiRow, SmallMoleculeRow, SnapshotRow
from kagigata.runner import Manifest, RunDir, StageState, build_plan, stages_for
from kagigata.runner.dag import (
    ANALYSIS_TAIL_STAGE_NAMES,
    STAGES,
    TAIL_STAGE_NAMES,
    downstream_of,
)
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


def snapshot(row_id: str = "S1", **kwargs: object) -> SnapshotRow:
    """スナップショットの行。既定は PPI の形（鎖を指定）。"""
    fields: dict[str, object] = {"ligand_chains": ("B",), "receptor_chains": ("A",)}
    fields.update(kwargs)
    return SnapshotRow(
        row_number=2,
        row_id=row_id,
        pdb_path=Path("x.pdb"),
        **fields,  # type: ignore[arg-type]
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


def test_snapshot_shares_the_analysis_tail_but_not_md() -> None:
    """**スナップショットは解析の段を共有し、MD の段を通らない。**

    `build_systems` と `md` を返すと、`status` が永遠に来ないステージを「未了」として
    見せ続ける（MD ジョブが 1 つも作られないので、待っても埋まらない）。
    """
    names = [stage.name for stage in stages_for("snapshot")]

    assert names[-len(ANALYSIS_TAIL_STAGE_NAMES) :] == list(ANALYSIS_TAIL_STAGE_NAMES)
    assert "md" not in names
    assert "build_systems" not in names
    assert "dock" not in names
    assert names[0] == "prep_snapshot"
    # GPU を使うステージは増えていない。
    assert [name for name, stage in STAGES.items() if stage.uses_gpu] == ["md"]


def test_the_md_modes_still_get_the_full_tail() -> None:
    """**解析の段を切り出しても MD 側の尾部は変わらない。**

    `_TAIL` を 2 つに割ったので、割り方を間違えると MD の 2 モードから
    `build_systems` か `md` が静かに消える。
    """
    for mode in ("small-molecule", "ppi"):
        names = [stage.name for stage in stages_for(mode)]  # type: ignore[arg-type]
        assert names[-len(TAIL_STAGE_NAMES) :] == list(TAIL_STAGE_NAMES)
        assert "build_systems" in names
        assert "md" in names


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

    **既定値を書き写さない。** 以前は `"md.ns: 20.0 -> 50.0"` と直書きしていて、
    既定を 100 ns に変えたときに落ちた。検査したいのは「変わった設定を名指しするか」
    であって既定値が何かではないので、前の値は `before` から取る。
    """
    before = Config()
    manifest = Manifest(mode="ppi", input_path="in.csv", config=before.dump())
    manifest.begin("md", before)
    manifest.finish("md")

    changed_to = before.md.ns + 30.0
    after = Config(md={"ns": changed_to})  # type: ignore[arg-type]
    skip, differences = manifest.can_skip("md", after)
    assert not skip
    assert differences == [f"md.ns: {before.md.ns} -> {changed_to}"]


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
    config = Config()
    directory.write_resolved_config(config)
    loaded = yaml.safe_load(directory.config_path.read_text(encoding="utf-8"))
    # **既定値を書き写さない。** 検査したいのは「省略せず全部書くか」であって、
    # `md.ns` が何かではない（直書きしていたので既定を 100 ns にしたとき落ちた）。
    assert loaded["md"]["ns"] == config.md.ns
    assert "qc" in loaded and "retention" in loaded


# --------------------------------------------------------------------------
# 計画と見積り
# --------------------------------------------------------------------------
def test_job_count_is_rows_times_poses_times_replicas() -> None:
    """**掛け算そのものを検査する。**

    既定に頼ると（いまは 4 ポーズ・1 レプリカ）レプリカ側の掛け算が 1 倍のままで、
    **掛け算が壊れても通ってしまう**。だから入力をここで固定する。
    """
    rows, poses, replicas = 10, 4, 3
    config = Config(
        docking={"top_n": poses},  # type: ignore[arg-type]
        md={"replicas": replicas},  # type: ignore[arg-type]
    )
    plan = build_plan(
        [smallmol(f"L{i}") for i in range(rows)], config, "small-molecule", ["GPU-a", "GPU-b"]
    )
    assert len(plan.jobs) == rows * poses * replicas


def test_a_snapshot_plan_has_no_md_jobs_and_no_gpus() -> None:
    """**MD を流さないので、ジョブも時間も GPU も 0。**

    `--dry-run` の数字は利用者が払う費用の宣言なので、MD を走らせないモードが
    「100 ns × 4 ポーズ」を名乗ってはいけない。
    """
    plan = build_plan([snapshot("S1"), snapshot("S2")], Config(), "snapshot", [])

    assert plan.jobs == []
    assert plan.hours == 0.0
    assert plan.waves == 0
    assert plan.slots == 0
    assert plan.gpu_uuids == []
    assert plan.backend == ""
    assert plan.n_rows == 2
    assert plan.advice, "MD を走らせないことを言わずに 0 を並べるだけでは読めない"


def test_a_snapshot_plan_still_estimates_disk() -> None:
    """**ディスクだけは実数で見積る。**

    この数字は `check_disk` の拒否ゲートに効くので、**小さく出すほうが危ない**。
    軌道が無いからといって 0.0 にすると、受け付けたバッチが書いている最中に
    ディスクを使い切る。行が増えれば増える。
    """
    one = build_plan([snapshot("S1")], Config(), "snapshot", []).disk_gb
    three = build_plan(
        [snapshot("S1"), snapshot("S2"), snapshot("S3")], Config(), "snapshot", []
    ).disk_gb

    assert one > 0.0
    assert three > one


def test_ppi_has_one_pose() -> None:
    """**PPI はポーズが 1 つだけ。** ジョブ数はレプリカ数に等しい。

    レプリカ数は固定する（既定は 1 なので、既定のままだと「ポーズが 1 つ」と
    「レプリカが 1 本」を区別できず、ポーズを増やす退行を捕まえられない）。
    """
    replicas = 3
    config = Config(md={"replicas": replicas})  # type: ignore[arg-type]
    plan = build_plan([ppi()], config, "ppi", ["GPU-a", "GPU-b"])
    assert len(plan.jobs) == replicas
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


def test_the_plan_and_the_pose_selector_count_the_same_poses() -> None:
    """**計画と実行が同じ数を数えること。**

    レビュー指摘 [P2] `stages/prep_smallmol.py:78`: 計画は `row.n_poses or top_n` を
    読むのに、実際の選択は全体設定 `docking.top_n` だけを見ていた。`N_POSES=1` と
    `top_n=4` の組では**計画 1 ポーズ・実行 4 ポーズ**になり、`--dry-run` が出す
    ディスクと実時間が 4 倍外れる。見積りを信じて踏み込むための口なので、
    外れてはいけない。

    ここでは両経路に同じ行を渡して、出る数が一致することだけを見る。
    """
    from kagigata.engines.poses import select_poses
    from kagigata.engines.vina_engine import DockedPose

    def pose(index: int, x: float) -> DockedPose:
        # 互いに十分離れた 1 原子ポーズ（クラスタリングで畳まれない）。
        line = f"ATOM      1  C   LIG A   1    {x:8.3f}{0.0:8.0f}{0.0:8.0f}  1.00  0.00    +0.000 C"
        return DockedPose(pose_index=index, affinity=-9.0 + index, energies=(), pdbqt=line)

    docked = [pose(index, index * 20.0) for index in range(4)]
    config = Config(docking={"top_n": 4}, md={"replicas": 1})  # type: ignore[arg-type]
    row = smallmol("L1", n_poses=1)

    plan = build_plan([row], config, "small-molecule", ["GPU-a"])
    selected = select_poses(docked, config, top_n=row.n_poses or config.docking.top_n)
    assert len(selected) == len(plan.jobs) == 1

    # 全体設定だけを見る呼び方（修正前の呼び出し側）では 4 本返る。
    # **食い違いが実在することをここで固定する** — この行が 1 を返すように
    # なったら、行単位の上書きを無視する実装に戻ったということ。
    assert len(select_poses(docked, config)) == 4


def test_the_estimate_warns_when_the_run_is_long() -> None:
    """**着手前にコストを知るための口。** 数字だけでなく、何を下げれば効くかも出す。

    **規模はここで固定する。既定に依存させない。**

    実際に踏んだ: 既定が 5 ポーズ × 3 レプリカ × 20 ns から 1 ポーズ × 1 レプリカ ×
    100 ns になった時点で、10 行の見積りが 11 時間に落ちて閾値 24 時間を下回り、
    **助言の経路を一切通らないまま通過する**状態になった（その後ポーズが 4 本に
    戻って再び超えたが、それは偶然である）。閾値を跨ぐ規模はここで作る。
    """
    plan = build_plan(
        [smallmol(f"L{i}") for i in range(10)],
        Config(
            md={"backend": "openmm", "replicas": 3},  # type: ignore[arg-type]
            docking={"top_n": 5},  # type: ignore[arg-type]
        ),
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


def test_a_cli_flag_that_clashes_with_a_row_is_refused() -> None:
    """**退行テスト。黙って片方を選んではいけない。**

    実測で踏んだ症状:

        kagigata run --input examples/trypsin/input.csv --ns 100 --replicas 1
        → 12 ジョブ / 24 ns（CSV の MD_NS=2.0, REPLICAS=3 が勝っていた）

    利用者は 100 ns を頼んで 2 ns を得る。設定モデルを `extra="forbid"` に
    しているのは「設定したつもりの値が効かないまま長い計算が走る」のを防ぐため
    なので、同じ事故を別の入口から通してはいけない。

    どちらが正しいかはこちらには分からないので、推測せず名指しして拒む。
    """
    from kagigata.errors import UsageError
    from kagigata.runner.plan import check_no_override_conflict

    rows = [smallmol("L1", md_ns=2.0)]
    with pytest.raises(UsageError, match="MD_NS") as caught:
        check_no_override_conflict(rows, ns=100.0, replicas=None, n_poses=None)
    assert caught.value.hint, "対処法の 1 行が無い"
    assert "L1" in caught.value.message, "どの行が衝突しているか名指ししていない"


def test_a_cli_flag_that_agrees_with_the_row_is_not_a_conflict() -> None:
    """同じ値なら衝突ではない（偽の拒否をしない）。"""
    from kagigata.runner.plan import check_no_override_conflict

    check_no_override_conflict([smallmol("L1", md_ns=2.0)], ns=2.0, replicas=None, n_poses=None)


def test_a_flag_is_fine_when_no_row_pins_it() -> None:
    """列を持たない CSV にフラグを渡すのは普通の使い方。通ること。"""
    from kagigata.runner.plan import check_no_override_conflict

    check_no_override_conflict([smallmol("L1")], ns=100.0, replicas=1, n_poses=4)


def test_the_disk_estimate_scales_with_the_run_length() -> None:
    """**退行テスト。** ディスク見積りが `md.ns` に比例すること。

    以前は 1 run 0.025 GB の**定数**で、20 ns・2,000 フレームを前提にしていた。
    既定が 100 ns になった時点で実測と 2.2 倍ずれた（見積り 25 MB 対 実測約 54 MB）。

    **小さく出るのが危ない向きである。** ディスクは「上限超過なら拒否する」側の
    数字なので、過小だと受け付けたバッチが書いている最中にディスクを使い切り、
    半端な成果物が残る（計画 §7 の最悪の失敗モード）。
    """
    short = build_plan([smallmol(md_ns=20.0)], Config(), "small-molecule", ["GPU-a"]).disk_gb
    long = build_plan([smallmol(md_ns=100.0)], Config(), "small-molecule", ["GPU-a"]).disk_gb
    ratio = long / short
    assert ratio > 3.0, (
        f"5 倍長い run の見積りが {ratio:.2f} 倍しかない。定数に戻っていないか"
        "（軌道以外の固定費があるので厳密に 5 倍にはならない）"
    )


def test_the_disk_estimate_follows_the_input_and_the_measured_byte_rate() -> None:
    """**実測に錨を打つ。** XTC は 1 原子 1 フレームあたり約 3.9 バイト。

    実走した 2 系から測った値:

        トリプシン  744 KiB /（200 フレーム × 985 原子） = 3.87 B
        MDM2–p53    967 KiB /（200 フレーム × 1285 原子） = 3.86 B

    **軌道にはタンパク質とリガンドを全部残す**ので、部分集合の原子数は定数では
    なく入力の重原子数から出す（水素を補って約 2.1 倍）。定数に戻すと、大きな
    標的で**見積りが過小**になる — ディスクは拒否ゲートの数字なので、過小は
    「受け付けたバッチが書いている最中にディスクを使い切る」に直結する。
    """
    from kagigata.runner.plan import (
        ATOMS_PER_INPUT_HEAVY_ATOM,
        BYTES_PER_ATOM_FRAME,
        PER_RUN_OVERHEAD_GB,
        subset_atoms_for,
    )

    def row_for(row_id: str, pdb: str) -> SmallMoleculeRow:
        return SmallMoleculeRow(
            row_number=2,
            row_id=row_id,
            pdb_path=Path(pdb),
            smiles="CCO",
            box=Box(0, 0, 0, 20, 20, 20),
        )

    root = Path(__file__).resolve().parents[2]
    row = row_for("small", str(root / "tests" / "data" / "receptor.pdb"))
    plan = build_plan([row], Config(), "small-molecule", ["GPU-a"])
    atoms = subset_atoms_for([row])[row.row_id]
    # フィクスチャはクランビン鎖 A（水と水素を除いた重原子 327）。
    assert atoms == int(327 * ATOMS_PER_INPUT_HEAVY_ATOM)

    frames = Config().md.ns * 1000.0 / Config().md.save_interval_ps
    per_run = frames * atoms * BYTES_PER_ATOM_FRAME / 1024**3 + PER_RUN_OVERHEAD_GB
    assert plan.disk_gb == pytest.approx(len(plan.jobs) * per_run, rel=1e-9)

    # **入力が大きくなれば見積りも増える**（定数に戻っていないこと）。
    bigger = build_plan(
        [row_for("big", str(root / "tests" / "data" / "complex_touching.pdb"))],
        Config(),
        "small-molecule",
        ["GPU-a"],
    )
    assert bigger.disk_gb > plan.disk_gb

    # **読めない入力でも見積りを止めず、余裕側に倒す**（拒否ゲートの数字なので）。
    unknown = build_plan(
        [row_for("gone", "does-not-exist.pdb")], Config(), "small-molecule", ["GPU-a"]
    )
    assert unknown.disk_gb > bigger.disk_gb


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


# --------------------------------------------------------------------------
# マニフェスト — 書かれていなかったので何も守っていなかった
# --------------------------------------------------------------------------
def test_a_different_mode_on_the_same_run_dir_is_refused(tmp_path: Path) -> None:
    """**退行テスト。** モードの違う run を同じディレクトリに重ねられないこと。

    実測で踏んだ: `Manifest.save()` がどこからも呼ばれておらず `manifest.json`
    が存在しなかった。`check_compatible` は読めなければ `None` を返すので、
    **低分子で作った run ディレクトリに PPI の別入力を重ねても黙って通った**。

    計画が警告する「どの行がどの入力から来たのか追えなくなる」状態そのもので、
    2 つの実験が 1 つのディレクトリで上書きし合う。
    """
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.rundir import RunDir, RunDirConflict

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("ID\nx\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    Manifest.for_run(mode="small-molecule", input_path=csv_path, config={}).save(directory.path)

    with pytest.raises(RunDirConflict, match="--mode"):
        directory.check_compatible("ppi", csv_path)


def test_a_different_input_on_the_same_run_dir_is_refused(tmp_path: Path) -> None:
    """入力が違う run も重ねられないこと。"""
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.rundir import RunDir, RunDirConflict

    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    for path in (first, second):
        path.write_text("ID\nx\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    Manifest.for_run(mode="ppi", input_path=first, config={}).save(directory.path)

    with pytest.raises(RunDirConflict, match="別の入力"):
        directory.check_compatible("ppi", second)


def test_the_manifest_records_the_input_digest(tmp_path: Path) -> None:
    """**パスが同じでも中身が差し替わったことを検出できるように sha256 を入れる。**

    `input_path` の比較だけでは、同じ名前のまま別の内容になった CSV を見逃す。
    """
    from kagigata.runner.manifest import Manifest

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("ID\nx\n", encoding="utf-8")
    manifest = Manifest.for_run(mode="ppi", input_path=csv_path, config={})
    assert len(manifest.input_sha256) == 64, manifest.input_sha256

    csv_path.write_text("ID\ny\n", encoding="utf-8")
    changed = Manifest.for_run(mode="ppi", input_path=csv_path, config={})
    assert changed.input_sha256 != manifest.input_sha256


def test_the_manifest_records_every_derived_seed(tmp_path: Path) -> None:
    """**種無しの RNG をどこにも置かない**という判断は、記録されて初めて意味を持つ。"""
    from kagigata.runner.control import write_manifest
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.rundir import RunDir

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("ID\nx\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    plan = build_plan([smallmol("L1")], Config(), "small-molecule", ["GPU-a"])

    write_manifest(directory, "small-molecule", csv_path, Config(), plan)
    loaded = Manifest.load(directory.path)
    assert loaded is not None
    assert len(loaded.derived_seeds) == len(plan.jobs) > 0, loaded.derived_seeds
    assert all(seed > 0 for seed in loaded.derived_seeds.values())
    assert loaded.row_ids == ["L1"]


def test_rewriting_the_manifest_keeps_the_creation_time(tmp_path: Path) -> None:
    """再開のたびに作成時刻を作り直さないこと（いつ始めた run かが消える）。"""
    from kagigata.runner.control import write_manifest
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.rundir import RunDir

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("ID\nx\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    plan = build_plan([smallmol("L1")], Config(), "small-molecule", ["GPU-a"])

    write_manifest(directory, "small-molecule", csv_path, Config(), plan)
    created = Manifest.load(directory.path).created_at  # type: ignore[union-attr]
    write_manifest(directory, "small-molecule", csv_path, Config(), plan)
    assert Manifest.load(directory.path).created_at == created  # type: ignore[union-attr]


def test_one_job_cannot_use_two_gpus_in_the_estimate() -> None:
    """**退行テスト。** 並列はジョブ数で上限が決まる。

    実測で踏んだ: PPI（1 ポーズ × 1 レプリカ = 1 ジョブ）の見積りが 0.4 h と
    出たが、GPU 2 枚で割っていたので**実際の約半分**だった。既定が 1 レプリカに
    なってジョブ数が減ったため、この誤りが効くようになった。

    GPU を増やしても、ジョブが 1 個なら時間は変わらないのが正しい。
    """
    one_gpu = build_plan([ppi()], Config(), "ppi", ["GPU-a"])
    two_gpus = build_plan([ppi()], Config(), "ppi", ["GPU-a", "GPU-b"])
    assert len(one_gpu.jobs) == len(two_gpus.jobs) == 1
    assert two_gpus.hours == pytest.approx(one_gpu.hours), (
        f"1 ジョブなのに GPU 2 枚で {two_gpus.hours} h と出た（1 枚なら {one_gpu.hours} h）"
    )


def test_more_gpus_still_help_when_there_are_more_jobs() -> None:
    """ジョブが十分あれば GPU を増やした分だけ速くなること（上限が効きすぎない）。"""
    rows = [smallmol(f"L{i}") for i in range(4)]
    one = build_plan(rows, Config(), "small-molecule", ["GPU-a"])
    two = build_plan(rows, Config(), "small-molecule", ["GPU-a", "GPU-b"])
    assert two.hours == pytest.approx(one.hours / 2, rel=0.01), (
        f"GPU を 2 倍にしたのに {one.hours} h → {two.hours} h"
    )


# --------------------------------------------------------------------------
# 再開した run の解析 — セグメントが 2 本になる経路
# --------------------------------------------------------------------------
def test_multi_segment_trajectories_are_passed_as_strings(tmp_path: Path) -> None:
    """**退行テスト。再開した run が解析できなかった。**

    `Path` のリストを MDAnalysis に渡すと形式を判定できずに落ちる（実測:
    `Cannot find an appropriate coordinate reader for file
    '[PosixPath(...), PosixPath(...)]'`）。1 本のときは `Path` でも通るので、
    **中断・再開してセグメントが 2 本になった run だけが落ちていた**。

    つまりこの経路は一度も通っていなかった。中断・再開は製品の中核機能なので、
    そこが解析できないのは致命的だった（実測で、100 ns を 4 本完走させた
    あとに解析だけが落ちた）。
    """
    import numpy as np

    from kagigata.frame.inputframe import InputFrame
    from kagigata.runner.md_job import SYSTEM_DIRNAME, MDJob
    from kagigata.runner.pipeline import trajectory_inputs
    from kagigata.runner.rundir import RunDir
    from kagigata.runner.supervisor import JobState
    from kagigata.specs import LigandSpec, PoseSpec

    (tmp_path / "x.pdb").write_text("END\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    system_dir = directory.row_dir("r1") / "md" / "pose_0" / SYSTEM_DIRNAME
    system_dir.mkdir(parents=True, exist_ok=True)
    InputFrame(
        input_pdb=str(tmp_path / "x.pdb"),
        input_pdb_sha256="0" * 64,
        atom_map={0: 0},
        input_positions=np.zeros((1, 3)),
        n_topology_atoms=1,
    ).save(system_dir)

    job_dir = directory.md_dir("r1", 0, 0)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "subset_topology.pdb").write_text("END\n", encoding="utf-8")
    # **2 本のセグメント。** 再開した run の形。
    for name in ("traj.000.xtc", "traj.001.xtc"):
        (job_dir / name).write_bytes(b"")
    MDJob(row_id="r1", pose=0, replica=0, target_ns=1.0, seed=1, job_dir=job_dir).write_state(
        state=str(JobState.DONE), completed_ns=1.0
    )

    pose = PoseSpec(
        row_id="r1",
        pose_index=0,
        receptor_chains=("A",),
        ligand=LigandSpec(kind="chain", chains=("B",)),
        system_dir=system_dir,
        frame_dir=system_dir,
    )
    job = MDJob(row_id="r1", pose=0, replica=0, target_ns=1.0, seed=1, job_dir=job_dir)
    inputs = trajectory_inputs([pose], [job], Config())
    trajectory = inputs[0][0].trajectory
    assert isinstance(trajectory, list), f"2 本なのにリストでない: {trajectory!r}"
    assert all(isinstance(item, str) for item in trajectory), (
        f"MDAnalysis は Path のリストを読めない: {trajectory!r}"
    )


# --------------------------------------------------------------------------
# 「クラッシュ」と「科学的に空」の区別
# --------------------------------------------------------------------------
def test_a_cuda_failure_is_not_reported_as_an_absent_pose(tmp_path: Path) -> None:
    """**退行テスト。壊れた GPU が `no_stable_pose` として報告された。**

    計画 §5 が要求しているのはこれである —「全ポーズ棄却時は専用終了コードで
    『安定ポーズなし』を返す。**AI 呼び出し側が「クラッシュ」と「科学的に空」を
    区別できる必要がある**」。

    実測で踏んだ症状: barnase の検証中に GPU が使用率 100%・メモリ 0 MiB・
    プロセス 0 で固まり、cuPotential のカーネルが `unspecified launch failure`
    で落ちた。それが `no_stable_pose` と報告された。**barnase–barstar は剛直
    界面の陽性対照**なので、エージェントが読めば「安定な複合体を作らない」と
    結論する — 真実の逆である。
    """
    from kagigata.errors import ErrorCode
    from kagigata.runner.failure import _no_inputs_error

    log = tmp_path / "job.log"
    log.write_text(
        "[nv-plugin cupo] CUDA error CudaNonbondedKernels.cu:676: unspecified launch failure\n",
        encoding="utf-8",
    )
    summary = {
        "n_done": 0,
        "n_failed": 1,
        "n_interrupted": 0,
        "failed": [{"job_id": "bb1/pose_0/rep_0", "log": str(log)}],
    }
    error = _no_inputs_error(ppi("bb1"), summary)
    assert error.code == ErrorCode.CUDA_PLATFORM_UNAVAILABLE, error.code
    assert "科学的な結論ではない" in error.message
    assert "doctor" in error.hint, "どう確かめればよいかを言っていない"


def test_an_interrupted_row_is_not_reported_as_an_absent_pose(tmp_path: Path) -> None:
    """中断も科学的な結論ではない。再開できると言うこと。"""
    from kagigata.errors import ErrorCode
    from kagigata.runner.failure import _no_inputs_error

    summary = {"n_done": 0, "n_failed": 0, "n_interrupted": 2, "failed": []}
    error = _no_inputs_error(ppi("x"), summary)
    assert error.code == ErrorCode.RESUME_STATE_MISSING
    assert "再開" in error.hint


def test_completed_jobs_without_trajectories_are_a_scientific_result(tmp_path: Path) -> None:
    """**ジョブが完走したのに軌道が無いときだけ** `no_stable_pose` になること。

    これが本来の意味（ポーズが品質管理で棄却された）。区別が逆になると、
    呼び出し側の分岐が全部狂う。
    """
    from kagigata.errors import ErrorCode
    from kagigata.runner.failure import _no_inputs_error

    summary = {"n_done": 3, "n_failed": 0, "n_interrupted": 0, "failed": []}
    error = _no_inputs_error(ppi("x"), summary)
    assert error.code == ErrorCode.NO_STABLE_POSE
    assert "完走した" in error.message


def test_a_changed_input_with_the_same_path_is_refused(tmp_path: Path) -> None:
    """**退行テスト。同じパスの入力の中身を差し替えても通っていた。**

    レビュー指摘 [P1]: sha が変わっても `check_compatible` が通った。同じ行 ID で
    SMILES や参照 PDB を更新すると、**以前の系・軌道を再利用したまま、新しい
    入力の manifest で結果を説明し得る**。どの行がどの入力から来たのか追えなく
    なるという、まさに避けたい状態である。
    """
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.rundir import RunDir, RunDirConflict

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("ID,PDB,LIGAND_CHAINS\nx,a.pdb,B\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    Manifest.for_run(mode="ppi", input_path=csv_path, config={}).save(directory.path)

    # 同じパス・同じ行 ID で中身だけ差し替える。
    csv_path.write_text("ID,PDB,LIGAND_CHAINS\nx,b.pdb,B\n", encoding="utf-8")
    with pytest.raises(RunDirConflict, match="中身が変わっている") as caught:
        directory.check_compatible("ppi", csv_path)
    assert "force-rerun" in caught.value.hint, "意図した作り直しの道を示していない"


def test_an_unchanged_input_still_passes(tmp_path: Path) -> None:
    """中身が同じなら通ること（偽の拒否をしない。再開の経路が死ぬ）。"""
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.rundir import RunDir

    csv_path = tmp_path / "in.csv"
    csv_path.write_text("ID,PDB,LIGAND_CHAINS\nx,a.pdb,B\n", encoding="utf-8")
    directory = RunDir.create(tmp_path / "out")
    Manifest.for_run(mode="ppi", input_path=csv_path, config={}).save(directory.path)
    assert directory.check_compatible("ppi", csv_path) is not None


# --------------------------------------------------------------------------
# 低分子のポケットアンカー
# --------------------------------------------------------------------------
def _unreadable_ligand_sdf(pose: Any) -> None:
    """読めない `ligand.sdf` を置く。

    **SDF が無いことと、SDF はあるが配座が読めないことは別の失敗である。**
    前者は配位子の化学そのものが復元できないので `_ligand_sdf_for` が止める
    （`tests/unit/test_pose_qc.py`）。後者は化学は手元にあり、アンカーの復元だけが
    失敗するので、アンカーを名指しして止まる。アンカーのエラー経路を固定するには
    こちらが要る。
    """
    from kagigata.stages.prep_smallmol import LIGAND_SDF

    (pose.system_dir / LIGAND_SDF).write_text("これは分子ではない\n", encoding="utf-8")


def _small_molecule_pose(tmp_path: Path) -> Any:
    """低分子のポーズ 1 つ（系のディレクトリは空）。

    アンカーも SDF も置かない。各テストが必要なものだけを置く。
    """
    from kagigata.specs import LigandSpec, PoseSpec

    system_dir = tmp_path / "pose_0" / "system"
    system_dir.mkdir(parents=True)
    return PoseSpec(
        row_id="tryp1",
        pose_index=0,
        receptor_chains=("A",),
        ligand=LigandSpec(kind="small_molecule", smiles="NC(=[NH2+])c1ccccc1"),
        system_dir=system_dir,
        frame_dir=system_dir,
        provenance={"source": "docking"},
    )


def test_a_missing_anchor_is_recovered_from_the_saved_conformer(tmp_path: Path) -> None:
    """**退行テスト。アンカーが無いと黙って `None` で先へ進んでいた。**

    レビュー指摘 [P1] `runner/pipeline.py:218`: 旧 run の再解析とアンカー破損で
    `None` のまま進み、**ポケット距離による剛直コアの選択が外れた**。
    壊れ方は「明らかに壊れる」ではなく「数 Å ずれる」で、計画 §15 が
    この製品最大のリスクとして挙げている形そのもの。

    保存した配座から復元できるならする。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.runner.pipeline import _anchor_for
    from kagigata.stages.prep_smallmol import LIGAND_SDF

    pose = _small_molecule_pose(tmp_path)
    molecule = Chem.AddHs(Chem.MolFromSmiles("NC(=[NH2+])c1ccccc1"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=11) == 0
    writer = Chem.SDWriter(str(pose.system_dir / LIGAND_SDF))
    writer.write(molecule)
    writer.close()

    anchor = _anchor_for(pose)
    assert anchor is not None, "配座があるのに復元していない"
    # 重原子だけ（水素は要らない）。
    n_heavy = sum(1 for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1)
    assert anchor.shape == (n_heavy, 3), anchor.shape


def test_an_unrecoverable_anchor_stops_with_the_row_named(tmp_path: Path) -> None:
    """**復元できないなら止める。** 黙って進むと座標が数 Å ずれる。

    `.npy` も無く、保存した配座も読めない状態。SDF 自体は置く（無い場合は
    化学が復元できないという**別の**失敗で止まる — `test_pose_qc.py`）。
    """
    from kagigata.runner.failure import PipelineError
    from kagigata.runner.pipeline import _anchor_for

    pose = _small_molecule_pose(tmp_path)
    _unreadable_ligand_sdf(pose)
    with pytest.raises(PipelineError, match="アンカーが無い") as caught:
        _anchor_for(pose)
    assert "tryp1" in str(caught.value), "行を名指ししていない"


def test_a_corrupt_anchor_file_falls_back_to_the_conformer(tmp_path: Path) -> None:
    """**途中まで書かれた `.npy` を読めたふりをしない。**"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.runner.pipeline import _anchor_for
    from kagigata.stages.prep_smallmol import ANCHOR_NPY, LIGAND_SDF

    pose = _small_molecule_pose(tmp_path)
    (pose.frame_dir / ANCHOR_NPY).write_bytes(b"\x93NUMPY truncated")
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=5) == 0
    writer = Chem.SDWriter(str(pose.system_dir / LIGAND_SDF))
    writer.write(molecule)
    writer.close()

    anchor = _anchor_for(pose)
    assert anchor is not None and anchor.shape[1] == 3


def test_ppi_needs_no_anchor(tmp_path: Path) -> None:
    """PPI はリガンド鎖が入力 PDB にあるので、アンカーが無くてよい。"""
    from kagigata.runner.pipeline import _anchor_for
    from kagigata.specs import LigandSpec, PoseSpec

    system_dir = tmp_path / "pose_0" / "system"
    system_dir.mkdir(parents=True)
    pose = PoseSpec(
        row_id="bb1",
        pose_index=0,
        receptor_chains=("A",),
        ligand=LigandSpec(kind="chain", chains=("B",)),
        system_dir=system_dir,
        frame_dir=system_dir,
    )
    assert _anchor_for(pose) is None


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("0 バイト", b""),
        ("壊れたヘッダ", b"\x93NUMPY broken"),
    ],
)
def test_a_damaged_anchor_file_falls_back_instead_of_raising(
    tmp_path: Path, name: str, payload: bytes
) -> None:
    """**退行テスト。0 バイトの `.npy` が復元の前に例外で止まっていた。**

    レビュー指摘 [P2] `runner/restore.py:69`: `np.load` の例外を
    `(OSError, ValueError)` で捕まえていたが、0 バイトのファイルは
    `EOFError` を上げるので**復元経路に入る前に落ちた**。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from kagigata.runner.pipeline import _anchor_for
    from kagigata.stages.prep_smallmol import ANCHOR_NPY, LIGAND_SDF

    pose = _small_molecule_pose(tmp_path / name)
    (pose.frame_dir / ANCHOR_NPY).write_bytes(payload)
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=5) == 0
    writer = Chem.SDWriter(str(pose.system_dir / LIGAND_SDF))
    writer.write(molecule)
    writer.close()

    anchor = _anchor_for(pose)
    assert anchor is not None and anchor.shape[1] == 3, f"{name} で復元できていない"


@pytest.mark.parametrize(
    ("name", "array"),
    [
        ("NaN 入り", [[float("nan"), 0.0, 0.0]]),
        ("列数 6", [[0.0] * 6]),
    ],
)
def test_an_invalid_anchor_array_is_rejected(tmp_path: Path, name: str, array: list) -> None:
    """**退行テスト。NaN 入りと列数 6 の配列をそのまま受理していた。**

    レビュー指摘 [P2]: アンカーはポケットの位置を**距離で**示すものなので、
    NaN や 6 列が入ると剛直コアの選択が静かに外れる（計画 §15 の
    「数 Å ずれる形の失敗」）。形 `(N, 3)` と有限性を両方見る。
    """
    import numpy as np

    from kagigata.runner.failure import PipelineError
    from kagigata.runner.pipeline import _anchor_for
    from kagigata.stages.prep_smallmol import ANCHOR_NPY

    pose = _small_molecule_pose(tmp_path / name)
    np.save(pose.frame_dir / ANCHOR_NPY, np.array(array, dtype=float))
    _unreadable_ligand_sdf(pose)

    # 配座も読めないので、名指しのエラーに統一される。
    with pytest.raises(PipelineError, match="アンカーが無い"):
        _anchor_for(pose)


def test_a_valid_anchor_is_used_as_is(tmp_path: Path) -> None:
    """**正しいアンカーは読む**（偽の拒否をしない）。"""
    import numpy as np

    from kagigata.runner.pipeline import _anchor_for
    from kagigata.stages.prep_smallmol import ANCHOR_NPY

    pose = _small_molecule_pose(tmp_path)
    saved = np.arange(12, dtype=float).reshape(4, 3)
    np.save(pose.frame_dir / ANCHOR_NPY, saved)
    anchor = _anchor_for(pose)
    assert anchor is not None
    assert np.allclose(anchor, saved)
