"""終わった run への後処理。`rank` / `report` / `gc` / `inspect`。

**どれも MD をやり直さない。** 出力 CSV を真実として読み直す。それが成り立つのは
`score_of` / `tier_of` の入力がすべて列として出ているからで（計画 §4.4 の
「全ての入力指標を列として出す」）、複合値だけを出していたら重みを変える操作は
MD のやり直しになっていた。

ここで守りたい退行は 2 つある:

1. **`gc --level results` が成果物を消さないこと。** 消すのは中間生成物だけ。
   取り違えると、計算をやり直す以外に復旧手段が無い。
2. **再順位付けが `score_profile` を書き換えること。** 書き換えないと、重みを
   上書きした表が `default` と自称して出る（どの重みの表か分からなくなる）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kagigata.config.schema import Config
from kagigata.exports import write_csv
from kagigata.io.schema import COLUMN_NAMES
from kagigata.runner.postrun import (
    PostRunError,
    collect,
    collect_garbage,
    find_rows,
    read_rows,
    report,
    rerank,
)


def _row(**values: Any) -> dict[str, Any]:
    """出力 CSV の 1 行。指定しない列は空にする（本番と同じ形）。"""
    row = dict.fromkeys(COLUMN_NAMES, "")
    row.update(values)
    return row


def _run_dir(tmp_path: Path, rows: list[dict[str, Any]], *, with_frames: bool = True) -> Path:
    """`run` が書いたのと同じ形の run ディレクトリを作る。

    `with_frames` は `frames.parquet` を置くかどうか。**`gc --level results` は
    これが無いと軌道を消さない**（消すと統計が復元不能になるため）。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames

    run_dir = tmp_path / "out"
    exports = run_dir / "rows" / "r1" / "exports"
    exports.mkdir(parents=True)
    write_csv(exports / "pharmacophores.csv", rows)
    if with_frames:
        write_frames(exports / FRAMES_NAME, [])
    return run_dir


#: 3 件。occupancy と reproducibility の効き方が違うように選んである。
SAMPLE = [
    _row(
        ID="r1",
        tier="supporting",
        rank="1",
        score="0.5",
        interaction_type="Hydrophobic",
        protein_resseq="57",
        protein_resname="LEU",
        occupancy="0.95",
        occupancy_ci95_lo="0.90",
        reproducibility="0.33",
        n_runs_observed="3",
        frame_verdict="GREEN",
        md_ns_per_run="100",
        mean_lifetime_ns="50",
        geom_quality="0.8",
        rmsf="0.5",
        score_profile="default",
        reference_pdb="ref.pdb",
        x="1.0",
        y="2.0",
        z="3.0",
        pharmacophore_type="Hydrophobe",
    ),
    _row(
        ID="r1",
        tier="supporting",
        rank="2",
        score="0.4",
        interaction_type="HBDonor",
        protein_resseq="54",
        protein_resname="LEU",
        occupancy="0.60",
        occupancy_ci95_lo="0.55",
        reproducibility="1.0",
        n_runs_observed="3",
        frame_verdict="GREEN",
        md_ns_per_run="100",
        mean_lifetime_ns="10",
        geom_quality="0.5",
        rmsf="1.0",
        score_profile="default",
        reference_pdb="ref.pdb",
        x="4.0",
        y="5.0",
        z="6.0",
        pharmacophore_type="Donor",
    ),
    _row(
        ID="r1",
        tier="marginal",
        rank="3",
        score="0.1",
        interaction_type="Hydrophobic",
        protein_resseq="99",
        protein_resname="ALA",
        occupancy="0.10",
        # **CI が空**。`n_eff` が足りなかった行（0 と混ぜてはいけない）。
        occupancy_ci95_lo="",
        reproducibility="0.33",
        n_runs_observed="1",
        frame_verdict="GREEN",
        md_ns_per_run="100",
        mean_lifetime_ns="2",
        geom_quality="0.2",
        rmsf="2.0",
        score_profile="default",
        reference_pdb="ref.pdb",
        x="7.0",
        y="8.0",
        z="9.0",
        pharmacophore_type="Hydrophobe",
    ),
]


# --------------------------------------------------------------------------
# 読み取り
# --------------------------------------------------------------------------
def test_rows_are_found_under_each_row_directory(tmp_path: Path) -> None:
    """成果物は**行ごと**に `rows/<ID>/exports/` にある。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    found = find_rows(run_dir)
    assert [item.row_id for item in found] == ["r1"]
    assert found[0].csv_path.name == "pharmacophores.csv"


def test_a_missing_run_directory_is_refused_by_name(tmp_path: Path) -> None:
    """無いディレクトリは名指しで落ちる（黙って空を返さない）。"""
    with pytest.raises(PostRunError, match="が無い"):
        find_rows(tmp_path / "nope")


def test_a_run_without_results_is_refused(tmp_path: Path) -> None:
    """ディレクトリはあるが出力が無いとき、それと分かる理由で落ちること。"""
    (tmp_path / "out" / "rows").mkdir(parents=True)
    with pytest.raises(PostRunError, match=r"pharmacophores\.csv"):
        find_rows(tmp_path / "out")


def test_an_empty_confidence_interval_stays_empty(tmp_path: Path) -> None:
    """**空欄を 0 にしてはいけない。**

    `occupancy_ci95_lo` の空欄は「`n_eff` が足りず CI を出していない」の意味で、
    0 と混ぜると `core` の判定（下限 >= 0.5）が変わる。
    """
    run_dir = _run_dir(tmp_path, SAMPLE)
    rows = read_rows(find_rows(run_dir)[0].csv_path)
    assert rows[2]["occupancy_ci95_lo"] == ""


# --------------------------------------------------------------------------
# rank（MD を再計算しない再順位付け）
# --------------------------------------------------------------------------
def test_reranking_changes_the_order_when_the_weights_change(tmp_path: Path) -> None:
    """**これが `rank` を入れた理由。** 重みを変えると順位が変わること。

    標本の 1 件目は occupancy が高く reproducibility が低い、2 件目はその逆。
    したがって reproducibility に全部の重みを置けば順位が入れ替わる。
    """
    run_dir = _run_dir(tmp_path, SAMPLE)
    config = Config(
        ranking={  # type: ignore[arg-type]
            "w_occupancy": 0.0,
            "w_reproducibility": 1.0,
            "w_persistence": 0.0,
            "w_geometry": 0.0,
            "w_precision": 0.0,
        }
    )
    rerank(run_dir, config)
    rows = read_rows(find_rows(run_dir)[0].csv_path)
    first = rows[0]
    assert first["interaction_type"] == "HBDonor", (
        f"reproducibility を全部の重みにしたのに 1 位が {first['interaction_type']}"
    )
    assert first["rank"] == "1"


def test_reweighting_cannot_lift_a_row_above_a_higher_tier(tmp_path: Path) -> None:
    """**ティアがスコアより強い。** 重みを変えても `marginal` は `core` を越えない。

    これは計画 §4.3 の判断そのものである — 固定電荷力場は π スタッキングと
    カチオン–π を系統的に過小安定化し塩橋を過大安定化するので、**種をまたいだ
    全順序は支持できない**。だから主たる出力はティアで、`rank` は便宜である。
    重みをいじってティアの壁を越えられてしまうなら、その判断が壊れている。

    この検査は、こちらが書き間違えた検査から出てきた。重みを全部
    reproducibility に寄せれば 1 位が入れ替わると見込んだが、1 件目が `core`、
    2 件目が `supporting` だったので動かなかった。**仕様どおりだった。**
    """
    run_dir = _run_dir(tmp_path, SAMPLE)
    # 3 件目（marginal、occupancy 0.10、CI 無し）に全部の重みを寄せても上に来ない。
    config = Config(
        ranking={  # type: ignore[arg-type]
            "w_occupancy": 0.0,
            "w_reproducibility": 0.0,
            "w_persistence": 0.0,
            "w_geometry": 0.0,
            "w_precision": 1.0,
        }
    )
    rerank(run_dir, config)
    rows = read_rows(find_rows(run_dir)[0].csv_path)
    tiers = [row["tier"] for row in rows]
    assert tiers == sorted(tiers, key=lambda t: {"core": 0, "supporting": 1, "marginal": 2}[t]), (
        f"ティア順に並んでいない: {tiers}"
    )
    assert rows[-1]["protein_resseq"] == "99", "marginal の行が上に来た"


def test_reranking_records_which_weights_produced_the_table(tmp_path: Path) -> None:
    """**退行テスト。** 重みを変えたら `score_profile` も変わること。

    変わらないと、上書きした表が `score_profile=default` と自称して出る。
    出力の自己文書化という設計判断（`coord_frame` と同じ考え）に反する。
    """
    run_dir = _run_dir(tmp_path, SAMPLE)
    rerank(run_dir, Config(ranking={"profile": "custom(occupancy=0.9)"}))  # type: ignore[arg-type]
    rows = read_rows(find_rows(run_dir)[0].csv_path)
    assert all(row["score_profile"] == "custom(occupancy=0.9)" for row in rows)


def test_reranking_is_idempotent(tmp_path: Path) -> None:
    """同じ重みで 2 回やっても 2 回目は何も変わらないこと。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    config = Config()
    rerank(run_dir, config)
    again = rerank(run_dir, config)
    assert again["n_rows_changed"] == 0, again


def test_reranking_reports_the_weight_sum(tmp_path: Path) -> None:
    """スコアは正規化していない重み付き和なので、和が 1 でなければ 0-1 の外に出る。

    読む人が尺度を誤解しないよう、和を返す。
    """
    run_dir = _run_dir(tmp_path, SAMPLE)
    result = rerank(run_dir, Config(ranking={"w_occupancy": 0.9}))  # type: ignore[arg-type]
    assert result["weight_sum"] == pytest.approx(0.9 + 0.25 + 0.15 + 0.10 + 0.10)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def test_the_query_honours_top_k(tmp_path: Path) -> None:
    """kagiana は**全点一致を要求する**ので、点数を絞れる口が要る。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    result = report(run_dir, query=True, top_k=2)
    assert result["rows"][0]["query"]["n_points"] == 2
    written = (run_dir / "rows" / "r1" / "exports" / "kagiana_query.csv").read_text(
        encoding="utf-8"
    )
    # ヘッダ 1 行 + 2 点。
    assert len([line for line in written.splitlines() if line.strip()]) == 3


def test_report_without_flags_writes_nothing(tmp_path: Path) -> None:
    """フラグが無ければ何も書かない（数えるだけ）。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    result = report(run_dir)
    assert result["csv_only"] is True
    assert not (run_dir / "rows" / "r1" / "exports" / "kagiana_query.csv").exists()


# --------------------------------------------------------------------------
# gc
# --------------------------------------------------------------------------
def _with_artifacts(run_dir: Path) -> dict[str, Path]:
    """中間生成物を置く。`gc` が何を消して何を残すかを測るため。"""
    job = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_0"
    job.mkdir(parents=True)
    paths = {
        "checkpoint": job / "state.xml.gz",
        "trajectory": job / "traj.000.xtc",
        "job_record": job / "job.json",
        "topology": job / "subset_topology.pdb",
        "csv": run_dir / "rows" / "r1" / "exports" / "pharmacophores.csv",
    }
    for name, path in paths.items():
        if name != "csv":
            path.write_bytes(b"x" * 1024)
    return paths


def test_gc_results_removes_trajectories_but_not_the_deliverables(tmp_path: Path) -> None:
    """**これが一番危ない退行。** 成果物を消したら、計算をやり直す以外に戻せない。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    paths = _with_artifacts(run_dir)
    collect_garbage(run_dir, "results")

    assert not paths["checkpoint"].exists(), "チェックポイントが残っている"
    assert not paths["trajectory"].exists(), "軌道が残っている"
    assert paths["csv"].exists(), "**出力 CSV を消した**"
    assert paths["job_record"].exists(), "ジョブ記録を消した（再開の判断に要る）"
    assert paths["topology"].exists(), "部分集合トポロジを消した（解析に要る）"


def test_gc_analysis_keeps_the_trajectory(tmp_path: Path) -> None:
    """`analysis` は再開用の状態だけを捨てる。解析はまだできる。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    paths = _with_artifacts(run_dir)
    collect_garbage(run_dir, "analysis")
    assert not paths["checkpoint"].exists()
    assert paths["trajectory"].exists(), "`analysis` で軌道を消してはいけない"


def test_gc_all_removes_nothing(tmp_path: Path) -> None:
    """`all` は「全部残す」の意味（`output.keep` と同じ語彙）。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    paths = _with_artifacts(run_dir)
    result = collect_garbage(run_dir, "all")
    assert result["n_files"] == 0
    assert all(path.exists() for name, path in paths.items() if name != "csv")


def test_gc_dry_run_removes_nothing_but_counts(tmp_path: Path) -> None:
    """`--dry-run` は数えるだけ。消す前に量が分かる。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    paths = _with_artifacts(run_dir)
    result = collect_garbage(run_dir, "results", dry_run=True)
    assert result["n_files"] == 2, result
    assert result["freed_bytes"] > 0
    assert paths["trajectory"].exists(), "`--dry-run` なのに消した"


def test_an_unknown_gc_level_is_refused(tmp_path: Path) -> None:
    """知らないレベルは名指しで落ちる。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    with pytest.raises(PostRunError, match="保持レベル"):
        collect_garbage(run_dir, "everything")


# --------------------------------------------------------------------------
# inspect
# --------------------------------------------------------------------------
def test_inspect_counts_tiers_and_empty_columns(tmp_path: Path) -> None:
    """**空の列を数えて出す。** 「列はあるが何も入っていない」を見えるようにする。"""
    run_dir = _run_dir(tmp_path, SAMPLE)
    result = collect(run_dir)
    entry = result["rows"][0]
    assert entry["n_interactions"] == 3
    assert entry["tiers"] == {"supporting": 2, "marginal": 1}
    assert entry["interaction_types"] == {"Hydrophobic": 2, "HBDonor": 1}
    # 標本で埋めていない列は空として挙がる。
    assert "interaction_subtype" in entry["empty_columns"]
    # 埋めた列は挙がらない。
    assert "occupancy" not in entry["empty_columns"]


def test_inspect_refuses_an_unknown_row(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path, SAMPLE)
    with pytest.raises(PostRunError, match="行 nope"):
        collect(run_dir, row_id="nope")


# --------------------------------------------------------------------------
# analyze --reanalyze（MD をやり直さない解析のやり直し）
# --------------------------------------------------------------------------
def _synthetic_run(out: Path) -> tuple[Any, str]:
    """合成フィクスチャから、解析をやり直せる run ディレクトリを組む。

    **GPU も MD も使わない。** `run` が残すはずのものを手で置くので、
    「復元に何が要るか」がこの関数そのものに書かれている:
    `resolved_config.yaml` / `manifest.json` / `pose_*/pose.json` /
    `pose_*/system/frame.json` / `rep_*/{subset_topology.pdb, traj.*.xtc}` と
    `job.json` の DONE。
    """
    import shutil

    from openmm import app

    from kagigata.frame.inputframe import build_input_frame
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.md_job import SYSTEM_DIRNAME, MDJob
    from kagigata.runner.pipeline import save_pose_spec
    from kagigata.runner.rundir import RunDir
    from kagigata.runner.supervisor import JobState
    from kagigata.specs import LigandSpec, PoseSpec

    data = Path(__file__).parent.parent / "data"
    topology = data / "synthetic_complex_topology.pdb"
    trajectory = data / "synthetic_complex.xtc"

    directory = RunDir.create(out)
    directory.prepare()
    # **QC を外す。** フィクスチャは後半でリガンドを離す（占有率 0.5 を仕込む
    # ため）ので、接触ゼロ 50% で正しく棄却される。ここで見たいのは再解析の
    # 経路なので判定は外す。
    config = Config(  # type: ignore[arg-type]
        md={"replicas": 1}, qc={"max_zero_contact_fraction": 1.0}
    )
    directory.write_resolved_config(config)

    row_id = "r1"
    system_dir = directory.row_dir(row_id) / "md" / "pose_0" / SYSTEM_DIRNAME
    system_dir.mkdir(parents=True, exist_ok=True)
    build_input_frame(app.PDBFile(str(topology)).topology, topology).save(system_dir)
    save_pose_spec(
        PoseSpec(
            row_id=row_id,
            pose_index=0,
            receptor_chains=("A",),
            ligand=LigandSpec(kind="chain", chains=("B",)),
            system_dir=system_dir,
            frame_dir=system_dir,
            provenance={"source": "input_complex"},
        )
    )

    job_dir = directory.md_dir(row_id, 0, 0)
    job_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(topology, job_dir / "subset_topology.pdb")
    shutil.copy(trajectory, job_dir / "traj.000.xtc")
    MDJob(row_id=row_id, pose=0, replica=0, target_ns=20.0, seed=1, job_dir=job_dir).write_state(
        state=str(JobState.DONE), completed_ns=20.0, attempts=1
    )

    csv_path = out / "in.csv"
    csv_path.write_text(
        f"ID,PDB,LIGAND_CHAINS,RECEPTOR_CHAINS\n{row_id},{topology},B,A\n", encoding="utf-8"
    )
    Manifest.for_run(mode="ppi", input_path=csv_path, config=config.dump()).save(out)
    return directory, row_id


def test_reanalysis_produces_the_outputs_without_running_md(tmp_path: Path) -> None:
    """**幸福経路。** ディスクの軌道だけで解析と出力をやり直せること。

    MD も GPU も使わない。これが通るということは、復元に要るものが全部
    ディスクに残っているということ（設定・モード・入力・結合モード・軌道）。
    """
    pytest.importorskip("prolif")
    from kagigata.runner.postrun import reanalyze

    directory, row_id = _synthetic_run(tmp_path / "out")
    result = reanalyze(tmp_path / "out")

    entry = result["reanalyzed"][0]
    assert entry["row_id"] == row_id
    assert entry["n_poses"] == 1
    exports = directory.row_dir(row_id) / "exports"
    written = {path.name for path in exports.glob("*")}
    assert {
        "pharmacophores.csv",
        "pharmacophores.pml",
        "kagiana_query.csv",
        "provenance.json",
    } <= written, written
    assert read_rows(exports / "pharmacophores.csv"), "行が 1 つも出ていない"


def test_reanalysis_does_not_touch_the_job_records(tmp_path: Path) -> None:
    """**ジョブ記録を書き換えないこと。**

    再解析がジョブの状態を触るのは筋が違う（種や目標を書き戻すと、記録が
    「いつ書かれたか」の意味を失う）。だから書く側の `md_jobs_for` ではなく
    読むだけの `md_jobs_of` を呼んでいる。
    """
    pytest.importorskip("prolif")
    from kagigata.runner.postrun import reanalyze

    directory, row_id = _synthetic_run(tmp_path / "out")
    job_json = directory.md_dir(row_id, 0, 0) / "job.json"
    before = job_json.read_text(encoding="utf-8")
    reanalyze(tmp_path / "out")
    assert job_json.read_text(encoding="utf-8") == before, "job.json が書き換わった"


def test_reanalysis_refuses_a_run_without_pose_specs(tmp_path: Path) -> None:
    """**ポーズの仕様が無い古い run は推測で埋めずに落ちる。**

    どの鎖がリガンドか・SDF がどれか・ドッキングのスコアが何だったかは
    推測では復元できない。
    """
    from kagigata.runner.pipeline import POSE_SPEC_NAME
    from kagigata.runner.postrun import reanalyze

    directory, row_id = _synthetic_run(tmp_path / "out")
    (directory.row_dir(row_id) / "md" / "pose_0" / POSE_SPEC_NAME).unlink()
    with pytest.raises(PostRunError, match=r"pose\.json"):
        reanalyze(tmp_path / "out")


def test_reanalysis_refuses_a_run_whose_trajectories_were_collected(tmp_path: Path) -> None:
    """軌道を捨てた run は、そう言って落ちること。

    **`gc` は生記録が無ければ軌道を消さない**ようになったので、ここでは
    生記録を置いたうえで `results` まで掃除してから再解析を試す。
    「掃除したら再解析できない」は仕様であり、`gc` の `note` にも書いてある。
    """
    pytest.importorskip("prolif")
    from kagigata.io.frames import FRAMES_NAME, write_frames
    from kagigata.runner.postrun import collect_garbage, reanalyze

    directory, row_id = _synthetic_run(tmp_path / "out")
    write_frames(directory.row_dir(row_id) / "exports" / FRAMES_NAME, [])
    collect_garbage(tmp_path / "out", "results")
    with pytest.raises(PostRunError, match="軌道"):
        reanalyze(tmp_path / "out")


def test_gc_refuses_to_delete_trajectories_without_frame_records(tmp_path: Path) -> None:
    """**退行テスト。生記録が無いのに軌道を消していた。**

    レビュー指摘 [P1]: `gc --level results` の前提は「統計は `frames.parquet`
    から再計算できるので軌道は捨ててよい」である（計画 §7）。ところが
    **その parquet を書き出す経路自体が無かった**。消すと共起・寿命・別の
    ブロック長での信頼区間が復元できなくなる。

    前提が成り立っていないときに前提つきの操作をしてはいけない。
    """
    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    _with_artifacts(run_dir)
    with pytest.raises(PostRunError, match="frames"):
        collect_garbage(run_dir, "results")

    # `analysis` までなら通る（軌道を消さないので前提が要らない）。
    collect_garbage(run_dir, "analysis")


def test_gc_deletes_trajectories_once_frame_records_exist(tmp_path: Path) -> None:
    """生記録があれば軌道を消す（偽の拒否をしない）。"""
    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=True)
    paths = _with_artifacts(run_dir)
    collect_garbage(run_dir, "results")
    assert not paths["trajectory"].exists()
    assert paths["csv"].exists()


def test_keep_does_not_delete_trajectories_of_failed_rows(tmp_path: Path) -> None:
    """**退行テスト。`--keep` が失敗した行の軌道まで消していた。**

    レビュー指摘 [P1]: `run_pipeline` が部分失敗を返しても、`--keep` の掃除を
    run ディレクトリ全体に掛けていた。**MD が完了して解析だけ失敗した行で
    `--keep results` を指定すると、修正後の再解析に必要な XTC まで消えた。**

    成果物が確定した行だけを掃除する。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames
    from kagigata.runner.postrun import collect_garbage_for_rows

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=True)
    done = _with_artifacts(run_dir)

    # 失敗した行を作る（軌道はあるが成果物は無い）。
    failed_job = run_dir / "rows" / "r2" / "md" / "pose_0" / "rep_0"
    failed_job.mkdir(parents=True)
    failed_trajectory = failed_job / "traj.000.xtc"
    failed_trajectory.write_bytes(b"x" * 1024)
    write_frames(run_dir / "rows" / "r1" / "exports" / FRAMES_NAME, [])

    collect_garbage_for_rows(run_dir, "results", row_ids=["r1"])

    assert not done["trajectory"].exists(), "成功した行の軌道が残っている"
    assert failed_trajectory.exists(), "**失敗した行の軌道を消した**（再解析できない）"


def test_keep_deletes_nothing_when_every_row_failed(tmp_path: Path) -> None:
    """**全部失敗した run で全部消すのが最悪の挙動**なので、空は「何もしない」に倒す。"""
    from kagigata.runner.postrun import collect_garbage_for_rows

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=True)
    paths = _with_artifacts(run_dir)
    result = collect_garbage_for_rows(run_dir, "results", row_ids=[])
    assert result["n_files"] == 0
    assert paths["trajectory"].exists()
    assert paths["checkpoint"].exists()
