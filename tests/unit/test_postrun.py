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

import json
import re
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
    read_analysis_version,
    read_rows,
    report,
    rerank,
)


def _row(**values: Any) -> dict[str, Any]:
    """出力 CSV の 1 行。指定しない列は空にする（本番と同じ形）。"""
    row = dict.fromkeys(COLUMN_NAMES, "")
    row.update(values)
    return row


def _frame_records(*run_ids: str, rows: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """その run を覆うフレーム記録。

    **空の記録では足りない。** `gc --level results` は「消す軌道の run を
    記録が覆っているか」と「解析したフレーム数を覆っているか」まで見る
    （レビュー指摘 [P1]）。

    `rows` を渡すと、その出力行と**同じ鍵**の記録を作る。クエリの共起判定は
    記録を引くので、鍵が合っていないと「記録に無い点」として全部落ちる
    （本番では必ず合っているので、フィクスチャも合わせる）。
    """

    def _float(value: Any, fallback: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return fallback

    # **座標とモードも写す。** 共起の判定は出力行の座標の許容幅の中で成立した
    # フレームを数えるので（レビュー指摘 [P1]）、記録と行がずれていると
    # 「その座標では一度も成立していない」と判定されて点が消える。
    keys = (
        [("A", 189, "HBDonor", "c0", 0.0, 0.0, 0.0, "")]
        if rows is None
        else [
            (
                # **鎖も写す。** 共起の鍵に `protein_chain` が入っているので、
                # 記録と行で違うと一致しない（レビュー指摘 [P1]）。
                str(row.get("protein_chain") or ""),
                int(row.get("protein_resseq") or 0),
                str(row.get("interaction_type") or ""),
                str(row.get("ligand_feature_id") or ""),
                _float(row.get("x")),
                _float(row.get("y")),
                _float(row.get("z")),
                # 本番は必ずモードを書く。空の行は `_rows_by_mode` が
                # `pose_0` に寄せるので、記録も同じにする。
                str(row.get("binding_mode_id") or "pose_0"),
            )
            for row in rows
        ]
    )
    return [
        {
            "run_id": run_id,
            "frame": 0,
            "binding_mode_id": mode,
            "protein_chain": chain,
            "protein_resseq": resseq,
            "protein_resname": "ASP",
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "strict": False,
            "distance_a": 2.9,
            "angle_deg": 160.0,
            "protein_atoms": "OD1",
            "ligand_atoms": "N1",
            "x": x,
            "y": y,
            "z": z,
        }
        for run_id in run_ids
        for chain, resseq, interaction, feature, x, y, z, mode in keys
    ]


def _coverage_for(run_dir: Path, run_id: str, n_frames: int = 1) -> None:
    """網羅性の記録を書く。**実在する軌道セグメントを一覧に入れる。**

    `gc` は「削除対象のセグメントが解析済みか」も見るので、一覧が実物と
    合っていないと拒否される（レビュー指摘 [P1]: あとから増えたセグメントを
    消していた）。
    """
    from kagigata.io.frames import COVERAGE_NAME, segment_identity, write_coverage

    row_id = run_id.split("/")[0]
    job = run_dir / "rows" / row_id / "md" / "/".join(run_id.split("/")[1:])
    found = sorted(job.glob("traj.*.xtc")) if job.is_dir() else []
    write_coverage(
        run_dir / "rows" / row_id / "exports" / COVERAGE_NAME,
        {run_id: n_frames},
        {run_id: [segment_identity(path) for path in found]},
    )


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
        write_frames(exports / FRAMES_NAME, _frame_records("r1/pose_0/rep_0", rows=rows))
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
        point_from_fdef="True",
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
        point_from_fdef="True",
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
        point_from_fdef="True",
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
def _with_artifacts(
    run_dir: Path,
    *,
    state: str = "done",
    with_coverage: bool = True,
    n_frames: int = 1,
) -> dict[str, Path]:
    """中間生成物を置く。`gc` が何を消して何を残すかを測るため。

    `job.json` は**本物の JSON** にする。`gc` はジョブの状態を読んで
    「成果物が確定していないジョブは触らない」と判断するので（レビュー指摘
    [P1]）、中身がゴミだと保護側に倒れて検査にならない。
    """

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
        if name == "csv":
            continue
        if name == "job_record":
            path.write_text(
                json.dumps({"state": state, "completed_ns": 100.0, "attempts": 1}),
                encoding="utf-8",
            )
        else:
            path.write_bytes(b"x" * 1024)
    # **軌道を作ったあとに網羅性を宣言する**（本番と同じ順序。解析は MD の
    # あとに走り、「どのセグメントを解析したか」を書く）。
    if with_coverage:
        _coverage_for(run_dir, "r1/pose_0/rep_0", n_frames=n_frames)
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
def _synthetic_run(out: Path, *, output: dict[str, Any] | None = None) -> tuple[Any, str]:
    """合成フィクスチャから、解析をやり直せる run ディレクトリを組む。

    **GPU も MD も使わない。** `run` が残すはずのものを手で置くので、
    「復元に何が要るか」がこの関数そのものに書かれている:
    `resolved_config.yaml` / `manifest.json` / `pose_*/pose.json` /
    `pose_*/system/frame.json` / `rep_*/{subset_topology.pdb, traj.*.xtc}` と
    `job.json` の DONE。
    """
    import shutil

    from openmm import app

    from kagigata.files import sha256_of
    from kagigata.frame.inputframe import build_input_frame
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.md_job import SYSTEM_DIRNAME, MDJob
    from kagigata.runner.pipeline import save_pose_spec
    from kagigata.runner.rundir import RunDir
    from kagigata.runner.supervisor import JobState
    from kagigata.specs import LigandSpec, PoseSpec

    data = Path(__file__).parent.parent / "data"
    trajectory = data / "synthetic_complex.xtc"
    # **参照 PDB は run ディレクトリの外にコピーして使う。** 追跡しているフィクス
    # チャの中身を書き換える検査があるため（`check_reference_unchanged`）。
    topology = out.parent / "reference.pdb"
    topology.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(data / "synthetic_complex_topology.pdb", topology)

    directory = RunDir.create(out)
    directory.prepare()
    config = Config(md={"replicas": 1}, output=output or {})  # type: ignore[arg-type]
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
            provenance={
                "source": "input_complex",
                "input_pdb": str(topology),
                # **本番と同じ形**（`stages/prep_ppi.py` が入れる）。
                "input_pdb_sha256": sha256_of(topology),
            },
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


def test_pymol_script_false_actually_stops_writing_it(tmp_path: Path) -> None:
    """**`output.pymol_script: false` が効くこと。**

    この設定は定義も文書化もされていたのに `src/` のどこからも読まれておらず、
    解析は無条件に `.pml` を書いていた。修正前のコードでこのテストは落ちる。
    設定にあるのに効かないのは、このリポジトリが [P1] として何度も直してきた
    壊れ方である。

    **出力 CSV は書かれる**（止めるのは副産物だけ）ことも一緒に見る。
    """
    pytest.importorskip("prolif")
    from kagigata.runner.postrun import reanalyze

    directory, row_id = _synthetic_run(tmp_path / "out", output={"pymol_script": False})
    result = reanalyze(tmp_path / "out")

    exports = directory.row_dir(row_id) / "exports"
    assert (exports / "pharmacophores.csv").exists(), "出力 CSV まで止めてはいけない"
    assert not (exports / "pharmacophores.pml").exists()
    # **書いていないパスを返さない。** 返すと呼び出し側が無いファイルを開く。
    assert result["reanalyzed"][0]["outputs"]["pymol"] == ""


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
    write_frames(
        directory.row_dir(row_id) / "exports" / FRAMES_NAME,
        _frame_records(f"{row_id}/pose_0/rep_0"),
    )
    _coverage_for(tmp_path / "out", f"{row_id}/pose_0/rep_0")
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
    (failed_job / "job.json").write_text(
        '{"state": "done", "completed_ns": 100.0}', encoding="utf-8"
    )
    write_frames(
        run_dir / "rows" / "r1" / "exports" / FRAMES_NAME, _frame_records("r1/pose_0/rep_0")
    )
    _coverage_for(run_dir, "r1/pose_0/rep_0")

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


def test_gc_refuses_when_the_records_do_not_cover_every_trajectory(tmp_path: Path) -> None:
    """**退行テスト。記録の「存在」だけを見て軌道を消していた。**

    レビュー指摘 [P1] `io/frames.py:82`: `gc --level results` はファイルが
    あるかだけを見ていた。**3 本の run のうち 1 本しか解析していない記録でも
    3 本すべての軌道を消せる** — 残りの 2 本は二度と解析できない。

    記録が覆っていない run の軌道があるなら、消してはいけない。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    covered = _with_artifacts(run_dir)

    # 2 本目の run（記録に無い）。
    other = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_1"
    other.mkdir(parents=True)
    uncovered = other / "traj.000.xtc"
    uncovered.write_bytes(b"x" * 1024)
    (other / "job.json").write_text('{"state": "done", "completed_ns": 100.0}', encoding="utf-8")

    # 記録は 1 本目だけを覆う。
    write_frames(
        run_dir / "rows" / "r1" / "exports" / FRAMES_NAME, _frame_records("r1/pose_0/rep_0")
    )
    _coverage_for(run_dir, "r1/pose_0/rep_0")

    with pytest.raises(PostRunError, match="解析していない run"):
        collect_garbage(run_dir, "results")
    assert covered["trajectory"].exists(), "拒否したのに軌道を消している"
    assert uncovered.exists()

    # 両方を覆えば通る（偽の拒否をしない）。
    write_frames(
        run_dir / "rows" / "r1" / "exports" / FRAMES_NAME,
        _frame_records("r1/pose_0/rep_0", "r1/pose_0/rep_1"),
    )
    from kagigata.io.frames import COVERAGE_NAME as _CN
    from kagigata.io.frames import segment_identity as _si
    from kagigata.io.frames import write_coverage as _wc

    _wc(
        run_dir / "rows" / "r1" / "exports" / _CN,
        {"r1/pose_0/rep_0": 1, "r1/pose_0/rep_1": 1},
        {
            "r1/pose_0/rep_0": [_si(covered["trajectory"])],
            "r1/pose_0/rep_1": [_si(uncovered)],
        },
    )
    collect_garbage(run_dir, "results")
    assert not covered["trajectory"].exists()
    assert not uncovered.exists()


def test_gc_refuses_a_record_file_it_cannot_read(tmp_path: Path) -> None:
    """**途中まで書かれた記録を「完成品」と誤認しない。**

    計画 §7 が挙げる最悪の失敗モードがこれ（ディスク満杯で死んだとき、
    半端な成果物が残って再開がそれを完成品と誤認する）。読めないファイルは
    「無い」と同じに扱う。
    """
    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    paths = _with_artifacts(run_dir)
    broken = run_dir / "rows" / "r1" / "exports" / "frames.parquet"
    broken.write_bytes(b"PAR1 \x00\x01 truncated")

    with pytest.raises(PostRunError, match="読めない"):
        collect_garbage(run_dir, "results")
    assert paths["trajectory"].exists()


def test_gc_keeps_an_interrupted_replica_in_an_otherwise_done_row(tmp_path: Path) -> None:
    """**退行テスト。完了レプリカのある行で、中断レプリカの再開状態まで消していた。**

    レビュー指摘 [P1] `cli.py:389`: 掃除の単位が**行**だったので、同じ行に
    完了レプリカと中断レプリカが混在すると、完了分で行が「成功」になり
    `--keep results` が中断分の XTC と `state.xml.gz` まで消した。
    消したあとは `completed_ns` から続けられないので、**その run は最初から
    やり直し**になる（100 ns なら数時間）。

    掃除の単位はジョブである。
    """

    from kagigata.runner.postrun import collect_garbage_for_rows

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    done = _with_artifacts(run_dir, state="done")

    # 同じ行の 2 本目が中断している（`completed_ns` から続けられる）。
    interrupted = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_1"
    interrupted.mkdir(parents=True)
    keep_traj = interrupted / "traj.000.xtc"
    keep_state = interrupted / "state.xml.gz"
    keep_traj.write_bytes(b"x" * 1024)
    keep_state.write_bytes(b"x" * 1024)
    (interrupted / "job.json").write_text(
        json.dumps({"state": "interrupted", "completed_ns": 59.6, "attempts": 1}),
        encoding="utf-8",
    )

    from kagigata.io.frames import FRAMES_NAME, write_frames

    write_frames(
        run_dir / "rows" / "r1" / "exports" / FRAMES_NAME,
        _frame_records("r1/pose_0/rep_0"),
    )
    # 中断レプリカは解析していないので宣言に入らない（入れてはいけない）。
    _coverage_for(run_dir, "r1/pose_0/rep_0")

    collect_garbage_for_rows(run_dir, "results", row_ids=["r1"])

    assert not done["trajectory"].exists(), "完了したジョブの軌道が残っている"
    assert keep_traj.exists(), "**中断したレプリカの軌道を消した**（最初からやり直しになる）"
    assert keep_state.exists(), "**中断したレプリカの再開状態を消した**"


def test_gc_protects_a_job_record_it_cannot_read(tmp_path: Path) -> None:
    """**読めないジョブ記録は「確定していない」に倒す。**

    消す側に倒すと、状態が分からないジョブの再開状態を消す。取り返せない
    操作なので、分からないときは触らない。
    """
    from kagigata.runner.postrun import collect_garbage

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    paths = _with_artifacts(run_dir, state="done")
    paths["job_record"].write_bytes(b"\x00 not json")

    from kagigata.io.frames import FRAMES_NAME, write_frames

    write_frames(
        run_dir / "rows" / "r1" / "exports" / FRAMES_NAME, _frame_records("r1/pose_0/rep_0")
    )
    _coverage_for(run_dir, "r1/pose_0/rep_0")
    collect_garbage(run_dir, "results")
    assert paths["trajectory"].exists(), "状態が読めないジョブの軌道を消した"


def test_report_query_does_not_mix_binding_modes(tmp_path: Path) -> None:
    """**退行テスト。`report --query` が別ポーズの点を 1 ファイルに混ぜていた。**

    レビュー指摘 [P1] `runner/postrun.py:248`: `run` は結合モードごとに出すのに、
    `report --query` は全ポーズの行を 1 つの `write_query` に渡していた。
    順位はポーズごとに 1 から振り直されるので、**別々のポーズの 1 位が同じ
    必須クエリに入る**。kagiana は全点一致を要求するので、**実際には共存
    しなかった 2 点が同一分子への必須条件になる**（どの分子も満たせない）。

    両方の入口が同じ選択処理を通ること。
    """
    from kagigata.runner.postrun import report

    rows = [
        _row(
            ID="r1",
            rank="1",
            binding_mode_id="pose_0",
            protein_resseq="189",
            pharmacophore_type="Donor",
            point_from_fdef="True",
            x="1.0",
            y="0.0",
            z="0.0",
            ligand_feature_id="c0",
        ),
        _row(
            ID="r1",
            rank="1",
            binding_mode_id="pose_1",
            protein_resseq="220",
            pharmacophore_type="Acceptor",
            point_from_fdef="True",
            x="9.0",
            y="0.0",
            z="0.0",
            ligand_feature_id="c1",
        ),
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)
    result = report(run_dir, query=True, top_k=4)

    exports = run_dir / "rows" / "r1" / "exports"
    merged = exports / "kagiana_query.csv"
    assert not merged.exists(), "**全ポーズを 1 ファイルに混ぜている**"
    per_mode = sorted(path.name for path in exports.glob("kagiana_query.pose_*.csv"))
    assert per_mode == ["kagiana_query.pose_0.csv", "kagiana_query.pose_1.csv"], per_mode

    # 各ファイルは自分のポーズの点だけを持つ。
    for name, expected in (("pose_0", "1.000"), ("pose_1", "9.000")):
        text = (exports / f"kagiana_query.{name}.csv").read_text(encoding="utf-8")
        body = [line for line in text.splitlines()[1:] if line.strip()]
        assert len(body) == 1, f"{name} に {len(body)} 点ある（混ざっている）"
        assert expected in body[0], body[0]

    entry = result["rows"][0]["query"]
    assert entry["n_points"] == 2
    assert len(entry["per_mode"]) == 2


def test_report_query_keeps_one_file_for_a_single_mode(tmp_path: Path) -> None:
    """ポーズが 1 つなら従来どおり `kagiana_query.csv`（PPI の経路）。"""
    from kagigata.runner.postrun import report

    rows = [
        _row(
            ID="r1",
            rank="1",
            binding_mode_id="pose_0",
            pharmacophore_type="Donor",
            point_from_fdef="True",
            x="1.0",
            y="0.0",
            z="0.0",
        )
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)
    report(run_dir, query=True, top_k=4)
    exports = run_dir / "rows" / "r1" / "exports"
    assert (exports / "kagiana_query.csv").exists()
    assert not list(exports.glob("kagiana_query.pose_*.csv"))


def test_reanalysis_refuses_when_the_reference_structure_changed(tmp_path: Path) -> None:
    """**退行テスト。参照 PDB の中身を差し替えても再解析が通っていた。**

    レビュー指摘 [P1] `runner/rundir.py:154`: 入力 CSV の sha は照合して
    いたが、**CSV を固定して参照 PDB の中身だけを変えると受理された**。
    軌道は古い構造から作られているのに、出力は `coord_frame=input_pdb` と
    言って新しい PDB の座標系で説明される。

    **明らかに壊れるのではなく数 Å ずれる**形の失敗で、計画 §15 がこの製品
    最大のリスクとして挙げているもの。
    """
    pytest.importorskip("prolif")
    from kagigata.prep.reference import ReferenceChanged
    from kagigata.runner.postrun import reanalyze

    _directory, row_id = _synthetic_run(tmp_path / "out")

    # 再解析が通ることを先に確かめる（この検査が空振りでないこと）。
    reanalyze(tmp_path / "out")

    # 参照 PDB の中身を変える（パスと名前はそのまま）。
    reference = tmp_path / "reference.pdb"
    assert reference.exists(), "フィクスチャの参照 PDB が見つからない"
    reference.write_text(
        reference.read_text(encoding="utf-8") + "REMARK   変更した\n", encoding="utf-8"
    )

    with pytest.raises(ReferenceChanged, match="中身が変わっている") as caught:
        reanalyze(tmp_path / "out")
    assert row_id in str(caught.value), "行を名指ししていない"


def test_rerank_keeps_subsites_of_one_interaction_at_one_rank(tmp_path: Path) -> None:
    """**退行テスト。`[1,1,2]` が `[1,2,3]` になっていた。**

    レビュー指摘 [P2] `runner/postrun.py:191`: 初回（`rank.py`）は**相互作用**に
    順位を振り、`exports/csv_out.py` がサブサイトごとに行を出すので、同じ
    相互作用のサブサイト 2 行は同じ順位を持つ。`rerank` は**行**を数えていた
    ので、**重みを変えずに呼んでも順位が変わった**。

    `rank` は便宜の列だが、変わらない操作で変わるのは信用を落とす
    （`rerank` の売りは「MD を再計算せずに順位だけ付け直す」こと）。
    """
    from kagigata.runner.postrun import rerank

    def row(
        rank: str, interaction_id: str, resseq: str, interaction: str, score: str
    ) -> dict[str, Any]:
        return _row(
            ID="r1",
            tier="core",
            rank=rank,
            interaction_id=interaction_id,
            score=score,
            interaction_type=interaction,
            protein_resseq=resseq,
            protein_resname="LEU",
            occupancy="0.9",
            occupancy_ci95_lo="0.8",
            reproducibility="1.0",
            n_runs_observed="3",
            frame_verdict="GREEN",
            md_ns_per_run="100",
            mean_lifetime_ns="20",
            geom_quality="0.8",
            rmsf="0.5",
            binding_mode_id="pose_0",
            ligand_feature_id="c0",
        )

    # 同じ相互作用のサブサイト 2 行（rank 1）と、別の相互作用（rank 2）。
    rows = [
        row("1", "A57-Hydrophobic-c0-s0", "57", "Hydrophobic", "0.9"),
        row("1", "A57-Hydrophobic-c0-s1", "57", "Hydrophobic", "0.9"),
        row("2", "A54-HBDonor-c1-s0", "54", "HBDonor", "0.5"),
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)
    rerank(run_dir, Config())

    written = read_rows(run_dir / "rows" / "r1" / "exports" / "pharmacophores.csv")
    by_id = {item["interaction_id"]: item["rank"] for item in written}
    assert by_id["A57-Hydrophobic-c0-s0"] == by_id["A57-Hydrophobic-c0-s1"], (
        f"同じ相互作用のサブサイトに別の順位が付いた: {by_id}"
    )
    # 相互作用は 2 つなので、出る順位は 1 と 2 の 2 種類だけ
    # （どちらが 1 位かは再計算したスコアが決めるので、ここでは問わない）。
    assert set(by_id.values()) == {"1", "2"}, by_id
    # サブサイト 2 行は同じ順位を共有するので、順位ごとの行数は 2 と 1 になる。
    from collections import Counter

    assert sorted(Counter(by_id.values()).values()) == [1, 2], by_id

    # `rank_within_type` も相互作用の単位（サブサイトで増えない）。
    within = {item["interaction_id"]: item["rank_within_type"] for item in written}
    assert within["A57-Hydrophobic-c0-s0"] == within["A57-Hydrophobic-c0-s1"], within


def test_gc_counts_the_frames_not_just_the_run_ids(tmp_path: Path) -> None:
    """**退行テスト。40 フレームの軌道にフレーム 0 だけの記録で軌道を消せた。**

    レビュー指摘 [P1] `runner/retention.py:159`: run ID があるかだけを見ていた。
    記録だけでは「書き漏らし」と「接触が無かった」の区別が付かない（接触 0 の
    フレームも 1 行書く設計なので）。だから**解析した側が
    `frames_coverage.json` に宣言**し、`gc` が突き合わせる。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    paths = _with_artifacts(run_dir)
    exports = run_dir / "rows" / "r1" / "exports"

    # 40 フレーム解析したと宣言しつつ、記録は 1 フレームだけ。
    write_frames(exports / FRAMES_NAME, _frame_records("r1/pose_0/rep_0"))
    _coverage_for(run_dir, "r1/pose_0/rep_0", n_frames=40)  # 宣言 40 / 記録 1

    with pytest.raises(PostRunError, match="覆っていない"):
        collect_garbage(run_dir, "results")
    assert paths["trajectory"].exists(), "拒否したのに軌道を消している"

    # 宣言と一致すれば通る（偽の拒否をしない）。
    _coverage_for(run_dir, "r1/pose_0/rep_0", n_frames=1)
    collect_garbage(run_dir, "results")
    assert not paths["trajectory"].exists()


def test_gc_refuses_a_record_in_the_old_format(tmp_path: Path) -> None:
    """**原子対・幾何の列が無い古い記録では軌道を消さない。**

    レビュー指摘 [P1]: 「旧形式で原子対・幾何の列が足りない場合も通ります」。
    別のカットオフで再解析するには、どの原子対が何 Å だったかが要る。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    paths = _with_artifacts(run_dir)
    exports = run_dir / "rows" / "r1" / "exports"

    # 列を落とした記録（`protein_atoms` / `distance_a` が無い）。
    old = [
        {
            key: value
            for key, value in record.items()
            if key not in ("protein_atoms", "ligand_atoms", "distance_a", "angle_deg")
        }
        for record in _frame_records("r1/pose_0/rep_0")
    ]
    import csv as _csv

    path = exports / "frames.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = _csv.DictWriter(handle, fieldnames=list(old[0]))
        writer.writeheader()
        writer.writerows(old)
    _coverage_for(run_dir, "r1/pose_0/rep_0")

    with pytest.raises(PostRunError, match="列が足りない"):
        collect_garbage(run_dir, "results")
    assert paths["trajectory"].exists()

    # 現行形式なら通る。
    write_frames(exports / FRAMES_NAME, _frame_records("r1/pose_0/rep_0"))
    collect_garbage(run_dir, "results")
    assert not paths["trajectory"].exists()


def test_keep_analysis_preserves_a_failed_replica_that_made_progress(tmp_path: Path) -> None:
    """**退行テスト。進捗のある失敗レプリカの再開状態を消していた。**

    レビュー指摘 [P1] `runner/retention.py:172`: 完了レプリカと
    `failed, completed_ns=5` が同じ行にあると、`--keep analysis` が失敗
    レプリカの `state.xml.gz` を消した。再投入すると**「5 ns まで進んだ」
    という記録だけが残り、続ける先が無い**（100 ns なら数時間がやり直し）。
    """
    import json as _json

    from kagigata.runner.postrun import collect_garbage_for_rows

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=True)
    done = _with_artifacts(run_dir, state="done")

    failed = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_1"
    failed.mkdir(parents=True)
    keep_state = failed / "state.xml.gz"
    keep_state.write_bytes(b"x" * 1024)
    (failed / "job.json").write_text(
        _json.dumps({"state": "failed", "completed_ns": 5.0, "attempts": 2}), encoding="utf-8"
    )

    collect_garbage_for_rows(run_dir, "analysis", row_ids=["r1"])

    assert not done["checkpoint"].exists(), "完了したジョブのチェックポイントが残っている"
    assert keep_state.exists(), (
        "**進捗のある失敗レプリカの再開状態を消した**（記録上の進捗だけが残る）"
    )


def test_a_failed_replica_with_no_progress_is_cleaned(tmp_path: Path) -> None:
    """**1 フレームも進まずに落ちたジョブは掃除する。**

    `failed` を無条件に保護すると、空のチェックポイントまで残って
    `analysis` が何も空けなくなる。保護の根拠は「続けられる進捗がある」こと。
    """
    import json as _json

    from kagigata.runner.postrun import collect_garbage_for_rows

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=True)
    _with_artifacts(run_dir, state="done")

    failed = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_1"
    failed.mkdir(parents=True)
    state = failed / "state.xml.gz"
    state.write_bytes(b"x" * 1024)
    (failed / "job.json").write_text(
        _json.dumps({"state": "failed", "completed_ns": 0.0, "attempts": 3}), encoding="utf-8"
    )

    collect_garbage_for_rows(run_dir, "analysis", row_ids=["r1"])
    assert not state.exists(), "進捗の無い失敗ジョブのチェックポイントが残っている"


def test_gc_reports_a_progress_record_without_a_resume_point(tmp_path: Path) -> None:
    """**再開点と記録上の進捗の食い違いを名指しする。**

    `completed_ns > 0` と書いてあるのに `state.xml.gz` が無いジョブは、
    再投入しても続けられない。どちらが正しいか機械には決められないので、
    結果に出して再投入前に気付けるようにする。
    """
    import json as _json

    from kagigata.runner.postrun import collect_garbage

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=True)
    _with_artifacts(run_dir, state="done")
    broken = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_1"
    broken.mkdir(parents=True)
    (broken / "job.json").write_text(
        _json.dumps({"state": "interrupted", "completed_ns": 59.6, "job_id": "r1/pose_0/rep_1"}),
        encoding="utf-8",
    )

    result = collect_garbage(run_dir, "analysis", dry_run=True)
    assert any("state.xml.gz が無い" in problem for problem in result["resume_point_problems"]), (
        result["resume_point_problems"]
    )


def test_reanalysis_refuses_when_the_csv_points_at_another_pdb(tmp_path: Path) -> None:
    """**退行テスト。CSV の参照先を別の PDB に変えると素通りしていた。**

    レビュー指摘 [P1] `runner/postrun.py:376`: 実行後に CSV の参照先を
    12 Å 平行移動した別の PDB に変えると、manifest の入力 SHA と違うのに
    **旧軌道と新しい参照先が出力処理へ渡った**。`check_reference_unchanged`
    は pose の provenance に記録した**古いパス**を見るので、CSV が別の
    ファイルを指すように変わった場合は捕まえられなかった。
    """
    pytest.importorskip("prolif")
    from kagigata.runner.postrun import reanalyze

    _directory, row_id = _synthetic_run(tmp_path / "out")
    reanalyze(tmp_path / "out")  # まずは通ること

    # 12 Å 平行移動した別の PDB を作り、CSV の参照先をそちらへ変える。
    original = (tmp_path / "reference.pdb").read_text(encoding="utf-8")
    moved_lines = []
    for line in original.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x = float(line[30:38]) + 12.0
            line = f"{line[:30]}{x:8.3f}{line[38:]}"
        moved_lines.append(line)
    other = tmp_path / "moved.pdb"
    other.write_text("\n".join(moved_lines) + "\n", encoding="utf-8")

    csv_path = tmp_path / "out" / "in.csv"
    csv_path.write_text(
        f"ID,PDB,LIGAND_CHAINS,RECEPTOR_CHAINS\n{row_id},{other},B,A\n", encoding="utf-8"
    )

    with pytest.raises(PostRunError, match="中身が変わっている"):
        reanalyze(tmp_path / "out")


def test_a_system_prepared_at_another_ph_is_not_reused(tmp_path: Path) -> None:
    """**退行テスト。pH 7.4 で調製した系が pH 5.0 指定で再利用された。**

    レビュー指摘 [P1]: プロトン化は**結果ではなく仮定**であり、His の誤りは
    Donor と Acceptor を反転させる（`config/blocks.py` の `prep.ph` の説明）。
    設定を変えたのに古い系を使い回すと、**設定したつもりの条件で計算して
    いない**。
    """
    from kagigata.config import Config
    from kagigata.prep.reference import ReferenceChanged, check_prep_conditions_unchanged

    # **実際に保存される形**（`system.json`）で渡す。レビュー指摘 [P1]:
    # 呼び出し側が階層を崩していたので、照合側が鍵を見つけられず
    # 黙って読み飛ばしていた。
    # `mode` と `has_membrane` も実際に保存される（`prep/system.py`）。水系と
    # 膜系では持っている鍵が違うので、種別は他の条件より先に照合される。
    # 力場・HMR・温度・配位子力場も実際に保存される（系の物理を決めるので
    # すべて照合する。`test_the_system_physics_must_match_before_a_system_is_reused`）。
    meta = {
        "n_atoms": 11535,
        "has_membrane": False,
        "prep": {
            "ph": 7.4,
            "keep_waters": False,
            # **整形の閾値も系の中身を決める。** 鎖を分ける場所と切断端の処置
            # （中性キャップか荷電末端か）が変わるので、原子数も電荷も違う系になる。
            "conditioning": {"thresholds": {"chain_break_a": 2.0, "cap_breaks_within_a": 10.0}},
        },
        "provenance": {
            "forcefields": ["amber14-all.xml", "amber14/tip3p.xml"],
            "ligand_forcefield": "なし",
            "solvation": {"mode": "water", "padding_a": 10.0, "salt_molar": 0.15},
            "hmr_solute_only": True,
            "temperature_k": 300.0,
        },
    }
    stored = meta["prep"]
    # 同じ条件なら通る。
    check_prep_conditions_unchanged(None, Config(), row_id="p1", meta=meta)

    with pytest.raises(ReferenceChanged, match=r"prep\.ph") as caught:
        check_prep_conditions_unchanged(
            None,
            Config(prep={"ph": 5.0}),  # type: ignore[arg-type]
            row_id="p1",
            meta=meta,
        )
    assert "p1" in str(caught.value)

    # 結晶水の扱いも条件（軌道の中身が変わる）。
    with pytest.raises(ReferenceChanged, match="keep_waters"):
        check_prep_conditions_unchanged(
            None,
            Config(prep={"keep_waters": True}),  # type: ignore[arg-type]
            row_id="p1",
            meta=meta,
        )

    # **条件の記録が無い古い系は拒否する。** レビュー指摘 [P1]（4 巡目）:
    # 旧 `system.json` に `prep` が無い場合、pH を変えても受理されていた。
    # 「確認できなければ再調製してください」が完了条件なので、確認できない
    # ことを理由に止める。
    with pytest.raises(ReferenceChanged, match="記録が無い"):
        check_prep_conditions_unchanged(
            None,
            Config(prep={"ph": 5.0}),  # type: ignore[arg-type]
            row_id="p1",
        )

    # **塩濃度も照合する。** 0.15 M で溶媒化した系に 0.50 M を指定しても
    # 再利用されていた（静電遮蔽が変わるので塩橋の寿命に効く）。
    # 保存先は `provenance.solvation.salt_molar` で、1 段浅く渡すと
    # 照合側が鍵を見つけられず黙って読み飛ばす（レビュー指摘 [P1]）。
    with pytest.raises(ReferenceChanged, match="salt_molar"):
        check_prep_conditions_unchanged(
            None,
            Config(md={"salt_molar": 0.50}),  # type: ignore[arg-type]
            row_id="p1",
            meta=meta,
        )
    with pytest.raises(ReferenceChanged, match="padding_a"):
        check_prep_conditions_unchanged(
            None,
            Config(md={"padding_a": 12.0}),  # type: ignore[arg-type]
            row_id="p1",
            meta=meta,
        )
    _ = stored


def test_old_records_without_modes_mark_cooccurrence_unverified(tmp_path: Path) -> None:
    """**記録にモードが無いときは「共起を確かめていない」と言う。**

    レビュー指摘 [P1]: 「フレーム記録が欠損・破損した場合は共起を未検証と
    明示してください」。`binding_mode_id` 列より前に作られた run では
    ポーズに絞れない。**黙って全ポーズの記録で照合すると流用**になり、
    **黙って空にすると点が全部消える**。どちらでもなく明示する。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames
    from kagigata.runner.postrun import report

    rows = [
        _row(
            ID="r1",
            rank="1",
            binding_mode_id="pose_0",
            protein_resseq="189",
            interaction_type="HBDonor",
            ligand_feature_id="c0",
            pharmacophore_type="Donor",
            point_from_fdef="True",
            x="1.0",
            y="0.0",
            z="0.0",
        )
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)
    # モードを持たない古い形式の記録。
    old = [
        {key: value for key, value in record.items() if key != "binding_mode_id"}
        for record in _frame_records("r1/pose_0/rep_0", rows=rows)
    ]
    write_frames(run_dir / "rows" / "r1" / "exports" / FRAMES_NAME, old)

    result = report(run_dir, query=True, top_k=4)
    entry = result["rows"][0]["query"]
    assert entry["n_points"] == 1, "点が黙って消えている"
    assert entry["per_mode"][0]["cooccurrence_verified"] is False, (
        "共起を確かめていないのに確かめたと言っている"
    )


def test_current_records_mark_cooccurrence_verified(tmp_path: Path) -> None:
    """現行の記録なら「確かめた」と出ること（偽の未検証にしない）。"""
    from kagigata.runner.postrun import report

    rows = [
        _row(
            ID="r1",
            rank="1",
            binding_mode_id="pose_0",
            protein_resseq="189",
            interaction_type="HBDonor",
            ligand_feature_id="c0",
            pharmacophore_type="Donor",
            point_from_fdef="True",
            x="1.0",
            y="0.0",
            z="0.0",
        )
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=True)
    result = report(run_dir, query=True, top_k=4)
    entry = result["rows"][0]["query"]
    assert entry["per_mode"][0]["cooccurrence_verified"] is True
    assert entry["n_points"] == 1


def test_gc_refuses_a_renamed_segment_because_the_order_changes(tmp_path: Path) -> None:
    """**退行テスト。改名を内容一致だけで受け入れ、連結の順が入れ替わった。**

    レビュー指摘 [P1]: 解析は `sorted(job_dir.glob("traj.*.xtc"))` で
    **名前順に論理連結**する。20 フレームずつの `traj.000.xtc` と
    `traj.001.xtc` を解析したあと `.000` を `.002` に改名すると、名前順では
    `001, 002` になり**前後が入れ替わる**。記録のフレーム k はもう現物の
    フレーム k ではない（レビューの実測: 先頭フレームの同じ原子対が
    記録 6.95 Å に対し現物 14.96 Å）。それでも両方消えていた。

    ハッシュが一致すれば改名を受け入れていたのが原因。セグメントは追記しない
    設計で名前が変わる正当な経路は無いので、**相対パス・内容・並びが記録と
    同一のときだけ**消す。
    """
    from kagigata.io.frames import (
        COVERAGE_NAME,
        FRAMES_NAME,
        segment_identity,
        write_coverage,
        write_frames,
    )

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    job = run_dir / "rows" / "r1" / "md" / "pose_0" / "rep_0"
    job.mkdir(parents=True)
    (job / "job.json").write_text(
        json.dumps({"state": "done", "completed_ns": 100.0}), encoding="utf-8"
    )
    # セグメントごとに違う内容（順が変わったことが測れるように）。
    first, second = job / "traj.000.xtc", job / "traj.001.xtc"
    first.write_bytes(b"A" * 2048)
    second.write_bytes(b"B" * 2048)
    row_dir = run_dir / "rows" / "r1"
    write_frames(row_dir / "exports" / FRAMES_NAME, _frame_records("r1/pose_0/rep_0"))
    write_coverage(
        row_dir / "exports" / COVERAGE_NAME,
        {"r1/pose_0/rep_0": 1},
        {"r1/pose_0/rep_0": [segment_identity(first, row_dir), segment_identity(second, row_dir)]},
    )

    # 記録どおりなら消せる、を先に確かめる（偽の拒否をしない）。
    import shutil

    keep = tmp_path / "keep"
    shutil.copytree(run_dir, keep)
    collect_garbage(keep, "results")
    assert not (keep / "rows/r1/md/pose_0/rep_0/traj.000.xtc").exists()

    # `.000` を `.002` に改名 → 名前順で前後が入れ替わる。
    renamed = job / "traj.002.xtc"
    first.rename(renamed)
    with pytest.raises(PostRunError, match="解析したセグメントと違う"):
        collect_garbage(run_dir, "results")
    assert renamed.exists() and second.exists(), "拒否したのに軌道を消している"


def test_gc_keeps_a_quarantined_attempt_that_no_analysis_covers(tmp_path: Path) -> None:
    """**退避した旧試行は消さない**（どの解析記録も覆っていない）。

    `--force-rerun` は旧試行を `previous.<n>/` へ退避する。解析はジョブ
    ディレクトリ直下だけを連結するので、退避分は解析されていない。
    `results` の前提は「統計は parquet から再計算できる」だが、退避分の
    parquet は無いので前提が成り立たない。

    同時に、**退避分があるだけで正当な掃除が止まらない**ことも固定する
    （記録どおりの現物は消える）。
    """
    run_dir = _run_dir(tmp_path, SAMPLE)
    paths = _with_artifacts(run_dir)
    quarantined = paths["trajectory"].parent / "previous.0" / "traj.000.xtc"
    quarantined.parent.mkdir()
    quarantined.write_bytes(b"old" * 64)

    collect_garbage(run_dir, "results")
    assert not paths["trajectory"].exists(), "記録どおりの軌道は消えるべき"
    assert quarantined.exists(), "解析していない退避分を消している"


def test_every_system_setting_is_either_checked_or_excused() -> None:
    """**照合表が腐らないようにする。**

    レビューで 2 度続けて「表に足し忘れた設定」で同じ壊れ方をした
    （塩濃度・パディング、そのあと脂質力場・HMR）。だから足し忘れを
    機械に捕まえさせる。

    `prep/system.py`・`prep/membrane.py`・`prep/conditioning.py` が読む設定は、
    **照合する**か、`NOT_SYSTEM_SETTINGS` に理由付きで載っているか、
    力場の一覧で照合されるか（`COVERED_BY_FORCEFIELDS`）のどれかでなければ
    ならない。新しい設定が系に入るようになったら、このテストが落ちる。
    """
    import re
    from pathlib import Path as _Path

    from kagigata.prep.reference import (
        COVERED_BY_FORCEFIELDS,
        MEMBRANE_CONDITIONS,
        NOT_SYSTEM_SETTINGS,
        SYSTEM_CONDITIONS,
        WATER_CONDITIONS,
    )

    root = _Path(__file__).resolve().parents[2] / "src" / "kagigata" / "prep"
    used: set[str] = set()
    # **`conditioning.py` も入れる。** 入力を整形する段で読む設定（鎖を分ける
    # 閾値・切断端をキャップにする距離）は、系の原子数と電荷を変える。
    for name in ("system.py", "membrane.py", "conditioning.py"):
        source = (root / name).read_text(encoding="utf-8")
        used |= {
            f"{block}.{field}"
            for block, field in re.findall(r"config\.([a-z_]+)\.([a-z_]+)", source)
        }
    # 系を決めないもの（乱数の種、バックエンドの選択）は設定の読み取りではあるが
    # 組成にも物理にも入らない。表に載せる代わりにここで明示する。
    used -= {"md.backend"}

    checked = {
        dotted for _, dotted, _ in SYSTEM_CONDITIONS + WATER_CONDITIONS + MEMBRANE_CONDITIONS
    }
    excused = set(NOT_SYSTEM_SETTINGS) | set(COVERED_BY_FORCEFIELDS)
    unhandled = sorted(used - checked - excused)
    assert not unhandled, (
        f"系を組むときに読む設定 {unhandled} が照合表にも除外理由にも無い。"
        "系を使い回すときに黙って無視されるので、"
        "`SYSTEM_CONDITIONS` に足すか `NOT_SYSTEM_SETTINGS` に理由を書くこと"
    )
    # 逆向きも見る: 表にあるのに誰も読まない設定は、名前が変わった跡である。
    stale = sorted(checked - used)
    assert not stale, f"照合表の {stale} は系を組むときに読まれていない（名前が変わった？）"


def test_the_system_physics_must_match_before_a_system_is_reused() -> None:
    """**退行テスト。力場・HMR・温度・配向を照合していなかった。**

    レビュー指摘 [P1]: 膜の脂質力場を Lipid21 から Lipid17 に変えても
    Lipid21 の系が再利用され、水系で HMR を無効にしても**溶質水素は 4.0 amu
    のまま**だった（同じ設定で新規調製すると 1.008 amu）。一般化して測ると
    **温度・配位子力場・膜の配向**も同じように漏れていた。

    `meta` は実際に OpenMM で組んだ来歴の形そのまま
    （`provenance.forcefields` / `hmr_solute_only` / `temperature_k`）。
    """
    from kagigata.config import Config
    from kagigata.prep.reference import ReferenceChanged, check_prep_conditions_unchanged

    water = {
        "n_atoms": 5887,
        "has_membrane": False,
        "prep": {
            "ph": 7.4,
            "keep_waters": False,
            # **整形の閾値も系の中身を決める。** 鎖を分ける場所と切断端の処置
            # （中性キャップか荷電末端か）が変わるので、原子数も電荷も違う系になる。
            "conditioning": {"thresholds": {"chain_break_a": 2.0, "cap_breaks_within_a": 10.0}},
        },
        "provenance": {
            "forcefields": ["amber14-all.xml", "amber14/tip3p.xml"],
            # **既定で組んだ系にする。** 既定と違う値を置くと、下の反例のうち
            # 配位子力場を指定しないものが**この照合で先に落ちて**、見たい条件
            # （脂質力場・配向）を検めないまま通ってしまう。
            "ligand_forcefield": "openff",
            "solvation": {"mode": "water", "padding_a": 10.0, "salt_molar": 0.15},
            "hmr_solute_only": True,
            "temperature_k": 300.0,
        },
    }
    membrane_settings = {
        "enabled": True,
        "lipid_forcefield": "amber19/lipid21.xml",
        "orientation": "auto",
    }
    membrane = {
        "n_atoms": 90000,
        "has_membrane": True,
        "prep": {
            "ph": 7.4,
            "keep_waters": False,
            # **整形の閾値も系の中身を決める。** 鎖を分ける場所と切断端の処置
            # （中性キャップか荷電末端か）が変わるので、原子数も電荷も違う系になる。
            "conditioning": {"thresholds": {"chain_break_a": 2.0, "cap_breaks_within_a": 10.0}},
        },
        "provenance": {
            "forcefields": [
                "amber14/protein.ff14SB.xml",
                "amber14/tip3p.xml",
                "amber19/lipid21.xml",
            ],
            "ligand_forcefield": "openff",
            "solvation": {
                "mode": "membrane",
                "lipid": "POPC",
                "padding_nm": 1.5,
                "salt_molar": 0.15,
                "orientation": {"orientation": "auto"},
            },
            "hmr_solute_only": True,
            "temperature_k": 300.0,
        },
    }

    # 同じ設定なら通る（偽の拒否をしない）。
    check_prep_conditions_unchanged(None, Config(), row_id="p1", meta=water)
    check_prep_conditions_unchanged(
        None,
        Config(membrane=membrane_settings, md={"backend": "openmm"}),
        row_id="p1",
        meta=membrane,
    )

    for pattern, config, meta in [
        ("hmr_solute_only", Config(md={"hmr_solute_only": False, "timestep_fs": 2.0}), water),
        ("temperature_k", Config(md={"temperature_k": 310.0}), water),
        ("ligand_forcefield", Config(prep={"ligand_forcefield": "gaff2"}), water),
        (
            "力場",
            Config(
                membrane=membrane_settings | {"lipid_forcefield": "amber14/lipid17.xml"},
                md={"backend": "openmm"},
            ),
            membrane,
        ),
        (
            "orientation",
            Config(membrane=membrane_settings | {"orientation": "input"}, md={"backend": "openmm"}),
            membrane,
        ),
    ]:
        with pytest.raises(ReferenceChanged, match=pattern):
            check_prep_conditions_unchanged(None, config, row_id="p1", meta=meta)

    # **配位子の無い系（PPI）は「なし」が残る。** 既定の `openff` と素朴に
    # 比べると、PPI の系が一切再利用できなくなるので照合しない。
    ppi = dict(water)
    ppi["provenance"] = dict(water["provenance"], ligand_forcefield="なし")
    check_prep_conditions_unchanged(None, Config(), row_id="p1", meta=ppi)


def test_gc_keeps_the_trajectory_when_a_frame_number_is_missing(tmp_path: Path) -> None:
    """**退行テスト。欠番のある記録で GC が元軌道を消した。**

    レビュー指摘 [P1]（10 巡目）: 5 フレームの軌道に対して記録が
    `[0,1,3,4,5]`（2 番が欠けて 5 番が入っている）でも `gc --level results` が
    XTC と状態を消した。そのあと再投入すると完了判定が 2 番の欠落を認識して
    全長を計算し直すが、**元の軌道の 2 番はもう回収できない**。

    完了判定と同じ「`0..n-1` の全包含」を GC でも要求する。
    """
    from kagigata.io.frames import FRAMES_NAME, write_frames

    def build(name: str, frames: list[int]) -> tuple[Path, dict[str, Path]]:
        run_dir = _run_dir(tmp_path / name, SAMPLE, with_frames=False)
        paths = _with_artifacts(run_dir, n_frames=5)
        write_frames(
            run_dir / "rows" / "r1" / "exports" / FRAMES_NAME,
            [
                record
                for frame in frames
                for record in _frame_records("r1/pose_0/rep_0", rows=SAMPLE[:1])
                if (record.update({"frame": frame}) or True)
            ],
        )
        return run_dir, paths

    # 欠番あり → 拒否（軌道が残る）。
    run_dir, paths = build("gap", [0, 1, 3, 4, 5])
    with pytest.raises(PostRunError, match="覆っていない"):
        collect_garbage(run_dir, "results")
    assert paths["trajectory"].exists(), "欠番のある記録で軌道を消している"

    # 0〜4 が揃っていれば消せる（偽の拒否をしない）。
    run_dir, paths = build("ok", [0, 1, 2, 3, 4])
    collect_garbage(run_dir, "results")
    assert not paths["trajectory"].exists()


def test_reranking_gives_a_candidate_its_parents_rank_and_score(tmp_path: Path) -> None:
    """**退行テスト。再順位付けが候補に独立の順位を振っていた。**

    レビュー指摘 [P2]。候補の行（同じ部位の別の座標定義・観測していない族）は
    初回の順位付けで**主の行の順位とスコアを受け継ぐ**。ところが `kagigata rank`
    は CSV だけを見るので、候補を自分の `interaction_id` と占有率 0 で採番して
    いた。実測 — メチルアンモニウムで H 結合だけを観測した CSV は初回出力で
    Donor と同じ N 上の未観測 `PosN` がともに 1 位・0.948671 なのに、設定を
    変えずに `kagigata rank` を掛けると **`PosN` だけ 2 位・0.098671** になった。

    親は `candidate_of` 列で引く。**重みを変えたときも親の新しい値に追従する。**
    """
    parent = _row(
        ID="r1",
        tier="core",
        rank="1",
        score="0.9",
        interaction_id="A4-HBDonor-c1-s0",
        interaction_type="HBDonor",
        pharmacophore_type="Donor",
        point_definition="SingleAtomDonor",
        protein_chain="A",
        protein_resseq="4",
        protein_resname="GLU",
        ligand_feature_id="c1",
        occupancy="1.0",
        occupancy_ci95_lo="0.9",
        reproducibility="1.0",
        n_runs_observed="1",
        frame_verdict="GREEN",
        md_ns_per_run="100",
        mean_lifetime_ns="50",
        geom_quality="0.8",
        rmsf="0.5",
        reference_pdb="ref.pdb",
        x="1.0",
        y="2.0",
        z="3.0",
        point_from_fdef="True",
    )
    candidate = _row(
        ID="r1",
        tier="marginal",
        rank="1",
        score="0.9",
        interaction_id="A4-Cationic-c1-PosIonizable.PosN-s0",
        interaction_type="Cationic",
        pharmacophore_type="PosIonizable",
        point_definition="PosN",
        candidate_of="A4-HBDonor-c1",
        flags="candidate_not_observed",
        protein_chain="A",
        protein_resseq="4",
        protein_resname="GLU",
        ligand_feature_id="c1",
        occupancy="0.0",
        reproducibility="0.0",
        n_runs_observed="0",
        frame_verdict="GREEN",
        md_ns_per_run="100",
        mean_lifetime_ns="0",
        geom_quality="0.0",
        rmsf="0.5",
        reference_pdb="ref.pdb",
        x="1.0",
        y="2.0",
        z="3.0",
        point_from_fdef="True",
    )
    run_dir = _run_dir(tmp_path, [parent, candidate])

    def reranked(config: Config) -> dict[str, dict[str, Any]]:
        rerank(run_dir, config)
        return {
            str(row["interaction_id"]): row for row in read_rows(find_rows(run_dir)[0].csv_path)
        }

    rows = reranked(Config())
    assert len(rows) == 2, "行が消えている"
    # **行順も変えない。** 候補は親の直後（実測: 末尾にまとめていたので、
    # `kagigata rank` を掛けるだけで膜 run の候補 52 行が全部末尾に動いた）。
    order = [str(row["interaction_id"]) for row in read_rows(find_rows(run_dir)[0].csv_path)]
    assert order == ["A4-HBDonor-c1-s0", "A4-Cationic-c1-PosIonizable.PosN-s0"], order
    child = rows["A4-Cationic-c1-PosIonizable.PosN-s0"]
    adult = rows["A4-HBDonor-c1-s0"]
    assert child["rank"] == adult["rank"] == "1", (child["rank"], adult["rank"])
    assert child["score"] == adult["score"], (child["score"], adult["score"])
    # **ティアは候補自身の占有率で決める**（観測 0 を `core` にしてはいけない）。
    assert adult["tier"] == "core", adult["tier"]
    assert child["tier"] == "marginal", child["tier"]

    # **重みを変えたら、候補は親の新しいスコアに追従する。**
    heavy = Config(
        ranking={  # type: ignore[arg-type]
            "w_occupancy": 0.1,
            "w_reproducibility": 0.0,
            "w_persistence": 0.0,
            "w_geometry": 0.9,
            "w_precision": 0.0,
        }
    )
    rows = reranked(heavy)
    child = rows["A4-Cationic-c1-PosIonizable.PosN-s0"]
    adult = rows["A4-HBDonor-c1-s0"]
    assert child["score"] == adult["score"], (child["score"], adult["score"])
    assert child["rank"] == adult["rank"], (child["rank"], adult["rank"])


def _donor_pair(mode: str, occupancy: str, repro: str) -> list[dict[str, Any]]:
    """1 ポーズぶんの (実測の Donor, 同じ N の未観測 PosN)。親 ID はポーズ共通。"""
    common: dict[str, Any] = {
        "ID": "r1",
        "protein_chain": "A",
        "protein_resseq": "5",
        "protein_resname": "GLN",
        "ligand_feature_id": "c1",
        "binding_mode_id": mode,
        "frame_verdict": "GREEN",
        "md_ns_per_run": "100",
        "mean_lifetime_ns": "50",
        "geom_quality": "0.8",
        "rmsf": "0.5",
        "reference_pdb": "ref.pdb",
        "x": "1.0",
        "y": "2.0",
        "z": "3.0",
        "point_from_fdef": "True",
        "n_runs_observed": "1",
    }
    return [
        _row(
            tier="core",
            rank="1",
            score="0",
            interaction_id="A5-HBDonor-c1-s0",
            interaction_type="HBDonor",
            pharmacophore_type="Donor",
            point_definition="SingleAtomDonor",
            occupancy=occupancy,
            occupancy_ci95_lo=occupancy,
            reproducibility=repro,
            **common,
        ),
        _row(
            tier="marginal",
            rank="1",
            score="0",
            interaction_id="A5-Cationic-c1-PosIonizable.PosN.N1-s0",
            interaction_type="Cationic",
            pharmacophore_type="PosIonizable",
            point_definition="PosN",
            candidate_of="A5-HBDonor-c1",
            flags="candidate_not_observed",
            occupancy="0.0",
            reproducibility="0.0",
            **common,
        ),
    ]


def test_a_candidate_takes_its_own_poses_parent(tmp_path: Path) -> None:
    """**退行テスト。候補が別のポーズのスコアを引き継いでいた。**

    レビュー指摘 [P2]。親の ID（`A5-HBDonor-c1`）はポーズ間で共通なので、
    鍵にポーズを含めないと取り違える。実測 — 同じ GLN5 への H 結合が pose_0 で
    2/2・pose_1 で 1/2 フレームの入力で、初回は各ポーズの Donor と未観測 PosN が
    0.948671 / 0.725 で揃うのに、設定を変えずに `kagigata rank` を掛けると
    **pose_1 の PosN だけが pose_0 の 0.948671** になった。
    """
    rows = _donor_pair("pose_0", "1.0", "1.0") + _donor_pair("pose_1", "0.5", "0.5")
    run_dir = _run_dir(tmp_path, rows)
    rerank(run_dir, Config())
    by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for row in read_rows(find_rows(run_dir)[0].csv_path):
        by_mode.setdefault(str(row["binding_mode_id"]), {})[str(row["pharmacophore_type"])] = row

    for mode, found in by_mode.items():
        assert found["Donor"]["score"] == found["PosIonizable"]["score"], (
            f"{mode}: 候補が別のポーズのスコアを引き継いでいる "
            f"（{found['PosIonizable']['score']} / 親 {found['Donor']['score']}）"
        )
    # 2 つのポーズは違うスコアを持つ（取り違えていたら同じ値になる）。
    assert by_mode["pose_0"]["Donor"]["score"] != by_mode["pose_1"]["Donor"]["score"]


def test_an_old_artifact_without_the_parent_column_is_not_renumbered(tmp_path: Path) -> None:
    """**退行テスト。親の列が無い旧版の候補に独立順位を振り、版だけ上げていた。**

    レビュー指摘 [P2]。解析版 30 の CSV（`candidate_of` 列が空）を最新の
    `kagigata rank` に渡すと、同じ設定でも **Donor は 1 位・0.948671、同じ N の
    未観測 PosN は 2 位・0.098671** になり、さらに書き戻しでヘッダが
    `analysis_version=31` になった（軌道を再解析していないのに新版の解析済みに
    見える）。

    部位に実測の行が 1 つだけなら親は一意に決まるので、その順位を使う。
    **どちらにしても解析版は上げない。**
    """
    rows = _donor_pair("pose_0", "1.0", "1.0")
    for row in rows:
        row["candidate_of"] = ""
    run_dir = _run_dir(tmp_path, rows)
    csv_path = find_rows(run_dir)[0].csv_path
    # 版 30 として書き直す（`_run_dir` は現在の版で書く）。
    write_csv(csv_path, rows, analysis_version="30")
    assert read_analysis_version(csv_path) == "30"

    rerank(run_dir, Config())
    written = {str(row["pharmacophore_type"]): row for row in read_rows(csv_path)}
    assert written["PosIonizable"]["rank"] == written["Donor"]["rank"] == "1", written
    assert written["PosIonizable"]["score"] == written["Donor"]["score"], written
    # **解析版は上げない。** 軌道を触っていない。
    assert read_analysis_version(csv_path) == "30", "再順位付けで解析版が変わった"


def test_an_old_artifact_with_an_ambiguous_parent_is_left_alone(tmp_path: Path) -> None:
    """親を一意に復元できない旧版の CSV は**書き換えず、理由を言う**。

    レビュー指摘 [P2] の後半。独立順位を振るくらいなら触らないほうがよい
    （観測していない候補が実測の行として並ぶ）。
    """
    rows = _donor_pair("pose_0", "1.0", "1.0")
    other = dict(rows[0])
    other["interaction_id"] = "A5-Hydrophobic-c1-s0"
    other["interaction_type"] = "Hydrophobic"
    other["pharmacophore_type"] = "Hydrophobe"
    rows.append(other)
    for row in rows:
        row["candidate_of"] = ""
    run_dir = _run_dir(tmp_path, rows)
    csv_path = find_rows(run_dir)[0].csv_path
    write_csv(csv_path, rows, analysis_version="30")
    before = csv_path.read_text(encoding="utf-8")

    report = rerank(run_dir, Config())
    assert csv_path.read_text(encoding="utf-8") == before, "触らないはずの CSV を書き換えた"
    skipped = report["skipped_rows"]
    assert skipped and skipped[0]["reason"] == "candidate_parent_unknown", skipped
    assert "reanalyze" in skipped[0]["hint"], skipped


# --------------------------------------------------------------------------
# 視覚出力を既存の run に後付けする（`report --viewer` / `--lignetwork`）
# --------------------------------------------------------------------------
def test_report_adds_the_viewer_to_an_existing_run(tmp_path: Path) -> None:
    """**既存の run に後から足せること。** 軌道も解析もやり直さない。

    映す構造を「入力座標系に既にあるファイル」に限ってあるのはこのためで、
    MD の代表フレームを使う設計にすると、ここで軌道を読み直すことになっていた。
    """
    from kagigata.runner.postrun import report

    reference = tmp_path / "reference.pdb"
    reference.write_text(
        "ATOM      1  N   LEU A  57      0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  LEU A  57      1.000   0.000   0.000  1.00  0.00           C\nEND\n",
        encoding="utf-8",
    )
    # **鎖を入れる。** 本番の行は必ず埋まっている（`rows_for` が束から取る）。
    # 鎖の無い行を参照 PDB の鎖つき残基に当てるのは推測なので、こちらは
    # 「参照に無い残基」として記録する（下のテストがその側を見る）。
    rows = [
        _row(
            ID="r1",
            protein_chain="A",
            protein_resseq="57",
            protein_resname="LEU",
            reference_pdb=str(reference),
            # **座標を入れる。** ビューアは描ける点の相手残基だけを棒にする
            # （見えない点の残基に棒を出すと、何の棒か分からない）。
            x="1.0",
            y="0.0",
            z="0.0",
        )
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)

    result = report(run_dir, viewer=True)

    exports = run_dir / "rows" / "r1" / "exports"
    # **ファイル 1 つで完結する。** 複製したディレクトリも隣のファイルも作らない。
    assert (exports / "pharmacophores.html").exists()
    assert not (exports / "viewer").exists()
    entry = result["rows"][0]
    assert entry["viewer"]["path"].endswith("pharmacophores.html")
    assert entry["viewer"]["reference"]["embedded"] is True
    # 残基が参照 PDB の原子番号に解けている（3D で棒を出す選択に使う）。
    assert entry["viewer"]["n_residues"] == 1
    assert not entry["viewer"]["residues_not_in_reference"]
    assert result["csv_only"] is False


def test_report_without_the_flags_writes_nothing_new(tmp_path: Path) -> None:
    """フラグが無ければ視覚出力は書かない（既存の `--pymol` / `--query` と同じ形）。"""
    from kagigata.runner.postrun import report

    run_dir = _run_dir(tmp_path, SAMPLE, with_frames=False)
    result = report(run_dir)

    exports = run_dir / "rows" / "r1" / "exports"
    assert not (exports / "pharmacophores.html").exists()
    assert result["csv_only"] is True


def test_report_says_why_ppi_has_no_2d_diagram(tmp_path: Path) -> None:
    """**PPI で 2D 図を頼まれたら、出ない理由を返す。** 黙って無視しない。"""
    from kagigata.runner.postrun import report

    rows = [_row(ID="r1", source_mode="ppi")]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)
    result = report(run_dir, lignetwork=True)

    entry = result["rows"][0]
    assert entry["lignetwork"] == {}
    assert "低分子だけ" in entry["lignetwork_note"]
    assert not list((run_dir / "rows" / "r1" / "exports").glob("lignetwork.*.html"))


def test_report_finds_the_ligand_sdf_without_the_pose_spec(tmp_path: Path) -> None:
    """**`pose.json` を読まずに `ligand.sdf` を見つける。**

    `report` は出力 CSV だけで動ける経路にしてある（系の記録が掃除されていても
    視覚出力は書ける）。だから SDF はディレクトリの形から拾う。
    """
    pytest.importorskip("rdkit")
    from kagigata.runner.viewer import discover_ligand_sdfs

    row_dir = tmp_path / "rows" / "r1"
    for pose in (0, 2):
        system = row_dir / "md" / f"pose_{pose}" / "system"
        system.mkdir(parents=True)
        (system / "ligand.sdf").write_text("placeholder", encoding="utf-8")
    # ポーズでないディレクトリは拾わない。
    (row_dir / "md" / "receptor.pdbqt").write_text("x", encoding="utf-8")

    found = discover_ligand_sdfs(row_dir)
    assert sorted(found) == ["pose_0", "pose_2"]
    assert found["pose_0"].name == "ligand.sdf"


def test_a_blank_chain_uses_the_same_rule_as_the_analysis(tmp_path: Path) -> None:
    """**空の鎖 ID は解析と同じ規則で `A` にする。**

    レビュー指摘 [P2]: `frame/inputframe.atom_identities_of_pdb` は
    `line[21:22].strip() or "A"` で空欄を `A` にする。ビューア側が生の桁を使って
    いたので、鎖欄が空の単鎖 PDB では**解析側が `ASP113.A`、ビューアが `ASP113`**
    になり、同じファイルを渡したのに「参照 PDB に無い残基」として棒が出なかった。

    **これは推測ではなく、解析が既に採っている規則の共有である。**（以前この
    テストは「鎖の無い行を当てない」と書いていたが、当てないことで食い違いが
    起きていた。規則を 1 つにするほうが正しい。）
    """
    from kagigata.runner.postrun import report

    reference = tmp_path / "reference.pdb"
    # **22 桁目（鎖）を空にする。** これがレビューの再現条件（単鎖 PDB）。
    reference.write_text(
        "ATOM      1  N   LEU    57      0.000   0.000   0.000  1.00  0.00           N\nEND\n",
        encoding="utf-8",
    )
    assert reference.read_text(encoding="utf-8").splitlines()[0][21] == " "
    rows = [
        _row(
            ID="r1",
            # 解析はここに `A` を入れる（空欄を `A` に正規化しているので）。
            protein_chain="A",
            protein_resseq="57",
            protein_resname="LEU",
            reference_pdb=str(reference),
            x="1.0",
            y="0.0",
            z="0.0",
        )
    ]
    run_dir = _run_dir(tmp_path, rows, with_frames=False)

    entry = report(run_dir, viewer=True)["rows"][0]
    # 鎖欄が空の PDB も、行の `A` と同じ `LEU57.A` に揃う（棒が出る）。
    assert entry["viewer"]["residues_not_in_reference"] == []
    assert entry["viewer"]["n_residues"] == 1


def test_md_reanalysis_enumerates_the_replicas_the_row_recorded(tmp_path: Path) -> None:
    """**軌道の列挙にも行ごとの設定を使うこと**（レビュー指摘 4 巡目 [P1]）。

    `REPLICAS` を CSV で上書きしていない行では、`md_jobs_of` が
    `config.md.replicas` で**保存軌道の探索本数**を決める。採点と来歴を行ごとの
    設定にしたのに列挙だけ run の設定のままだったので、別の行の実行で共有設定が
    1 本になっていると、**2 本とも完了済みの行を再解析しても 2 本目を黙って
    除外していた**（実測で取り込んだ本数 2 → 1、特徴表 153 → 114 行。来歴は
    `config.md.replicas=2` なのに `qc.n_runs_analyzed=1`）。
    """
    import shutil

    pytest.importorskip("prolif")
    from kagigata.runner.md_job import MDJob
    from kagigata.runner.postrun import reanalyze
    from kagigata.runner.supervisor import JobState

    out = tmp_path / "out"
    directory, row_id = _synthetic_run(out)

    # **2 本目の完了済みレプリカを置く。** 軌道は 1 本目と同じファイルでよい
    # （ここで見たいのは「何本取り込んだか」である）。
    first = directory.md_dir(row_id, 0, 0)
    second = directory.md_dir(row_id, 0, 1)
    second.mkdir(parents=True, exist_ok=True)
    for name in ("subset_topology.pdb", "traj.000.xtc"):
        shutil.copy(first / name, second / name)
    if (first / "subset_atoms.json").exists():
        shutil.copy(first / "subset_atoms.json", second / "subset_atoms.json")
    MDJob(row_id=row_id, pose=0, replica=1, target_ns=20.0, seed=2, job_dir=second).write_state(
        state=str(JobState.DONE), completed_ns=20.0, attempts=1
    )

    # 行の設定を 2 本にして 1 回走らせる（来歴に 2 本が残る）。
    config_path = out / "resolved_config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("replicas: 1", "replicas: 2"),
        encoding="utf-8",
    )
    both = reanalyze(out)["reanalyzed"][0]
    assert both["n_runs_analyzed"] == 2, f"2 本置いたのに {both['n_runs_analyzed']} 本"
    rows_with_two = len(read_rows(directory.row_dir(row_id) / "exports" / "pharmacophores.csv"))

    # **共有設定だけを 1 本に戻す。** 行の来歴は 2 本のままである。
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("replicas: 2", "replicas: 1"),
        encoding="utf-8",
    )
    again = reanalyze(out)["reanalyzed"][0]

    assert again["n_runs_analyzed"] == 2, (
        f"共有設定の本数で軌道を切り捨てている（{again['n_runs_analyzed']} 本）"
    )
    assert (
        len(read_rows(directory.row_dir(row_id) / "exports" / "pharmacophores.csv"))
        == rows_with_two
    ), "取り込んだ軌道が減って特徴表が縮んだ"


def test_md_reanalysis_does_not_hint_a_stage_that_cannot_be_run(tmp_path: Path) -> None:
    """**MD の再解析も、打てないステージを案内しないこと**（レビュー指摘 13 巡目 [P3]）。

    11 巡目に `reanalyze` のヒント用ステージ名を「snapshot なら `prep_snapshot`、
    それ以外は `prep`」と書いた。12 巡目に共有関数の既定を `None`（＝ステージ名を
    出さない）に変えたが、**明示した `"prep"` がその既定を上書きしていた**ので、
    MD では `--force-rerun prep` を案内し続けた。`prep` はどのモードにも無く、
    MD の `--force-rerun` は `md` 以外を黙って無視するので、言われたとおり打つと
    調製で同じ不一致に戻る（レビュー実測で終了コード 1・完了 0 行）。

    **`src/` の文字列を走査するテストでは捕まらない** — ヒントが変数から
    組み立てられているため。だから**公開の口が返すヒントそのもの**を検める。
    """
    pytest.importorskip("prolif")
    from kagigata.errors import KagigataError
    from kagigata.runner.dag import stages_for
    from kagigata.runner.postrun import reanalyze

    _directory, _row_id = _synthetic_run(tmp_path / "out")

    # **参照 PDB の重原子を 0.06 Å 動かす。** 参照の照合が止めるはず。
    reference = tmp_path / "reference.pdb"
    lines = reference.read_text(encoding="utf-8").splitlines(keepends=True)
    moved = False
    for index, line in enumerate(lines):
        if line.startswith("ATOM"):
            lines[index] = line[:30] + f"{float(line[30:38]) + 0.06:8.3f}" + line[38:]
            moved = True
            break
    assert moved, "動かす原子が無い"
    reference.write_text("".join(lines), encoding="utf-8")

    with pytest.raises(KagigataError) as caught:
        reanalyze(tmp_path / "out")

    assert caught.value.code == "manifest_mismatch"
    hint = caught.value.hint
    named = re.findall(r"--force-rerun ([a-z_]+)", hint)
    known = {
        stage.name for mode in ("small-molecule", "ppi", "snapshot") for stage in stages_for(mode)
    }
    assert not [name for name in named if name not in known], (
        f"実在しないステージを案内している: {hint}"
    )
    # **MD では `--force-rerun` を案内しない。** 保存した系は作り直せない。
    assert "--force-rerun" not in hint.split("`--force-rerun` は MD の")[0], hint
    assert "別の出力先" in hint, hint


def test_rank_rebuilds_current_exports_and_preserves_source_provenance(tmp_path: Path) -> None:
    root = _run_dir(tmp_path, SAMPLE)
    exports = find_rows(root)[0].exports_dir
    report(root, query=True, pymol=True, viewer=True)
    existing = {
        p
        for p in exports.iterdir()
        if p.suffix in {".html", ".pml", ".csv"} and p.name != "pharmacophores.csv"
    }
    assert {p.suffix for p in existing} >= {".html", ".pml", ".csv"}
    for path in existing:
        path.write_text("stale")
    provenance = exports / "provenance.json"
    provenance.write_text(json.dumps({"config": Config().dump(), "seeds": {"original": 10}}))
    cfg = Config(ranking={"w_occupancy": 0.0, "w_reproducibility": 1.0, "profile": "custom"})
    rerank(root, cfg)
    updated = json.loads(provenance.read_text())
    assert updated["seeds"] == {"original": 10}
    assert updated["score_formula"]["weights"]["w_occupancy"] == 0.0
    assert updated["config"]["ranking"]["profile"] == "custom"
    assert read_rows(exports / "pharmacophores.csv")[0]["interaction_type"] == "HBDonor"
    assert all(path.read_text() != "stale" for path in existing)


def test_missing_ci_breaks_tie_after_zero(tmp_path: Path) -> None:
    first = dict(SAMPLE[0], occupancy_ci95_lo="", protein_resseq="10", interaction_id="a")
    second = dict(SAMPLE[0], occupancy_ci95_lo="0", protein_resseq="20", interaction_id="b")
    root = _run_dir(tmp_path, [first, second])
    rerank(root, Config())
    assert read_rows(find_rows(root)[0].csv_path)[0]["protein_resseq"] == "20"


def test_reanalysis_missing_input_reports_input_changed(tmp_path: Path) -> None:
    from kagigata.runner.postrun import reanalyze

    root = tmp_path / "out"
    _synthetic_run(root)
    (root / "in.csv").unlink()
    with pytest.raises(PostRunError) as info:
        reanalyze(root)
    assert info.value.code == "input_changed"


def test_reanalysis_skips_rows_not_started(tmp_path: Path) -> None:
    from kagigata.runner.manifest import Manifest
    from kagigata.runner.postrun import reanalyze

    root = tmp_path / "out"
    _synthetic_run(root)
    source = root / "in.csv"
    source.write_text(
        source.read_text() + source.read_text().splitlines()[1].replace("r1,", "r2,") + "\n"
    )
    Manifest.for_run(mode="ppi", input_path=source, config=Config().dump()).save(root)
    result = reanalyze(root)
    assert [row["row_id"] for row in result["reanalyzed"]] == ["r1"]
    assert result["skipped_rows"] == [{"row_id": "r2", "reason": "not_started"}]
    assert not (root / "rows" / "r2").exists()
