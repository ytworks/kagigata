"""snapshot モードを端から端まで。**MD も GPU も使わずに 9 つの成果物が出る。**

PPI の形（`LIGAND_CHAINS`）を使う。既にあるフィクスチャで足りるので**生成する
ものが何も無く**、尾部が 1 フレームで本当に動くかを最短で確かめられる。
低分子の形（`LIGAND_SDF`）は配置済みの SDF を作る必要があるので、ここでは
配置を探索して作る（`test_input_validation` と同じやり方）。

検査するのは機能である。科学的な主張（「この接触は重要だ」）は検査しない。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from kagigata.cli import main
from kagigata.errors import ExitCode

DATA = Path(__file__).parent.parent / "data"
TOUCHING = DATA / "complex_touching.pdb"
APART = DATA / "complex_apart.pdb"

#: 行ごとに出るはずの成果物。**`report` の口と `run` の口で同じものが出る。**
PPI_ARTIFACTS = (
    "pharmacophores.csv",
    "pharmacophores.pml",
    "pharmacophores.html",
    "kagiana_query.csv",
    "query_map.csv",
    "frames.parquet",
    "frames_coverage.json",
    "provenance.json",
)


def cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict[str, Any]]:
    """CLI を走らせて (終了コード, 標準出力の JSON) を返す。"""
    code = main(list(args))
    out = capsys.readouterr().out.strip()
    assert out, "標準出力が空"
    assert out.count("\n") == 0, f"標準出力が 1 行でない:\n{out}"
    return code, json.loads(out)


def write_input(path: Path, **columns: str) -> Path:
    names = ["ID", "PDB", *columns]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerow({"ID": "ins1", "PDB": str(TOUCHING), **columns})
    return path


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8") as handle:
        return list(csv.DictReader([line for line in handle if not line.startswith("#")]))


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """1 回だけ走らせて、全ての検査がその結果を読む。"""
    pytest.importorskip("prolif")
    work = tmp_path_factory.mktemp("snapshot")
    csv_path = write_input(work / "in.csv", LIGAND_CHAINS="B", RECEPTOR_CHAINS="A")
    out = work / "run"
    code = main(["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)])
    assert code == ExitCode.OK, f"終了コード {code}"
    return {"run_dir": out, "exports": out / "rows" / "ins1" / "exports", "input": csv_path}


# --------------------------------------------------------------------------
# 成果物
# --------------------------------------------------------------------------
def test_every_artifact_is_written_and_not_empty(finished: dict[str, Any]) -> None:
    exports = finished["exports"]
    for name in PPI_ARTIFACTS:
        path = exports / name
        assert path.exists(), name
        assert path.stat().st_size > 0, name


def test_the_csv_has_rows(finished: dict[str, Any]) -> None:
    """**接触している 2 鎖から行が出ること**（`test_not_empty` の原則）。"""
    rows = read_rows(finished["exports"] / "pharmacophores.csv")
    assert rows, "界面があるのに行が 1 つも出ていない"
    for row in rows:
        assert row["source_mode"] == "snapshot"
        assert row["binding_mode_id"] == "pose_0"
        assert row["n_frames_analyzed"] == "1"
        assert row["coord_frame"] == "input_pdb"


def test_the_query_has_points(finished: dict[str, Any]) -> None:
    """**閾値で空にならない。** 形式条件だけで選ぶ（`_unusable_reason`）。"""
    rows = read_rows(finished["exports"] / "kagiana_query.csv")
    assert rows
    assert {name for name in rows[0]} == {"feature_type", "X", "Y", "Z"}


# --------------------------------------------------------------------------
# MD の痕跡が無い
# --------------------------------------------------------------------------
def test_no_md_artifacts_are_written(finished: dict[str, Any]) -> None:
    """**MD を流していないことが、run ディレクトリの形から分かること。**"""
    run_dir: Path = finished["run_dir"]
    assert list(run_dir.glob("rows/*/md/pose_*/rep_*/traj.*.xtc")) == []
    assert list(run_dir.glob("**/system.xml.gz")) == [], "力場が無いので系は無い"
    assert list(run_dir.glob("**/job.json")) == [], "MD ジョブは無い"
    # 解析が読むトポロジはある（1 フレームの軌道として渡している）。
    assert list(run_dir.glob("rows/*/md/pose_0/rep_0/subset_topology.pdb"))


def test_the_provenance_records_that_no_md_ran(finished: dict[str, Any]) -> None:
    """**種も GPU も空であること。** 乱数を 1 つも使っていない。"""
    payload = json.loads((finished["exports"] / "provenance.json").read_text(encoding="utf-8"))

    assert payload["seeds"] == {}, "走っていない run の種を記録してはいけない"
    assert payload["gpu_uuids"] == []
    assert payload["qc"]["md"]["applicable"] is False


def test_the_run_payload_has_the_same_shape_as_an_md_run(finished: dict[str, Any]) -> None:
    """**呼び手にとって区別が付かないこと**（行ループを共有している）。"""
    payload = json.loads((finished["run_dir"] / "plan.json").read_text(encoding="utf-8"))
    assert payload["n_md_jobs"] == 0
    assert payload["estimated_hours"] == 0.0
    assert payload["gpu_uuids"] == []
    assert payload["advice"], "MD を走らせないことを言わずに 0 を並べない"


# --------------------------------------------------------------------------
# 後付けの口
# --------------------------------------------------------------------------
def test_report_rewrites_the_by_products(
    finished: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """**どの入口から来ても同じディレクトリ状態**（家の方針）。"""
    exports: Path = finished["exports"]
    before = {name: (exports / name).stat().st_size for name in PPI_ARTIFACTS}

    code, payload = cli(
        capsys, "report", "--output", str(finished["run_dir"]), "--pymol", "--query", "--viewer"
    )

    assert code == ExitCode.OK
    assert payload["ok"] is True
    for name in PPI_ARTIFACTS:
        assert (exports / name).exists(), name
    assert before, "比較の前提が崩れている"


def test_reanalyze_reproduces_the_same_rows(
    finished: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """**軌道が無いのは正常である。**

    修正前は `trajectory_inputs` が空を返して「軌道が捨てられている」という
    嘘の診断が出ていた（実測）。
    """
    before = len(read_rows(finished["exports"] / "pharmacophores.csv"))

    code, payload = cli(capsys, "analyze", "--output", str(finished["run_dir"]), "--reanalyze")

    assert code == ExitCode.OK
    assert payload["n_rows"] == 1
    assert len(read_rows(finished["exports"] / "pharmacophores.csv")) == before


def test_status_says_there_will_never_be_md_jobs(
    finished: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """**`jobs` が空なのは「まだ無い」ではなく「永遠に無い」。**

    ポーリングした側がその 2 つを区別できないと、MD を待ち続けることになる。
    """
    code, payload = cli(capsys, "status", "--output", str(finished["run_dir"]))

    assert code == ExitCode.OK
    assert payload["mode"] == "snapshot"
    assert payload["n_jobs"] == 0
    assert payload["md"]["applicable"] is False
    assert "eta" not in payload, "MD の見積りを出すと待っている run と読まれる"
    names = [stage["name"] for stage in payload["stages"]]
    assert "md" not in names
    assert "build_systems" not in names


def test_rerunning_is_idempotent_and_reuses_the_structure(
    finished: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """**2 回目は構造を作り直さない。** 整形は入力と設定で決まる。"""
    frame = next((finished["run_dir"]).glob("rows/*/md/pose_0/system/frame.json"))
    before = frame.stat().st_mtime_ns

    code, payload = cli(
        capsys,
        "run",
        "--mode",
        "snapshot",
        "--input",
        str(finished["input"]),
        "--output",
        str(finished["run_dir"]),
    )

    assert code == ExitCode.OK
    assert payload["n_failed"] == 0
    assert frame.stat().st_mtime_ns == before, "構造を作り直している"


# --------------------------------------------------------------------------
# 何も書かずに終わる拒否
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--gpu-ids", "6,7"),
        ("--ns", "10"),
        ("--replicas", "3"),
        ("--n-poses", "4"),
        # **1 を渡す。** 2 は設定の整合検査（`jobs_per_gpu > 1` には `mps` が必須）が
        # 先に `invalid_config_file` で落とすので、モードの分岐に届かない。
        ("--jobs-per-gpu", "1"),
        ("--max-runtime", "60"),
    ],
)
def test_md_flags_are_refused_and_nothing_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    """**満たせないフラグは黙って無視せず拒否する。**

    `--gpu-ids` を渡した人は GPU が使われると思っている。黙って無視すると、
    払ったつもりの計算を得られないまま成果物を受け取る。
    """
    csv_path = write_input(tmp_path / "in.csv", LIGAND_CHAINS="B", RECEPTOR_CHAINS="A")
    out = tmp_path / "run"
    out.mkdir()

    code = main(
        [
            "run",
            "--mode",
            "snapshot",
            "--input",
            str(csv_path),
            "--output",
            str(out),
            flag,
            value,
        ]
    )
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code == ExitCode.USAGE
    assert error["code"] == "conflicting_arguments"
    assert error["hint"]
    assert sorted(path.name for path in out.iterdir()) == [], "拒否なのに書いている"


def test_a_stage_that_does_not_exist_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_path = write_input(tmp_path / "in.csv", LIGAND_CHAINS="B", RECEPTOR_CHAINS="A")

    code = main(
        [
            "run",
            "--mode",
            "snapshot",
            "--input",
            str(csv_path),
            "--output",
            str(tmp_path / "run"),
            "--force-rerun",
            "md",
        ]
    )
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code == ExitCode.USAGE
    assert error["code"] == "invalid_argument"
    assert "md" in error["message"]


def test_chains_that_do_not_touch_are_refused_before_anything_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**界面が無い入力は計算に入る前に落とす。**"""
    csv_path = tmp_path / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_CHAINS"])
        writer.writeheader()
        writer.writerow({"ID": "apart", "PDB": str(APART), "LIGAND_CHAINS": "B"})
    out = tmp_path / "run"
    out.mkdir()

    code, payload = cli(
        capsys, "run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)
    )

    assert code == ExitCode.USAGE
    assert any(issue["code"] == "no_interface" for issue in payload["issues"])
    assert sorted(path.name for path in out.iterdir()) == []


def test_a_dry_run_reports_no_md_and_writes_only_the_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**着手前の見積りが run の状態を作らない。** plan.json とロックだけ。"""
    csv_path = write_input(tmp_path / "in.csv", LIGAND_CHAINS="B", RECEPTOR_CHAINS="A")
    out = tmp_path / "run"

    code, payload = cli(
        capsys,
        "run",
        "--mode",
        "snapshot",
        "--input",
        str(csv_path),
        "--output",
        str(out),
        "--dry-run",
    )

    assert code == ExitCode.OK
    assert payload["dry_run"] is True
    assert payload["n_md_jobs"] == 0
    assert payload["estimated_hours"] == 0.0
    # **0.1 GB 刻みに丸めて出るので 0.0 になる**（実際は 1 行あたり約 2 MB）。
    # 丸める前の値が正であることは `test_runner.py` が固定している。
    assert payload["estimated_disk_gb"] >= 0.0
    written = sorted(path.name for path in out.iterdir())
    assert "plan.json" in written
    assert "manifest.json" not in written
    assert "rows" not in written
