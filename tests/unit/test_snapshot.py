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
import re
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


@pytest.fixture(scope="module", autouse=True)
def _disk_space():
    """検証環境の空き容量に依存させない。投入拒否は別のテストで検める。"""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("kagigata.runner.resources.free_disk_gb", lambda path: 100.0)
        yield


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


def test_the_provenance_records_the_snapshot_formula(finished: dict[str, Any]) -> None:
    """**来歴が MD の式とクレームを名乗らないこと**（レビュー指摘 [P2]）。

    モードに関わらず MD の式・MD のクレーム・`ranking_version=3` を書いていたので、
    MD を 1 ns も流していない run の来歴が「占有率 0.40・再現性 0.25 …の重み付き和で
    スコアを付けた」と名乗っていた。出力 CSV のヘッダは同じ区別を既にしていたので、
    **3 箇所のうち 1 箇所だけが MD のふりをしていた。**
    """
    payload = json.loads((finished["exports"] / "provenance.json").read_text(encoding="utf-8"))

    assert "ranking_version" not in payload, "順位を出していない run が順位付けの版を名乗った"
    assert payload["snapshot_score_version"]
    assert "投入した 1 つの構造" in payload["claims"]
    assert "シミュレーション中" not in payload["claims"], "MD のクレームが混ざっている"

    formula = payload["score_formula"]
    assert "Q_geom" in formula["expression"]
    assert "occupancy" not in formula["expression"], "MD の式が残っている"
    # **有効な重みと飽和面積を出す。** 無いと行の値を手で再現できない。
    assert set(formula["weights"]) == {"w_geometry", "w_strict", "w_burial"}
    assert formula["burial_saturate_a2"] > 0
    assert formula["version"] == payload["snapshot_score_version"]
    assert "interaction_prior" not in formula, "置いていない事前重みを名乗っている"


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
    """**どの入口から来ても同じディレクトリ状態**（家の方針）。

    `.pml` は byte 一致まで見る。レビュー指摘 [P2]: `report --pymol` が
    `single_frame` を渡していなかったので、**絵が静かに MD の約束に戻って
    いた** — 球の半径が宣言値 1.500 Å から予備値 0.500 Å になり、見出しが
    「半径は r68」「透明度はティア」と言い直した。どちらも空の列である。
    """
    exports: Path = finished["exports"]
    before = {name: (exports / name).stat().st_size for name in PPI_ARTIFACTS}
    pml_before = (exports / "pharmacophores.pml").read_bytes()

    code, payload = cli(
        capsys, "report", "--output", str(finished["run_dir"]), "--pymol", "--query", "--viewer"
    )

    assert code == ExitCode.OK
    assert payload["ok"] is True
    for name in PPI_ARTIFACTS:
        assert (exports / name).exists(), name
    assert before, "比較の前提が崩れている"

    assert (exports / "pharmacophores.pml").read_bytes() == pml_before, (
        "report で書き直した .pml が run 直後と違う"
    )
    pml = (exports / "pharmacophores.pml").read_text(encoding="utf-8")
    assert "半径は測定ではない" in pml
    assert "球の半径は r68" not in pml, "点群が無いのに r68 を名乗っている"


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


def _run(tmp_path: Path, out: Path, *extra: str) -> int:
    """この行をスナップショットとして流す。拒否と再開のテストで使う。

    **`jsonio` の「1 プロセス 1 回」を毎回解除する。** 1 つのテストで CLI を
    何度も走らせるのがここの眼目なので（1 回目 → 再開 → `--force-rerun`）、
    解除しないと 2 回目が `unexpected` で落ちて、検めたい挙動に届かない。
    conftest が用意している口をそのまま使う（本番経路は呼ばない）。
    """
    from kagigata import jsonio

    jsonio.reset_for_tests()
    csv_path = write_input(tmp_path / "in.csv", LIGAND_CHAINS="B", RECEPTOR_CHAINS="A")
    return main(
        ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out), *extra]
    )


def test_a_refused_resume_leaves_the_directory_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**拒否は何も書かずに終わる**（レビュー指摘 [P1]）。

    設定を書いてから頭部が条件の違いに気付いていたので、`prep.ph` を変えて
    再開すると `manifest_mismatch` で落ちるのに、**`resolved_config.yaml` と
    manifest は新しい値に書き換わっていた**。そのあと `analyze --reanalyze` は
    記録された新しい値を読んで成功し、古い pH で作られた構造の成果物に
    新しい pH と書いた。**失敗した run が、嘘を言うディレクトリを残していた。**
    """
    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    config_before = (out / "resolved_config.yaml").read_bytes()
    manifest_before = (out / "manifest.json").read_bytes()
    assert b"ph: 7.4" in config_before, "前提（既定の pH）が変わっている"

    other = tmp_path / "ph.yaml"
    other.write_text("prep:\n  ph: 5.0\n", encoding="utf-8")
    code = _run(tmp_path, out, "--config", str(other))
    captured = capsys.readouterr()

    assert code != ExitCode.OK
    error = json.loads(captured.err.strip().splitlines()[-1])
    assert error["code"] == "manifest_mismatch"
    assert error["details"] == {"setting": "prep.ph", "stored": 7.4, "requested": 5.0}

    assert (out / "resolved_config.yaml").read_bytes() == config_before, (
        "拒否なのに設定を書き換えている"
    )
    assert (out / "manifest.json").read_bytes() == manifest_before, (
        "拒否なのに manifest を書き換えている"
    )


def test_reanalyze_ignores_a_hand_edited_run_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**行の来歴が勝つ。** run の設定を手で直しても採点は変わらない。

    レビュー指摘 3 巡目 [P1] で `reanalyze` が**行ごとの設定**を使うように
    したので、`resolved_config.yaml` を書き換えても（たとえ manifest ごと
    書き換えても）その行の採点には効かない。これは正しい — 構造はその行の
    設定で作られているので、行の記録だけが構造と整合する。
    """
    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()
    before = (out / "rows" / "ins1" / "exports" / "pharmacophores.csv").read_bytes()

    config = out / "resolved_config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("ph: 7.4", "ph: 5.0"), "utf-8")
    manifest = out / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["config"]["prep"]["ph"] = 5.0
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    jsonio.reset_for_tests()
    assert main(["analyze", "--reanalyze", "--output", str(out)]) == ExitCode.OK
    capsys.readouterr()

    assert (out / "rows" / "ins1" / "exports" / "pharmacophores.csv").read_bytes() == before
    recorded = json.loads(
        (out / "rows" / "ins1" / "exports" / "provenance.json").read_text(encoding="utf-8")
    )
    assert recorded["config"]["prep"]["ph"] == 7.4, "書き換えた run の設定が来歴に入った"


def test_reanalyze_checks_the_conditions_when_the_row_record_is_gone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**行の設定が引けないときは run の設定で採点するので、構造と照合する**
    （レビュー指摘 [P1] の後半）。

    参照構造の照合はファイルの中身しか見ないので、整形条件の違いは素通りして
    **成果物の来歴が構造と合わなくなる**（pH 7.4 で作られた構造の来歴に
    「pH 5.0」と書く）。行の来歴が無い成果物でも、そこで止める。
    """
    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    # **行の来歴から設定を外す**（この仕組みより前の成果物を模す）。
    provenance = out / "rows" / "ins1" / "exports" / "provenance.json"
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    payload.pop("config", None)
    provenance.write_text(json.dumps(payload), encoding="utf-8")

    config = out / "resolved_config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("ph: 7.4", "ph: 5.0"), "utf-8")
    manifest = out / "manifest.json"
    stored = json.loads(manifest.read_text(encoding="utf-8"))
    stored["config"]["prep"]["ph"] = 5.0
    manifest.write_text(json.dumps(stored), encoding="utf-8")

    jsonio.reset_for_tests()
    code = main(["analyze", "--reanalyze", "--output", str(out)])
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "manifest_mismatch"
    assert error["details"]["setting"] == "prep.ph"


def test_force_rerun_rebuilds_the_structure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**作り直せと言われたら作り直す**（レビュー指摘 [P2]）。

    `--force-rerun prep_snapshot` は既知のステージとして受け取られるのに、
    その先で何にも使われていなかった — 構造は再利用され、`prep_snapshot_reuse`
    が stderr に出た。作り直せと言った人は作り直されると思っている。
    """
    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    system = next(out.glob("rows/*/md/pose_0/system/system.json"))
    before = system.stat().st_mtime_ns

    # 既定の再開では作り直さない（対照）。
    assert _run(tmp_path, out) == ExitCode.OK
    assert "prep_snapshot_reuse" in capsys.readouterr().err
    assert system.stat().st_mtime_ns == before

    assert _run(tmp_path, out, "--force-rerun", "prep_snapshot") == ExitCode.OK
    stderr = capsys.readouterr().err

    assert "prep_snapshot_reuse" not in stderr, "作り直せと言われたのに再利用している"
    assert "prep_snapshot_done" in stderr
    assert system.stat().st_mtime_ns != before, "構造が書き直されていない"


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


# --------------------------------------------------------------------------
# 低分子の形（配置済みの SDF）
#
# フィクスチャは `runs/ff-verify` の**本物の Vina ポーズ**で、入力 PDB と同じ
# 座標系にある（`tests/data/FIXTURES.md`）。合成した配置より確かなのは、原子の
# 順序・水素・結合次数・形式電荷が本番経路が書いたものそのままだから。
# --------------------------------------------------------------------------
RECEPTOR = DATA / "receptor.pdb"
POSED_LIGAND = DATA / "ligand_posed.sdf"


@pytest.fixture(scope="module")
def finished_smallmol(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    pytest.importorskip("prolif")
    work = tmp_path_factory.mktemp("snapshot_sm")
    csv_path = work / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_SDF"])
        writer.writeheader()
        writer.writerow({"ID": "ben1", "PDB": str(RECEPTOR), "LIGAND_SDF": str(POSED_LIGAND)})
    out = work / "run"
    code = main(["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)])
    assert code == ExitCode.OK, f"終了コード {code}"
    return {"run_dir": out, "exports": out / "rows" / "ben1" / "exports"}


def test_the_smallmol_form_writes_the_2d_diagram(finished_smallmol: dict[str, Any]) -> None:
    """**低分子だけが 2D 図を持つ**（LigNetwork はリガンド分子を要求する）。"""
    exports: Path = finished_smallmol["exports"]
    for name in (*PPI_ARTIFACTS, "lignetwork.pose_0.html"):
        assert (exports / name).exists(), name
        assert (exports / name).stat().st_size > 0, name


def test_the_2d_diagram_does_not_call_the_width_an_occupancy(
    finished_smallmol: dict[str, Any],
) -> None:
    """**太さは一定である**（占有率を測っていない）。図だけ受け取った人に言う。"""
    text = (finished_smallmol["exports"] / "lignetwork.pose_0.html").read_text(encoding="utf-8")
    assert "MD を流していない 1 構造の図です" in text
    assert "辺の太さは推定値です" not in text, "推定ではない（1 フレームを測っている）"


def test_the_smallmol_form_keeps_the_ligand_chemistry(
    finished_smallmol: dict[str, Any],
) -> None:
    """**SDF が結合次数と形式電荷を決める。** PDB 経由だと芳香環が失われる。"""
    saved = finished_smallmol["run_dir"] / "rows" / "ben1" / "md" / "pose_0" / "system"
    assert (saved / "ligand.sdf").exists(), "解析が読む化学を残していない"
    assert (saved / "anchor_positions.npy").exists(), "配位子が入力 PDB に無いので要る"

    pose = json.loads((saved.parent / "pose.json").read_text(encoding="utf-8"))
    assert pose["ligand"]["kind"] == "small_molecule"
    assert pose["provenance"]["anchor_from"] == "input_sdf"


def test_the_geometric_score_orders_the_rows(finished_smallmol: dict[str, Any]) -> None:
    """**順位が出ること。** 空だとクエリの上位 K が CSV の順序に静かに変わる。"""
    rows = read_rows(finished_smallmol["exports"] / "pharmacophores.csv")
    primaries = [row for row in rows if not row["candidate_of"]]
    assert primaries

    all_ranks = [int(row["snapshot_rank"]) for row in rows if row["snapshot_rank"]]
    assert all_ranks == sorted(all_ranks)
    ranks = [int(row["snapshot_rank"]) for row in primaries]
    assert ranks == sorted(set(ranks)), "順位が重複している"
    assert min(ranks) == 1

    scored = [row for row in primaries if row["snapshot_score"]]
    assert scored, "幾何スコアが 1 行も出ていない"
    for row in scored:
        assert 0.0 <= float(row["snapshot_score"]) <= 1.0
        assert row["Q_geom"] or row["Q_strict"] or row["Q_burial"], "素の値が無い"


def test_an_unobserved_candidate_has_no_score(finished: dict[str, Any]) -> None:
    """**観測されていない候補に合成値を出さない**（レビュー指摘 [P1]）。

    未観測の候補には接触の幾何が無いので、計算できる項は相手残基の埋没度だけで
    ある。`score_of` は計算できた項で再正規化するので、**埋没度 1 つが満点の
    スコアになっていた**。実測（インスリン A+B）— A:7 の `MetalDonor` が
    `snapshot_detected=False` / `n_pair_observations=0` のまま `snapshot_score=1.0`
    を出し、観測された接触の 0.576792 を上回って選択順の 1 位に座っていた。
    """
    rows = read_rows(finished["exports"] / "pharmacophores.csv")
    unobserved = [row for row in rows if row["snapshot_detected"] == "False"]
    assert unobserved, "このフィクスチャに未観測の候補が無いと、何も検めていない"

    for row in unobserved:
        assert row["snapshot_score"] == "", (
            f"{row['interaction_id']} は観測されていないのにスコアが出ている"
            f"（{row['snapshot_score']}）"
        )
        # 埋没度は残基について測った値なので残す。**合成値だけを止める。**
        assert row["n_pair_observations"] == "0"


def test_an_observed_candidate_carries_the_contacts_geometry(
    finished: dict[str, Any],
) -> None:
    """**同じ接触の別の座標定義は、その接触の幾何を持つ**（レビュー指摘 [P1]）。

    候補の束に原子対の記録を複写し忘れていたので、観測された候補の `Q_geom` と
    `Q_strict` が空・`n_pair_observations` が 0 のまま、埋没度だけから
    `snapshot_score=1.0` が出ていた。実測で**代替の点が、代替元の主の行
    （0.576792）を上回って**並んだ。
    """
    import re

    rows = read_rows(finished["exports"] / "pharmacophores.csv")
    # **`candidate_of` はサブサイトの接尾辞を落とした形で主の行を指す**
    # （`analysis/snapshot._primary_key_of`）。付けたまま引くと 1 件も当たらない。
    primaries = {
        re.sub(r"-s\d+$", "", row["interaction_id"]): row for row in rows if not row["candidate_of"]
    }
    observed = [row for row in rows if row["candidate_of"] and row["snapshot_detected"] == "True"]
    assert observed, "このフィクスチャに観測された候補が無いと、何も検めていない"

    checked = 0
    for row in observed:
        primary = primaries.get(row["candidate_of"])
        if primary is None:
            continue
        checked += 1
        for column in ("snapshot_score", "Q_geom", "Q_strict", "n_pair_observations"):
            assert row[column] == primary[column], (
                f"{row['interaction_id']} の {column} が主の行と違う"
                f"（候補 {row[column]!r} / 主 {primary[column]!r}）"
            )
    assert checked, "主の行を引けた候補が 1 件も無い"


def test_the_burial_is_the_absolute_area(finished_smallmol: dict[str, Any]) -> None:
    """**覆った面積が行ごとに変わること。** 相対値は順位を反転させる。"""
    rows = read_rows(finished_smallmol["exports"] / "pharmacophores.csv")
    areas = {row["contact_buried_a2"] for row in rows if row["contact_buried_a2"]}
    assert len(areas) > 1, "全行で同じ値なら順位付けに効かない"


def test_the_header_names_the_score_version(finished_smallmol: dict[str, Any]) -> None:
    """**`ranking_version` を出さない**（`score` が空のファイルで版を名乗らない）。"""
    header = [
        line
        for line in (finished_smallmol["exports"] / "pharmacophores.csv")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith("#")
    ]
    version_line = next(line for line in header if "analysis_version" in line)

    assert "snapshot_score_version=" in version_line
    assert "mode=snapshot" in version_line
    assert "ranking_version" not in version_line


def test_inspect_does_not_report_a_histogram_keyed_by_nothing(
    finished: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    """**空文字を鍵にしたヒストグラムを出さない。**

    実測で `tiers: {"": 31}` が出ていた。読んだ側にはデータの壊れに見えるし、
    情報を 1 つも運ばない（「全行でこの列が空」は `empty_columns` が既に言う）。
    内訳が空になったことは `notes` で言う。
    """
    code, payload = cli(capsys, "inspect", "--output", str(finished["run_dir"]))

    assert code == ExitCode.OK
    row = payload["rows"][0]
    assert row["tiers"] == {}
    assert row["frame_verdicts"] == {}
    assert "" not in row["tiers"]
    # 測った内訳は出る。
    assert row["interaction_types"], "相互作用の種が 1 つも出ていない"
    assert any("tier は空" in note for note in row["notes"]), row["notes"]


def test_a_peptide_sized_receptor_works(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """**ペプチドほどの受容体でも端から端まで通ること。**

    クランビンの**連続した 8 残基**（7-14）だけを残した受容体を流す。5 Å 以内の
    原子対は 29（検証の閾値 10 を満たす）だが、8 Å 以内の**主鎖**重原子は 11 しか
    なく、剛直コアの閾値 12 に届かない。

    レビューはここが `RigidCore` で落ちると指摘したが、**再現しなかった** —
    `build_rigid_core` には「主鎖だけで足りないなら重原子全体に緩める」段が
    あり（`frame/rigidcore.py`、まさに「小さな系やペプチドで起きる」と
    書いてある）、そこで回復する。落ちるのは重原子全体でも 12 個に届かない
    入力で、検証の 10 原子対を満たしながらそうなる入力は作れなかった。

    このテストが守るのは**その緩和の段**である。外すか閾値を上げると、
    ペプチドの受容体が通らなくなる。

    **連続した断片にする。** 近い残基を飛び飛びに拾うと、繋がっていない残基の
    集まりになって `subset_topology.pdb` を RDKit が読めず、読み戻しの番が
    先に落とす（実測）。それは別の正しい拒否である。
    """
    pytest.importorskip("prolif")

    kept = set(range(7, 15))
    lines = RECEPTOR.read_text(encoding="utf-8").splitlines(keepends=True)
    receptor = tmp_path / "tiny.pdb"
    receptor.write_text(
        "".join(
            line
            for line in lines
            if not line.startswith(("ATOM", "HETATM")) or int(line[22:26]) in kept
        ),
        encoding="utf-8",
    )
    assert any(
        line.startswith("ATOM") for line in receptor.read_text(encoding="utf-8").splitlines()
    )

    csv_path = tmp_path / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_SDF"])
        writer.writeheader()
        writer.writerow({"ID": "tiny1", "PDB": str(receptor), "LIGAND_SDF": str(POSED_LIGAND)})

    out = tmp_path / "run"
    code, payload = cli(
        capsys, "run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)
    )

    assert code == ExitCode.OK, f"小さな受容体で落ちた: {payload}"
    assert payload["n_failed"] == 0
    rows = read_rows(out / "rows" / "tiny1" / "exports" / "pharmacophores.csv")
    assert rows, "行が出ていない"
    # **剛直コアの列は空。** 「コアに入っていない」ではなく「コアという概念が無い」。
    assert {row["protein_in_rigid_core"] for row in rows} == {""}
    assert {row["frame_verdict"] for row in rows} == {""}


def test_the_provenance_claims_no_frame_verdict(finished: dict[str, Any]) -> None:
    """**何も検めていないものに合格証を出さない**（レビュー指摘 [P2] の実体）。

    `GREEN` の意味は「入力座標系の復元が信頼できる」であり、**復元という手続きが
    行われ、失敗し得た**ことを前提にした合格証である。投入構造 1 つでは座標が
    最初から入力 PDB の座標系にあるので失敗し得ない。

    出力 CSV の `frame_verdict` と `local_frame_rmsd` は空にしていたのに、
    来歴は `{'mean_a': 0.0, 'verdict': 'GREEN'}` を書いていた（実測）—
    **3 箇所のうち 1 箇所だけが合格証を出していた。** 重ね合わせ自体をやめ、
    判定の代わりに言葉で理由を置く。

    恒等変換だったことは実測で確かめてある: 重ね合わせを外しても
    `pharmacophores.csv` の座標とスコア、`kagiana_query.csv` が完全に一致する。
    """
    payload = json.loads((finished["exports"] / "provenance.json").read_text(encoding="utf-8"))
    diagnostics = payload["frame_diagnostics"]["pose_0"]
    assert diagnostics, "run の診断が無いと何も検めていない"

    for run_id, entry in diagnostics.items():
        assert entry["verdict"] is None, f"{run_id} が座標系の合格証を出している"
        assert entry["superposed"] is False
        assert entry["mean_a"] is None, "恒等変換の 0.0 を測定値として出している"
        assert entry["note"], "判定を出さない理由を言葉で置くこと"
        assert entry["n_frames"] == 1


def test_report_uses_each_rows_own_radius(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**行ごとの来歴の半径で描くこと**（レビュー指摘 2 巡目 [P2]）。

    `resolved_config.yaml` は run に 1 つしか無く、**最後に走らせた設定**を持つ。
    2 行を 1.5 Å で完走させたあと `run --rows ben1` で 1 行だけ 3.0 Å にすると、
    再計算していない `ben2` の来歴は 1.5 Å のままなのに、`report` はその行の絵も
    3.0 Å で描いていた（run 全体の最後の設定を全行に当てていた）。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    csv_path = tmp_path / "two.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_SDF"])
        writer.writeheader()
        for row_id in ("ben1", "ben2"):
            writer.writerow({"ID": row_id, "PDB": str(RECEPTOR), "LIGAND_SDF": str(POSED_LIGAND)})
    wider = tmp_path / "wider.yaml"
    wider.write_text("snapshot:\n  coord_tolerance_a: 3.0\n", encoding="utf-8")
    out = tmp_path / "run"

    base = ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)]
    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK
    # **1 行だけ作り直す。** これで run の設定と行の来歴がずれる。
    jsonio.reset_for_tests()
    assert main([*base, "--rows", "ben1", "--config", str(wider)]) == ExitCode.OK
    capsys.readouterr()

    def recorded(row_id: str) -> float:
        payload = json.loads(
            (out / "rows" / row_id / "exports" / "provenance.json").read_text(encoding="utf-8")
        )
        return float(payload["score_formula"]["coord_tolerance_a"])

    assert recorded("ben1") == 3.0
    assert recorded("ben2") == 1.5, "作り直していない行の来歴が書き換わっている"

    jsonio.reset_for_tests()
    assert main(["report", "--output", str(out), "--pymol", "--viewer"]) == ExitCode.OK
    capsys.readouterr()

    for row_id, expected in (("ben1", "3.0"), ("ben2", "1.5")):
        exports = out / "rows" / row_id / "exports"
        pml = (exports / "pharmacophores.pml").read_text(encoding="utf-8")
        html = (exports / "pharmacophores.html").read_text(encoding="utf-8")
        assert f"宣言値 {expected} Å" in pml, f"{row_id} の .pml が他の行の半径で描かれている"
        assert f'"default_radius_a": {expected}' in html, (
            f"{row_id} の HTML が他の行の半径で描かれている"
        )


def test_a_row_with_no_contacts_keeps_its_promises_on_re_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**行が 0 件でも、絵がモードと参照を失わないこと**（レビュー指摘 2 巡目 [P2]）。

    `LIGAND_RESID_RANGE` で範囲を絞ると接触が 1 件も無い行ができる。正常に完了する
    が行が無いので、行から取っていたモードと参照 PDB が空になり、
    `report --pymol` が **`load , receptor`** という参照の無いスクリプトを書き、
    ビューアも参照構造なし・`single_frame=false`・半径 0.5 Å で MD 用の説明文に
    なっていた（実測）。**`run` 直後の成果物は正しかった**ので、書き直すだけで
    壊れていたことになる。

    ヘッダ（成果物の自己記述。`mode=snapshot`）と来歴（`inputs.pdb`）は行が
    無くても残っているので、そこから復元する。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    csv_path = write_input(
        tmp_path / "in.csv",
        LIGAND_CHAINS="B",
        RECEPTOR_CHAINS="A",
        LIGAND_RESID_RANGE="2-2",
    )
    out = tmp_path / "run"
    jsonio.reset_for_tests()
    code = main(["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)])
    capsys.readouterr()
    assert code == ExitCode.EMPTY

    exports = out / "rows" / "ins1" / "exports"
    assert read_rows(exports / "pharmacophores.csv") == [], (
        "このフィクスチャは接触 0 件でなければ意味が無い"
    )
    before = (exports / "pharmacophores.pml").read_text(encoding="utf-8")
    assert "load " in before and ", receptor" in before

    jsonio.reset_for_tests()
    assert main(["report", "--output", str(out), "--pymol", "--viewer"]) == ExitCode.OK
    capsys.readouterr()

    pml = (exports / "pharmacophores.pml").read_text(encoding="utf-8")
    assert "load , receptor" not in pml, "参照 PDB を失っている"
    assert str(TOUCHING) in pml, "参照 PDB が別のものになっている"
    assert "半径は測定ではない" in pml, "絵が MD の約束に戻っている"
    assert "球の半径は r68" not in pml

    html = (exports / "pharmacophores.html").read_text(encoding="utf-8")
    assert '"single_frame": true' in html
    assert '"default_radius_a": 1.5' in html


def test_a_changed_seed_is_refused_on_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**シードが違えば別の構造である**（レビュー指摘 2 巡目 [P1]）。

    シードは水素の初期配置を決める。照合していなかったので、既定シードで完了した
    出力先に `--seed` を指定すると**保存構造をそのまま再利用**していた。実測で、
    同じシードを新しい出力先に流すと検出が 1 行増え（B:GLY23 の H 結合アクセプター）、
    検索クエリまで変わる。「指定したのに効かない」が最も静かな壊れ方である。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()
    config_before = (out / "resolved_config.yaml").read_bytes()

    jsonio.reset_for_tests()
    code = _run(tmp_path, out, "--seed", "91234")
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "manifest_mismatch"
    assert error["details"]["field"] == "hydrogen_seed"
    assert error["details"]["stored"] != error["details"]["requested"]
    assert (out / "resolved_config.yaml").read_bytes() == config_before, (
        "拒否なのに設定を書き換えている"
    )


def test_a_changed_sdf_is_refused_before_the_config_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**SDF の不一致も設定を書く前に見ること**（レビュー指摘 2 巡目 [P1]）。

    `prep.ph` の不一致は止まるのに SDF は止まっていなかったので、**座標を
    0.15 Å 動かして許容半径を変えて再開すると**、SDF の `manifest_mismatch` を
    返した時点で `resolved_config.yaml` は新しい半径になっていた。成功済みの行の
    来歴は古い半径のままなので、以降の `report --pymol` がその行を別の半径で描く。

    入力 CSV は変えない（変えると manifest の入力 sha の門が先に当たって、
    この経路を検められない）。**CSV が指す SDF の中身だけ**を動かす。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    sdf = tmp_path / "lig.sdf"
    sdf.write_text(POSED_LIGAND.read_text(encoding="utf-8"), encoding="utf-8")
    csv_path = tmp_path / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_SDF"])
        writer.writeheader()
        writer.writerow({"ID": "ben1", "PDB": str(RECEPTOR), "LIGAND_SDF": str(sdf)})
    out = tmp_path / "run"
    base = ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)]

    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK
    capsys.readouterr()
    config_before = (out / "resolved_config.yaml").read_bytes()
    provenance = out / "rows" / "ben1" / "exports" / "provenance.json"
    radius_before = json.loads(provenance.read_text(encoding="utf-8"))["score_formula"][
        "coord_tolerance_a"
    ]

    # **中身だけを動かす。** 座標 3 列を 0.15 Å ずらす。
    moved = []
    for line in sdf.read_text(encoding="utf-8").splitlines(keepends=True):
        if len(line) > 34:
            try:
                x, y, z = float(line[0:10]), float(line[10:20]), float(line[20:30])
            except ValueError:
                moved.append(line)
                continue
            moved.append(f"{x + 0.15:10.4f}{y:10.4f}{z:10.4f}" + line[30:])
            continue
        moved.append(line)
    sdf.write_text("".join(moved), encoding="utf-8")

    wider = tmp_path / "wider.yaml"
    wider.write_text("snapshot:\n  coord_tolerance_a: 4.0\n", encoding="utf-8")
    jsonio.reset_for_tests()
    code = main([*base, "--config", str(wider)])
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "manifest_mismatch"
    assert error["details"]["field"] == "sha256"
    assert (out / "resolved_config.yaml").read_bytes() == config_before, (
        "拒否なのに設定を書き換えている"
    )
    after = json.loads(provenance.read_text(encoding="utf-8"))["score_formula"]
    assert after["coord_tolerance_a"] == radius_before


def test_a_stale_burial_record_is_not_reused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**別の版で測った埋没度を使い回さない**（レビュー指摘 2 巡目 [P1]）。

    面積は構造の隣（`system.json`）に保存してあるので、過程が変わっても古い値が
    残る。実測で、PR の途中版（解析版 42）で作った構造を最新版で再開すると
    **解析版 44 の CSV に版 42 の面積が残っていた** — A:13 が 108.60 Å²・
    スコア 0.576792 で、範囲を当てた正しい値は 37.4539 Å²・0.554514 である。

    2 つの口で扱いが違うのが要点:

    - `run` は構造を作り直せるので**作り直す**（数秒）
    - `analyze --reanalyze` は作り直さない口なので**名指しで拒否**して案内する
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio
    from kagigata.io.versions import ANALYSIS_VERSION

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    meta_path = next(out.glob("rows/*/md/pose_0/system/system.json"))
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    assert payload["snapshot"]["burial_analysis_version"] == ANALYSIS_VERSION
    assert payload["snapshot"]["receptor_burial_a2"], "埋没度が保存されていない"

    pose_path = meta_path.parent.parent / "pose.json"

    def mark_stale() -> None:
        """**両方の記録を古くする。** 旧い版が作った構造は実際にそうなる。

        採点が読むのは `pose.json` の方で、`system.json` だけを古くした状態は
        別の拒否（`burial_records_disagree`）になる。
        """
        stored = json.loads(meta_path.read_text(encoding="utf-8"))
        stored["snapshot"]["burial_analysis_version"] = "42"
        meta_path.write_text(json.dumps(stored), encoding="utf-8")
        if pose_path.is_file():
            spec = json.loads(pose_path.read_text(encoding="utf-8"))
            snapshot = ((spec.get("provenance") or {}).get("system") or {}).get("snapshot")
            if isinstance(snapshot, dict):
                snapshot["burial_analysis_version"] = "42"
                pose_path.write_text(json.dumps(spec), encoding="utf-8")

    # (1) `run` は作り直す。
    mark_stale()
    jsonio.reset_for_tests()
    assert _run(tmp_path, out) == ExitCode.OK
    stderr = capsys.readouterr().err
    assert "prep_snapshot_rebuild_stale_burial" in stderr, "古い埋没度を使い回している"
    assert "prep_snapshot_reuse" not in stderr
    assert (
        json.loads(meta_path.read_text(encoding="utf-8"))["snapshot"]["burial_analysis_version"]
        == ANALYSIS_VERSION
    )

    # (2) `analyze --reanalyze` は拒否する（作り直せない口である）。
    mark_stale()
    jsonio.reset_for_tests()
    code = main(["analyze", "--reanalyze", "--output", str(out)])
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "stale_burial"
    assert "42" in error["message"] and ANALYSIS_VERSION in error["message"]
    assert "--force-rerun prep_snapshot" in error["hint"]


def test_reanalyze_uses_the_rows_own_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**再解析は対象行が記録した設定で採点すること**（レビュー指摘 3 巡目 [P1]）。

    `resolved_config.yaml` は run に 1 つしか無い。`run --rows ben1` でその行だけ
    重みと半径を変えたあと `analyze --reanalyze --row ben2` を設定指定なしで
    走らせると、**ben2 にもその重みと半径が適用されていた**（実測で 48 行中
    28 行のスコアと 48 行すべての順位が変わり、`A13-Hydrophobic-c2-s0` が
    0.707296・4 位から 1.0・1 位になった）。

    `reanalyze` は `--config` を取らないので、**行の来歴が唯一の正しい出所**である。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    csv_path = tmp_path / "two.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_SDF"])
        writer.writeheader()
        for row_id in ("ben1", "ben2"):
            writer.writerow({"ID": row_id, "PDB": str(RECEPTOR), "LIGAND_SDF": str(POSED_LIGAND)})
    other = tmp_path / "geom.yaml"
    other.write_text(
        "snapshot:\n"
        "  coord_tolerance_a: 3.0\n"
        "  w_geometry: 1.0\n"
        "  w_strict: 0.0\n"
        "  w_burial: 0.0\n",
        encoding="utf-8",
    )
    out = tmp_path / "run"
    base = ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)]

    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK
    capsys.readouterr()

    def scored(row_id: str) -> dict[str, str]:
        rows = read_rows(out / "rows" / row_id / "exports" / "pharmacophores.csv")
        return next(row for row in rows if row["interaction_id"].startswith("A13-Hydrophobic"))

    before = scored("ben2")
    assert before["snapshot_score"] and before["snapshot_rank"]

    # ben1 だけを別の重み・別の半径で作り直す。
    jsonio.reset_for_tests()
    assert main([*base, "--rows", "ben1", "--config", str(other)]) == ExitCode.OK
    capsys.readouterr()

    jsonio.reset_for_tests()
    assert main(["analyze", "--reanalyze", "--output", str(out), "--row", "ben2"]) == ExitCode.OK
    capsys.readouterr()

    after = scored("ben2")
    assert after["snapshot_score"] == before["snapshot_score"], "他の行の重みで採点している"
    assert after["snapshot_rank"] == before["snapshot_rank"], "他の行の重みで順位が変わった"

    formula = json.loads(
        (out / "rows" / "ben2" / "exports" / "provenance.json").read_text(encoding="utf-8")
    )["score_formula"]
    assert formula["coord_tolerance_a"] == 1.5, "他の行の半径が来歴に載った"
    assert formula["weights"]["w_burial"] > 0.0, "他の行の重みが来歴に載った"


def test_reanalyze_refuses_when_the_two_burial_records_disagree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**採点に使う面積と版を同じ記録から読むこと**（レビュー指摘 3 巡目 [P2]）。

    版は `system.json`、面積は `pose.json` の `provenance.system.snapshot` から
    読んでいた。**別の記録なので食い違う** — 新しい `system.json` を書いたあと
    `pose.json` を更新する前に中断した状態では、版の検査を通って旧値が新しい版の
    結果として出ていた（実測で A:13 が 109.42 Å²・スコア 0.576792。同じ座標から
    の正しい値は 37.9155 Å²・0.558553）。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    # **`system.json` だけを更新した状態を作る**（`pose.json` は古いまま）。
    meta_path = next(out.glob("rows/*/md/pose_0/system/system.json"))
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    areas = dict(stored["snapshot"]["receptor_burial_a2"])
    assert areas, "埋没度が保存されていない"
    key = sorted(areas)[0]
    stored["snapshot"]["receptor_burial_a2"][key] = round(areas[key] + 70.0, 4)
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    jsonio.reset_for_tests()
    code = main(["analyze", "--reanalyze", "--output", str(out)])
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "burial_records_disagree"
    assert "pose.json" in error["message"] and "system.json" in error["message"]


def test_a_badly_placed_added_atom_does_not_grow_a_bond(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**距離からの推定が調製の結合を上書きしないこと**（レビュー指摘 4 巡目 [P1]）。

    解析は部分集合トポロジ PDB を `MolFromPDBFile(proximityBonding=True)` で読む
    （CONECT は残基テンプレートと衝突するので書けない）。**距離から結合を推定する**
    ので、調製が補った原子の位置が悪いと在りもしない結合が生える。

    実測（付属の `examples/mdm2/complex.pdb`）— PDBFixer が足した A:VAL109 の OXT が
    CA から 1.827 Å に置かれ、CA–OXT が結合と推定されて **CA の価が 5**
    （N・HA・C・CB・OXT）になり、`system_build_failed`・0 行で止まっていた。
    MD 経路では最小化で OXT が動くので起きない — **最小化しないこの経路だけが踏む。**

    調製のトポロジが持つ結合を隣に残し、**余った結合を落とす**（足しはしない）。
    付属の 2 例では落ちる結合が 0 本なので、あちらの数値は動かない。
    """
    pytest.importorskip("prolif")

    complex_pdb = Path("examples/mdm2/complex.pdb")
    if not complex_pdb.is_file():
        pytest.skip("examples/mdm2/complex.pdb が無い")

    csv_path = tmp_path / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["ID", "PDB", "LIGAND_CHAINS", "RECEPTOR_CHAINS"]
        )
        writer.writeheader()
        writer.writerow(
            {"ID": "mdm2", "PDB": str(complex_pdb), "LIGAND_CHAINS": "B", "RECEPTOR_CHAINS": "A"}
        )
    out = tmp_path / "run"
    code, payload = cli(
        capsys, "run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)
    )

    assert code == ExitCode.OK, f"MDM2–p53 で落ちた: {payload}"
    assert payload["n_failed"] == 0
    exports = out / "rows" / "mdm2" / "exports"
    assert read_rows(exports / "pharmacophores.csv"), "接触が 1 件も出ていない"
    assert (exports / "kagiana_query.csv").read_text(encoding="utf-8").count("\n") > 1, (
        "検索点が出ていない"
    )

    # **落ちたのはちょうど 1 本**（CA–OXT）であることを固定する。
    from kagigata.analysis.molecules import _match_recorded_bonds
    from kagigata.frame.subset import prep_bonds

    frame_pdb = next(out.glob("rows/mdm2/md/pose_0/rep_0/subset_topology.pdb"))
    recorded = prep_bonds(frame_pdb.parent)
    assert recorded, "調製の結合が記録されていない"

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    guessed = Chem.MolFromPDBFile(
        str(frame_pdb), removeHs=False, sanitize=False, proximityBonding=True
    )
    _pruned, dropped, added = _match_recorded_bonds(guessed, recorded)
    assert (dropped, added) == (1, 0), f"落ちた {dropped} 本・足した {added} 本（1 本・0 本のはず）"


def test_the_fallback_refuses_a_formula_that_does_not_match(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**後退したときは残っている記録と照合する**（レビュー指摘 4 巡目 [P2]）。

    行の来歴から `config` だけが欠けた成果物では、シードと pH が同じなら門を
    通ってしまい、**`score_formula` に元の重みと半径が残っていても他の行の設定で
    再採点していた**（実測で 48 件中 28 件のスコア、全 48 件の順位）。

    `score_formula` はその行を採点した重みと半径を持っているので、設定が復元
    できなくても食い違いは見える。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    csv_path = tmp_path / "two.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["ID", "PDB", "LIGAND_SDF"])
        writer.writeheader()
        for row_id in ("ben1", "ben2"):
            writer.writerow({"ID": row_id, "PDB": str(RECEPTOR), "LIGAND_SDF": str(POSED_LIGAND)})
    other = tmp_path / "geom.yaml"
    other.write_text(
        "snapshot:\n  w_geometry: 1.0\n  w_strict: 0.0\n  w_burial: 0.0\n", encoding="utf-8"
    )
    out = tmp_path / "run"
    base = ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)]

    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK
    jsonio.reset_for_tests()
    assert main([*base, "--rows", "ben1", "--config", str(other)]) == ExitCode.OK
    capsys.readouterr()

    # **行の来歴から設定だけを外す**（旧形式・不完全な保存結果を模す）。
    provenance = out / "rows" / "ben2" / "exports" / "provenance.json"
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    payload.pop("config", None)
    provenance.write_text(json.dumps(payload), encoding="utf-8")
    csv_before = (out / "rows" / "ben2" / "exports" / "pharmacophores.csv").read_bytes()

    jsonio.reset_for_tests()
    code = main(["analyze", "--reanalyze", "--output", str(out), "--row", "ben2"])
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "scoring_settings_differ"
    assert "w_geometry" in error["message"]
    assert (out / "rows" / "ben2" / "exports" / "pharmacophores.csv").read_bytes() == csv_before, (
        "拒否なのに成果物を上書きしている"
    )


def test_both_known_donors_of_mdm2_are_detected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**既知の水素結合 2 件が付加水素の向きで消えないこと**（レビュー指摘 5・6 巡目 [P1]）。

    この経路は最小化しないので、補った水素の向きは PDBFixer が置いたままになる。
    実測（付属の MDM2–p53）— p53 Trp23 のインドール NH → MDM2 Leu54 の主鎖 O は
    重原子 N–O が 2.831 Å なのに、HE1 が環平面から 0.545 Å 外れて N–H…O が
    **101.11°**。検出下限 130° を割るので接触表にもクエリにも出なかった
    （シード 1・2・3 でも出ない。種の引きの問題ではない）。

    芳香平面の N–H は sp2 で環平面内にあり、環内の 2 原子がなす角の外側を二等分
    する向きを取る。そこに置くと **149.98°** になり、順位 1 で戻る。
    """
    pytest.importorskip("prolif")

    complex_pdb = Path("examples/mdm2/complex.pdb")
    if not complex_pdb.is_file():
        pytest.skip("examples/mdm2/complex.pdb が無い")

    import numpy as np

    csv_path = tmp_path / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["ID", "PDB", "LIGAND_CHAINS", "RECEPTOR_CHAINS"]
        )
        writer.writeheader()
        writer.writerow(
            {"ID": "mdm2", "PDB": str(complex_pdb), "LIGAND_CHAINS": "B", "RECEPTOR_CHAINS": "A"}
        )
    out = tmp_path / "run"
    code, _payload = cli(
        capsys, "run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)
    )
    assert code == ExitCode.OK

    # 幾何: N–H…O が検出下限を超えていること。
    frame_pdb = next(out.glob("rows/mdm2/md/pose_0/rep_0/subset_topology.pdb"))
    places: dict[tuple[str, int, str], Any] = {}
    for line in frame_pdb.read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM"):
            places[(line[21], int(line[22:26]), line[12:16].strip())] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )

    def angle_of(
        donor: tuple[str, int, str], proton: tuple[str, int, str], acceptor: tuple[str, int, str]
    ) -> float:
        first = places[donor] - places[proton]
        second = places[acceptor] - places[proton]
        return float(
            np.degrees(
                np.arccos(
                    np.clip(
                        first @ second / (np.linalg.norm(first) * np.linalg.norm(second)),
                        -1.0,
                        1.0,
                    )
                )
            )
        )

    # (1) インドール NH（環）。(2) 主鎖アミド NH。**どちらも下限を超えること。**
    indole = angle_of(("B", 23, "NE1"), ("B", 23, "HE1"), ("A", 54, "O"))
    backbone = angle_of(("B", 19, "N"), ("B", 19, "H"), ("A", 72, "OE1"))
    assert indole > 130.0, f"Trp23 の N-H...O が {indole:.2f}°（下限 130°）"
    assert backbone > 130.0, f"Phe19 の N-H...O が {backbone:.2f}°（下限 130°）"

    # 結果: 2 件とも行に出て、クエリにドナーが 2 点入ること。
    exports = out / "rows" / "mdm2" / "exports"
    rows = read_rows(exports / "pharmacophores.csv")
    donors = {
        row["ligand_feature_id"]
        for row in rows
        if row["interaction_type"] == "HBDonor"
        and ("TRP23" in row["ligand_feature_id"] or "PHE19" in row["ligand_feature_id"])
    }
    assert any("TRP23" in name for name in donors), "Trp23 のドナーが出ていない"
    assert any("PHE19" in name for name in donors), "Phe19 の主鎖ドナーが出ていない"
    query = [
        row["feature_type"]
        for row in csv.DictReader(
            (exports / "kagiana_query.csv").read_text(encoding="utf-8").splitlines()
        )
    ]
    assert query.count("Donor") >= 2, f"クエリのドナーが 2 点に届いていない: {query}"

    # 直したことを来歴に残すこと（位置は測ったものではない）。
    prepared = json.loads((exports / "provenance.json").read_text(encoding="utf-8"))
    realigned = prepared["preparation"]["pose_0"]["planar_nh_realigned"]
    assert any("TRP23" in name for name in realigned), realigned
    assert any("PHE19" in name for name in realigned), "主鎖アミドを直していない"


def test_unaffected_snapshot_from_conditioning_3_and_analysis_47_can_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("prolif")
    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()
    pose = next(out.glob("rows/*/md/pose_0"))
    meta_path, spec_path = pose / "system/system.json", pose / "pose.json"
    meta, spec = json.loads(meta_path.read_text()), json.loads(spec_path.read_text())
    for stored in (meta, spec["provenance"]["system"]):
        stored["snapshot"].update(conditioning_version="3", burial_analysis_version="47")
        stored["prep"].pop("cofactor_resnames", None)
    meta_path.write_text(json.dumps(meta))
    spec_path.write_text(json.dumps(spec))
    table = pose.parents[1] / "exports/pharmacophores.csv"
    original = table.read_bytes()
    before = meta_path.read_bytes()
    # 2 記録のうち一方が古い世代の水素配置なら再解析を許可しない。
    original_spec = spec_path.read_bytes()
    spec["provenance"]["system"]["snapshot"]["conditioning_version"] = "2"
    spec_path.write_text(json.dumps(spec))
    jsonio.reset_for_tests()
    assert main(["analyze", "--output", str(out), "--reanalyze"]) != ExitCode.OK
    assert "conditioning_records_disagree" in capsys.readouterr().err
    assert table.read_bytes() == original
    spec_path.write_bytes(original_spec)
    # 移行可否よりも元の参照と鎖選択の照合が先。通常再開で上書きしない。
    meta["snapshot"]["selection"]["ligand_chains"] = ["Q"]
    meta_path.write_text(json.dumps(meta))
    altered = meta_path.read_bytes()
    assert _run(tmp_path, out) != ExitCode.OK
    assert "manifest_mismatch" in capsys.readouterr().err
    assert meta_path.read_bytes() == altered and table.read_bytes() == original
    meta_path.write_bytes(before)
    jsonio.reset_for_tests()
    code, _ = cli(capsys, "analyze", "--output", str(out), "--reanalyze")
    assert code == ExitCode.OK
    assert table.read_bytes() == original
    assert _run(tmp_path, out) == ExitCode.OK
    assert "prep_snapshot_reuse" in capsys.readouterr().err
    assert meta_path.read_bytes() == before
    assert table.read_bytes() == original


def test_a_structure_from_another_conditioning_version_is_rebuilt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**別の整形の版で作った構造を使い回さない**（レビュー指摘 5・8 巡目）。

    整形の仕方が変わったので、それより前に作った構造は古い水素座標を持つ。
    使い回すと、新しい版の成果物に古い構造から出た結果が載る。

    **真偽値では世代を区別できなかった**（8 巡目 [P2]）。入力の水素も動かして
    いた世代も `planar_nh_aligned: true` を記録するので、新しい版が「現行の
    構造」として使い回し、通常再開も再解析も旧い水素座標のまま成功した
    （3INS の B:Leu6 が 139.65° のはずが 160.41°、順位 7 のはずが 3 で検索点に
    入った）。だから**版**で判定する。

    ここでは**その世代をそのまま模す**（版を外し、真偽値だけ残す）。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    from kagigata.io.versions import PREP_CONDITIONING_VERSION

    meta_path = next(out.glob("rows/*/md/pose_0/system/system.json"))
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    assert stored["snapshot"]["conditioning_version"] == PREP_CONDITIONING_VERSION
    stored["snapshot"].pop("conditioning_version")
    # **前の世代は真偽値を残す。** これがあるだけでは使い回してはいけない。
    stored["snapshot"]["planar_nh_aligned"] = True
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    jsonio.reset_for_tests()
    assert _run(tmp_path, out) == ExitCode.OK
    stderr = capsys.readouterr().err

    assert "prep_snapshot_rebuild_old_conditioning" in stderr, "古い構造を使い回している"
    assert "prep_snapshot_reuse" not in stderr
    assert (
        json.loads(meta_path.read_text(encoding="utf-8"))["snapshot"]["conditioning_version"]
        == PREP_CONDITIONING_VERSION
    )


def test_a_recorded_bond_missed_by_the_guess_is_restored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**推定の取りこぼしも記録に合わせること**（レビュー指摘 6 巡目 [P1]）。

    はじめ「調製のトポロジは正しい結合を持っているので、推定が余分に付けたぶん
    だけが問題である」と書いたが、**推定は取りこぼしもする**。実測（付属の
    GLP-1R–チルゼパチド）— `subset_atoms.json` に R:TYR101 の CB–HB2
    （距離 1.246 Å）が記録されているのに距離推定ではこの 1 本が抜け、**水素が
    孤立したまま ProLIF に渡って `FragmentedResidueError`** で解析 0 件になった。

    記録が化学の出所で、距離の推定はその近似にすぎない。両方向に合わせる。
    """
    pytest.importorskip("prolif")

    from rdkit import Chem, RDLogger

    from kagigata.analysis.molecules import _match_recorded_bonds
    from kagigata.frame.subset import prep_bonds

    # **孤立した水素を作る。** 記録には結合があるのに推定が落とした状態を、
    # 推定の側から 1 本抜いて再現する（本番ではこれが距離の都合で起きる）。
    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    frame_pdb = next(out.glob("rows/*/md/pose_0/rep_0/subset_topology.pdb"))
    recorded = prep_bonds(frame_pdb.parent)
    assert recorded, "調製の結合が記録されていない"

    RDLogger.DisableLog("rdApp.*")
    guessed = Chem.MolFromPDBFile(
        str(frame_pdb), removeHs=False, sanitize=False, proximityBonding=True
    )
    editable = Chem.RWMol(guessed)
    hydrogen = next(
        bond
        for bond in guessed.GetBonds()
        if "H" in (bond.GetBeginAtom().GetSymbol(), bond.GetEndAtom().GetSymbol())
    )
    left, right = hydrogen.GetBeginAtomIdx(), hydrogen.GetEndAtomIdx()
    editable.RemoveBond(left, right)
    before = editable.GetMol()
    assert before.GetAtomWithIdx(left).GetDegree() == 0 or (
        before.GetAtomWithIdx(right).GetDegree() == 0
    ), "水素が孤立していないと、この経路を検めていない"

    after, dropped, added = _match_recorded_bonds(before, recorded)

    assert added >= 1, f"記録にある結合を足していない（落とした {dropped} / 足した {added}）"
    assert after.GetBondBetweenAtoms(left, right) is not None, "抜いた結合が戻っていない"


def test_reanalyze_refuses_another_conditioning_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**再解析も整形の版を検めること**（レビュー指摘 6・8 巡目 [P2]）。

    `run` の再開は構造の記録の `planar_nh_aligned` を見て作り直すが、再解析は
    埋没度の版しか見ていなかった。**古い記録にも版 45 がある**ので素通りし、
    古い水素配置のまま成功していた（実測: 同じ MDM2 の出力で、通常再開は 61 行で
    Trp23 のドナーがクエリ先頭に入るのに、`analyze --reanalyze` は 59 行のまま
    成功し、両方が解析版 45 を名乗った）。

    こちらは作り直せないので、名指しで拒否して再調製を案内する。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    # 正常な記録では通ること（対照）。
    jsonio.reset_for_tests()
    assert main(["analyze", "--reanalyze", "--output", str(out)]) == ExitCode.OK
    capsys.readouterr()

    # **両方の記録を前の世代にする。** 採点が読むのは `pose.json` の側である。
    # 真偽値だけを残すのが「入力の水素も動かしていた世代」の形である。
    meta_path = next(out.glob("rows/*/md/pose_0/system/system.json"))
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    stored["snapshot"].pop("conditioning_version", None)
    stored["snapshot"]["planar_nh_aligned"] = True
    meta_path.write_text(json.dumps(stored), encoding="utf-8")
    pose_path = meta_path.parent.parent / "pose.json"
    spec = json.loads(pose_path.read_text(encoding="utf-8"))
    snapshot = ((spec.get("provenance") or {}).get("system") or {}).get("snapshot")
    assert isinstance(snapshot, dict)
    snapshot.pop("conditioning_version", None)
    snapshot["planar_nh_aligned"] = True
    pose_path.write_text(json.dumps(spec), encoding="utf-8")
    csv_before = next(out.glob("rows/*/exports/pharmacophores.csv")).read_bytes()

    jsonio.reset_for_tests()
    code = main(["analyze", "--reanalyze", "--output", str(out)])
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])

    assert code != ExitCode.OK
    assert error["code"] == "stale_hydrogens"
    assert "--force-rerun prep_snapshot" in error["hint"]
    assert next(out.glob("rows/*/exports/pharmacophores.csv")).read_bytes() == csv_before, (
        "拒否なのに成果物を上書きしている"
    )


def test_an_interrupted_rebuild_does_not_claim_the_new_conditioning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**版は「完成している」という主張なので、完成してから書く**
    （レビュー指摘 9 巡目 [P2]）。

    版を `system.json` と一緒に書いていたので、**解析用 PDB を書く前に中断すると
    版だけが新しくなった**。そこから再開すると再利用の門を通って
    `prep_snapshot_reuse` になり、終了コード 0 で `pose.json` にも新しい版が載り、
    `analyze --reanalyze` まで旧座標の結果を成功として出した（実測: 3INS の
    B:Leu6 が 160.41°・順位 3 で検索点に入り、5-HT1B のフレーム 230 が 106 行で
    Val201 の H 結合が検索点から欠落）。

    **この中断位置からの再開でテストする**（家の方針: 各書き込み点での中断と再開）。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio
    from kagigata.io.versions import PREP_CONDITIONING_VERSION
    from kagigata.stages import snapshot as stage

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()

    meta_path = next(out.glob("rows/*/md/pose_0/system/system.json"))
    frame_pdb = next(out.glob("rows/*/md/pose_0/rep_0/subset_topology.pdb"))
    before = frame_pdb.read_bytes()

    # **旧い世代にしておく。** 再開が作り直す対象になる。
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    stored["snapshot"]["conditioning_version"] = "0"
    meta_path.write_text(json.dumps(stored), encoding="utf-8")

    class Interrupted(Exception):
        pass

    original = stage._write_frame

    def interrupt(*_args: Any, **_kwargs: Any) -> None:
        raise Interrupted("解析用 PDB を書く直前で中断する")

    stage._write_frame = interrupt  # type: ignore[assignment]
    try:
        jsonio.reset_for_tests()
        # **行の失敗として受け取られる**（パイプラインが例外を拾うので raise しない）。
        assert _run(tmp_path, out) != ExitCode.OK
    finally:
        stage._write_frame = original  # type: ignore[assignment]
    capsys.readouterr()

    # **中断の跡: 版は無く、解析用 PDB は旧いまま。**
    interrupted = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "conditioning_version" not in interrupted["snapshot"], (
        "解析用 PDB を書く前に版を主張している"
    )
    assert frame_pdb.read_bytes() == before, "中断したのに解析用 PDB が変わっている"

    # **そこからの再開は作り直す**（使い回さない）。
    jsonio.reset_for_tests()
    assert _run(tmp_path, out) == ExitCode.OK
    stderr = capsys.readouterr().err

    assert "prep_snapshot_reuse" not in stderr, "中断した出力を使い回している"
    assert "prep_snapshot_done" in stderr
    assert (
        json.loads(meta_path.read_text(encoding="utf-8"))["snapshot"]["conditioning_version"]
        == PREP_CONDITIONING_VERSION
    )


def test_an_interrupted_force_rerun_invalidates_the_old_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**作り直しに入る時点で古い完了記録を落とすこと**（レビュー指摘 10 巡目 [P2]）。

    9 巡目に「版は最後に書く」ことにしたが、**作り直しでは古い版がそのまま残る**
    ので足りなかった。作り直しの途中で中断すると、**新しい参照（`frame.json`）と
    古い完了記録（`system.json` の版）が混ざった出力**が残る。次の再開は版を見て
    `prep_snapshot_reuse` を選び、終了コード 0 で**更新後の入力ハッシュを来歴に
    載せながら旧座標の結果**を出した（実測: 3INS の B:Leu6 が 158.34°・厳格 1・
    順位 3 で検索点に入る。同じ入力の新規実行は 139.65°・厳格 0・順位 7）。

    書き始める前に版を落としておけば、どこで中断しても「未完了」として読める。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio
    from kagigata.io.versions import PREP_CONDITIONING_VERSION
    from kagigata.stages import snapshot as stage

    out = tmp_path / "run"
    assert _run(tmp_path, out) == ExitCode.OK
    capsys.readouterr()
    meta_path = next(out.glob("rows/*/md/pose_0/system/system.json"))
    assert (
        json.loads(meta_path.read_text(encoding="utf-8"))["snapshot"]["conditioning_version"]
        == PREP_CONDITIONING_VERSION
    )

    class Interrupted(Exception):
        pass

    original = stage._write_structure

    def interrupt(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise Interrupted("記録を書く直前で中断する")

    stage._write_structure = interrupt  # type: ignore[assignment]
    try:
        jsonio.reset_for_tests()
        assert _run(tmp_path, out, "--force-rerun", "prep_snapshot") != ExitCode.OK
    finally:
        stage._write_structure = original  # type: ignore[assignment]
    capsys.readouterr()

    # **中断の跡: 版が落ちている。** 記録そのものは診断のために残る。
    interrupted = json.loads(meta_path.read_text(encoding="utf-8"))["snapshot"]
    assert "conditioning_version" not in interrupted, "作り直しの途中なのに版が残っている"
    assert interrupted.get("receptor_chains"), "記録ごと消してしまっている"

    # **そこからの再開は作り直す。**
    jsonio.reset_for_tests()
    assert _run(tmp_path, out) == ExitCode.OK
    stderr = capsys.readouterr().err

    assert "prep_snapshot_reuse" not in stderr, "未完了の出力を使い回している"
    assert "prep_snapshot_done" in stderr
    assert (
        json.loads(meta_path.read_text(encoding="utf-8"))["snapshot"]["conditioning_version"]
        == PREP_CONDITIONING_VERSION
    )


def test_the_input_changed_hint_names_a_stage_that_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**案内したコマンドが実行できること**（レビュー指摘 11 巡目 [P3]）。

    入力 PDB を同じパスで更新すると参照の照合が `manifest_mismatch` で止まるが、
    共有の `check_reference_unchanged` が返すヒントは `--force-rerun prep` だった。
    **`prep` はこのモードに無い**ので、言われたとおりに打つと `invalid_argument`・
    終了コード 2 になる。**実行できないコマンドを案内するのは、案内が無いより
    悪い。**

    ここでは「ヒントの綴りをそのまま打って通ること」を検める。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    pdb = tmp_path / "complex.pdb"
    pdb.write_text(TOUCHING.read_text(encoding="utf-8"), encoding="utf-8")
    csv_path = tmp_path / "in.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["ID", "PDB", "LIGAND_CHAINS", "RECEPTOR_CHAINS"]
        )
        writer.writeheader()
        writer.writerow(
            {"ID": "ins1", "PDB": str(pdb), "LIGAND_CHAINS": "B", "RECEPTOR_CHAINS": "A"}
        )
    out = tmp_path / "run"
    base = ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)]

    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK
    capsys.readouterr()

    # **同じパスの入力を更新する。** 原子 1 つを 0.20 Å 動かす。
    moved: list[str] = []
    done = False
    for line in pdb.read_text(encoding="utf-8").splitlines(keepends=True):
        if not done and line.startswith("ATOM") and line[21] == "B":
            moved.append(line[:30] + f"{float(line[30:38]) + 0.20:8.3f}" + line[38:])
            done = True
            continue
        moved.append(line)
    assert done, "動かす原子が無い"
    pdb.write_text("".join(moved), encoding="utf-8")

    jsonio.reset_for_tests()
    assert main(base) != ExitCode.OK
    error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert error["code"] == "manifest_mismatch"

    # **ヒントから綴りを取り出して、そのまま打つ。**
    stage = re.search(r"--force-rerun ([a-z_]+)", error["hint"])
    assert stage, f"ヒントに綴りが無い: {error['hint']}"

    from kagigata.runner.dag import stages_for

    assert stage.group(1) in {item.name for item in stages_for("snapshot")}, (
        f"このモードに無いステージを案内している: {stage.group(1)}"
    )
    jsonio.reset_for_tests()
    assert main([*base, "--force-rerun", stage.group(1)]) == ExitCode.OK, (
        "案内したコマンドが通らない"
    )


def test_the_changed_csv_hint_names_recoveries_that_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**案内した手順が実際に通ること**（レビュー指摘 12 巡目 [P3]）。

    11 巡目に直したのは「PDB の中身が変わった」経路だけだった。**入力 CSV 自体を
    変えると、PDB より先に CSV のハッシュが照合される**ので別の経路になる。
    そこのヒストは `--force-rerun md`（通常再開）と `--force-rerun prep`（再解析）で、
    どちらも**このモードに無い**ので終了コード 2 になる。

    さらに悪いことに、在る `prep_snapshot` を指定しても同じ `manifest_mismatch` で
    止まる — **この経路は `--force-rerun` では直らない**（検査が
    `check_compatible` の中で走り、あの関数は `force_rerun` を受け取りもしない）。

    だからヒントは「新しい出力先で走らせる」「入力を元に戻す」の 2 つを出す。
    ここでは**その 2 つを実際に実行して通ること**を検める。
    """
    pytest.importorskip("prolif")

    from kagigata import jsonio

    first = tmp_path / "a.pdb"
    second = tmp_path / "b.pdb"
    for path in (first, second):
        path.write_text(TOUCHING.read_text(encoding="utf-8"), encoding="utf-8")

    csv_path = tmp_path / "in.csv"

    def point_at(pdb: Path) -> None:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["ID", "PDB", "LIGAND_CHAINS", "RECEPTOR_CHAINS"]
            )
            writer.writeheader()
            writer.writerow(
                {"ID": "ins1", "PDB": str(pdb), "LIGAND_CHAINS": "B", "RECEPTOR_CHAINS": "A"}
            )

    out = tmp_path / "run"
    base = ["run", "--mode", "snapshot", "--input", str(csv_path), "--output", str(out)]
    point_at(first)
    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK
    capsys.readouterr()

    # **CSV 自体を変える。** 行は同じで、指す PDB が別ファイルになる。
    point_at(second)

    for command, code in (
        (base, "manifest_mismatch"),
        (["analyze", "--reanalyze", "--output", str(out)], "input_changed"),
    ):
        jsonio.reset_for_tests()
        assert main(command) != ExitCode.OK
        error = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
        assert error["code"] == code, error
        hint = error["hint"]
        # **`--force-rerun` を案内しないこと。** この経路では直らない。
        assert "--force-rerun" not in hint.split("**`--force-rerun` では直らない**")[0], (
            f"直らない手段を案内している: {hint}"
        )
        assert "新しい出力先" in hint and "元に戻し" in hint, hint

    # **案内 (1): 変更後の入力を新しい出力先で走らせる。**
    jsonio.reset_for_tests()
    assert (
        main(
            [
                "run",
                "--mode",
                "snapshot",
                "--input",
                str(csv_path),
                "--output",
                str(tmp_path / "new"),
            ]
        )
        == ExitCode.OK
    ), "案内した「新しい出力先」が通らない"
    capsys.readouterr()

    # **案内 (2): 入力を元に戻して、この出力先を使い続ける。**
    point_at(first)
    jsonio.reset_for_tests()
    assert main(["analyze", "--reanalyze", "--output", str(out)]) == ExitCode.OK, (
        "案内した「元に戻す」が通らない"
    )
    capsys.readouterr()
    jsonio.reset_for_tests()
    assert main(base) == ExitCode.OK


def test_every_force_rerun_hint_names_a_real_stage() -> None:
    """**案内する `--force-rerun` の綴りが、どこかのモードに在ること。**

    レビュー指摘 11・12 巡目 [P3] は同じ形で 2 度来た。綴りを 1 つずつ直しても
    **`src/` には他にも 8 件残っていた** — しかも `prep` は
    **どのモードにも無い**（small-molecule は `prep_receptor` / `prep_ligand`、
    ppi は `prep_complex`、snapshot は `prep_snapshot`）。MD の `--force-rerun` は
    `md` 以外を黙って無視するので、言われたとおり打っても同じ拒否に戻るだけ
    だった（`cli.py` の help が「いまは `md` のみ」と書いている）。

    **1 件ずつ直すのをやめて、機械で守る。** 文面にステージ名を書くなら、
    その綴りが実在すること。
    """
    import re as regex
    from pathlib import Path as FilePath

    from kagigata.runner.dag import stages_for

    known = {
        stage.name for mode in ("small-molecule", "ppi", "snapshot") for stage in stages_for(mode)
    }
    source = FilePath(__file__).resolve().parents[2] / "src" / "kagigata"
    found: dict[str, list[str]] = {}
    for path in sorted(source.rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name in regex.findall(r"--force-rerun ([a-z_]+)", line):
                if name not in known:
                    found.setdefault(name, []).append(f"{path.name}:{number}")

    assert found == {}, f"実在しないステージを案内している: {found}"


def test_snapshot_ranks_are_ordered_and_prep_seed_is_recorded(finished: dict[str, Any]) -> None:
    from kagigata.seeds import seed_for

    manifest = json.loads((finished["run_dir"] / "manifest.json").read_text())
    assert manifest["row_ids"] == ["ins1"]
    assert manifest["derived_seeds"] == {
        "ins1/prep_snapshot": seed_for(manifest["seed"], "ins1", 0, 0, stage="prep_snapshot")
    }
    rows = read_rows(finished["exports"] / "pharmacophores.csv")
    ranks = [int(row["snapshot_rank"]) for row in rows if row["snapshot_rank"]]
    assert ranks and ranks == sorted(ranks)


def test_rank_refuses_all_skipped_snapshot(
    finished: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    csv = finished["exports"] / "pharmacophores.csv"
    before = csv.read_bytes()
    code, result = cli(capsys, "rank", "--output", str(finished["run_dir"]))
    assert code == ExitCode.FAILURE
    assert result["ok"] is False
    assert result["skipped_rows"]
    assert csv.read_bytes() == before
