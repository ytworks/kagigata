"""GPU のあるマシンでだけ回すテスト。**CI では回さない。**

ここに置くのは「GPU が実在することに依存する判定」で、CPU のみのランナーでは
意味が変わってしまうもの。GPU の無い環境で `pytest` を既定の選択（`tests/unit`）で
走らせると、このファイルは読まれない。

    scripts/in_docker.sh --gpus 6,7 python -m pytest tests/gpu -q

GPU 番号について。ホストで `--gpus 6,7` を指定したコンテナの中では、その2枚は
0 と 1 に見える。だから中で渡す `--gpu-ids` は外とは違う。この読み替えが要るのが
「GPU の同一性は UUID」という設計判断の理由。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kagigata import jsonio
from kagigata.cli import main
from kagigata.errors import ExitCode

pytestmark = pytest.mark.gpu

DATA = Path(__file__).parent.parent / "data"


@pytest.fixture(autouse=True)
def reset_emitter() -> None:
    jsonio.reset_for_tests()


def _free_gpu_ids() -> str:
    """空いている GPU を2枚まで選ぶ。無ければ skip。

    固定の番号を書かないのは、どのカードが空いているかがマシンの状況で変わるため。
    """
    from kagigata.gpu import free_gpus

    idle = free_gpus()
    if not idle:
        pytest.skip("空いている GPU が無い（他ジョブが全て使っている）")
    return ",".join(str(gpu.index) for gpu in idle[:2])


def _input_csv(tmp_path: Path) -> Path:
    path = tmp_path / "in.csv"
    path.write_text(
        f"ID,PDB,SMILES,X,Y,Z,DX,DY,DZ\nL1,{DATA / 'receptor.pdb'},CCO,1.0,8.0,0.0,20,24,20\n",
        encoding="utf-8",
    )
    return path


def test_doctor_require_cuda_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """**M0 の de-risk の本体。**

    OpenMM の CUDA で実際にコンテキストを作って 10 ステップ積分する。`import openmm`
    が通ることと sm_120 向けのカーネルを吐けることは別で、ここが落ちる組み合わせが
    実際にあった（cuda-nvrtc がドライバより新しいと PTX を読めない）。
    """
    code = main(["doctor", "--require-cuda", "--gpu-ids", _free_gpu_ids(), "--min-free-gb", "0"])
    report = json.loads(capsys.readouterr().out.strip())
    cuda = next(check for check in report["checks"] if check["name"] == "openmm_cuda")
    assert cuda["ok"], cuda
    assert cuda["detail"]["n_steps"] == 10
    assert isinstance(cuda["detail"]["potential_kj_per_mol"], float)
    assert code == ExitCode.OK


def test_doctor_reports_blackwell_capability(capsys: pytest.CaptureFixture[str]) -> None:
    """compute capability を報告すること。どの世代向けのカーネルが要るかの根拠。"""
    main(["doctor", "--min-free-gb", "0"])
    report = json.loads(capsys.readouterr().out.strip())
    gpus = next(check for check in report["checks"] if check["name"] == "gpus")
    assert gpus["detail"]["gpus"], "GPU が1枚も見えない"
    for gpu in gpus["detail"]["gpus"]:
        assert gpu["uuid"].startswith("GPU-"), "UUID を記録すること"
        assert gpu["compute_capability"]


def test_dry_run_records_gpu_uuids(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """**UUID で記録すること。** インデックスはコンテナ境界で意味が変わるので、
    マニフェストに書いた番号は別のコンテナでの再開に無価値になる。"""
    code = main(
        [
            "run",
            "--mode",
            "small-molecule",
            "--input",
            str(_input_csv(tmp_path)),
            "--output",
            str(tmp_path / "out"),
            "--gpu-ids",
            _free_gpu_ids(),
            "--dry-run",
        ]
    )
    plan = json.loads(capsys.readouterr().out.strip())
    assert code == ExitCode.OK
    assert plan["dry_run"] is True
    assert plan["gpu_uuids"], "GPU を UUID で記録すること"
    assert all(uuid.startswith("GPU-") for uuid in plan["gpu_uuids"])
    assert plan["n_md_jobs"] == 5 * 3, "既定は top_n=5 × replicas=3"
    assert plan["estimated_hours"] > 0


def test_dry_run_writes_only_the_plan(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """着手前の見積りが run の状態を作ってしまってはいけない。"""
    out = tmp_path / "out"
    main(
        [
            "run",
            "--mode",
            "small-molecule",
            "--input",
            str(_input_csv(tmp_path)),
            "--output",
            str(out),
            "--gpu-ids",
            _free_gpu_ids(),
            "--dry-run",
        ]
    )
    capsys.readouterr()
    written = sorted(p.name for p in out.iterdir())
    assert written == [".kagigata.lock", "plan.json"], (
        f"plan.json とロック以外を書いている: {written}"
    )


def test_busy_gpu_is_refused_with_the_foreign_pid(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """他ジョブが載った GPU を黙って共有せず、相手の PID を名指しして落ちること。

    このマシンでは cuFEP が一部のカードを使っている。空いているカードしか無い
    状況では確かめられないので、その場合は skip する。
    """
    from kagigata.gpu import free_gpus, query_machine_gpus

    machine = query_machine_gpus()
    if not machine:
        pytest.skip("NVML が応答しない")
    idle = {gpu.index for gpu in free_gpus(machine)}
    busy = [gpu for gpu in machine if gpu.index not in idle]
    if not busy:
        pytest.skip("使用中の GPU が無いので、拒否の経路を確かめられない")

    code = main(
        [
            "run",
            "--mode",
            "small-molecule",
            "--input",
            str(_input_csv(tmp_path)),
            "--output",
            str(tmp_path / "out"),
            "--gpu-ids",
            str(busy[0].index),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()
    assert code == ExitCode.RESOURCE, "資源の拒否は 5（時間を置けば解消し得る）"
    assert captured.out == "", "拒否のときに標準出力を汚さない"
    error = json.loads(captured.err.strip())
    assert error["code"] == "gpu_busy"
    assert busy[0].uuid in error["message"], "GPU を UUID で名指しすること"
    assert "--allow-busy-gpus" in error["hint"]
