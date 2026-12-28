"""GPU が無い CI でも doctor の選択と実効条件の判定を確かめる。"""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from kagigata import _cuda_probe, envcheck
from kagigata.cli import main
from kagigata.errors import ExitCode
from kagigata.gpu import GpuProcess, MachineGpu


@pytest.fixture
def probe_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    machine = [
        MachineGpu(
            i,
            f"GPU-{i}",
            "test",
            0,
            96_000,
            90_000,
            (12, 0),
            (GpuProcess(987654, 300, "foreign"),) if i == 3 else (),
        )
        for i in range(4)
    ]
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setattr(envcheck, "query_machine_gpus", lambda: machine)
    monkeypatch.setattr(envcheck, "check_modules", lambda: envcheck.Check("modules", True, "ok"))
    monkeypatch.setattr(
        envcheck, "check_cupotential", lambda: envcheck.Check("cupotential", False, "absent")
    )
    calls: list[tuple[str, str | None]] = []

    def probe(name: str, index: str | None = None) -> envcheck.Check:
        calls.append((name, index))
        return envcheck.Check(f"openmm_{name.lower()}", True, "ok")

    monkeypatch.setattr(envcheck, "check_openmm_platform", probe)
    return calls


@pytest.mark.parametrize(
    ("args", "device", "uuids"),
    [
        ([], "1", ["GPU-1"]),
        (["--gpu-ids", "1, GPU-2"], "1,0", ["GPU-1", "GPU-2"]),
    ],
)
def test_doctor_maps_visible_free_gpus_like_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    probe_calls: list[tuple[str, str | None]],
    args: list[str],
    device: str,
    uuids: list[str],
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,1,3")
    assert main(["doctor", "--require-cuda", "--min-free-gb", "0", *args]) == ExitCode.OK
    checks = {c["name"]: c for c in json.loads(capsys.readouterr().out)["checks"]}
    gpus = checks["gpus"]["detail"]
    assert gpus["suggested_gpu_ids"] == "1,2"  # 0 は不可視、3 は使用中
    assert gpus["free_uuids"] == ["GPU-1", "GPU-2"]
    assert [g["cuda_index"] for g in gpus["gpus"]] == [None, 1, 0, 2]
    assert checks["openmm_cuda"]["detail"]["gpu_uuids"] == uuids
    assert probe_calls == [("CUDA", device)]


@pytest.mark.parametrize(
    ("mask", "ids"),
    [("2,1", "0"), ("2,3", "3"), ("3", None), ("", None), ("MIG-1", None), ("1", "1,GPU-1")],
)
def test_doctor_never_probes_hidden_busy_or_duplicate_gpus(
    monkeypatch: pytest.MonkeyPatch,
    probe_calls: list[tuple[str, str | None]],
    mask: str,
    ids: str | None,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    report, ok = envcheck.doctor_report(require_cuda=True, gpu_ids=ids, min_free_gb=0)
    assert not ok and "openmm_cuda" in report["failed"]
    assert probe_calls == [("CPU", None)]


@pytest.mark.parametrize("ids", [None, "0", "GPU-1"])
def test_nvml_failure_keeps_cpu_diagnostics_without_choosing_an_unknown_device(
    monkeypatch: pytest.MonkeyPatch, probe_calls: list[tuple[str, str | None]], ids: str | None
) -> None:
    monkeypatch.setattr(envcheck, "query_machine_gpus", lambda: [])
    report, ok = envcheck.doctor_report(require_cuda=True, gpu_ids=ids, min_free_gb=0)
    assert not ok and {"gpus", "openmm_cuda"}.issubset(report["failed"])
    assert probe_calls == [("CPU", None)]


@pytest.mark.parametrize(
    ("platform", "precision", "devices", "ok"),
    [
        ("CUDA", "mixed", "1, 0", True),
        ("CUDA", "single", "1,0", False),
        ("CUDA", "mixed", "0,1", False),
        ("CPU", "mixed", "1,0", False),
    ],
)
def test_probe_reads_actual_context_before_integration(
    monkeypatch: pytest.MonkeyPatch, platform: str, precision: str, devices: str, ok: bool
) -> None:
    mm = MagicMock()
    monkeypatch.setitem(sys.modules, "openmm", mm)
    monkeypatch.setattr(_cuda_probe, "_build_system", lambda *args: (MagicMock(), []))
    context = mm.Context.return_value
    actual = context.getPlatform.return_value
    actual.getName.return_value = platform
    actual.getPropertyValue.side_effect = lambda ctx, key: {
        "Precision": precision,
        "DeviceIndex": devices,
    }[key]
    context.getState.return_value.getPotentialEnergy.return_value.value_in_unit.return_value = 1.5
    result = _cuda_probe.probe("CUDA", "1,0")
    assert result["ok"] is ok, result
    assert mm.Context.call_args.args[-1] == {"Precision": "mixed", "DeviceIndex": "1,0"}
    step = mm.LangevinMiddleIntegrator.return_value.step
    if ok:
        assert result["precision"] == "mixed" and result["device_index"] == "1,0"
        step.assert_called_once_with(10)
    else:
        assert result["stage"] == "context"
        step.assert_not_called()


@pytest.mark.parametrize(("code", "precision"), [(-11, "mixed"), (0, "single"), (0, None)])
def test_probe_success_needs_clean_exit_and_verified_precision(
    monkeypatch: pytest.MonkeyPatch, code: int, precision: str | None
) -> None:
    payload = {"ok": True, "platform": "CUDA", "precision": precision, "device_index": "0"}
    completed = subprocess.CompletedProcess([], code, json.dumps(payload), "")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: completed)
    assert not envcheck.check_openmm_platform("CUDA", "0").ok
