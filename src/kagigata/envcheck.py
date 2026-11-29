"""`kagigata doctor` の中身。実行環境が本当に使えるかを機械可読に報告する。

ankyra の `doctor --json` と同じ役割だが、本プロダクトでは**検査が1つ増えている**:
OpenMM の CUDA プラットフォームで実際にコンテキストを作って積分する
（`_cuda_probe`）。`import openmm` が通ることと、その OpenMM が sm_120 向けの
カーネルを吐けることは別だからで、ここが M0 の de-risk の要点。

報告は「全部まとめて1個の JSON」。AI エージェントが1回の呼び出しで環境の全体を
把握できるようにする。失敗した検査があっても他を飛ばさず、全部やってから返す。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from . import PROGRAM_NAME, __version__
from .files import free_disk_gb
from .gpu import MachineGpu, free_gpus, query_machine_gpus

#: 版数を報告するライブラリ。import できなければその理由を載せる。
#: ここに並ぶものが揃っていなければ、このツールは動かない。
REQUIRED_MODULES: Final[tuple[str, ...]] = (
    "numpy",
    "pandas",
    "pydantic",
    "click",
    "yaml",
    "rdkit",
    "openmm",
    "prolif",
    "MDAnalysis",
    "pdbfixer",
    "meeko",
    "vina",
)

#: 無くても大半の機能が動くもの。
OPTIONAL_MODULES: Final[tuple[str, ...]] = (
    "openff.toolkit",
    "openmmforcefields",
    "mdtraj",
    "pyarrow",
    "sklearn",
    "pynvml",
)

#: Blackwell（RTX PRO 6000）の compute capability。これを見たら sm_120 向けの
#: カーネルが要る、という判断の根拠にする。
BLACKWELL_CAPABILITY: Final = (12, 0)

#: CUDA 探針のタイムアウト（秒）。カーネルの初回 compile を含むので余裕を見る。
CUDA_PROBE_TIMEOUT_S: Final = 300


@dataclass
class Check:
    """1つの検査の結果。"""

    name: str
    ok: bool
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.name, "ok": self.ok, "summary": self.summary}
        if self.detail:
            payload["detail"] = self.detail
        return payload


#: import 名と配布物名が違うもの。版は配布物のメタデータから読むのが正しく、
#: `module.__version__` は click のように非推奨化されることがある。
_DISTRIBUTION_NAMES: Final[dict[str, str]] = {
    "yaml": "PyYAML",
    "sklearn": "scikit-learn",
    "openff.toolkit": "openff-toolkit",
    "pynvml": "nvidia-ml-py",
}


def _version_of(name: str, module: Any) -> str:
    """モジュールの版を読む。配布物のメタデータを優先する。"""
    from importlib.metadata import PackageNotFoundError, version

    for candidate in (_DISTRIBUTION_NAMES.get(name), name, name.replace(".", "-")):
        if not candidate:
            continue
        try:
            return version(candidate)
        except PackageNotFoundError:
            continue
        except Exception:
            break
    # メタデータから読めないもの（openmm は __version__ 相当を version.version に置く）
    for attribute in ("__version__", "version"):
        found = getattr(module, attribute, None)
        if isinstance(found, str):
            return found
        nested = getattr(found, "version", None)
        if isinstance(nested, str):
            return nested
    return "unknown"


def module_versions(names: tuple[str, ...]) -> dict[str, Any]:
    """各モジュールを import して版を読む。失敗はその理由を文字列で残す。"""
    import importlib

    found: dict[str, Any] = {}
    for name in names:
        try:
            module = importlib.import_module(name)
        except Exception as error:
            found[name] = {"ok": False, "error": f"{type(error).__name__}: {error}"}
            continue
        found[name] = {"ok": True, "version": _version_of(name, module)}
    return found


def check_modules() -> Check:
    """必須モジュールが揃っているか。"""
    required = module_versions(REQUIRED_MODULES)
    optional = module_versions(OPTIONAL_MODULES)
    missing = sorted(name for name, info in required.items() if not info["ok"])
    return Check(
        name="modules",
        ok=not missing,
        summary=(
            "必須モジュールは揃っている"
            if not missing
            else f"必須モジュールが入っていない: {', '.join(missing)}"
        ),
        detail={"required": required, "optional": optional, "missing": missing},
    )


def check_gpus(machine: list[MachineGpu] | None = None) -> Check:
    """GPU を UUID 付きで一覧し、空いているものを示す。

    空いている GPU を名指しするのは、`--gpu-ids` に既定値が無いため。
    利用者と AI エージェントは、この出力を見て何を渡すかを決める。
    """
    rows = query_machine_gpus() if machine is None else list(machine)
    if not rows:
        return Check(
            name="gpus",
            ok=False,
            summary="GPU を1枚も見つけられなかった（NVML が応答しない、またはドライバが無い）",
            detail={"gpus": [], "free": []},
        )
    idle = free_gpus(rows)
    blackwell = [g for g in rows if g.compute_capability == BLACKWELL_CAPABILITY]
    return Check(
        name="gpus",
        ok=bool(idle),
        summary=(
            f"GPU {len(rows)} 枚、うち空き {len(idle)} 枚"
            f"（{', '.join(str(g.index) for g in idle)}）"
            if idle
            else f"GPU {len(rows)} 枚、空きは無い（全てに他ジョブが載っている）"
        ),
        detail={
            "gpus": [g.to_payload() for g in rows],
            "free": [g.index for g in idle],
            "free_uuids": [g.uuid for g in idle],
            "suggested_gpu_ids": ",".join(str(g.index) for g in idle) or None,
            "n_blackwell": len(blackwell),
        },
    )


def check_openmm_platform(platform_name: str = "CUDA", device_index: str | None = None) -> Check:
    """OpenMM の `platform_name` で実際にコンテキストを作って 10 ステップ積分する。

    別プロセスで走らせる（`_cuda_probe` の docstring を参照）。segfault しても
    doctor は生き残り、「この検査は失敗」と報告できる。
    """
    command = [sys.executable, "-m", "kagigata._cuda_probe", platform_name]
    if device_index is not None:
        command.append(device_index)
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=CUDA_PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return Check(
            name=f"openmm_{platform_name.lower()}",
            ok=False,
            summary=f"OpenMM の {platform_name} 検査が {CUDA_PROBE_TIMEOUT_S} 秒で終わらなかった",
            detail={"timeout_s": CUDA_PROBE_TIMEOUT_S},
        )

    payload: dict[str, Any]
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        # 探針がクラッシュして JSON を出せなかった。これ自体が答え。
        return Check(
            name=f"openmm_{platform_name.lower()}",
            ok=False,
            summary=f"OpenMM の {platform_name} 検査が異常終了した（終了コード {completed.returncode}）",
            detail={
                "returncode": completed.returncode,
                "stdout": completed.stdout[-2000:],
                "stderr": completed.stderr[-2000:],
            },
        )

    if payload.get("ok"):
        return Check(
            name=f"openmm_{platform_name.lower()}",
            ok=True,
            summary=(
                f"OpenMM {payload.get('openmm_version')} が {platform_name} で "
                f"{payload.get('n_steps')} ステップ積分できた"
            ),
            detail=payload,
        )
    return Check(
        name=f"openmm_{platform_name.lower()}",
        ok=False,
        summary=(
            f"OpenMM の {platform_name} が使えない"
            f"（{payload.get('stage')}: {payload.get('error')}）"
        ),
        detail={**payload, "stderr": completed.stderr[-2000:]},
    )


def check_disk(path: str | Path = ".", min_free_gb: float = 20.0) -> Check:
    """書き込み先の空き容量。

    共有ファイルシステムなので、ここで足りていても run の途中で尽き得る。
    だから run 側は**各 MD ジョブの直前**にも検査する。ここはあくまで入口の確認。
    """
    target = Path(path)
    try:
        free = free_disk_gb(target if target.exists() else Path.cwd())
    except OSError as error:
        return Check(
            name="disk",
            ok=False,
            summary=f"空き容量を調べられなかった: {error}",
            detail={"path": str(target)},
        )
    writable = os.access(target if target.exists() else Path.cwd(), os.W_OK)
    ok = free >= min_free_gb and writable
    if not writable:
        summary = f"{target} に書き込めない"
    elif free < min_free_gb:
        summary = f"空き {free:.1f} GB が下限 {min_free_gb:.1f} GB を下回っている"
    else:
        summary = f"空き {free:.1f} GB"
    return Check(
        name="disk",
        ok=ok,
        summary=summary,
        detail={
            "path": str(target),
            "free_gb": round(free, 2),
            "min_free_gb": min_free_gb,
            "writable": writable,
        },
    )


def check_executables() -> Check:
    """外部コマンド。Vina は Python バインディングを使うので必須ではないが、
    あることを報告しておく（バイナリでの検証に使えるため）。"""
    found = {name: shutil.which(name) for name in ("vina", "nvidia-smi", "obabel")}
    return Check(
        name="executables",
        ok=True,
        summary="外部コマンドの有無を記録した（いずれも必須ではない）",
        detail=found,
    )


def doctor_report(
    *,
    require_cuda: bool = False,
    gpu_ids: str | None = None,
    work_dir: str | Path = ".",
    min_free_gb: float = 20.0,
) -> tuple[dict[str, Any], bool]:
    """すべての検査を走らせて、1個の報告と「全部通ったか」を返す。

    `require_cuda` が真のときだけ CUDA 検査の失敗を全体の失敗とみなす。偽のときも
    検査自体は走らせて結果を載せる（GPU の無い CI でも報告の形が変わらないように）。
    """
    checks: list[Check] = [check_modules(), check_gpus()]

    device_index: str | None = None
    if gpu_ids:
        # DeviceIndex は CUDA device 番号で指定する。プール解決を通さずに渡された
        # 値をそのまま使うのは doctor が診断用であるため（run 側は resolve_pool を通す）。
        device_index = gpu_ids.replace(" ", "")

    cuda_check = check_openmm_platform("CUDA", device_index)
    checks.append(cuda_check)
    if not cuda_check.ok:
        # CUDA が駄目なとき、OpenMM そのものが壊れているのか CUDA だけなのかを
        # 切り分けられるようにしておく。
        checks.append(check_openmm_platform("CPU"))

    checks.append(check_disk(work_dir, min_free_gb))
    checks.append(check_executables())

    def is_fatal(check: Check) -> bool:
        if check.ok:
            return False
        if check.name == "openmm_cuda":
            return require_cuda
        if check.name in {"gpus", "openmm_cpu"}:
            return require_cuda
        return True

    failures = [c.name for c in checks if is_fatal(c)]
    report = {
        "program": PROGRAM_NAME,
        "version": __version__,
        "python": sys.version.split()[0],
        "require_cuda": require_cuda,
        "checks": [c.to_payload() for c in checks],
        "n_failed": len(failures),
        "failed": failures,
    }
    return report, not failures


__all__ = [
    "BLACKWELL_CAPABILITY",
    "OPTIONAL_MODULES",
    "REQUIRED_MODULES",
    "Check",
    "check_disk",
    "check_executables",
    "check_gpus",
    "check_modules",
    "check_openmm_platform",
    "doctor_report",
    "module_versions",
]
