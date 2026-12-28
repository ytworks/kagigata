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
from .errors import KagigataError
from .files import free_disk_gb
from .gpu import MachineGpu, free_gpus, query_machine_gpus, resolve_pool, visible_gpus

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
    "nv_openmm_plugin": "nv-openmm-plugin",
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


def _conda_version(package: str) -> str | None:
    """conda のメタデータから版を読む。

    cuPotential のプラグインは `__version__` も Python の配布メタデータも持たない
    （conda 専用パッケージ）ので、`conda-meta/` を見るしかない。版を記録しないと、
    速度が変わったときに何が原因か分からなくなる。
    """
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    found = sorted(Path(prefix, "conda-meta").glob(f"{package}-*.json"))
    if not found:
        return None
    # ファイル名は <name>-<version>-<build>.json
    stem = found[-1].stem
    rest = stem[len(package) + 1 :]
    return rest.rsplit("-", 1)[0] or None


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
    # NVML は CUDA_VISIBLE_DEVICES で隠した GPU も返す。run に渡せる空きだけを示す。
    try:
        visible = {g.machine_index: g.cuda_index for g in visible_gpus(rows)}
    except KagigataError as error:
        return Check(
            name="gpus",
            ok=False,
            summary=error.message,
            detail={"gpus": [g.to_payload() for g in rows], "free": [], **error.to_payload()},
        )
    idle = [g for g in free_gpus(rows) if g.index in visible and g.uuid.startswith("GPU-")]
    blackwell = [g for g in rows if g.compute_capability == BLACKWELL_CAPABILITY]
    return Check(
        name="gpus",
        ok=bool(idle),
        summary=(
            f"GPU {len(rows)} 枚、うち空き {len(idle)} 枚"
            f"（{', '.join(str(g.index) for g in idle)}）"
            if idle
            else f"GPU {len(rows)} 枚、可視範囲に空きは無い"
        ),
        detail={
            "gpus": [{**g.to_payload(), "cuda_index": visible.get(g.index)} for g in rows],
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
        if not isinstance(payload, dict) or not isinstance(payload.get("ok"), bool):
            raise ValueError("探針の出力が不正")
        # 終了時に CUDA の後始末で異常終了した場合も、直前の成功 JSON を信用しない。
        if payload["ok"] and completed.returncode != 0:
            raise ValueError("探針が成功報告の後に異常終了した")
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

    if (
        payload["ok"]
        and platform_name == "CUDA"
        and (
            payload.get("platform") != "CUDA"
            or payload.get("precision") != "mixed"
            or not payload.get("device_index")
            or (device_index is not None and payload["device_index"] != device_index)
        )
    ):
        return Check(
            name="openmm_cuda",
            ok=False,
            summary="探針の報告から要求した GPU と混合精度を確認できない",
            detail=payload,
        )
    if payload["ok"]:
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


def check_cupotential() -> Check:
    """cuPotential（NVIDIA の OpenMM プラグイン）が使えるか。

    **これは速度のためだけの検査ではない。** この箱での実測で stock OpenMM の
    約 2.9 倍（49k 原子で 3300 対 1139 ns/day、ポテンシャルエネルギーは 0.01% 以内で
    一致）だったので、MD の既定バックエンドにしている。無ければ stock に落ちるだけで
    動くので、失敗は致命ではない。

    プラグインは conda-forge に無く、NVIDIA の GitHub リリースから入る early access
    なので、版を記録して出力に残す（相互作用の数値ではないが、速度と再現性に効く）。
    """
    try:
        import nv_openmm_plugin as plugin
    except Exception as error:
        return Check(
            name="cupotential",
            ok=False,
            summary=f"cuPotential が使えない（stock OpenMM で動く）: {type(error).__name__}",
            detail={
                "error": str(error),
                "fallback": "md.backend を openmm にすると明示的に stock を使う",
            },
        )
    version = _conda_version("nv-openmm-plugin") or _version_of("nv_openmm_plugin", plugin)
    required = {
        "cuda-version": ">=13.4,<13.5",
        "cuda-nvrtc": ">=13.4,<13.5",
        "libnvjitlink": ">=13.4,<13.5",
        "libcufft": ">=12.4,<12.5",
    }
    return Check(
        name="cupotential",
        ok=True,
        summary=f"cuPotential {version} を import できた（MD の既定バックエンド）",
        detail={
            "version": str(version),
            "requires": required,
            "note": (
                "libnvjitlink が 13.5 に上がるとプラグインの要求を満たさなくなる。"
                "ロックで範囲を固定している理由"
            ),
        },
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


def _check_cuda(machine: list[MachineGpu], gpus: Check, gpu_ids: str | None) -> Check:
    """run と同じ指定を、コンテナ内で実際に見える CUDA の番号に直す。"""
    if gpu_ids is None:
        # NVML が応答しない場合も、空きを確認できない GPU に自動配置しない。
        if not gpus.ok:
            return Check("openmm_cuda", False, gpus.summary, {"stage": "selection"})
        gpu_ids = str(gpus.detail["free"][0])
    try:
        pool = resolve_pool(gpu_ids, machine=machine)
    except KagigataError as error:
        return Check(
            "openmm_cuda", False, error.message, {"stage": "selection", **error.to_payload()}
        )
    check = check_openmm_platform("CUDA", ",".join(str(g.cuda_index) for g in pool))
    check.detail["gpu_uuids"] = [g.uuid for g in pool]
    return check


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
    machine = query_machine_gpus()
    gpus = check_gpus(machine)
    checks: list[Check] = [check_modules(), gpus]
    cuda_check = _check_cuda(machine, gpus, gpu_ids)
    checks.append(cuda_check)
    checks.append(check_cupotential())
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
        # cuPotential が無いことは致命にしない（stock OpenMM で動く）。
        return check.name != "cupotential"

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
    "check_cupotential",
    "check_disk",
    "check_executables",
    "check_gpus",
    "check_modules",
    "check_openmm_platform",
    "doctor_report",
    "module_versions",
]
