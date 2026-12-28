"""計算バックエンド。cuPotential と stock OpenMM を同じ口で扱う。

cuFEP の `backends/` から取り込み、kagigata に要らない部分（alchemical state の
扱い）を落としたもの。**既定は cuPotential** — この箱での実測で stock の約 2.9 倍
（49k 原子で 3300 対 1139 ns/day、ポテンシャルエネルギーは 0.01% 以内で一致）。

プラグイン 0.3.5 の要求（**実際に全部踏んだ**）:

- `NonbondedForce` が厳密に 1 つ、`PME` または `LJPME`
- `ewaldErrorTolerance = 5e-4` **厳密に**
- 箱の各辺がカットオフの **3 倍以上**
- 精度は `mixed` か `single`（`double` は不可）
- CUDA の構成要素が 13.4 で揃っていること（`libnvjitlink` が 13.5 に上がると
  `CUFFT_NVJITLINK_FAILURE` で落ちる）

プラグインが無い環境では stock に落ちる。`doctor` が両方を検査し、cuPotential が
無いことは致命にしない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Protocol

from ..errors import EnvironmentNotReady, ErrorCode

#: プラグイン 0.3.5 が要求する Ewald 許容誤差。**厳密に一致していないと拒否される。**
REQUIRED_EWALD_TOLERANCE: Final = 5e-4

#: 箱の各辺に要るカットオフの倍数。
MIN_BOX_CUTOFF_RATIO: Final = 3.0


class BackendError(EnvironmentNotReady):
    """バックエンドを使えない。終了コードは 4（環境の不足）。"""


class Backend(Protocol):
    """系・積分器・バロスタット・コンテキストを作る口。

    cuFEP の `Backend` と同じ形にしてある（移植と差し替えを容易にするため）。
    """

    name: str
    precision: str

    def available(self) -> tuple[bool, str]:
        """使えるか。使えない理由も返す。"""
        ...

    def prepare_system(self, system: Any) -> Any:
        """系をこのバックエンド向けに直す。stock では何もしない。"""
        ...

    def make_integrator(
        self, temperature: Any, friction: Any, timestep: Any, seed: int = 0
    ) -> Any: ...

    def make_isotropic_barostat(
        self, pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
    ) -> Any: ...

    def make_membrane_barostat(
        self, pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
    ) -> Any:
        """膜用のバロスタット。**膜タンパク質では等方バロスタットを使えない**
        （膜面内と法線方向を別に扱う必要がある）。"""
        ...


@dataclass
class StockOpenMM:
    """stock の OpenMM。cuPotential が無い環境のフォールバック。"""

    name: str = "openmm"
    precision: str = "mixed"

    def available(self) -> tuple[bool, str]:
        try:
            import openmm as mm

            mm.Platform.getPlatformByName("CUDA")
        except Exception as error:
            return False, str(error)
        return True, "stock OpenMM の CUDA プラットフォームが使える"

    def prepare_system(self, system: Any) -> Any:
        return system

    def make_integrator(self, temperature: Any, friction: Any, timestep: Any, seed: int = 0) -> Any:
        import openmm as mm

        integrator = mm.LangevinMiddleIntegrator(temperature, friction, timestep)
        integrator.setRandomNumberSeed(int(seed))
        integrator.setConstraintTolerance(1e-6)
        return integrator

    def make_isotropic_barostat(
        self, pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
    ) -> Any:
        import openmm as mm

        barostat = mm.MonteCarloBarostat(pressure, temperature, int(frequency))
        barostat.setRandomNumberSeed(int(seed))
        return barostat

    def make_membrane_barostat(
        self, pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
    ) -> Any:
        import openmm as mm

        barostat = mm.MonteCarloMembraneBarostat(
            pressure,
            0.0 * mm.unit.bar * mm.unit.nanometer,  # 表面張力 0 = 面積を自由にする
            temperature,
            mm.MonteCarloMembraneBarostat.XYIsotropic,
            mm.MonteCarloMembraneBarostat.ZFree,
            int(frequency),
        )
        barostat.setRandomNumberSeed(int(seed))
        return barostat


@dataclass
class CuPotential:
    """NVIDIA の cuPotential プラグイン。

    stock の `NonbondedForce`（PME）を `nv.NonbondedForce` に差し替え、
    プラグインの積分器とバロスタットを使う。他の力は stock の CUDA カーネルに残る。
    """

    name: str = "cupotential"
    precision: str = "mixed"
    #: プラグインの積分器を使うか。使うと重心運動の除去を自分でやる。
    use_plugin_integrator: bool = True

    def _plugin(self) -> Any:
        try:
            import nv_openmm_plugin as plugin
        except Exception as error:
            raise BackendError(
                ErrorCode.DEPENDENCY_NOT_FOUND,
                f"cuPotential（nv_openmm_plugin）が使えない: {error}",
                "md.backend を openmm にすると stock OpenMM で動く（実測で約 1/2.9 の速度）",
            ) from error
        return plugin

    def available(self) -> tuple[bool, str]:
        try:
            self._plugin()
            import openmm as mm

            mm.Platform.getPlatformByName("CUDA")
        except Exception as error:
            return False, str(error)
        return True, "cuPotential が使える"

    @staticmethod
    def check_system(system: Any) -> None:
        """プラグインが受け取れる系かを先に確かめる。

        **全部実際に踏んだ条件。** 黙って失敗させるより、何が足りないかを言って落ちる。
        """
        import openmm as mm
        from openmm import unit

        nonbonded = [force for force in system.getForces() if isinstance(force, mm.NonbondedForce)]
        if len(nonbonded) != 1:
            raise BackendError(
                ErrorCode.SYSTEM_BUILD_FAILED,
                f"NonbondedForce が {len(nonbonded)} 個ある（cuPotential は 1 個を要求）",
                "系の組み立てを見直すこと",
            )
        force = nonbonded[0]
        if force.getNonbondedMethod() not in (
            mm.NonbondedForce.PME,
            mm.NonbondedForce.LJPME,
        ):
            raise BackendError(
                ErrorCode.SYSTEM_BUILD_FAILED,
                "cuPotential は PME または LJPME を要求する",
                "createSystem に nonbondedMethod=PME を渡すこと",
            )
        tolerance = force.getEwaldErrorTolerance()
        if abs(tolerance - REQUIRED_EWALD_TOLERANCE) > 1e-12:
            raise BackendError(
                ErrorCode.SYSTEM_BUILD_FAILED,
                f"cuPotential は ewaldErrorTolerance={REQUIRED_EWALD_TOLERANCE} を"
                f"厳密に要求する（{tolerance} が設定されている）",
                f"force.setEwaldErrorTolerance({REQUIRED_EWALD_TOLERANCE}) を呼ぶこと",
            )
        cutoff = force.getCutoffDistance().value_in_unit(unit.nanometer)
        vectors = system.getDefaultPeriodicBoxVectors()
        edges = [
            vectors[0][0].value_in_unit(unit.nanometer),
            vectors[1][1].value_in_unit(unit.nanometer),
            vectors[2][2].value_in_unit(unit.nanometer),
        ]
        if min(edges) < MIN_BOX_CUTOFF_RATIO * cutoff:
            raise BackendError(
                ErrorCode.SYSTEM_BUILD_FAILED,
                f"箱の辺 {min(edges):.3f} nm がカットオフ {cutoff:.3f} nm の "
                f"{MIN_BOX_CUTOFF_RATIO:g} 倍を下回る",
                "溶媒のパディングを増やすこと（md.padding_a）",
            )

    def prepare_system(self, system: Any) -> Any:
        """stock の力を nv のものに差し替える。

        **ここが唯一のバックエンド固有の変換点である。** 系の組み立て
        （`prep/system.py`）は stock の力だけを作り、この変換は MD を始める直前に
        かける。理由は、**nv の力は `XmlSerializer` に proxy が無く直列化できない**
        こと（実測: 保存した系を読み直す経路で
        `There is no serialization proxy registered for type 'NvMonteCarloBarostat'`）。
        系はディスクを経由して子プロセスに渡るので、保存するものは stock でなければ
        ならない。副産物として、**同じ系を両バックエンドで流せる**（エネルギーの
        一致検査がやりやすい）。
        """
        import openmm as mm

        plugin = self._plugin()
        self.check_system(system)

        index = next(
            position
            for position, force in enumerate(system.getForces())
            if isinstance(force, mm.NonbondedForce)
        )
        source = system.getForce(index)
        # **箱の余裕（`NonbondedForce` の第 2 引数）は渡さない。** 隣の cuFEP は
        # 膜バロスタットのときだけ 1.3 を渡しているが、この版のプラグインは
        # 既定が `AutoBoxSafety` で、222,614 原子の膜系に 1.3 を渡しても
        # 渡さなくても同じように走る（実測。渡すと PME メッシュが
        # 72,75,75 → 80,84,84 に増えるだけ）。**膜系が落ちていた原因は別**で、
        # 建てた側鎖の重なりだった（`engines/minimize.py`）。
        converted = plugin.NonbondedForce(source)
        converted.setForceGroup(source.getForceGroup())
        system.removeForce(index)
        system.addForce(converted)

        self._swap_barostat(system)

        if self.use_plugin_integrator:
            # プラグインの積分器は重心運動を自分で除くので、stock の
            # CMMotionRemover は外す（残すと二重に効く）。
            for position in reversed(range(system.getNumForces())):
                if isinstance(system.getForce(position), mm.CMMotionRemover):
                    system.removeForce(position)
        return system

    def _swap_barostat(self, system: Any) -> None:
        """stock のバロスタットを nv のものに差し替える。

        設定（圧力・温度・頻度・種）は**元のバロスタットから読む**。設定を再度
        渡す経路を作ると、系の組み立てと MD で値がずれ得る。
        """
        import openmm as mm

        for position in reversed(range(system.getNumForces())):
            force = system.getForce(position)
            if isinstance(force, mm.MonteCarloMembraneBarostat):
                replacement = self.make_membrane_barostat(
                    force.getDefaultPressure(),
                    force.getDefaultTemperature(),
                    force.getFrequency(),
                    force.getRandomNumberSeed(),
                )
            elif isinstance(force, mm.MonteCarloBarostat):
                replacement = self.make_isotropic_barostat(
                    force.getDefaultPressure(),
                    force.getDefaultTemperature(),
                    force.getFrequency(),
                    force.getRandomNumberSeed(),
                )
            else:
                continue
            system.removeForce(position)
            system.addForce(replacement)

    def make_integrator(self, temperature: Any, friction: Any, timestep: Any, seed: int = 0) -> Any:
        if not self.use_plugin_integrator:
            return StockOpenMM(precision=self.precision).make_integrator(
                temperature, friction, timestep, seed
            )
        integrator = self._plugin().LangevinMiddleIntegrator(
            temperature, friction, timestep, seed=int(seed)
        )
        integrator.setConstraintTolerance(1e-6)
        return integrator

    def make_isotropic_barostat(
        self, pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
    ) -> Any:
        return self._plugin().MonteCarloBarostat(pressure, temperature, int(frequency), int(seed))

    def make_membrane_barostat(
        self, pressure: Any, temperature: Any, frequency: int = 25, seed: int = 0
    ) -> Any:
        """膜バロスタットは**常に stock のものを使う**。

        プラグインが持っていても使わない。実測で cuPotential 0.3.5 の膜系が
        平衡化の最初の段で `CUDA_ERROR_LAUNCH_FAILED (719)` を出して落ちており、
        半等方のバロスタットだけ stock に戻すのが隣の cuFEP の方式である
        （あちらは `make_membrane_barostat` を基底クラスに 1 つだけ持ち、
        「always the stock OpenMM class」と書いてある）。

        落としてよいのは、バロスタットの移動は MD の速度を支配しないため
        （支配するのは非結合力で、そちらはプラグインが受け持つ）。
        """
        return StockOpenMM(precision=self.precision).make_membrane_barostat(
            pressure, temperature, frequency, seed
        )


#: 名前 → バックエンド。
_BACKENDS = {
    "cupotential": CuPotential,
    "cupo": CuPotential,
    "nv": CuPotential,
    "openmm": StockOpenMM,
    "stock": StockOpenMM,
}


def get_backend(name: str, *, precision: str = "mixed") -> Backend:
    """名前からバックエンドを作る。"""
    factory = _BACKENDS.get(name.lower())
    if factory is None:
        raise BackendError(
            ErrorCode.INVALID_ARGUMENT,
            f"知らないバックエンド {name!r}",
            "cupotential または openmm を指定すること",
        )
    if factory is CuPotential and precision == "double":
        # プラグインは double を持たない。黙って落とすより言って直させる。
        raise BackendError(
            ErrorCode.INVALID_ARGUMENT,
            "cuPotential は double 精度を持たない",
            "mixed か single にするか、md.backend を openmm にすること",
        )
    return factory(precision=precision)  # type: ignore[call-arg,return-value]


def resolve_backend(name: str, *, precision: str = "mixed") -> tuple[Backend, str]:
    """要求されたバックエンドを作り、使えなければ stock に落ちる。

    返すのは (バックエンド, 実際に使うことになった理由)。**落ちたことを記録する** —
    速度が 1/3 になるので、黙って落ちると「なぜ遅いのか」が分からなくなる。
    """
    backend = get_backend(name, precision=precision)
    usable, reason = backend.available()
    if usable:
        return backend, reason
    if backend.name == "openmm":
        raise BackendError(
            ErrorCode.CUDA_PLATFORM_UNAVAILABLE,
            f"stock OpenMM の CUDA が使えない: {reason}",
            "`kagigata doctor --require-cuda` で環境を確かめること",
        )
    fallback = StockOpenMM(precision=precision)
    usable, fallback_reason = fallback.available()
    if not usable:
        raise BackendError(
            ErrorCode.CUDA_PLATFORM_UNAVAILABLE,
            f"cuPotential も stock も使えない（cuPotential: {reason} / stock: {fallback_reason}）",
            "`kagigata doctor --require-cuda` で環境を確かめること",
        )
    return fallback, (
        f"cuPotential が使えないので stock に落ちた（{reason}）。実測で約 2.9 倍遅くなる"
    )


__all__ = [
    "MIN_BOX_CUTOFF_RATIO",
    "REQUIRED_EWALD_TOLERANCE",
    "Backend",
    "BackendError",
    "CuPotential",
    "StockOpenMM",
    "get_backend",
    "resolve_backend",
]
