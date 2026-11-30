"""MD の実行本体。1 ジョブ 1 プロセスで走る側。

スーパーバイザが `kagigata stage md-run --job-id ...` として起動する。
**単体で実行できる**ので、失敗したジョブを AI エージェントがそのまま再実行できる。

ここで押さえること:

**軌道は部分集合で書く。** リガンド＋ポケット 10 Å 以内の残基全体だけ。全系を書くと
1 run 1.2 GB になり、低分子 1 行で 18 GB、4 行でディスクが埋まる。

**PBC 修正は書き出し時に一度だけ。** 分子を連結し、リガンドをタンパク質の隣に
イメージしてから書く。ProLIF は箱を知らないので、ここで直さないと解析ごとにやり直す
ことになる。

**軌道は番号付きセグメントで書く**（`traj.000.xtc`）。追記しない。中断で切り詰められた
XTC への追記は脆く、静かに誤った軌道を作る。

**`completed_ns` はチェックポイントがアトミックに置かれた後で初めて記録する。**
順序を逆にすると、再開が「終わっていない計算を終わったこと」にしてしまう。
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from ..engines.backend import Backend, resolve_backend
from ..errors import KagigataError
from ..files import atomic_write_json, quarantine_attempt
from ..frame.pbc import box_matrix, fix_frame, molecule_indices

#: 位置拘束を入れる力の群。他の力と混ざらないようにする（検査できるように）。
RESTRAINT_FORCE_GROUP = 11

#: 平衡化の段。(拘束力 kcal/mol/Å², 長さ ns)。拘束を段階的に抜く。
EQUILIBRATION_STAGES: tuple[tuple[float, float], ...] = (
    (10.0, 0.1),
    (2.0, 0.4),
    (0.0, 0.6),
)


class MDRunError(KagigataError):
    """MD を走らせられない。"""


@dataclass
class MDOutput:
    """1 run の成果物。"""

    job_dir: Path
    segments: list[Path]
    subset_topology: Path
    checkpoint: Path
    completed_ns: float
    n_frames: int
    seconds: float
    backend: str
    note: str = ""
    #: 中断されたか。**予定のフレーム数まで行かずに止まった**ことを意味する。
    #: 呼び出し側はこれを見てジョブの状態を `interrupted` にし、exit 130 を返す。
    interrupted: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "segments": [str(path) for path in self.segments],
            "subset_topology": str(self.subset_topology),
            "checkpoint": str(self.checkpoint),
            "completed_ns": round(self.completed_ns, 4),
            "n_frames": self.n_frames,
            "interrupted": self.interrupted,
            "seconds": round(self.seconds, 2),
            "backend": self.backend,
            "note": self.note,
        }


def subset_selection(
    topology: Any, ligand_indices: np.ndarray, keep_cutoff_a: float, positions: Any
) -> np.ndarray:
    """軌道に残す原子。リガンド＋近傍の残基**全体**、水は除く。

    残基全体にするのは、半端な残基だと ProLIF が結合次数を取れなくなるため。
    """
    import numpy as np_
    from openmm import unit

    coordinates = np_.array(positions.value_in_unit(unit.angstrom))
    ligand = coordinates[ligand_indices]

    residues = list(topology.residues())
    keep: list[int] = []
    water = {"HOH", "WAT", "TIP3", "NA", "CL", "K"}
    for residue in residues:
        indices = [atom.index for atom in residue.atoms()]
        if residue.name in water:
            continue
        points = coordinates[indices]
        distance = float(np_.min(np_.linalg.norm(points[:, None, :] - ligand[None, :, :], axis=-1)))
        if distance <= keep_cutoff_a:
            keep.extend(indices)
    return np_.array(sorted(set(keep)), dtype=int)


def next_segment(job_dir: Path) -> tuple[Path, int]:
    """次に書く軌道セグメント。**追記しない。**

    中断で切り詰められた XTC に追記すると、静かに誤った軌道になる。MDAnalysis は
    軌道のリストを受けるので、セグメントは解析時に論理的に連結できる。
    """
    existing = sorted(job_dir.glob("traj.*.xtc"))
    number = len(existing)
    return job_dir / f"traj.{number:03d}.xtc", number


def frames_in(segment: Path) -> int:
    """セグメントのフレーム数。読めないものは 0 とする（捨てる対象になる）。"""
    import mdtraj

    try:
        with mdtraj.open(str(segment)) as handle:
            return len(handle)
    except (OSError, ValueError, IndexError):
        # 切り詰められた XTC はここに来る。中身が信用できないので捨てる。
        return 0


def discard_unaccounted_segments(
    job_dir: Path, resume_from_ns: float, save_interval_ps: float
) -> list[Path]:
    """`completed_ns` に数えられていないセグメントを消す。消したものを返す。

    **これが無いと、`kill -9` された run がフレームを二重に数えさせる。**
    実測で踏んだ: スーパーバイザを殺したジョブは `completed_ns=0` のまま
    128 フレーム入りの `traj.000.xtc` を残した。チェックポイントが無いので
    再開は 0 からやり直し、`traj.001.xtc` を書く。解析は `traj.*.xtc` を全部
    読むので、同じ時間帯のフレームが 2 回入る。**目に見えない壊れ方。**

    `completed_ns` はチェックポイントを置いた後でしか進まないので、
    「会計に入っているフレーム数」は常にセグメントの境界に一致する。したがって
    各セグメントは丸ごと会計に入っているか、丸ごと入っていないかのどちらか。
    """
    per_frame_ns = save_interval_ps / 1000.0
    accounted = round(resume_from_ns / per_frame_ns) if per_frame_ns > 0 else 0
    removed: list[Path] = []
    seen = 0
    for segment in sorted(job_dir.glob("traj.*.xtc")):
        if seen >= accounted:
            segment.unlink(missing_ok=True)
            removed.append(segment)
            continue
        seen += frames_in(segment)
    if removed:
        jsonio.progress(
            "md_discard_segments",
            removed=[path.name for path in removed],
            accounted_frames=accounted,
            note="completed_ns に数えられていないセグメント（中断されたまま"
            "チェックポイントを書けなかった試行の残り）を消した",
        )
    return removed


class _PbcCorrectedXTCReporter:
    """部分集合を XTC に書く。**書く直前に PBC の後始末をする。**

    `mdtraj.reporters.XTCReporter` をそのまま使わないのは、座標に手を入れる口が
    無いため。OpenMM のレポータ契約（`describeNextReport` / `report`）は小さいので、
    自分で実装して間に `frame/pbc.fix_frame` を挟む。

    **なぜ必要か**（実測）: OpenMM は分子ごとに箱へ畳むので、共有結合で繋がって
    いない 2 本の鎖は別のイメージに置かれ得る。グリコフォリン A の膜貫通二量体で
    A-B の最接近が 2.18 Å（トポロジ）から 61.05 Å（軌道）になり、ProLIF が
    相互作用を 1 つも見つけなかった。インスリンはジスルフィドで 1 分子なので
    たまたま通っていた。
    """

    def __init__(
        self,
        path: str,
        interval: int,
        *,
        subset: np.ndarray,
        topology: Any,
        ligand_indices: np.ndarray,
    ) -> None:
        import mdtraj

        self._interval = int(interval)
        self._subset = np.asarray(subset, dtype=int)
        self._ligand = np.asarray(ligand_indices, dtype=int)
        # 受容体 = 部分集合のうちリガンドでないもの。重心の基準にする。
        self._receptor = np.array(
            [index for index in self._subset if index not in set(self._ligand.tolist())],
            dtype=int,
        )
        self._molecules = molecule_indices(topology)
        self._writer = mdtraj.formats.XTCTrajectoryFile(path, "w")
        self._closed = False

    def describeNextReport(self, simulation: Any) -> tuple[Any, ...]:
        """次の報告までのステップ数と、何が要るか。

        **`enforcePeriodicBox=False` を頼む。** 畳まれた座標を受け取ると、
        分子が箱の面で切れているかどうかが分からなくなる。自分で畳み直す。
        """
        steps = self._interval - simulation.currentStep % self._interval
        return (steps, True, False, False, False, False)

    def report(self, simulation: Any, state: Any) -> None:
        from openmm import unit

        positions = np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=float
        )
        box = box_matrix(state.getPeriodicBoxVectors())
        fixed = fix_frame(positions, box, self._molecules, self._ligand, self._receptor)
        self._writer.write(
            fixed[self._subset].astype(np.float32),
            time=simulation.context.getState().getTime().value_in_unit(unit.picosecond),
            box=box.astype(np.float32),
        )

    def close(self) -> None:
        if not self._closed:
            self._writer.close()
            self._closed = True


def run_md(
    job_dir: Path,
    built: Any,
    config: Config,
    *,
    target_ns: float,
    seed: int,
    ligand_indices: np.ndarray,
    resume_from_ns: float = 0.0,
    backend: Backend | None = None,
    on_frame: Callable[[int, float], None] | None = None,
) -> MDOutput:
    """1 run を走らせる。`resume_from_ns` から続ける。"""
    from openmm import app, unit

    job_dir.mkdir(parents=True, exist_ok=True)
    engine, reason = (
        (backend, "指定された")
        if backend
        else resolve_backend(config.md.backend, precision="mixed")
    )

    # **バックエンド固有の変換はここでかける。** 保存された系は stock の力だけを
    # 持つ（cuPotential の力は XmlSerializer に proxy が無く直列化できないため。
    # `prep/system.py` と `engines/backend.py` に経緯）。おかげで同じ系を
    # どちらのバックエンドでも流せる。
    system = engine.prepare_system(built.system)

    integrator = engine.make_integrator(
        config.md.temperature_k * unit.kelvin,
        1.0 / unit.picosecond,
        config.md.timestep_fs * unit.femtoseconds,
        seed=seed,
    )

    # **拘束は Context を作る前に系へ足す。新規でも再開でも。**
    #
    # レビュー指摘 [P1]: 以前は `_equilibrate` の中で足していたので、
    # **再開経路の系には `k_restraint` が無かった**。平衡化を終えた state には
    # `k_restraint=0.0` が保存されているので、`loadState` がそれを適用しようと
    # して `Called setParameter() with invalid parameter name: k_restraint` で
    # 止まる（実測で再現）。つまり**中断した run は二度と再開できなかった** —
    # 中断・再開は製品の中核機能なので、ここが落ちるのは致命的だった。
    #
    # 足すだけなら害は無い（力定数 0 で恒等）。本番に入る前に必ず 0 にする。
    restraint = _add_position_restraint(system, built)
    simulation = app.Simulation(built.topology, system, integrator)

    checkpoint = job_dir / "state.xml.gz"
    started = time.perf_counter()

    # **進捗があるのに再開点が無いなら、進捗を 0 に戻してやり直す。**
    #
    # レビュー指摘 [P1]: `completed_ns > 0` と `state.xml.gz` が無いの組では、
    # 新しい座標から平衡化して `target_ns - resume_from_ns` だけ積分し、
    # **やっていない分を完了として計上していた**。実測 — 進捗 5 ns・目標
    # 5.00004 ns・再開状態なしで走らせると、新規座標から 1 フレーム書いて
    # 「5.00004 ns 完了」と報告した。
    #
    # 旧版の `gc` がチェックポイントを消した run がこの状態になる。黙って
    # 続けると**軌道の 5 ns ぶんが存在しないまま結果が出る**ので、古い試行を
    # 退避して全長を計算し直す。
    if resume_from_ns > 0 and not checkpoint.exists():
        quarantined = quarantine_attempt(job_dir)
        jsonio.progress(
            "md_progress_without_resume_point",
            completed_ns=resume_from_ns,
            quarantined=str(quarantined) if quarantined else None,
            note=(
                "completed_ns は記録されているが state.xml.gz が無い。"
                "新しい座標から続けると、やっていない区間を完了として"
                "計上することになるので、進捗を 0 に戻して全長を計算し直す"
            ),
        )
        resume_from_ns = 0.0

    if resume_from_ns > 0 and checkpoint.exists():
        simulation.loadState(str(checkpoint))
        jsonio.progress("md_resume", from_ns=resume_from_ns)
        # **再開でも拘束は 0 にしておく。** state が平衡化途中の値を持って
        # いる可能性を残さない（本番は拘束なしで走る）。
        _set_restraint_strength(simulation, restraint, 0.0)
    else:
        simulation.context.setPositions(built.positions)
        simulation.minimizeEnergy(maxIterations=5000)
        _equilibrate(simulation, built, config, seed, restraint)

    # 部分集合のトポロジを書く。**解析はこれを読む。**
    subset = subset_selection(
        built.topology, ligand_indices, config.md.keep_cutoff_a, built.positions
    )
    subset_topology = job_dir / "subset_topology.pdb"
    if not subset_topology.exists():
        _write_subset_topology(subset_topology, simulation, subset)
    # **「XTC 内番号 → 全系の原子番号」を残す。** PDB では復元できない情報が
    # あるので、鍵で引き直してはいけない（`SUBSET_ATOMS_JSON` の説明）。
    _write_subset_atoms(job_dir / SUBSET_ATOMS_JSON, subset)

    # **会計に入っていないセグメントを先に消す。** `kill -9` された試行が残した
    # フレームは `completed_ns` に入っていないので、残すと解析が二重に数える。
    discard_unaccounted_segments(job_dir, resume_from_ns, config.md.save_interval_ps)

    segment, _number = next_segment(job_dir)
    remaining_ns = max(0.0, target_ns - resume_from_ns)
    steps_per_frame = max(1, round(config.md.save_interval_ps * 1000.0 / config.md.timestep_fs))
    n_frames = round(remaining_ns * 1e6 / (config.md.save_interval_ps * 1000.0))

    # **PBC の後始末を書き出し時に挟む。** これが無いと、共有結合で繋がっていない
    # 2 本の鎖が別の周期イメージに畳まれ、**界面のある系が「相互作用 0」になる**
    # （実測: グリコフォリン A の二量体で A-B 最接近が 2.18 Å → 61.05 Å）。
    # ProLIF は箱を知らないので、ここで直すしかない（`frame/pbc.py`）。
    reporter = _PbcCorrectedXTCReporter(
        str(segment),
        steps_per_frame,
        subset=subset,
        topology=built.topology,
        ligand_indices=np.asarray(ligand_indices, dtype=int),
    )
    simulation.reporters.append(reporter)

    # **実際に書けたフレーム数を数える。** 中断されたとき、予定の `n_frames` を
    # 記録してはいけない。記録と軌道が食い違うと、再開が既に書いた区間をもう一度
    # 書き、解析は `traj.*.xtc` を全部読むので**フレームを二重に数える**。
    # 静かに誤った軌道になる、という計画のリスク 5 がまさにこれ。
    frames_written = 0
    interrupted = False
    try:
        for _frame in range(n_frames):
            simulation.step(steps_per_frame)
            frames_written += 1
            if on_frame is not None:
                # **走行中の進捗を外に出す。** これが無いと `job.json` の
                # `updated_at` が起動時刻で止まり、長い run が
                # 「見捨てられたジョブ」と判定されて**二重に投入される**
                # （同じディレクトリに 2 プロセスが書く）。
                on_frame(
                    frames_written,
                    resume_from_ns + frames_written * config.md.save_interval_ps / 1000.0,
                )
    except (KeyboardInterrupt, SystemExit):
        # ここで飲むのは、下でチェックポイントと実績を書くため。
        # 呼び出し側は `MDOutput.interrupted` を見て状態を決める。
        interrupted = True
    finally:
        reporter.close()
        simulation.reporters.clear()

    # **チェックポイントを置いてから `completed_ns` を記録する。** 順序を逆にすると、
    # 再開が「終わっていない計算を終わったこと」にしてしまう。
    simulation.saveState(str(checkpoint))
    completed = resume_from_ns + frames_written * config.md.save_interval_ps / 1000.0
    atomic_write_json(
        job_dir / "md_result.json",
        {
            "completed_ns": completed,
            "n_frames": frames_written,
            "n_frames_planned": n_frames,
            "interrupted": interrupted,
            "backend": engine.name,
            "backend_reason": reason,
            "subset_atoms": len(subset),
            "steps_per_frame": steps_per_frame,
        },
    )

    return MDOutput(
        job_dir=job_dir,
        segments=sorted(job_dir.glob("traj.*.xtc")),
        subset_topology=subset_topology,
        checkpoint=checkpoint,
        completed_ns=completed,
        n_frames=frames_written,
        seconds=time.perf_counter() - started,
        backend=engine.name,
        note=reason,
        interrupted=interrupted,
    )


def _equilibrate(
    simulation: Any, built: Any, config: Config, seed: int, restraint: Any = None
) -> None:
    """拘束を段階的に抜きながら平衡化する。

    **膜があるときは長く要る。** 脂質の再配列は遅く、短いと膜の面積が落ち着かない
    まま本番に入る。レプリカ間で共有できるので、1 ポーズあたり 1 回でよい。
    """
    from openmm import unit

    simulation.context.setVelocitiesToTemperature(config.md.temperature_k * unit.kelvin, seed)
    total = config.membrane.equilibration_ns if built.has_membrane else config.md.equilibration_ns
    scale = total / sum(length for _force, length in EQUILIBRATION_STAGES)

    # **拘束は呼び出し側が系に足してある**（Context を作る前。再開経路でも
    # 同じ系になるようにするため。`run_md` に経緯）。ここは段ごとに力定数を
    # 変えるだけ。以前は 10 / 2 / 0 kcal/mol/Å² が進捗ログにだけ出ていて、
    # 3 段とも拘束なしで `simulation.step()` が走っていた。

    for force, length in EQUILIBRATION_STAGES:
        steps = round(length * scale * 1e6 / config.md.timestep_fs)
        _set_restraint_strength(simulation, restraint, force)
        jsonio.progress("md_equilibrate", restraint_kcal=force, ns=round(length * scale, 3))
        if steps > 0:
            simulation.step(steps)

    # **本番の前に必ずゼロにする。** 最後の段が 0 でも、段の表を変えたときに
    # 拘束が残ったまま本番に入る事故を防ぐ。
    _set_restraint_strength(simulation, restraint, 0.0)


#: 位置拘束を掛ける原子の選び方。**重原子だけ**。水素に掛けても意味が無く、
#: 質量が小さいので積分が不安定になる。
def _restrained_indices(built: Any) -> list[int]:
    """拘束する原子（溶質の重原子）。水と脂質は拘束しない。

    水を拘束すると溶媒が緩和できず、平衡化の意味が無くなる。脂質も同じで、
    膜の面積が落ち着かないまま本番に入る。
    """
    from ..prep.membrane import LIPID_RESNAMES

    solvent = {"HOH", "WAT", "TIP3", "NA", "CL", "K", "MG", "ZN"} | set(LIPID_RESNAMES)
    return [
        int(atom.index)
        for atom in built.topology.atoms()
        if atom.residue.name.strip().upper() not in solvent
        and str(atom.element.symbol if atom.element else "H").upper() != "H"
    ]


def _add_position_restraint(system: Any, built: Any) -> Any:
    """参照位置への調和拘束を**系に**足して返す。力定数は段ごとに更新する。

    **`Context` を作る前に呼ぶ。** Context を作ってから足すと
    `reinitialize` が要るうえ、**再開経路で系が別物になる** —
    保存した state が持つ `k_restraint` の行き先が無くなり、`loadState` が
    `invalid parameter name` で止まる（レビュー指摘 [P1]、実測で再現）。

    `CustomExternalForce` にグローバルパラメータ 1 つを持たせ、段の切り替えでは
    **力を作り直さずパラメータだけ変える**（作り直すと速度と状態が失われる）。
    """
    import openmm
    from openmm import unit

    indices = _restrained_indices(built)
    if not indices:
        return None

    force = openmm.CustomExternalForce("k_restraint*periodicdistance(x, y, z, x0, y0, z0)^2")
    # **専用の力の群に入れる。** 他の力と混ざらないので、拘束エネルギーだけを
    # 取り出して「段ごとに本当に変わっているか」を検査できる。
    force.setForceGroup(RESTRAINT_FORCE_GROUP)
    force.addGlobalParameter("k_restraint", 0.0)
    for name in ("x0", "y0", "z0"):
        force.addPerParticleParameter(name)

    positions = built.positions
    for index in indices:
        point = positions[index]
        force.addParticle(
            index,
            [
                point.x if hasattr(point, "x") else point[0],
                point.y if hasattr(point, "y") else point[1],
                point.z if hasattr(point, "z") else point[2],
            ],
        )
    system.addForce(force)
    _ = unit
    return force


def _set_restraint_strength(simulation: Any, restraint: Any, kcal_per_mol_a2: float) -> None:
    """拘束の力定数を更新する。単位は kJ/mol/nm² に直して入れる。

    1 kcal/mol/Å² = 4.184 kJ/mol / (0.1 nm)² = 418.4 kJ/mol/nm²。
    """
    if restraint is None:
        return
    simulation.context.setParameter("k_restraint", float(kcal_per_mol_a2) * 418.4)


#: 部分集合の原子対応表。**PDB では復元できない情報があるので別に残す。**
#:
#: レビュー指摘 [P1]: 復元は部分集合 PDB を読み直し、
#: `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で入力 PDB に当て直していた。
#: ところが mdtraj の PDB 書き出しで**挿入コードが落ち、負の残基番号が
#: 9999 になる**（実測）。すると
#:
#: - `14` と `14A` の鍵が衝突し、復元が**同番号の別残基の座標**を拾う
#:   （実測: 既知のベンゼン環中心が **0.7063 Å** ずれ、局所フィット 1.0425 Å と
#:   ポーズ QC を通過したまま必須クエリに残った）、
#: - 解析側では 2 つの残基が 1 行に混ざり、**Leu に存在しない CE2** が
#:   Leu の接触として報告される、
#: - 入力の `-1` が出力で `9999` になる。
#:
#: だから「XTC 内番号 → 全系の原子番号」を書き出しの時点で残す。全系から
#: 入力 PDB への対応は調製時の `frame.json` が持っているので、2 つを継ぐと
#: 部分集合の原子を**入力 PDB の原子へ直接**対応付けられる。
SUBSET_ATOMS_JSON = "subset_atoms.json"


def _write_subset_atoms(path: Path, subset: np.ndarray) -> None:
    """部分集合の原子番号 → 全系の原子番号 を書く（`SUBSET_ATOMS_JSON`）。"""
    from ..files import atomic_write_json

    atomic_write_json(
        path,
        {
            "format": 1,
            "n_atoms": len(subset),
            # 添字が部分集合（XTC）内の番号、値が全系トポロジの番号。
            "system_indices": [int(index) for index in subset],
        },
    )


def _write_subset_topology(path: Path, simulation: Any, subset: np.ndarray) -> None:
    """部分集合のトポロジを PDB で書く。解析がこれを読む。

    **原子の同定にこの PDB を使ってはいけない。** 挿入コードが落ち、負の
    残基番号が 9999 になる（`SUBSET_ATOMS_JSON` の説明）。同定は
    `subset_atoms.json` と調製時の `frame.json` を継いで行う。
    """
    import mdtraj
    from openmm import app

    state = simulation.context.getState(getPositions=True)
    full = mdtraj.Topology.from_openmm(simulation.topology)
    sliced = full.subset(subset.tolist())
    import numpy as np_
    from openmm import unit

    coordinates = np_.array(state.getPositions().value_in_unit(unit.nanometer))[subset]
    frame = mdtraj.Trajectory(coordinates[None, :, :], sliced)
    frame.save_pdb(str(path))
    _ = app


__all__ = [
    "EQUILIBRATION_STAGES",
    "MDOutput",
    "MDRunError",
    "next_segment",
    "run_md",
    "subset_selection",
]
