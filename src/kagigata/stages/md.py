"""MD の実行本体。1 ジョブ 1 プロセスで走る側。

スーパーバイザが `kagigata stage md-run --job-id ...` として起動する。
**単体で実行できる**ので、失敗したジョブを AI エージェントがそのまま再実行できる。

ここで押さえること:

**軌道は部分集合で書く。** タンパク質とリガンドの全原子だけ（水と脂質は書かない）。全系を書くと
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

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from ..engines.backend import Backend, StockOpenMM, resolve_backend
from ..engines.md_state import load_state, save_state, seed_barostats, simulation_for
from ..engines.minimize import minimize
from ..errors import KagigataError
from ..files import atomic_write_json, quarantine_attempt, read_json
from ..frame.subset import (
    SUBSET_ATOMS_JSON,
    _PbcCorrectedXTCReporter,
    _write_subset_atoms,
    _write_subset_topology,
    discard_unaccounted_segments,
    frames_in,
    next_segment,
    solute_indices,
    subset_selection,
)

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


def _subset_matches_topology(pdb_path: Path, topology: Any, subset: np.ndarray) -> bool:
    """部分集合 PDB が、いまの選択と**同じ原子の並び**かどうか。

    対応表の無い旧 run で、再開していい選択かを裏づける唯一の手段。
    挿入コードは PDB から落ちているので、`(鎖, 番号, 原子名)` の並びで比べる
    （選択が変われば原子数か並びが必ず変わる）。読めなければ False に倒す。
    """
    if not pdb_path.exists():
        return False
    try:
        from ..frame.inputframe import _atoms_of_pdb

        written = [
            (chain, resseq, name) for chain, resseq, _icode, name in _atoms_of_pdb(pdb_path)[0]
        ]
    except (OSError, ValueError):
        return False
    atoms = list(topology.atoms())
    try:
        wanted = [
            (
                str(getattr(atoms[int(index)].residue.chain, "id", "") or "A").strip() or "A",
                int(atoms[int(index)].residue.id),
                str(atoms[int(index)].name).strip().upper(),
            )
            for index in subset
        ]
    except (IndexError, TypeError, ValueError):
        return False
    return written == wanted


def _recorded_subset(path: Path) -> list[int] | None:
    """前回の試行が記録した「XTC 内番号 → 全系の原子番号」。無ければ `None`。

    選択が変わっていないかの照合に使う（`SUBSET_ATOMS_JSON`）。
    """
    if not path.exists():
        return None
    try:
        payload = read_json(path)
        return [int(value) for value in (payload.get("system_indices") or [])]
    except (OSError, ValueError, TypeError):
        return None


def run_md(
    job_dir: Path,
    built: Any,
    config: Config,
    *,
    target_ns: float,
    seed: int,
    ligand_indices: np.ndarray,
    retained_metals: frozenset[int] = frozenset(),
    resume_from_ns: float = 0.0,
    backend: Backend | None = None,
    on_frame: Callable[[int, float], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> MDOutput:
    """1 run を走らせる。`resume_from_ns` から続ける。"""
    from openmm import unit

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
    # **最小化用に stock の系を取っておく。** 変換は破壊的なので変換前に取る。
    # 理由は `engines/minimize.py`（プラグインは建てた側鎖の重なりから
    # 最小化できない）。stock バックエンドでは要らない。複製は最大の系で
    # 3.3 秒、run に 1 回。使い終わったら手放す（下）。
    from ..seeds import seed_for

    seed = seed or 1
    barostat_seed = seed_for(seed, "barostat", 0, 0, stage="barostat")
    seed_barostats(built.system, barostat_seed)
    stock_system = copy.deepcopy(built.system) if engine.name != StockOpenMM.name else None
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
    restraint = _add_position_restraint(system, built, retained_metals=retained_metals)
    simulation = simulation_for(
        built.topology,
        system,
        integrator,
        engine.precision,
        cpu=backend is not None and isinstance(engine, StockOpenMM) and not engine.available()[0],
    )

    checkpoint = job_dir / "state.xml.gz"
    started = time.perf_counter()

    # **軌道に残す原子を先に決める。** 再開の判断より前に決めるのは、
    # 既存のセグメントが**同じ選択**で書かれているかを照合するため。
    #
    # **脂質接触を出す設定なら脂質も保存する。** レビュー指摘:
    # `membrane.exclude_lipid_interactions=false` は「脂質接触を出力する」
    # 指定なのに、軌道に脂質が無いので**その設定が働けなかった**。
    subset = subset_selection(
        built.topology,
        ligand_indices,
        keep_lipids=not config.membrane.exclude_lipid_interactions,
        retained_metals=retained_metals,
    )

    # **選択が変わったら続けない。** レビュー指摘 [P1]: 同じ出力先で
    # 別の原子集合に切り替えて再計算すると、XTC と対応表は
    # 642 原子・PDB は 325 原子になり、ジョブは `done` なのに解析が
    # mdtraj のトポロジ不一致で落ちた。既存のセグメントは古い選択で
    # 書かれているので、混ぜることはできない。
    recorded_subset = _recorded_subset(job_dir / SUBSET_ATOMS_JSON)
    changed = recorded_subset is not None and recorded_subset != [int(i) for i in subset]
    if recorded_subset is None and sorted(job_dir.glob("traj.*.xtc")):
        # **対応表が無い旧軌道からの継続再開。** レビュー指摘 [P1]: ここを
        # 素通りさせていたので、2 フレーム書いて中断した 325 原子の軌道に
        # 642 原子のセグメントが足され、ジョブは `done` のまま MDTraj が
        # トポロジ不一致で読めなくなった。対応表が無い以上、選択が同じで
        # あることは**部分集合 PDB の原子の並び**で裏づけるしかない。
        changed = not _subset_matches_topology(
            job_dir / "subset_topology.pdb", built.topology, subset
        )
    if changed:
        quarantined = quarantine_attempt(job_dir)
        jsonio.progress(
            "md_subset_changed",
            n_atoms_before=len(recorded_subset) if recorded_subset is not None else None,
            n_atoms_after=len(subset),
            quarantined=str(quarantined) if quarantined else None,
            note=(
                "軌道に残す原子の選択が前回と違う（この版より前に、距離で"
                "保存範囲を切っていた頃の軌道）、または対応表が無く同じ選択で"
                "あることを裏づけられない。既存のセグメントは古い選択で"
                "書かれているので混ぜられない。退避して全長を計算し直す"
            ),
        )
        resume_from_ns = 0.0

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
        load_state(simulation, checkpoint)
        jsonio.progress("md_resume", from_ns=resume_from_ns)
        # **再開でも拘束は 0 にしておく。** state が平衡化途中の値を持って
        # いる可能性を残さない（本番は拘束なしで走る）。
        _set_restraint_strength(simulation, restraint, 0.0)
    else:
        simulation.context.setPositions(built.positions)
        minimize(simulation, built, stock_system, precision=engine.precision)
        # **拘束の参照を最小化後の座標に移す。** 移さないと、最小化が解いた
        # 重なりを拘束が引き戻して `Particle coordinate is NaN` で落ちる
        # （`_retarget_restraint` に実測の経緯）。
        _retarget_restraint(simulation, restraint)
        _equilibrate(simulation, built, config, seed, restraint)
        # レポーターの位相を本番開始に合わせる。絶対時刻は保持する。
        simulation.currentStep = 0

    # **系の複製を抱えたまま本番を走らせない。** 最小化が済めば用は無い。
    stock_system = None

    # 部分集合のトポロジを書く。**解析はこれを読む。**（`subset` は上で決めた）
    subset_topology = job_dir / "subset_topology.pdb"
    if not subset_topology.exists():
        _write_subset_topology(subset_topology, simulation, subset, ligand_indices)
    # **「XTC 内番号 → 全系の原子番号」を残す。** PDB では復元できない情報が
    # あるので、鍵で引き直してはいけない（`SUBSET_ATOMS_JSON` の説明）。
    _write_subset_atoms(job_dir / SUBSET_ATOMS_JSON, subset, built.topology)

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
    interrupted = False
    try:
        for _frame in range(n_frames):
            if stop_requested and stop_requested():
                interrupted = True
                break
            simulation.step(steps_per_frame)
            frames_written = reporter.frames_written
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
    frames_written = reporter.frames_written
    if not frames_written:
        segment.unlink(missing_ok=True)
    save_state(simulation, checkpoint)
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
            "barostat_seed": barostat_seed,
            "platform": simulation.context.getPlatform().getName(),
            "precision": engine.precision
            if simulation.context.getPlatform().getName() == "CUDA"
            else None,
            "production_step": simulation.currentStep,
            "subset_atoms": len(subset),
            "steps_per_frame": steps_per_frame,
            # **連結し直さなかった分子の数。** 書き出さない分子（水・脂質）は
            # 触らない。全分子を毎フレーム辿ると、膜系では本番の壁時計の
            # 4 分の 3 が書き出し側に消える（`docs/validation.md`）。
            "untouched_molecules": int(reporter.untouched_molecules),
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
def _restrained_indices(built: Any, *, retained_metals: frozenset[int] = frozenset()) -> list[int]:
    """拘束する原子（溶質の重原子）。水と脂質は拘束しない。

    入力で指定した金属は全系の原子番号で選び、溶媒化で加えた同名イオンを除く。
    水を拘束すると溶媒が緩和できず、平衡化の意味が無くなる。脂質も同じで、
    膜の面積が落ち着かないまま本番に入る。
    """
    from ..prep.membrane import LIPID_RESNAMES, SOLVENT_RESNAMES

    solvent = SOLVENT_RESNAMES | LIPID_RESNAMES
    return [
        int(atom.index)
        for atom in built.topology.atoms()
        if (atom.index in retained_metals or atom.residue.name.strip().upper() not in solvent)
        and str(atom.element.symbol if atom.element else "H").upper() != "H"
    ]


def _add_position_restraint(
    system: Any, built: Any, *, retained_metals: frozenset[int] = frozenset()
) -> Any:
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

    indices = _restrained_indices(built, retained_metals=retained_metals)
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


def _retarget_restraint(simulation: Any, restraint: Any) -> float:
    """拘束の参照位置を**最小化後**の座標に移す。返すのは最大の移動量（Å）。

    **最小化前の座標に拘束してはいけない。** 入力に重なった原子があると、
    最小化がそれを解いた直後に拘束が元の重なりへ引き戻し、1 段目
    （10 kcal/mol/Å²）で `Particle coordinate is NaN` になる。

    実測（GLP-1R + チルゼパチド、7RGP、222,039 原子）: 2.9 Å の cryo-EM が
    部分的にしかモデルしていない側鎖を PDBFixer が補うため、同一残基内で
    重原子が **0.90 Å** まで重なる（単点 PE 1.05e+07 kJ/mol）。最小化は
    これを解く（PE −3.23e+06、4 fs で 1,000 ステップ回しても落ちない）が、
    そのとき拘束対象は**中央 1.22 Å・最大 5.23 Å** 動く。最小化前を参照に
    すると拘束エネルギーが **3.17e+05 kJ/mol** になり、落ちる（再現した）。

    拘束の役目は「溶媒と脂質が緩和する間、溶質を動かさない」ことなので、
    参照は**これから走らせる構造**でなければならない。
    """
    if restraint is None:
        return 0.0
    from openmm import unit

    state = simulation.context.getState(getPositions=True)
    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    worst, worst_index = 0.0, -1
    for slot in range(restraint.getNumParticles()):
        index, reference = restraint.getParticleParameters(slot)
        point = positions[int(index)]
        moved = 10.0 * (
            sum((float(point[axis]) - float(reference[axis])) ** 2 for axis in range(3)) ** 0.5
        )
        if moved > worst:
            worst, worst_index = moved, int(index)
        restraint.setParticleParameters(
            slot, int(index), [float(point[0]), float(point[1]), float(point[2])]
        )
    restraint.updateParametersInContext(simulation.context)
    # **どの残基が動いたかまで出す。** 大きさだけでは利用者が何もできない。
    # ここに出る残基は PDBFixer が原子を補った場所であり、「入力の構造が
    # 語っていない」場所である（出力では `rebuilt_region` が立つ）。
    jsonio.progress(
        "md_restraint_retargeted",
        max_moved_a=round(worst, 3),
        max_moved_atom=_atom_label(simulation.topology, worst_index),
        note=(
            "最小化で動いた分だけ拘束の参照を移した。大きいときは入力の"
            "側鎖が補われている（2.9 Å の cryo-EM で実測 5-9 Å）"
        ),
    )
    return worst


def _atom_label(topology: Any, index: int) -> str:
    """原子番号を `鎖:残基名番号.原子名` にする。見つからなければ空。"""
    if index < 0:
        return ""
    for atom in topology.atoms():
        if int(atom.index) == index:
            residue = atom.residue
            return f"{residue.chain.id}:{residue.name}{residue.id}.{atom.name}"
    return ""


def _set_restraint_strength(simulation: Any, restraint: Any, kcal_per_mol_a2: float) -> None:
    """拘束の力定数を更新する。単位は kJ/mol/nm² に直して入れる。

    1 kcal/mol/Å² = 4.184 kJ/mol / (0.1 nm)² = 418.4 kJ/mol/nm²。
    """
    if restraint is None:
        return
    simulation.context.setParameter("k_restraint", float(kcal_per_mol_a2) * 418.4)


#: `frame/subset.py` に移したものを**ここからも引けるようにする**。
#: 呼び出し側（`runner/`、テスト）は `stages.md` から引いているので、
#: `__all__` に入れておかないと ruff が「未使用の import」として削り、
#: `ImportError` になる（実際にこの作業中に踏んだ）。
__all__ = [
    "EQUILIBRATION_STAGES",
    "SUBSET_ATOMS_JSON",
    "MDOutput",
    "MDRunError",
    "discard_unaccounted_segments",
    "frames_in",
    "next_segment",
    "run_md",
    "solute_indices",
    "subset_selection",
]
