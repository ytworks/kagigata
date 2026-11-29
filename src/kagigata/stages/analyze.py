"""軌道から出力 CSV までの尾部。**両ユースケース共通。**

ここが M2 の完了条件にあたる処理で、MD も GPU も要らない（軌道が既にあればよい）。
流れ:

    軌道 → PBC 修正 → 剛直コアの決定 → フレームごとの重ね合わせ
         → ProLIF（presence / strict）→ 点と方向の抽出 → 束にまとめる
         → 統計と順位付け → CSV / PyMOL / kagiana クエリ

**点を拾うのは重ね合わせの後。** 順序を逆にすると、出力座標が MD の箱の座標系に
なってしまい、入力 PDB に重ねられない。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..analysis.fingerprint import FingerprintResult, Observation, run_fingerprint
from ..analysis.rank import GroupedObservations, RankedInteraction, rank_groups
from ..config.schema import Config
from ..frame import RigidCore, rigid_core_from_reference, superpose
from ..frame.diagnostics import summarise
from ..pharm.mapping import DirectionKind, PointRule, mapping_for, residue_group
from ..pharm.points import mean_direction, orient_towards, point_from_atoms, ring_normal
from ..prep.membrane import is_lipid


@dataclass
class TrajectoryInput:
    """解析する 1 本の軌道。

    鎖を名前で指定する（MDAnalysis の選択文字列ではない）。分子は RDKit に
    残基テンプレートから作らせるので、鎖で切り出せれば足りる。
    """

    run_id: str
    topology: Path
    trajectory: Path
    ligand_chains: tuple[str, ...]
    protein_chains: tuple[str, ...]
    #: リガンドがタンパク質鎖か（PPI）。
    ligand_is_protein: bool = False
    #: **入力 PDB との原子対応**（`frame/inputframe.py`）。出力座標を入力 PDB の
    #: 座標系に戻すために要る。`None` だと参照はトポロジの座標になり、
    #: **`coord_frame` 列が嘘になる**（`addSolvent` が溶質を箱中心へ移しているため）。
    #: 合成フィクスチャのテストでは、トポロジ自身が入力なので `None` でよい。
    input_frame: Any | None = None
    #: ポケットのアンカー座標（入力 PDB の座標系）。低分子モードで要る
    #: （低分子は SMILES 由来なので入力 PDB に無い）。
    anchor_positions: np.ndarray | None = None


@dataclass
class AnalyzeResult:
    """尾部の結果。"""

    ranked: list[RankedInteraction] = field(default_factory=list)
    frame_diagnostics: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    n_frames: int = 0


def build_rigid_core(
    universe: Any,
    ligand_indices: np.ndarray,
    config: Config,
    *,
    input_frame: Any | None = None,
    anchor_positions: np.ndarray | None = None,
) -> RigidCore:
    """剛直コアを決める。**参照座標は入力 PDB から取る。**

    `input_frame` を渡すと、参照座標は入力 PDB のものになる（対応の無い原子は NaN で、
    候補から外れる）。渡さないとトポロジの座標が参照になるが、**それは MD の箱の
    座標系**なので、本番の経路では必ず渡す。渡さない経路を残しているのは、
    トポロジ自身が入力である合成フィクスチャのテスト用。

    **一度だけ決めて固定する。** フレームごとに選び直すと選択自体が揺れて、
    座標系が静かに動く。
    """
    atoms = universe.atoms
    reference = (
        input_frame.reference_positions() if input_frame is not None else atoms.positions.copy()
    )
    # **脂質を剛直コアに入れてはいけない**（計画 §6.6）。脂質は動くので、
    # 重ね合わせの土台にすると座標系が揺れてポケットの座標がずれる。
    # 配位子と同じ扱い（候補から外す）にする。
    excluded = np.concatenate(
        [np.asarray(ligand_indices, dtype=int), _lipid_indices(universe)]
    ).astype(int)
    return rigid_core_from_reference(
        reference,
        atom_names=[str(name) for name in atoms.names],
        chain_ids=[_chain_of(atom) for atom in atoms],
        residue_numbers=[int(resid) for resid in atoms.resids],
        elements=[_element_of(atom) for atom in atoms],
        ligand_indices=excluded,
        anchor_positions=anchor_positions,
        cutoff_a=config.frame.rigid_core_cutoff_a,
        backbone_only=config.frame.backbone_only,
    )


def _lipid_indices(universe: Any) -> np.ndarray:
    """脂質の原子番号。剛直コアから外す。"""
    from ..prep.membrane import is_lipid

    return np.array(
        [int(atom.index) for atom in universe.atoms if is_lipid(str(atom.resname))],
        dtype=int,
    )


def _chain_of(atom: Any) -> str:
    for attribute in ("chainID", "segid"):
        value = getattr(atom, attribute, "")
        if value:
            return str(value)
    return "A"


def _element_of(atom: Any) -> str:
    element = getattr(atom, "element", "")
    if element:
        return str(element)
    name = str(getattr(atom, "name", ""))
    return name[0] if name else "C"


def analyze_trajectory(
    inputs: TrajectoryInput,
    config: Config,
    *,
    reference_positions: np.ndarray | None = None,
    core: RigidCore | None = None,
) -> tuple[list[GroupedObservations], dict[str, Any], FingerprintResult]:
    """1 本の軌道を解析して、束と診断を返す。

    `core` を渡せるようにしているのは、**全 run をプールした剛直コア**を使うため。
    run ごとに決めると `sigma_between_run` が比較不能になる。
    """
    import MDAnalysis as mda

    from ..analysis.molecules import load_templates

    templates = load_templates(inputs.topology)
    ligand_template = templates.group(inputs.ligand_chains)
    protein_template = templates.group(inputs.protein_chains)

    universe = mda.Universe(str(inputs.topology), str(inputs.trajectory))
    reference = (
        reference_positions
        if reference_positions is not None
        else (
            inputs.input_frame.reference_positions()
            if inputs.input_frame is not None
            else mda.Universe(str(inputs.topology)).atoms.positions.copy()
        )
    )
    rigid = (
        core
        if core is not None
        else build_rigid_core(
            universe,
            ligand_template.parent_indices,
            config,
            input_frame=inputs.input_frame,
            anchor_positions=inputs.anchor_positions,
        )
    )

    # **重ね合わせてから点を拾う。** 順序を逆にすると出力座標が MD の箱の座標系に
    # なり、入力 PDB に重ねられない。だから検出には復元済みの座標を渡す。
    restored: dict[int, np.ndarray] = {}
    fits: list[float] = []
    for frame in universe.trajectory:
        coordinates, fit = superpose(frame.positions, rigid.indices, rigid.reference)
        restored[int(frame.frame)] = coordinates
        fits.append(fit)

    fingerprint = run_fingerprint(
        ligand_template,
        protein_template,
        restored,
        config,
        ligand_is_protein=inputs.ligand_is_protein,
    )

    diagnostics = summarise(fits, config.frame.verdict_green_a, config.frame.verdict_amber_a)
    groups = _group_observations(fingerprint, restored, universe, inputs, config, reference)
    return groups, diagnostics, fingerprint


def _group_observations(
    fingerprint: FingerprintResult,
    restored: dict[int, np.ndarray],
    universe: Any,
    inputs: TrajectoryInput,
    config: Config,
    reference: np.ndarray,
) -> list[GroupedObservations]:
    """観測をグルーピングキーで束にし、点と方向を拾う。"""
    is_hydrogen = np.array([_element_of(atom).upper() == "H" for atom in universe.atoms])
    groups: dict[tuple[str, int, str, str], GroupedObservations] = {}

    excluded_lipids = 0
    for observation in fingerprint.observations:
        try:
            mapping = mapping_for(observation.interaction)
        except KeyError:
            continue  # 採用していない相互作用（理由は mapping.EXCLUDED が持つ）

        # **脂質との接触を出力から除く**（`membrane.exclude_lipid_interactions`、
        # 既定 true）。脂質はリガンドの周りに大量にあり、設計の制約にならない
        # 接触で順位付けが埋まる（計画 §6.6）。
        if config.membrane.exclude_lipid_interactions and is_lipid(observation.protein_resname):
            excluded_lipids += 1
            continue

        coordinates = restored.get(observation.frame)
        if coordinates is None:
            continue

        feature_id = _feature_id(observation, inputs)
        key = (
            observation.protein_chain,
            observation.protein_resseq,
            observation.interaction,
            feature_id,
        )
        group = groups.get(key)
        if group is None:
            group = GroupedObservations(
                protein_chain=observation.protein_chain,
                protein_resseq=observation.protein_resseq,
                protein_resname=observation.protein_resname,
                interaction=observation.interaction,
                ligand_feature_id=feature_id,
                extra=_extra_for(observation, inputs),
            )
            groups[key] = group

        series = group.series_by_run.setdefault(
            inputs.run_id, np.zeros(fingerprint.n_frames, dtype=bool)
        )
        series[observation.frame] = True

        point = _point_for(mapping.point_rule, coordinates, observation, is_hydrogen)
        if point is not None:
            group.points.append(point)
            # run ごとにも持つ（`sigma_between_run` の分離に要る）。
            group.points_by_run.setdefault(inputs.run_id, []).append(point)
            direction = _direction_for(mapping.direction, coordinates, observation, point)
            if direction is not None:
                group.directions.append(direction)

        for index in observation.protein_atoms:
            if 0 <= int(index) < len(universe.atoms):
                group.protein_atom_names.add(str(universe.atoms[int(index)].name).strip())

        group.distances.append(observation.distance)
        group.angles.append(observation.angle)
        if observation.strict:
            group.n_strict += 1

    if excluded_lipids:
        jsonio.progress(
            "lipid_contacts_excluded",
            n_observations=excluded_lipids,
            note=(
                "脂質との接触は設計の制約にならないので出力から除いた"
                "（membrane.exclude_lipid_interactions）"
            ),
        )
    return list(groups.values())


def _feature_id(observation: Observation, inputs: TrajectoryInput) -> str:
    """リガンド側フィーチャの識別子。

    PPI ではリガンド側残基そのものが識別子になる（どの残基を模倣すべきかが分かる）。
    低分子では原子番号から作る。**対称の畳み込みは RDKit の分子が要る**ので、
    分子を持てる経路（`stages/pharmacophore.py`）で後から精緻化する。
    """
    if inputs.ligand_is_protein:
        return f"{observation.ligand_resname}{observation.ligand_resseq}.{observation.ligand_chain}"
    return "a" + "-".join(str(index) for index in sorted(observation.ligand_atoms))


def _extra_for(observation: Observation, inputs: TrajectoryInput) -> dict[str, Any]:
    """出力の補助列。PPI ではリガンド側残基の情報を入れる。"""
    if not inputs.ligand_is_protein:
        return {}
    group, _family = residue_group(observation.ligand_resname)
    return {
        "ligand_chain": observation.ligand_chain,
        "ligand_resseq": observation.ligand_resseq,
        "ligand_resname": observation.ligand_resname,
        "ligand_group": group,
    }


def _point_for(
    rule: PointRule,
    coordinates: np.ndarray,
    observation: Observation,
    is_hydrogen: np.ndarray,
) -> np.ndarray | None:
    try:
        return point_from_atoms(
            coordinates,
            observation.ligand_atoms,
            rule,
            is_hydrogen=is_hydrogen,
            feature_indices=observation.ligand_atoms,
        )
    except ValueError:
        # 原子が足りないなどで点が作れない。黙って誤った点を作らない。
        return None


def _direction_for(
    kind: DirectionKind,
    coordinates: np.ndarray,
    observation: Observation,
    point: np.ndarray,
) -> np.ndarray | None:
    """1 フレームぶんの方向ベクトル。"""
    if kind is DirectionKind.NONE:
        return None

    partner = (
        coordinates[list(observation.protein_atoms)].mean(axis=0)
        if observation.protein_atoms
        else None
    )
    if kind is DirectionKind.POLAR:
        if partner is None:
            return None
        vector = partner - point
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 1e-9 else None

    # AXIAL: 環の法線。符号は相手の方向に揃える（揃えないと平均が壊れる）。
    if len(observation.ligand_atoms) < 3:
        return None
    try:
        normal = ring_normal(coordinates, observation.ligand_atoms)
    except ValueError:
        return None
    return orient_towards(normal, partner, point) if partner is not None else normal


def summarise_directions(group: GroupedObservations, kind: DirectionKind) -> dict[str, Any]:
    """束の方向をまとめる。種類に応じた平均を使う。"""
    if not group.directions:
        return {}
    axis, cone = mean_direction(np.array(group.directions), kind)
    if axis is None:
        return {"dir_cone_halfangle_deg": cone}
    return {
        "direction_x": round(float(axis[0]), 4),
        "direction_y": round(float(axis[1]), 4),
        "direction_z": round(float(axis[2]), 4),
        "dir_cone_halfangle_deg": cone,
    }


def _annotate(
    ranked: list[Any],
    core: RigidCore,
    diagnostics: dict[str, Any],
    first_run: TrajectoryInput,
) -> None:
    """束に依らない列を後から埋める。

    **「正直さのための列」がここに入る**（計画 §1.3）。方向・座標系の品質・
    剛直コアに入っているか・補われた領域かは、どれも「この数字をどこまで信じて
    よいか」を読者に伝えるためのもので、無いと複合スコアだけが残る。
    """
    core_residues = set(core.residues)
    # フレームごとの fit RMSD は run ごとに出ている。**最悪の run の値を使う。**
    # 平均にすると、1 本だけ座標系が怪しい run が薄まって見えなくなる。
    local_frame_rmsd = max(
        (float(value.get("mean_a") or 0.0) for value in diagnostics.values()), default=0.0
    )
    rebuilt = _rebuilt_residues(first_run)
    terminals, titratable = _residue_context(first_run)

    for item in ranked:
        mapping = mapping_for(item.group.interaction)
        item.metrics.update(summarise_directions(item.group, mapping.direction))
        item.metrics["local_frame_rmsd"] = round(local_frame_rmsd, 4)
        residue = (item.group.protein_chain, item.group.protein_resseq)
        item.metrics["protein_in_rigid_core"] = residue in core_residues
        item.metrics["rebuilt_region"] = residue in rebuilt
        flags: list[str] = []
        if item.metrics.get("frame_verdict") == "RED":
            flags.append("frame_unreliable")
        if residue in rebuilt:
            flags.append("rebuilt_region")
        if not item.cluster.localized:
            flags.append("not_localized")
        if item.metrics.get("occupancy_ci95_lo") in (None, ""):
            flags.append("no_ci_low_n_eff")
        if (
            item.metrics.get("censored_fraction") not in (None, "")
            and float(item.metrics.get("censored_fraction") or 0.0) > 0.5
        ):
            flags.append("lifetime_mostly_censored")
        names = sorted(item.group.protein_atom_names)
        item.metrics["protein_atoms"] = ";".join(names)
        # **主鎖が媒介しているか。** 主鎖の H 結合は側鎖を変えても消えないので、
        # 「この相互作用を外せるか」という設計上の問いの答えが変わる。
        item.metrics["backbone_mediated"] = bool(names) and all(
            name.upper() in BACKBONE_ATOM_NAMES for name in names
        )
        ligand_residue = (
            str(item.group.extra.get("ligand_chain") or ""),
            int(item.group.extra.get("ligand_resseq") or 0),
        )
        # **末端残基は偽の一過性相互作用を生む**（ペプチド末端がほつれる。計画 §5）。
        item.metrics["terminal_residue"] = residue in terminals or ligand_residue in terminals
        # **プロトン化は結果ではなく仮定である**（計画 §6）。His やタウトマーの
        # 誤りは Donor ↔ Acceptor を反転させるので、近くに滴定可能な残基が
        # あることは読者に伝える。直せはしないが、見えるようにはできる。
        item.metrics["ambiguous_protonation_nearby"] = (
            residue in titratable or ligand_residue in titratable
        )
        if item.metrics["terminal_residue"]:
            flags.append("terminal_residue")
        if item.metrics["ambiguous_protonation_nearby"]:
            flags.append("ambiguous_protonation")
        item.metrics["flags"] = ";".join(flags)


#: 主鎖の原子名。`backbone_mediated` の判定に使う。
BACKBONE_ATOM_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})

#: プロトン化状態が pH と環境で変わり得る残基。**仮定であることを印にする。**
TITRATABLE_RESNAMES = frozenset({"HIS", "HID", "HIE", "HIP", "ASP", "GLU", "CYS", "LYS", "TYR"})


def _residue_context(
    run: TrajectoryInput,
) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """(末端残基, 滴定可能な残基) を鎖ごとに拾う。"""
    try:
        import MDAnalysis as mda

        universe = mda.Universe(str(run.topology))
    except Exception:  # pragma: no cover
        return set(), set()

    by_chain: dict[str, set[int]] = {}
    titratable: set[tuple[str, int]] = set()
    for atom in universe.atoms:
        chain = _chain_of(atom)
        by_chain.setdefault(chain, set()).add(int(atom.resid))
        if str(atom.resname).strip().upper() in TITRATABLE_RESNAMES:
            titratable.add((chain, int(atom.resid)))

    terminals: set[tuple[str, int]] = set()
    for chain, residues in by_chain.items():
        if not residues:
            continue
        # **部分集合のトポロジなので「端」は切り出しの端でもある。** それも
        # 末端として扱う（どちらも相互作用が不安定になる理由になる）。
        terminals.add((chain, min(residues)))
        terminals.add((chain, max(residues)))
    return terminals, titratable


def _rebuilt_residues(run: TrajectoryInput) -> set[tuple[str, int]]:
    """入力 PDB に無い重原子を含む残基。**観測値のように見せない**ための印。

    PDBFixer が補った原子（欠けた側鎖やループ）がここに入る。原子対応が無い
    ところは入力の構造が語っていない場所なので、その残基に紐づく座標は
    「測った」とは言えない。
    """
    frame = run.input_frame
    if frame is None:
        return set()
    try:
        import MDAnalysis as mda

        universe = mda.Universe(str(run.topology))
    except Exception:  # pragma: no cover - トポロジが読めないなら印は付けない
        return set()
    rebuilt: set[tuple[str, int]] = set()
    for atom in universe.atoms:
        if _element_of(atom).upper() == "H":
            continue
        if int(atom.index) in frame.atom_map:
            continue
        rebuilt.add((_chain_of(atom), int(atom.resid)))
    return rebuilt


def analyze(
    runs: list[TrajectoryInput],
    config: Config,
    *,
    md_ns_per_run: float,
) -> AnalyzeResult:
    """複数 run を解析して順位付けまで行う。

    **剛直コアは最初の run から決めて全 run で共有する。** run ごとに決めると
    `sigma_between_run` が違う物差しの比較になる。
    """
    import MDAnalysis as mda

    if not runs:
        return AnalyzeResult()

    from ..analysis.molecules import load_templates

    reference_universe = mda.Universe(str(runs[0].topology))
    # **参照は入力 PDB。** トポロジの座標は MD の箱の座標系なので参照にならない。
    reference = (
        runs[0].input_frame.reference_positions()
        if runs[0].input_frame is not None
        else reference_universe.atoms.positions.copy()
    )
    first_templates = load_templates(runs[0].topology)
    shared_core = build_rigid_core(
        reference_universe,
        first_templates.group(runs[0].ligand_chains).parent_indices,
        config,
        input_frame=runs[0].input_frame,
        anchor_positions=runs[0].anchor_positions,
    )

    merged: dict[tuple[str, int, str, str], GroupedObservations] = {}
    diagnostics: dict[str, Any] = {}
    versions: dict[str, str] = {}
    parameters: dict[str, Any] = {}
    n_frames = 0

    for run in runs:
        groups, run_diagnostics, fingerprint = analyze_trajectory(
            run, config, reference_positions=reference, core=shared_core
        )
        diagnostics[run.run_id] = run_diagnostics
        versions = fingerprint.versions
        parameters = fingerprint.parameters
        n_frames += fingerprint.n_frames
        for group in groups:
            existing = merged.get(group.key)
            if existing is None:
                merged[group.key] = group
                continue
            existing.series_by_run.update(group.series_by_run)
            existing.points.extend(group.points)
            existing.points_by_run.update(group.points_by_run)
            existing.directions.extend(group.directions)
            existing.distances.extend(group.distances)
            existing.angles.extend(group.angles)
            existing.n_strict += group.n_strict

    worst = max(
        (str(value.get("verdict", "GREEN")) for value in diagnostics.values()),
        key=lambda verdict: {"GREEN": 0, "AMBER": 1, "RED": 2}.get(verdict, 0),
        default="GREEN",
    )
    ranked = rank_groups(
        list(merged.values()),
        config,
        frame_interval_ns=config.md.save_interval_ps / 1000.0,
        md_ns_per_run=md_ns_per_run,
        frame_verdict=worst,
    )
    _annotate(ranked, shared_core, diagnostics, runs[0])
    return AnalyzeResult(
        ranked=ranked,
        frame_diagnostics=diagnostics,
        versions=versions,
        parameters=parameters,
        n_frames=n_frames,
    )


__all__ = [
    "AnalyzeResult",
    "TrajectoryInput",
    "analyze",
    "analyze_trajectory",
    "build_rigid_core",
    "summarise_directions",
]
