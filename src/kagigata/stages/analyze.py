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
from ..analysis.annotate import annotate, summarise_directions
from ..analysis.charge_record import _charge_record
from ..analysis.fingerprint import FingerprintResult, Observation, run_fingerprint
from ..analysis.pose_qc import pose_qc_of
from ..analysis.rank import GroupedObservations, RankedInteraction, rank_groups
from ..analysis.residue_metrics import (
    _annotate_feature_environment,
    _chain_of,
    _element_of,
    _pocket_states,
    _residue_shape,
    _sidechain_rmsf,
)
from ..config.schema import Config
from ..frame import RigidCore, rigid_core_from_reference, superpose
from ..frame.diagnostics import summarise
from ..pharm.mapping import DirectionKind, PointRule, mapping_for, residue_group
from ..pharm.points import orient_towards, point_from_atoms, ring_normal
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
    #: 配位子の化学を持つ SDF（低分子モード）。**PDB は形式電荷も結合次数も
    #: 持たない**ので、これが無いと `Cationic` / `Aromatic` / `PosIonizable` が
    #: 原理的に検出されない（実測でベンザミジンが `NC(N)C1CCCCC1` になった）。
    ligand_sdf: Path | None = None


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


def _with_known_chemistry(template: Any, sdf: Path) -> Any:
    """配位子テンプレートの分子を、SDF の**既知の化学**に差し替える。

    `parent_indices`（部分集合トポロジでの原子番号）はそのまま使う。原子の順序は
    系を組むときに `posed.GetAtoms()` の順で置いたので一致する（実測で確認:
    部分集合の LIG 原子名が N1..H18 の昇順）。

    **なぜ必要か**（実測）: 解析は部分集合トポロジ（PDB）から分子を復元するが、
    PDB は形式電荷も結合次数も持たない。`LIG` は残基テンプレートに無いので
    距離だけの単結合で組まれ、ベンザミジン（`NC(=[NH2+])c1ccccc1`）が
    `NC(N)C1CCCCC1` になった — **電荷も芳香性も二重結合も失われる**。
    その状態では `Cationic` / `Anionic` / `CationPi` / `PiStacking` と、
    対応する `PosIonizable` / `NegIonizable` / `Aromatic` が原理的に検出されない。
    """
    from rdkit import Chem

    from ..analysis.molecules import ChainTemplate

    supplier = Chem.SDMolSupplier(str(sdf), removeHs=False, sanitize=True)
    molecule = next(iter(supplier), None)
    if molecule is None:
        raise ValueError(
            f"{sdf} から配位子を読めない。系の組み立てが SDF を書いているか確かめること"
        )
    if molecule.GetNumAtoms() != len(template.parent_indices):
        raise ValueError(
            f"{sdf} の原子数 {molecule.GetNumAtoms()} が軌道の配位子原子数 "
            f"{len(template.parent_indices)} と合わない。原子の順序か部分集合の"
            "選択が変わっている"
        )
    return ChainTemplate(
        chain=template.chain,
        molecule=molecule,
        parent_indices=template.parent_indices,
        n_residues=template.n_residues,
    )


def _fill_absent_runs(groups: Any, frames_by_run: dict[str, int]) -> None:
    """観測されなかった run を「全フレーム不成立」で埋める。

    **run 等重みの前提を成り立たせるため**（計画 §4.1）。束は観測があった run に
    だけ項目を持つので、埋めないと母数が「見えた run の数」になり、占有率も
    再現性も過大評価になる。
    """
    for group in groups:
        for run_id, n_frames in frames_by_run.items():
            if run_id not in group.series_by_run:
                group.series_by_run[run_id] = np.zeros(n_frames, dtype=bool)
        for run_id, n_frames in frames_by_run.items():
            series = group.series_by_run[run_id]
            if len(series) < n_frames:
                # セグメントが途中で切れた run。足りない分は不成立とする。
                padded = np.zeros(n_frames, dtype=bool)
                padded[: len(series)] = series
                group.series_by_run[run_id] = padded


def _lipid_indices(universe: Any) -> np.ndarray:
    """脂質の原子番号。剛直コアから外す。"""
    from ..prep.membrane import is_lipid

    return np.array(
        [int(atom.index) for atom in universe.atoms if is_lipid(str(atom.resname))],
        dtype=int,
    )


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
    if inputs.ligand_sdf is not None:
        ligand_template = _with_known_chemistry(ligand_template, inputs.ligand_sdf)

    # **セグメントが複数あるときは `*` で展開する。**
    #
    # `str()` をリストに当てると `"['a.xtc', 'b.xtc']"` という 1 個の文字列に
    # なり、MDAnalysis が形式を判定できずに落ちる（実測:
    # `Unknown coordinate trajectory format 'XTC')]'`）。セグメントが 1 本の
    # ときは通るので、**中断・再開して 2 本になった run だけが落ちていた** —
    # つまりこの経路は一度も通っていなかった。
    segments = (
        [str(path) for path in inputs.trajectory]
        if isinstance(inputs.trajectory, (list, tuple))
        else [str(inputs.trajectory)]
    )
    universe = mda.Universe(str(inputs.topology), *segments)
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
    # **電荷の割り当てを記録に残す。** これが無いと「塩橋が出ない」と
    # 「塩橋が検出できない」を区別できない（`analysis/charges.py` に実測の経緯）。
    # 結合次数が知覚されなかった残基はここに名前で出る。
    diagnostics["charges"] = _charge_record(templates, inputs)
    # **残基ごとの側鎖の揺らぎ。** 出力列 `protein_sidechain_rmsf`。
    # `rmsf`（ファーマコフォア点の揺らぎ）とは別の量で、「その残基の側鎖が
    # そもそも動いているか」を伝える。主鎖は剛直でも側鎖が揺れていれば、
    # その点を設計の制約として使うときの意味が変わる。
    diagnostics["sidechain_rmsf"] = _sidechain_rmsf(universe, restored)
    # **リガンド側残基の二次構造と相対埋没度。** PPI の出力列
    # `secondary_structure` と `ligand_res_rel_burial`。どちらも
    # 「どの残基を模倣すべきか」の判断に使う（ヘリックスの一面を埋める残基と、
    # ループの先端で偶然触っている残基は、設計上まったく別物である）。
    diagnostics["residue_shape"] = _residue_shape(inputs, restored)
    # **ポケットの状態。** 出力列 `pocket_state_id` / `n_pocket_states_observed`。
    # fit RMSD が二峰性なら、単一の平均点を出すのは誤りである（計画 §2）。
    diagnostics["pocket_states"] = _pocket_states(fits, config)
    # **ポーズの品質管理の材料。** 設定にあるのに読む経路が無かった
    # （レビュー指摘 [P1]）。離脱した軌道が占有率を静かに引き下げていた。
    diagnostics["qc"] = pose_qc_of(inputs, config, fingerprint, restored, ligand_template)
    groups = _group_observations(fingerprint, restored, universe, inputs, config, reference)
    # **配位子フィーチャの局所環境。** 出力列 `ligand_feature_env_smiles`。
    # どの原子かは `ligand_atom_names` で分かるが、**その原子が何に付いているか**
    # は設計で別の情報である（芳香環上の窒素と脂肪鎖上の窒素は置き換えが違う）。
    _annotate_feature_environment(groups, ligand_template)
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
            # どのフレームの点かも持つ（`frames.parquet` に座標を書くため）。
            group.frames_by_run.setdefault(inputs.run_id, []).append(int(observation.frame))
            direction = _direction_for(mapping.direction, coordinates, observation, point)
            if direction is not None:
                group.directions.append(direction)

        for index in observation.protein_atoms:
            if 0 <= int(index) < len(universe.atoms):
                group.protein_atom_names.add(str(universe.atoms[int(index)].name).strip())

        # **リガンド側の原子名も集める。** `observation.ligand_atoms` は
        # `metadata["parent_indices"]["ligand"]` をテンプレートの `parent_indices`
        # で引き直した**部分集合トポロジでの番号**なので、タンパク質側と同じ
        # `universe.atoms` で引ける（`analysis/fingerprint.py` に経緯）。
        for index in observation.ligand_atoms:
            if 0 <= int(index) < len(universe.atoms):
                group.ligand_atom_names.add(str(universe.atoms[int(index)].name).strip())
                group.ligand_atom_indices.add(int(index))

        group.distances.append(observation.distance)
        group.angles.append(observation.angle)
        if observation.strict:
            # **フレームを単位にする。** 同一フレームの別の原子対を二重に
            # 数えると占有率が 1 を超える（レビュー指摘 [P1]）。
            group.strict_frames.add((inputs.run_id, int(observation.frame)))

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
    frames_by_run: dict[str, int] = {}
    diagnostics: dict[str, Any] = {}
    versions: dict[str, str] = {}
    parameters: dict[str, Any] = {}
    n_frames = 0

    for run in runs:
        groups, run_diagnostics, fingerprint = analyze_trajectory(
            run, config, reference_positions=reference, core=shared_core
        )
        diagnostics[run.run_id] = run_diagnostics
        # **棄却された run は束に入れない。** 入れると「本当に存在しない」として
        # 扱われ、残りの run の占有率を引き下げる（計画 §5）。母数は
        # `qc` の集計に残るので、黙って捨てたことにはならない。
        if not run_diagnostics.get("qc", {}).get("passed", True):
            jsonio.progress(
                "run_rejected",
                run=run.run_id,
                reasons=run_diagnostics["qc"].get("reasons", []),
            )
            continue
        frames_by_run[run.run_id] = fingerprint.n_frames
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
            existing.frames_by_run.update(group.frames_by_run)
            existing.directions.extend(group.directions)
            existing.distances.extend(group.distances)
            existing.angles.extend(group.angles)
            existing.strict_frames |= group.strict_frames
            # **原子名を合流させる。** 合流させていなかったので、2 本目以降の
            # run でだけ関与した原子が落ちていた（`protein_atoms` 列も同じ）。
            existing.protein_atom_names |= group.protein_atom_names
            existing.ligand_atom_names |= group.ligand_atom_names
            existing.ligand_atom_indices |= group.ligand_atom_indices

    # **観測されなかった run を 0 で埋める。** これをしないと、
    # `series_by_run` に「見えた run だけ」が入り:
    #
    #   - `occupancy` が見えた run の中だけの平均になる（**過大評価**）
    #   - `reproducibility` が 1/1 = 1.0 になる（3 レプリカ中 1 本でも「完全に再現」）
    #
    # 実測で、陰性対照の 1 位が占有率 0.870・再現性 1.0 と報告された。実際は
    # 3 本のうち 1 本でしか見えておらず、run 等重みなら約 0.29 である。
    _fill_absent_runs(merged.values(), frames_by_run)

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
    annotate(ranked, shared_core, diagnostics, runs[0], _chain_of, _element_of)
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
