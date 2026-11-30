"""観測を**グルーピングキー**で束にする。解析の心臓部。

キーは `(鎖, 残基番号, 相互作用種, リガンド側フィーチャ)`。ここを誤ると
2 つの形で壊れる（計画 §3.3）:

1. **残基＋相互作用種だけで束ねると**、1 つの Asp を叩く 2 つの別ドナーが、
   間の何も無い点に平均される。だからリガンド側フィーチャの同一性を入れる。
2. **対称等価原子を畳まないと**、1 つのファーマコフォアが占有率半分の 2 行に
   割れ、どちらも報告ティアを下回って消える。

`stages/analyze.py` から切り出してある（1 モジュール 600 行の上限。
`stages/*` は互いを import しないので、下の層であるここに置く）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from ..pharm.mapping import DirectionKind, PointRule, mapping_for, residue_group
from ..pharm.points import orient_towards, point_from_atoms, ring_normal
from ..prep.membrane import is_lipid
from .fingerprint import FingerprintResult, Observation
from .rank import GroupedObservations
from .residue_metrics import _element_of


def _group_observations(
    fingerprint: FingerprintResult,
    restored: dict[int, np.ndarray],
    universe: Any,
    # **`TrajectoryInput` は `stages/analyze.py` が持つ。** 型で参照すると
    # 層が逆向き（analysis → stages）になるので `Any` で受ける。読むのは
    # `run_id` / `ligand_is_protein` / `ligand_resid_range` の 3 つだけ。
    inputs: Any,
    config: Config,
    reference: np.ndarray,
    ligand_template: Any | None = None,
) -> list[GroupedObservations]:
    """観測をグルーピングキーで束にし、点と方向を拾う。"""
    is_hydrogen = np.array([_element_of(atom).upper() == "H" for atom in universe.atoms])
    # **対称等価クラスは 1 回だけ作る**（観測ごとに作ると数万回走る）。
    classes_by_atom = {} if ligand_template is None else _symmetry_classes_by_atom(ligand_template)
    # **fdef フィーチャも 1 回だけ作る**（`PointRule.FEATURE_CENTROID` 用）。
    features_by_atom = {} if ligand_template is None else _fdef_features_by_atom(ligand_template)
    groups: dict[tuple[str, int, str, str], GroupedObservations] = {}

    excluded_lipids = 0
    excluded_out_of_range = 0
    for observation in fingerprint.observations:
        try:
            mapping = mapping_for(observation.interaction)
        except KeyError:
            continue  # 採用していない相互作用（理由は mapping.EXCLUDED が持つ）

        # **リガンド側の残基範囲を出力に効かせる**（`LIGAND_RESID_RANGE`）。
        # 範囲外の残基は MD には要る（断片の立体配座を保つ）が、**設計の制約には
        # ならない** — 「19-26 のペプチドを模倣したい」人に 18 番のドナーを
        # 渡すのは、作れないものを要求することになる（レビュー指摘 [P2]）。
        if inputs.ligand_resid_range is not None and observation.ligand_resseq:
            low, high = inputs.ligand_resid_range
            if not (low <= observation.ligand_resseq <= high):
                excluded_out_of_range += 1
                continue

        # **脂質との接触を出力から除く**（`membrane.exclude_lipid_interactions`、
        # 既定 true）。脂質はリガンドの周りに大量にあり、設計の制約にならない
        # 接触で順位付けが埋まる（計画 §6.6）。
        if config.membrane.exclude_lipid_interactions and is_lipid(observation.protein_resname):
            excluded_lipids += 1
            continue

        coordinates = restored.get(observation.frame)
        if coordinates is None:
            continue

        feature_id = _feature_id(observation, inputs, classes_by_atom)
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

        point = _point_for(
            mapping.point_rule,
            coordinates,
            observation,
            is_hydrogen,
            features_by_atom,
            mapping.pharmacophore_type,
        )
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

    if excluded_out_of_range:
        jsonio.progress(
            "ligand_residues_out_of_range_excluded",
            n_observations=excluded_out_of_range,
            resid_range=list(inputs.ligand_resid_range or ()),
            note=(
                "LIGAND_RESID_RANGE の外にあるリガンド残基の接触は出力から除いた"
                "（MD には鎖全体を使っている。範囲外は断片の立体配座を保つのに要る）"
            ),
        )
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


def _symmetry_classes_by_atom(ligand_template: Any) -> dict[int, int]:
    """リガンドの原子番号（部分集合トポロジ）→ 対称等価クラス番号。

    **1 本の軌道につき 1 回だけ作る。** `pharm/symmetry.key_for` は呼ぶたびに
    canonical ranking と SMARTS 照合をやり直すので、観測ごとに呼ぶと
    数万回走る（フレーム × 相互作用）。

    空の辞書を返すこともある（分子が無い、番号が合わない）。そのときは
    `_feature_id` が原子番号そのままに落ちる。
    """
    molecule = getattr(ligand_template, "molecule", None)
    if molecule is None:
        return {}
    try:
        from ..pharm.symmetry import equivalence_classes

        classes = equivalence_classes(molecule)
    except Exception:  # pragma: no cover - 畳めないことは致命ではない
        return {}
    parents = getattr(ligand_template, "parent_indices", None)
    if parents is None or len(parents) != len(classes):
        return {}
    return {int(parent): int(classes[index]) for index, parent in enumerate(parents)}


def _feature_id(
    observation: Observation,
    # **`TrajectoryInput` は `stages/analyze.py` が持つ。** 型で参照すると
    # 層が逆向き（analysis → stages）になるので `Any` で受ける。読むのは
    # `run_id` / `ligand_is_protein` / `ligand_resid_range` の 3 つだけ。
    inputs: Any,
    classes_by_atom: dict[int, int] | None = None,
) -> str:
    """リガンド側フィーチャの識別子。

    PPI ではリガンド側残基そのものが識別子になる（どの残基を模倣すべきかが分かる）。

    低分子では**対称等価クラスの多重集合**を使う。レビュー指摘 [P1]: 以前は
    原子番号をそのまま並べていたので、**回転するメチルや等価な水素が入れ替わる
    だけで別フィーチャになった**。アミジンの 2 つの NH2 が交互にドナーになると
    占有率 1.0 の 1 行ではなく占有率 0.5 の 2 行になり、**どちらも core ティアの
    下限 0.5 に届かずに消える** — まさにトリプシンの S1 塩橋で起こる形である
    （計画 §3.3 が「対称等価原子の統合が必須」と書いているのはこれ）。

    畳めないときは原子番号に落ちる（`a` 接頭辞）。畳めたかどうかは接頭辞で
    区別が付くようにしてある — 黙って畳めたふりをしない。
    """
    if inputs.ligand_is_protein:
        return f"{observation.ligand_resname}{observation.ligand_resseq}.{observation.ligand_chain}"
    if classes_by_atom:
        numbers = [
            classes_by_atom[int(index)]
            for index in observation.ligand_atoms
            if int(index) in classes_by_atom
        ]
        if len(numbers) == len(observation.ligand_atoms) and numbers:
            return "c" + "-".join(str(number) for number in sorted(numbers))
    return "a" + "-".join(str(index) for index in sorted(observation.ligand_atoms))


def _extra_for(observation: Observation, inputs: Any) -> dict[str, Any]:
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


def _fdef_features_by_atom(ligand_template: Any) -> dict[int, dict[str, tuple[int, ...]]]:
    """リガンドの原子番号（部分集合トポロジ）→ {feature family: その全原子}。

    **`PointRule.FEATURE_CENTROID` に渡すためのもの。** レビュー指摘 [P1]:
    その規則は「その原子が属する RDKit フィーチャ全体の重心」と定義されているのに、
    渡していたのは **ProLIF が報告した接触原子そのまま**だった。つまり規則が
    何もしておらず、参加原子の重心（= `GROUP_CENTROID`）と同じだった。

    害は点が飛ぶこと。フェニル環の疎水接触では、フレームごとに近づいた炭素が
    違う（ProLIF は接触した 1〜2 原子を返す）。環全体の重心なら動かないが、
    接触原子の重心は**環の縁を回る**。`r68` が広がり、出てくるのは
    「環がどこかにある」という弱い制約になる。`pharm/features.rdkit_features`
    の docstring が最初からそう書いていた — 呼ばれていなかっただけ。

    fdef は RDKit 同梱の `BaseFeatures.fdef`（kagiana と同じ）。
    **1 本の軌道につき 1 回だけ作る**（`GetFeaturesForMol` は安くない）。
    """
    molecule = getattr(ligand_template, "molecule", None)
    parents = getattr(ligand_template, "parent_indices", None)
    if molecule is None or parents is None:
        return {}
    try:
        from ..pharm.features import rdkit_features

        local = rdkit_features(molecule)
    except Exception:  # pragma: no cover - フィーチャが引けないことは致命ではない
        return {}
    if molecule.GetNumAtoms() != len(parents):
        return {}
    to_parent = [int(value) for value in parents]
    return {
        to_parent[index]: {
            family: tuple(to_parent[atom] for atom in atoms)
            for family, atoms in by_family.items()
            if all(atom < len(to_parent) for atom in atoms)
        }
        for index, by_family in local.items()
        if index < len(to_parent)
    }


#: 幾何に使う fdef 族の優先順。出力の語彙は変えない（kagiana が読む族名のまま）。
#:
#: **`Hydrophobe` では点が飛ぶ。** RDKit の fdef は `Hydrophobe` を**原子 1 個**
#: として定義し、環や脂肪鎖の全体は `LumpedHydrophobe` に入れる（実測:
#: ベンゼンの炭素は `Hydrophobe: (0,)` と `LumpedHydrophobe: (0..5)` の両方）。
#: 点が動かないことが目的なので、あるなら lumped を使う。
GEOMETRY_FAMILIES: dict[str, tuple[str, ...]] = {
    "Hydrophobe": ("LumpedHydrophobe", "Hydrophobe"),
}


def _point_for(
    rule: PointRule,
    coordinates: np.ndarray,
    observation: Observation,
    is_hydrogen: np.ndarray,
    features_by_atom: dict[int, dict[str, tuple[int, ...]]] | None = None,
    family: str = "",
) -> np.ndarray | None:
    feature_indices: tuple[int, ...] = tuple(observation.ligand_atoms)
    if rule is PointRule.FEATURE_CENTROID and features_by_atom:
        # 参加原子のどれかが属する、**その族の**フィーチャ全体に広げる。
        # 族を照合するのは、1 原子が複数のフィーチャに属するため（芳香環の
        # 炭素は Aromatic と Hydrophobe の両方）。合わないものに広げると
        # 疎水の点が芳香環の重心になり、意味が変わる。
        wanted = GEOMETRY_FAMILIES.get(family, (family,) if family else ())
        expanded: set[int] = set()
        for index in observation.ligand_atoms:
            by_family = features_by_atom.get(int(index)) or {}
            atoms: tuple[int, ...] | None = None
            for name in wanted:
                atoms = by_family.get(name)
                if atoms:
                    break
            if not atoms and not wanted:
                atoms = next(iter(by_family.values()), None)
            if atoms:
                expanded.update(atoms)
        if expanded:
            feature_indices = tuple(sorted(expanded))
    try:
        return point_from_atoms(
            coordinates,
            observation.ligand_atoms,
            rule,
            is_hydrogen=is_hydrogen,
            feature_indices=feature_indices,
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


__all__ = [
    "_direction_for",
    "_extra_for",
    "_fdef_features_by_atom",
    "_feature_id",
    "_group_observations",
    "_point_for",
    "_symmetry_classes_by_atom",
]
