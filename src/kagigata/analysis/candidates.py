"""同じ部位の**別のファーマコフォア候補**を、一覧に行として出す。

出力の行は「観測した接触」である。ではリガンドの 1 つの部位が**複数の種類の
特徴**を持つとき、一覧からそれを辿れるか — 辿れなかった（レビュー指摘 F1・F3）。

1. **観測しなかった種が消える。** メチルアンモニウムの N は fdef に `Donor` と
   `PosIonizable` の両方を持つ。相手を中性アセトアミドにすると H 結合だけが
   観測され、一覧は `Donor` 1 行になる。**その N が陽イオンでもあること**が
   一覧から読めない。
2. **座標の定義が 1 つしか出ない。** グアニジニウムの `PosIonizable` には
   単原子の `PosN`（N 1 個）と `Guanidine`（基全体）があり、点は飛ばないほう
   （基中心）を使う。**族名が同じでも座標は 1.2 Å 違う**のに、一覧には基中心の
   1 行しか出ない。kagiana は同じ fdef で候補分子を探すので、どちらの定義で
   照合するかは消費側が選ぶ。

## 出すもの

部位（= 観測したリガンド原子の集合）が持つ fdef の候補を
**(族, 定義) ごとに 1 行**出す。既に主の行があるものは出さない。

- その族の接触が**観測されている**なら、同じ接触の**別の座標定義**として出す
  （占有率も寿命もその接触のもの。観測を二重に数えない — 順位は主の行から
  受け継ぎ、独立な発見として並ばない）。
- 観測されていないなら、**占有率 0** の行として出す。「その部位に無い」と
  「この run で観測されなかった」を一覧で区別できるようにするのが目的なので、
  観測していない接触を 1 件でも数えてはいけない。

**順位は主の行から受け継ぐ。** 候補行が独立な発見として順位に並ぶと、1 つの
部位が上位を占める。`rank` / `score` は主の行と同じ値になり、
`point_definition` 列で座標の出どころが分かる。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..pharm.mapping import BY_INTERACTION, mapping_for
from .fdef_points import GEOMETRY_FAMILIES, FdefCandidates
from .groups import GroupedObservations

#: 族 → その族の点が出てくる既定の相互作用種。
#:
#: **観測されていない族を行にするときの種名**に使う。「この種を探して 0 回
#: だった」と言うためで、種名を持たない行を出さないため（`interaction_type` は
#: 出力の鍵の一部である）。複数の種が同じ族に写るときは、既定で有効な種を採る
#: （`PiStacking` は `FaceToFace` / `EdgeToFace` の合成）。
DEFAULT_INTERACTION_FOR_FAMILY: dict[str, str] = {
    "Donor": "HBDonor",
    "Acceptor": "HBAcceptor",
    "Aromatic": "PiStacking",
    "Hydrophobe": "Hydrophobic",
    "LumpedHydrophobe": "Hydrophobic",
    "PosIonizable": "Cationic",
    "NegIonizable": "Anionic",
    "ZnBinder": "MetalAcceptor",
}


def _families_of(interaction: str) -> frozenset[str]:
    """その相互作用の点が出てくる族（幾何の読み替えを含む）。"""
    try:
        family = mapping_for(interaction).pharmacophore_type
    except Exception:  # pragma: no cover - 対応表に無い種は上流で除かれる
        return frozenset()
    return frozenset(GEOMETRY_FAMILIES.get(family, (family,)))


def fdef_definitions(ligand_template: Any) -> dict[tuple[str, tuple[int, ...]], str]:
    """(族, 原子集合) → fdef の**型名**（`PosN` / `Guanidine` / `RH6_6` …）。

    `pharm/features.py` は族しか残さない（点の座標を出すのに型は要らない）。
    **族名だけでは座標が決まらない**ので、出力に型名を載せるために引き直す。
    """
    molecule = getattr(ligand_template, "molecule", None)
    parents = getattr(ligand_template, "parent_indices", None)
    if molecule is None or parents is None:
        return {}
    to_parent = [int(value) for value in parents]
    if molecule.GetNumAtoms() != len(to_parent):
        return {}
    try:
        import os

        from rdkit import RDConfig
        from rdkit.Chem import ChemicalFeatures

        factory = ChemicalFeatures.BuildFeatureFactory(
            os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        )
        features = list(factory.GetFeaturesForMol(molecule))
    except Exception:  # pragma: no cover - フィーチャが引けないことは致命ではない
        return {}

    # **鎖をまたぐ結合を切られた原子を含むフィーチャは落とす。**
    #
    # 切られた側は結合相手を 1 つ失った形で残るので、配位数に依存する定義が偽に
    # 成立する。実測（インスリン A+B）— 分割前の分子で硫黄に当たるフィーチャは
    # **0 件**なのに、鎖ごとに切ると切られた 4 本の硫黄に `ZnBinder1`
    # （`[S;D1]-[#6]`）が当たり、未観測の `MetalDonor` 候補として行に出ていた。
    # 鎖内のジスルフィドは degree 2 なので正しく当たらない。**落として失うものは
    # 無い**（分割前に 1 件も無いことが、それを言っている）。
    severed = frozenset(int(index) for index in getattr(ligand_template, "severed_atoms", ()) or ())

    found: dict[tuple[str, tuple[int, ...]], str] = {}
    for feature in features:
        local = [int(index) for index in feature.GetAtomIds()]
        if any(index >= len(to_parent) for index in local):
            continue
        atoms = tuple(to_parent[index] for index in local)
        if severed.intersection(atoms):
            continue
        key = (str(feature.GetFamily()), atoms)
        # 同じ (族, 原子集合) に 2 つの型が当たることは無いが、当たったら
        # 名前順で決める（原子の並び順で出力が変わらないようにする）。
        name = str(feature.GetType())
        if key not in found or name < found[key]:
            found[key] = name
    return found


def _candidate_point(
    restored: dict[int, np.ndarray], frame: int, atoms: tuple[int, ...], weights: tuple[float, ...]
) -> np.ndarray | None:
    """そのフレームの候補フィーチャの位置（fdef の重み付き）。"""
    coordinates = restored.get(int(frame))
    if coordinates is None:
        return None
    try:
        chosen = np.asarray(coordinates, dtype=float)[list(atoms)]
    except (IndexError, ValueError):
        return None
    return np.asarray(weights, dtype=float) @ chosen


def candidate_groups(
    groups: list[GroupedObservations],
    *,
    features_by_atom: dict[int, dict[str, FdefCandidates]],
    definitions: dict[tuple[str, tuple[int, ...]], str],
    restored: dict[int, np.ndarray],
    run_id: str,
    n_frames: int,
    names_of: Callable[[Any], list[str]] | None = None,
) -> list[GroupedObservations]:
    """主の行に出ていない (族, 定義) の候補を束にして返す。"""
    if not features_by_atom:
        return []

    # 主の行が既に持っている (相手, 部位, 族, 定義) と、(相手, 部位) → 主の行。
    taken: set[tuple[Any, ...]] = set()
    primary_by_site: dict[tuple[Any, ...], list[GroupedObservations]] = {}
    for group in groups:
        site = _site_key(group)
        primary_by_site.setdefault(site, []).append(group)
        for family, atoms in group.point_feature_atoms:
            taken.add((*site, family, atoms))

    made: dict[tuple[Any, ...], GroupedObservations] = {}
    for site, found in sorted(primary_by_site.items(), key=lambda item: str(item[0])):
        primaries = sorted(found, key=lambda group: (group.interaction, -len(group.points)))
        # **接触原子だけでなく、観測した点の定義原子も探索に入れる。**
        #
        # レビュー指摘 [P1]: 接触原子（`ligand_atom_indices`）からしか候補を
        # 集めていなかった。実測（グアニジニウム `[NH2+]=C(N)N` の固定 12
        # フレーム）— RDKit は 3 個の N すべてに `SingleAtomDonor` を定義し、
        # 観測された `Guanidine` の点も C と 3 個の N から出ているのに、
        # ProLIF が接触を返した N は 2 個だったので、**3 個目の N には 0% の行
        # すら出なかった**。点の定義に入っている原子は、その観測が「この基を
        # 指している」と言っているのだから、探索に含める。
        indices = {int(index) for group in primaries for index in group.ligand_atom_indices}
        for group in primaries:
            for _family, atoms in group.point_feature_atoms:
                indices.update(int(index) for index in atoms)
        if not indices:
            continue
        by_family: dict[str, dict[tuple[int, ...], tuple[float, ...]]] = {}
        for index in sorted(indices):
            for family, candidates in (features_by_atom.get(index) or {}).items():
                if family not in DEFAULT_INTERACTION_FOR_FAMILY:
                    continue
                for atoms, weights in candidates:
                    by_family.setdefault(family, {})[tuple(int(a) for a in atoms)] = tuple(weights)

        for family, candidates in sorted(by_family.items()):
            for source in primaries:
                for atoms, weights in _nested_candidates(
                    candidates, source, taken=taken, site=site, family=family
                ):
                    key = (*site, family, atoms)
                    if key in made:
                        continue
                    # **観測を引き継げるのは、この候補を入れ子に含む主の行だけ。**
                    #
                    # レビュー指摘 [P1]: 「この部位にその族の接触があるか」で
                    # 探していたので、**別の原子の観測を転用していた**。実測
                    # （グアニジニウムを固定した 12 フレーム、ProLIF が N2 の
                    # HBDonor を 12 回・N0 の HBDonor を 0 回検出）— CSV が
                    # **N0 の座標に占有率 1.0 の `SingleAtomDonor`** を出し、
                    # 原子名も N2 のもの（`H5;N1`）になった。
                    # 同じ部位に Donor があることは、その N で H 結合が起きた
                    # ことを意味しない。
                    observed = source if family in _families_of(source.interaction) else None
                    interaction = (
                        source.interaction
                        if observed is not None
                        else DEFAULT_INTERACTION_FOR_FAMILY[family]
                    )
                    if interaction not in BY_INTERACTION:  # pragma: no cover - 表と一致
                        continue
                    group = _make_candidate(
                        source=source,
                        observed=observed,
                        family=family,
                        atoms=atoms,
                        weights=weights,
                        definition=definitions.get((family, atoms), ""),
                        atom_names="+".join(sorted(names_of(atoms))) if names_of else "",
                        interaction=interaction,
                        restored=restored,
                        run_id=run_id,
                        n_frames=n_frames,
                    )
                    if group is not None:
                        made[key] = group
    return list(made.values())


def _nested_candidates(
    candidates: dict[tuple[int, ...], tuple[float, ...]],
    source: GroupedObservations,
    *,
    taken: set[tuple[Any, ...]],
    site: tuple[Any, ...],
    family: str,
) -> list[tuple[tuple[int, ...], tuple[float, ...]]]:
    """主の行の定義と**入れ子になっている**候補をすべて。

    ## なぜ入れ子に限るか（実測）

    最初は「主の行の原子に当たる候補すべて」を出していた。インドールの 5 員環の
    接触（原子 3,4,5,6,7）に対して、**縮環した 6 員環**（0,1,2,3,7,8）が
    「同じ接触の別の座標定義」として出た。2 つの環は別のファーマコフォアで
    （中心が 2.15 Å 離れている）、観測はどちらかを決めていない。
    `_chosen_features` が「決まらないなら点を出さない」としているのと同じ理由で、
    **部分的に重なるだけの候補は別の基**である。

    入れ子（一方が他方を含む）なら、同じ基を**粗く取るか細かく取るか**の違いに
    なる — グアニジニウムの `PosN`（N 1 個）と `Guanidine`（基全体）、
    環の `Hydrophobe`（炭素 1 個）と `LumpedHydrophobe`（環全体）。

    ## 1 つに絞らない

    一度は「同じ族で 2 つ以上あるなら出さない」としていた（点を 1 つ選ぶときの
    規則と同じ考え）。だが**ここは点を選ぶ場ではなく、候補を並べる場**である。
    レビュー指摘: グアニジニウムの 3 つの N はそれぞれ別の `SingleAtomDonor`
    で、H 結合を観測していない N も**一覧に残す**のが要件だった（占有率 0 で）。
    絞ると要件そのものが消える。選ぶのは消費側の仕事で、こちらは並べる。
    """
    defining = [set(atoms) for _family, atoms in source.point_feature_atoms] or [
        {int(index) for index in source.ligand_atom_indices}
    ]
    return [
        (atoms, weights)
        for atoms, weights in sorted(candidates.items())
        if (*site, family, atoms) not in taken
        and any(set(atoms) <= base or set(atoms) >= base for base in defining)
    ]


def drop_shadowed_candidates(groups: list[GroupedObservations]) -> list[GroupedObservations]:
    """**実観測の行と同じものを指す候補を落とす。** run を統合したあとに呼ぶ。

    候補はレプリカごとに作られるので、**ある run で観測されなかった族が、別の
    run では観測されている**ことがある。そのとき候補と実観測の行が並んで出る。

    実測（レビュー指摘 [P2]。メチルアンモニウムと GLU4、塩橋 4/4・H 結合 2/4
    フレーム）— 1 本で解析すると `Donor 0.5` と `PosIonizable 1.0` の 2 行。
    同じ 4 フレームを 2 本に分け、H 結合の 2 フレームを一方にまとめると、
    `Donor 0.5` のほかに**同じ N 座標・同じ定義・同じ ID の `Donor 0.0`**
    （`candidate_not_observed`）まで出た。

    相手残基・相互作用・族・定義原子が同じなら、**実観測の行が答え**である
    （全フレームを合わせた占有率が出る）。型や定義原子が違う候補は残す。
    """
    real: set[tuple[Any, ...]] = set()
    for group in groups:
        if group.candidate_of is not None:
            continue
        for family, atoms in group.point_feature_atoms:
            real.add((*group.key[:5], family, atoms))
    if not real:
        return list(groups)
    kept: list[GroupedObservations] = []
    for group in groups:
        if group.candidate_of is not None and any(
            (*group.key[:5], family, atoms) in real for family, atoms in group.point_feature_atoms
        ):
            continue
        kept.append(group)
    return kept


def _site_key(group: GroupedObservations) -> tuple[Any, ...]:
    """候補を数える単位。**相手の残基とリガンド側の部位。**"""
    return (
        group.protein_chain,
        group.protein_resseq,
        group.protein_icode,
        group.ligand_feature_id,
    )


def _make_candidate(
    *,
    source: GroupedObservations,
    observed: GroupedObservations | None,
    family: str,
    atoms: tuple[int, ...],
    weights: tuple[float, ...],
    definition: str,
    atom_names: str,
    interaction: str,
    restored: dict[int, np.ndarray],
    run_id: str,
    n_frames: int,
) -> GroupedObservations | None:
    """候補 1 つぶんの束。点は**主の行が観測したフレーム**で計算する。"""
    # 二座観測では同じフレームに複数の主点がある。候補は同じ定義・座標を
    # 1 回だけ積み、そのフレームの全観測を 1 つの点に対応付ける。
    frames = dict.fromkeys(source.frames_by_run.get(run_id, []))
    if not frames:
        return None
    points: list[np.ndarray] = []
    kept: list[int] = []
    for frame in frames:
        point = _candidate_point(restored, frame, atoms, weights)
        if point is None:
            continue
        points.append(point)
        kept.append(int(frame))
    if not points:
        return None

    group = GroupedObservations(
        protein_chain=source.protein_chain,
        protein_resseq=source.protein_resseq,
        protein_resname=source.protein_resname,
        protein_icode=source.protein_icode,
        interaction=interaction,
        ligand_feature_id=source.ligand_feature_id,
        extra=dict(source.extra),
    )
    group.identity_unresolved = source.identity_unresolved
    group.points = points
    group.point_runs = [run_id] * len(points)
    group.point_definitions = [definition] * len(points)
    group.point_directions = [None] * len(points)
    group.point_fdef_flags = [True] * len(points)
    group.points_by_run = {run_id: list(points)}
    group.frames_by_run = {run_id: kept}
    group.point_from_fdef = True
    group.point_feature_atoms = {(family, atoms)}
    group.geometry_family = family
    group.point_definition = definition
    group.point_atom_labels = [atom_names] * len(points)
    group.candidate_of = (*_site_key(source), source.interaction)
    group.protein_atom_names = set(source.protein_atom_names)
    group.ligand_atom_names = set(source.ligand_atom_names)
    group.ligand_atom_indices = set(source.ligand_atom_indices)

    if observed is not None:
        # **同じ接触の別の座標定義。** 占有率・寿命・幾何はその接触のもの。
        group.series_by_run = {
            name: np.array(series, dtype=bool, copy=True)
            for name, series in observed.series_by_run.items()
        }
        group.distances = list(observed.distances)
        group.angles = list(observed.angles)
        group.strict_frames = set(observed.strict_frames)
        # **原子対の記録もその接触のもの。** これを複写し忘れていたので、
        # 投入構造 1 つの幾何スコアが候補の行で**埋没度だけから**作られていた
        # （`Q_geom` と `Q_strict` が空、`n_pair_observations` が 0 なのに
        # `snapshot_score` が出る）。実測で、別の座標定義の候補が 1.0 になり、
        # **その候補が属する主の行の 0.576792 を上回った** — 代替の点が、
        # 代替元より良い点として並ぶ。
        #
        # `records` を読むのは `analysis/snapshot_score` だけなので、MD 経路の
        # 数値は動かない（`ANALYSIS_VERSION` は据え置き）。
        from dataclasses import replace

        indices = {frame: i for i, frame in enumerate(kept)}
        group.records = [replace(r, point_index=indices.get(r.frame)) for r in observed.records]
    else:
        # **観測されていない族。** 占有率 0。接触を 1 件も数えない。
        group.series_by_run = {run_id: np.zeros(int(n_frames), dtype=bool)}
    return group


__all__ = [
    "DEFAULT_INTERACTION_FOR_FAMILY",
    "candidate_groups",
    "fdef_definitions",
]
