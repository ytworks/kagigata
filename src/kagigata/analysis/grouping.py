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
from .rank import FrameRecord, GroupedObservations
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

    def names_of(indices: Any) -> list[str]:
        """部分集合トポロジの番号 → 原子名。"""
        return [
            str(universe.atoms[int(index)].name).strip()
            for index in indices
            if 0 <= int(index) < len(universe.atoms)
        ]

    def _residue_key(index: int) -> tuple[Any, Any]:
        atom = universe.atoms[int(index)]
        return (getattr(atom, "segid", ""), getattr(atom, "resid", -1))

    def equivalent_in_residue(indices: Any) -> list[int]:
        """**同じ残基の中で**対称等価な原子に広げる。

        fdef は `Acceptor` を原子 1 個として定義するので、Asp の OD1 と OD2 が
        別フィーチャに割れる。畳みを残基の中に限るのは、鎖全体でやると別の
        残基の等価な原子まで巻き込むため（すべての Leu の CD1 が 1 クラスに
        なることがある）。
        """
        wanted = [int(index) for index in indices]
        if not classes_by_atom:
            return wanted
        classes = {classes_by_atom[i] for i in wanted if i in classes_by_atom}
        if not classes:
            return wanted
        residues = {_residue_key(i) for i in wanted}
        return sorted(
            {
                index
                for index, number in classes_by_atom.items()
                if number in classes
                and 0 <= index < len(universe.atoms)
                and _residue_key(index) in residues
            }
            | set(wanted)
        )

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
        # **残基 0 も範囲の判定にかける。**
        #
        # レビュー指摘 [P1]: 条件が `and observation.ligand_resseq` だったので、
        # **残基番号 0 が真理値で偽になり、範囲 19-26 を素通りした**。
        # PDB の残基番号 0 は正当な値である（負の番号もある）。
        # 「リガンド側残基がある観測か」は残基名で判断する。
        if inputs.ligand_resid_range is not None and observation.ligand_resname:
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

        # PPI は残基のどの官能基かまで鍵に入れる（主鎖 N と側鎖 NZ を
        # 1 つにしないため。レビュー指摘 [P1]）。
        suffix = (
            _residue_group_suffix(
                observation,
                names_of,
                features_by_atom,
                mapping.pharmacophore_type,
                equivalent_in_residue,
            )
            if inputs.ligand_is_protein
            else ""
        )
        feature_id = _feature_id(observation, inputs, classes_by_atom, suffix)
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

        found = _point_for(
            mapping.point_rule,
            coordinates,
            observation,
            is_hydrogen,
            features_by_atom,
            mapping.pharmacophore_type,
        )
        record_point: tuple[float, float, float] | None = None
        if found is not None:
            point, geometry_family = found
            record_point = (float(point[0]), float(point[1]), float(point[2]))
            # **点が fdef のフィーチャから出たか。** 出ていなければ検索用の
            # 点にはしない（族が fdef に無い化学に、その族の点を出していた）。
            if geometry_family:
                group.point_from_fdef = True
            # 幾何に使った族を束に残す（出力する族名がこれになる）。
            if geometry_family and geometry_family != mapping.pharmacophore_type:
                group.geometry_family = geometry_family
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

        # **観測を単位に生記録を残す。** `frames.parquet` の素
        # （レビュー指摘 [P1]: 以前は `(run, frame)` の辞書から書いていたので
        # 距離と角度が常に空で、同一フレームの 2 件目以降が消えていた）。
        group.records.append(
            FrameRecord(
                run_id=inputs.run_id,
                frame=int(observation.frame),
                distance_a=float(observation.distance),
                angle_deg=float(observation.angle),
                strict=bool(observation.strict),
                point=record_point,
                protein_atoms=";".join(
                    sorted(
                        str(universe.atoms[int(i)].name).strip()
                        for i in observation.protein_atoms
                        if 0 <= int(i) < len(universe.atoms)
                    )
                ),
                ligand_atoms=";".join(
                    sorted(
                        str(universe.atoms[int(i)].name).strip()
                        for i in observation.ligand_atoms
                        if 0 <= int(i) < len(universe.atoms)
                    )
                ),
            )
        )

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


#: 主鎖の原子名。**残基内のどの官能基か**を区別するのに使う。
BACKBONE_ATOM_NAMES = frozenset({"N", "CA", "C", "O", "OXT", "H", "HA", "H1", "H2", "H3"})


def _residue_group_suffix(
    observation: Observation,
    names_of: Any,
    features_by_atom: dict[int, dict[str, FdefFeature]] | None,
    family: str,
    equivalent_in_residue: Any = None,
) -> str:
    """PPI のリガンド側残基の**どの官能基か**を表す接尾辞。

    レビュー指摘 [P1]: PPI の識別子は残基名・番号・鎖だけだったので、
    **同じ Lys の主鎖 N と側鎖 NZ が同じ相手に供与すると単一のフィーチャに
    なった**。設計上はまったく別の指示である（主鎖の水素結合は側鎖の改変では
    消せない。出力列 `backbone_mediated` を別に持っているのは、その区別に
    意味があるからこそ）。しかも 2 つを平均すると、**どちらの原子でもない点**が
    出る（Lys の主鎖 N と NZ は 5 Å 以上離れている）。

    官能基の切り方は fdef のフィーチャに合わせる（低分子側と同じ語彙）。
    fdef に無ければ、関与した重原子の名前を使い、主鎖か側鎖かだけは必ず分ける。

    **そのうえで、残基の中で対称等価な原子を畳む。** fdef は `Acceptor` を
    原子 1 個として定義するので（実測: 酢酸イオンでは片方の酸素にしか付かない）、
    フィーチャだけに頼ると **Asp の OD1 と OD2 が別フィーチャに割れる** —
    低分子側で直したのと同じ退行を PPI 側で作ることになる。畳みは残基の中に
    限る（鎖全体でやると、別の残基の等価な原子まで巻き込む）。
    """
    atoms: tuple[int, ...] | None = None
    if features_by_atom:
        wanted = GEOMETRY_FAMILIES.get(family, (family,)) if family else ()
        for index in observation.ligand_atoms:
            by_family = features_by_atom.get(int(index)) or {}
            for name in wanted:
                found = by_family.get(name)
                if found and (atoms is None or len(found[0]) > len(atoms)):
                    atoms = found[0]
                    break
    chosen = atoms if atoms else tuple(observation.ligand_atoms)
    if equivalent_in_residue is not None:
        chosen = tuple(equivalent_in_residue(chosen))
    names = sorted({name for name in names_of(chosen) if name})
    if not names:
        return "?"
    # 主鎖だけで成り立っているフィーチャは `backbone` と呼ぶ（原子名を並べる
    # より読みやすく、残基をまたいで同じ意味になる）。
    if all(name.upper() in BACKBONE_ATOM_NAMES for name in names):
        return "backbone"
    side = [name for name in names if name.upper() not in BACKBONE_ATOM_NAMES]
    return "+".join(side or names)


def _feature_id(
    observation: Observation,
    # **`TrajectoryInput` は `stages/analyze.py` が持つ。** 型で参照すると
    # 層が逆向き（analysis → stages）になるので `Any` で受ける。読むのは
    # `run_id` / `ligand_is_protein` / `ligand_resid_range` の 3 つだけ。
    inputs: Any,
    classes_by_atom: dict[int, int] | None = None,
    group_suffix: str = "",
) -> str:
    """リガンド側フィーチャの識別子。

    PPI ではリガンド側残基**と、その残基のどの官能基か**が識別子になる
    （どの残基を模倣すべきか、という問いにはそこまで要る）。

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
        residue = (
            f"{observation.ligand_resname}{observation.ligand_resseq}.{observation.ligand_chain}"
        )
        return f"{residue}:{group_suffix}" if group_suffix else residue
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


#: fdef のフィーチャ 1 つ: (原子, 正規化した重み)。
FdefFeature = tuple[tuple[int, ...], tuple[float, ...]]


def _fdef_features_by_atom(ligand_template: Any) -> dict[int, dict[str, FdefFeature]]:
    """リガンドの原子番号（部分集合トポロジ）→ {feature family: (原子, 重み)}。

    **点の座標を kagiana と一致させるためのもの。** レビュー指摘 [P1]:
    `PointRule.FEATURE_CENTROID` は「その原子が属する RDKit フィーチャ全体の
    重心」と定義されているのに、渡していたのは **ProLIF が報告した接触原子
    そのまま**だった。つまり規則が何もしておらず、参加原子の重心（=
    `GROUP_CENTROID`）と同じだった。多原子の荷電基でも、ProLIF が返した
    1 原子が点になっていた。

    害は 2 つ。

    1. **点が飛ぶ。** フェニル環の疎水接触ではフレームごとに近づいた炭素が
       違う（ProLIF は接触した 1〜2 原子を返す）。接触原子の重心は環の縁を
       回るので `r68` が広がり、出てくるのは「環がどこかにある」という弱い
       制約になる。
    2. **kagiana と座標が合わない。** あちらは fdef の定義（原子と**重み**）
       から点を置く。族名が同じでも座標が違えば、全点一致を要求するクエリは
       当たらない。

    重みを無視できないことは実測で確かめた: 酢酸イオンの `ZnBinder5` は
    4 原子のうち酸素 2 つにだけ重み 0.5 を持ち、素の重心とは **0.70 Å** ずれる。

    fdef は RDKit 同梱の `BaseFeatures.fdef`（kagiana と同じ）。
    **1 本の軌道につき 1 回だけ作る**（フィーチャ探索と重みの復元は安くない）。
    """
    molecule = getattr(ligand_template, "molecule", None)
    parents = getattr(ligand_template, "parent_indices", None)
    if molecule is None or parents is None:
        return {}
    try:
        from ..pharm.features import fdef_feature_weights

        local = fdef_feature_weights(molecule)
    except Exception:  # pragma: no cover - フィーチャが引けないことは致命ではない
        return {}
    if molecule.GetNumAtoms() != len(parents):
        return {}
    to_parent = [int(value) for value in parents]
    return {
        to_parent[index]: {
            family: (tuple(to_parent[atom] for atom in atoms), weights)
            for family, (atoms, weights) in by_family.items()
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


def _fdef_point(
    coordinates: np.ndarray,
    observation: Observation,
    features_by_atom: dict[int, dict[str, FdefFeature]],
    family: str,
) -> tuple[np.ndarray, str] | None:
    """fdef のフィーチャから点を出す。合うフィーチャが無ければ None。

    族を照合するのは、1 原子が複数のフィーチャに属するため（芳香環の炭素は
    `Aromatic` と `Hydrophobe` の両方）。合わないものに広げると疎水の点が
    芳香環の重心になり、意味が変わる。

    参加原子が複数のフィーチャにまたがるときは**最も原子数の多いもの**を採る。
    2 つを混ぜて平均すると、どちらのフィーチャの位置でもない点になる。
    """
    wanted = GEOMETRY_FAMILIES.get(family, (family,)) if family else ()
    chosen: FdefFeature | None = None
    chosen_family = ""
    for index in observation.ligand_atoms:
        by_family = features_by_atom.get(int(index)) or {}
        for name in wanted:
            found = by_family.get(name)
            if found and (chosen is None or len(found[0]) > len(chosen[0])):
                chosen, chosen_family = found, name
                break
    if chosen is None:
        return None
    atoms, weights = chosen
    if not atoms or len(atoms) != len(weights):
        return None
    points = np.asarray(coordinates, dtype=float)[list(atoms)]
    return np.asarray(weights, dtype=float) @ points, chosen_family


def _point_for(
    rule: PointRule,
    coordinates: np.ndarray,
    observation: Observation,
    is_hydrogen: np.ndarray,
    features_by_atom: dict[int, dict[str, FdefFeature]] | None = None,
    family: str = "",
) -> tuple[np.ndarray, str] | None:
    """1 フレームぶんの点と、**その座標を計算した fdef の族**。

    族を返すのは、対応表の族と違うことがあるため（疎水は
    `LumpedHydrophobe`）。**座標と族名が食い違うとクエリが成立しない**ので、
    出力にはこちらを載せる。`""` は対応表の族をそのまま使う意味。
    """
    # **fdef を使うのは「基そのものの点」を出す 2 つの規則だけ。**
    #
    # `HEAVY_ATOM`（水素結合）はドナー重原子そのものが点で、これは意図した
    # 定義である（計画 §3.2。H の位置ではない）。`RING_CENTROID` は ProLIF が
    # **スタックした環の原子**を返すので既に環重心であり、fdef に寄せると
    # 縮環（インドールなど）で 2 つの環が混ざって別の点になる。
    if rule in (PointRule.FEATURE_CENTROID, PointRule.GROUP_CENTROID) and features_by_atom:
        found = _fdef_point(coordinates, observation, features_by_atom, family)
        if found is not None:
            return found
        # **fdef に合う族が無い。** 接触原子の重心に落ちるが、族名を返さない
        # ことで「fdef の定義から出した点ではない」と伝える（呼び出し側が
        # 検索用の点から外す）。
    # `HEAVY_ATOM`（H 結合のドナー／アクセプタ重原子）と `RING_CENTROID`
    # （ProLIF が返すスタック環の原子）は、fdef を引かなくても**定義そのもの**
    # が一致する。これらは族名を返して「検索に使える点」と伝える。
    definitional = rule in (PointRule.HEAVY_ATOM, PointRule.RING_CENTROID)
    try:
        return (
            point_from_atoms(
                coordinates,
                observation.ligand_atoms,
                rule,
                is_hydrogen=is_hydrogen,
                feature_indices=observation.ligand_atoms,
            ),
            family if definitional else "",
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
    "FdefFeature",
    "_direction_for",
    "_extra_for",
    "_fdef_features_by_atom",
    "_fdef_point",
    "_feature_id",
    "_group_observations",
    "_point_for",
    "_symmetry_classes_by_atom",
]
