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
from ..pharm.points import orient_towards, ring_normal
from ..prep.membrane import is_lipid
from .candidates import candidate_groups, fdef_definitions
from .fdef_points import (
    FdefCandidates,
    FdefFeature,
    _chosen_feature,
    _fdef_features_by_atom,
    _fdef_point,
    _point_for,
    _points_for,
)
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
    # (族, 原子集合) → fdef の型名。出力列 `point_definition` に出す。
    definitions = {} if ligand_template is None else fdef_definitions(ligand_template)
    # **(群, run, フレーム, フィーチャ) を 1 回だけ集計に積むための印。**
    points_seen: set[tuple[Any, ...]] = set()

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
    # **落とした数を数える。** 既に数えている 2 つ（範囲外・脂質）と同じ形にする。
    # 理由が静的な表にあっても、**何件落ちたかは run ごとに違う**ので出す
    # （オーナーの要求仕様 2026-12-01: 勝手な理由で黙って消さない）。
    excluded_unmapped: dict[str, int] = {}
    excluded_without_coordinates = 0
    point_indices = {}
    for obs_id, observation in enumerate(fingerprint.observations):
        try:
            mapping = mapping_for(observation.interaction)
        except KeyError:
            # 採用していない相互作用（理由は mapping.EXCLUDED が持つ）
            name = str(observation.interaction)
            excluded_unmapped[name] = excluded_unmapped.get(name, 0) + 1
            continue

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
            # そのフレームの参照座標系への復元が無い。座標を出せないので束ねない。
            excluded_without_coordinates += 1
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
                # 環は**観測した原子集合と完全一致**するフィーチャで識別する
                # （座標と同じ規則。`_chosen_feature`）。
                match_observed_set=mapping.point_rule is PointRule.RING_CENTROID,
            )
            if inputs.ligand_is_protein
            else ""
        )
        feature_id = _feature_id(observation, inputs, classes_by_atom, suffix, is_hydrogen)
        key = (
            observation.protein_chain,
            observation.protein_resseq,
            # **挿入コードも鍵。** レビュー指摘 [P1]: 無かったので
            # `R:LEU113` と `R:TYR113A` の接触が CSV の 1 行に混ざり、
            # **Leu に存在しない CE2** が Leu の接触として報告された。
            observation.protein_icode,
            observation.interaction,
            feature_id,
        )
        group = groups.get(key)
        if group is None:
            group = GroupedObservations(
                protein_chain=observation.protein_chain,
                protein_resseq=observation.protein_resseq,
                protein_resname=observation.protein_resname,
                protein_icode=observation.protein_icode,
                interaction=observation.interaction,
                ligand_feature_id=feature_id,
                extra=_extra_for(observation, inputs),
            )
            groups[key] = group

        # **帰属できない観測があれば群に印を付ける。** 記録は残すが、
        # 入力 PDB 由来の必須点からは外す（レビュー指摘 [P1]）。
        if observation.identity_unresolved:
            group.identity_unresolved = True

        series = group.series_by_run.setdefault(
            inputs.run_id, np.zeros(fingerprint.n_frames, dtype=bool)
        )
        series[observation.frame] = True

        # **点は「観測ごと」ではなく「(run, フレーム, フィーチャ) ごとに 1 つ」。**
        #
        # ProLIF は 1 つのリガンドフィーチャに対して**タンパク質側の原子対ごとに**
        # 観測を返す。実測（barnase、2 ns × 3 レプリカ）— Trp44 の疎水接触は
        # 1 フレームに最大 12 件あり、12 件すべてが同じ `LumpedHydrophobe` の
        # **同じ重心**を指していた。それを 12 回積むと、そのフレームが平均で
        # 12 倍重くなる。40,800 の (run, フレーム, 群) のうち 5,747 が複数件で、
        # 群の中心が最大 **0.2662 Å** 動いた（68 群のうち 23 群で 0.001 Å 超）。
        # **点と、その点を決めた定義原子**を対で持つ（`frames.parquet` に書く）。
        # 接触原子（`ligand_atoms`）とは別の量で、「同じ点か」の判定はこちらに
        # 依る（`analysis/groups.py` の `FrameRecord.point_atoms` に実測）。
        record_points = []
        for point, geometry_family, defining in _points_for(
            mapping.point_rule,
            coordinates,
            observation,
            is_hydrogen,
            features_by_atom,
            mapping.pharmacophore_type,
        ):
            mark = (key, inputs.run_id, int(observation.frame), defining)
            point_index = point_indices.setdefault(mark, len(group.points))
            definition = definitions.get((geometry_family, defining), "") if geometry_family else ""
            record_points.append(
                (
                    (float(point[0]), float(point[1]), float(point[2])),
                    ";".join(sorted(names_of(defining))) if geometry_family else "",
                    point_index,
                )
            )
            # **点が fdef のフィーチャから出たか。** 出ていなければ検索用の
            # 点にはしない（族が fdef に無い化学に、その族の点を出していた）。
            if geometry_family:
                group.point_from_fdef = True
                # **どの定義で点を置いたかを残す。** 族名だけでは座標が決まらない
                # （`PosN` と `Guanidine` はどちらも `PosIonizable` で 1.2 Å 違う）。
                group.point_feature_atoms.add((geometry_family, defining))
                group.point_definition = ";".join(
                    sorted(set(filter(None, [*group.point_definition.split(";"), definition])))
                )
            # 幾何に使った族を束に残す（出力する族名がこれになる）。
            if geometry_family and geometry_family != mapping.pharmacophore_type:
                group.geometry_family = geometry_family
            # 生記録（`frames.parquet`）は原子対ごとに残し、**集計に積むのは
            # 1 回だけ**。記録を間引くと「どの原子対が何 Å だったか」が消える。
            mark = (key, inputs.run_id, int(observation.frame), defining)
            if mark in points_seen:
                continue
            points_seen.add(mark)
            group.points.append(point)
            group.point_runs.append(inputs.run_id)
            group.point_definitions.append(definition)
            # **点ごとに fdef 由来かを残す。** サブサイトごとに判定するため
            # （レビュー指摘 [P1]: 束のフラグが一致しなかったサブサイトにも
            # 複写されていた）。
            group.point_fdef_flags.append(bool(geometry_family))
            # **定義原子のラベルも点と同じ順で積む。** これが「同じ点か」を
            # 決める（`analysis/groups.py` の `point_atom_labels` に実測）。
            # 点ごとに持つので、サブサイトに分かれた行はその塊の定義原子だけを
            # 書ける。
            #
            # **fdef 由来でない点は空にする**（`point_fdef_flags` と同じ条件）。
            # その点に「座標を決めた fdef の定義原子」は存在しないので、接触原子を
            # そこに書いてはいけない。空なら `_point_identity` は従来どおり
            # `(基, 族)` に落ちる。実測 — 無条件に積んだら、本番の barnase で
            # `point_atoms` が空だった 11 行に値が入り、クエリの 4 点目が
            # Acceptor から別の Hydrophobe に入れ替わった。
            group.point_atom_labels.append(
                "+".join(sorted(names_of(defining))) if geometry_family else ""
            )
            # run ごとにも持つ（`sigma_between_run` の分離に要る）。
            group.points_by_run.setdefault(inputs.run_id, []).append(point)
            # どのフレームの点かも持つ（`frames.parquet` に座標を書くため）。
            group.frames_by_run.setdefault(inputs.run_id, []).append(int(observation.frame))
            direction = _direction_for(mapping.direction, coordinates, observation, point)
            group.point_directions.append(direction)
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
        #
        # 点が複数ある観測（二座配位）は**点ごとに 1 行**書く。サブサイトへの
        # 紐づけは座標の近さで行うので（`exports/cooccurrence.py`）、片方の点を
        # 落とすとそのサブサイトを支持する記録が 0 件になり、共起が未検証に
        # 倒れる。点が 1 つも定義できなかった観測も 1 行書く（座標は空）。
        protein_atom_names = ";".join(
            sorted(
                str(universe.atoms[int(i)].name).strip()
                for i in observation.protein_atoms
                if 0 <= int(i) < len(universe.atoms)
            )
        )
        ligand_atom_names = ";".join(
            sorted(
                str(universe.atoms[int(i)].name).strip()
                for i in observation.ligand_atoms
                if 0 <= int(i) < len(universe.atoms)
            )
        )
        for record_point, defining_names, point_index in record_points or [(None, "", None)]:
            group.records.append(
                FrameRecord(
                    run_id=inputs.run_id,
                    frame=int(observation.frame),
                    distance_a=float(observation.distance),
                    angle_deg=float(observation.angle),
                    strict=bool(observation.strict),
                    point=record_point,
                    protein_atoms=protein_atom_names,
                    ligand_atoms=ligand_atom_names,
                    point_atoms=defining_names,
                    point_index=point_index,
                    observation_id=obs_id,
                    angles=getattr(observation, "angles", ()),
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
    if excluded_unmapped:
        jsonio.progress(
            "unmapped_interactions_excluded",
            n_observations=sum(excluded_unmapped.values()),
            by_type={name: count for name, count in sorted(excluded_unmapped.items())},
            note=(
                "ファーマコフォアの族に対応づけていない相互作用種なので束ねなかった"
                "（対応表と除外の理由は analysis/mapping.py の EXCLUDED）"
            ),
        )
    if excluded_without_coordinates:
        jsonio.progress(
            "observations_without_restored_coordinates",
            n_observations=excluded_without_coordinates,
            note=(
                "そのフレームの参照座標系への復元が無いので束ねなかった。"
                "多ければ復元の網羅率を疑うこと（provenance の frame_diagnostics）"
            ),
        )
    made = list(groups.values())
    # **同じ部位の別の候補を行として足す。** 観測しなかった族と、同じ族の別の
    # 座標定義（`PosN` と `Guanidine`）が一覧から読めなかった
    # （レビュー指摘 F1・F3。`analysis/candidates.py` に実測）。
    return made + candidate_groups(
        made,
        features_by_atom=features_by_atom,
        definitions=definitions,
        restored=restored,
        run_id=inputs.run_id,
        n_frames=fingerprint.n_frames,
        names_of=names_of,
    )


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
    features_by_atom: dict[int, dict[str, FdefCandidates]] | None,
    family: str,
    equivalent_in_residue: Any = None,
    match_observed_set: bool = False,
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
        # **座標と同じ選択を使う。** 別に選ぶと識別と座標が食い違う。
        # レビュー指摘 [P1]: ここだけ「原子数の最も多いフィーチャ」を採って
        # いたので、Trp の 5 員環への接触にも 6 員環の原子名が付き、2 つの環が
        # 1 つの特徴 ID になった。結果、クエリは 2 点あるべきところ 1 点になり、
        # 交互接触では占有率が各 0.5 ではなく両方 1.0 になった（実測。しかも
        # 点は 2 つの環中心の中点＝**どちらの環にも無い位置**に出た）。
        found = _chosen_feature(observation, features_by_atom, family, match_observed_set)
        if found is not None:
            atoms = found[0][0]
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
    is_hydrogen: Any = None,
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

    **識別子は供与重原子だけから作る。水素は入れない。**

    レビュー指摘 [P1]: ProLIF のドナー観測には**水素が含まれる**。ベンザミジ
    ニウムでは 2 つの NH2 の窒素は共鳴等価に畳まれるのに（どちらもクラス 0）、
    **水素は畳まれない**（`=NH2+` と `-NH2` はグラフ上は非等価なので canonical
    rank が違う。共鳴の表は窒素しか併合していない）。その結果、実データで
    `c0-6`（H10;N1）と `c0-7`（H12;N3）の 2 群に割れていた — 100 ns の
    トリプシンで実測。

    ファーマコフォアは重原子で定義される（計画 §3.2: Donor の点は
    「ドナー重原子。H の位置ではない」）。D–H の対は距離と角度の計測に残る
    （`observation.ligand_atoms` はそのまま）。回転するメチルも同じ理由で
    割れなくなる。

    畳めないときは原子番号に落ちる（`a` 接頭辞）。畳めたかどうかは接頭辞で
    区別が付くようにしてある — 黙って畳めたふりをしない。
    """
    if inputs.ligand_is_protein:
        # **挿入コードを入れる。** レビュー指摘 [P1]: 入れていなかったので
        # 検出済みの `L:LEU505A` が `LEU505.L` になり、挿入コードの違う 2 残基が
        # 同じリガンドフィーチャになった（受容体側と同じ壊れ方）。
        residue = (
            f"{observation.ligand_resname}{observation.ligand_resseq}"
            f"{observation.ligand_icode}.{observation.ligand_chain}"
        )
        return f"{residue}:{group_suffix}" if group_suffix else residue
    # 水素を外す。外した結果が空になる種は無い（水素だけの相互作用はあり得ない）。
    heavy_atoms = [
        int(index)
        for index in observation.ligand_atoms
        if is_hydrogen is None
        or not (0 <= int(index) < len(is_hydrogen) and bool(is_hydrogen[int(index)]))
    ]
    chosen = heavy_atoms or [int(index) for index in observation.ligand_atoms]
    if classes_by_atom:
        numbers = [classes_by_atom[index] for index in chosen if index in classes_by_atom]
        if len(numbers) == len(chosen) and numbers:
            return "c" + "-".join(str(number) for number in sorted(numbers))
    return "a" + "-".join(str(index) for index in sorted(chosen))


def _extra_for(observation: Observation, inputs: Any) -> dict[str, Any]:
    """出力の補助列。PPI ではリガンド側残基の情報を入れる。"""
    if not inputs.ligand_is_protein:
        return {}
    group, _family = residue_group(observation.ligand_resname)
    return {
        "ligand_chain": observation.ligand_chain,
        "ligand_resseq": observation.ligand_resseq,
        # **挿入コードも出す。** 対応表から入力 PDB の残基へ戻れるようにする。
        "ligand_icode": observation.ligand_icode,
        "ligand_resname": observation.ligand_resname,
        "ligand_group": group,
    }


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
    # **`FdefFeature` / `FdefCandidates` は再輸出。** 消すと `grouping` 経由で
    # 読んでいる呼び出し側（テストを含む）が ImportError で落ちる。
    "FdefCandidates",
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
