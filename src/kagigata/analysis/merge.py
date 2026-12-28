"""**run をまたいで束を合流させる。** レプリカごとの観測を 1 つの行にする。

`stages/analyze.py` から切り出してある（1 モジュール 600 行の上限）。
ここを 1 箇所にまとめているのは、**合流し忘れたフィールドが「レプリカの順序で
出力が変わる」という形で現れる**ため。実測で踏んだものを docstring に残す。
"""

from __future__ import annotations

from typing import Any

from .groups import GroupedObservations


def merge_into(
    merged: dict[tuple[Any, ...], GroupedObservations], groups: list[GroupedObservations]
) -> None:
    """1 本の run の束を、統合済みの辞書に合流させる。**鍵が同じものを束ねる。**

    `GroupedObservations` の可変フィールドは**全部ここで合流させる**
    （`tests/unit/test_pharm.py` が取り落としを検査する）。
    """
    for group in groups:
        existing = merged.get(group.key)
        if existing is None:
            merged[group.key] = group
            continue
        existing.series_by_run.update(group.series_by_run)
        # **座標とフラグは同じ順序で結合する。**
        #
        # レビュー指摘 [P1]: `points` だけを伸ばして `point_fdef_flags` を
        # 置いていたので、2 本の run を結合すると**座標 200 件・フラグ
        # 100 件**になった。サブサイトごとの判定は添字でフラグを引くので、
        # **run の順序だけで検索点が 0 点／1 点に変わった**。
        existing.points.extend(group.points)
        existing.point_fdef_flags.extend(group.point_fdef_flags)
        existing.points_by_run.update(group.points_by_run)
        existing.frames_by_run.update(group.frames_by_run)
        existing.directions.extend(group.directions)
        existing.point_directions.extend(group.point_directions)
        existing.point_runs.extend(group.point_runs)
        existing.point_definitions.extend(group.point_definitions)
        existing.point_definition = ";".join(
            sorted(
                set(
                    filter(
                        None, (existing.point_definition + ";" + group.point_definition).split(";")
                    )
                )
            )
        )
        existing.distances.extend(group.distances)
        existing.angles.extend(group.angles)
        existing.strict_frames |= group.strict_frames
        # **原子名を合流させる。** 合流させていなかったので、2 本目以降の
        # run でだけ関与した原子が落ちていた（`protein_atoms` 列も同じ）。
        existing.protein_atom_names |= group.protein_atom_names
        existing.ligand_atom_names |= group.ligand_atom_names
        existing.ligand_atom_indices |= group.ligand_atom_indices
        # **観測単位の生記録も合流させる。** 合流させないと
        # `frames.parquet` に 1 本目の run しか入らず、`gc --level results`
        # が「記録に無い run の軌道がある」と言って拒否する
        # （そして記録自体も「全ての統計を再計算できる」を満たさない）。
        from dataclasses import replace

        offset = len(existing.points) - len(group.points)
        existing.records.extend(
            replace(r, point_index=r.point_index + offset) if r.point_index is not None else r
            for r in group.records
        )
        # 幾何に使った族と、fdef 由来かどうか。**どの run で測っても
        # 同じ化学なので同じ値になる**が、1 本目が点を作れなかった場合に
        # 落ちないよう or で束ねる。
        existing.geometry_family = existing.geometry_family or group.geometry_family
        existing.point_from_fdef = existing.point_from_fdef or group.point_from_fdef
        # **点を決めた定義原子も合流させる。**
        #
        # レビュー指摘 [P2]: ここを置いていたので、`point_feature_atoms` が
        # **先頭レプリカの集合のまま**になった。あとで
        # `drop_shadowed_candidates` がこの集合で「実観測と同じものを指す
        # 候補か」を判定するので、2 本目でだけ観測した原子の候補が
        # **未観測として残った**。実測（グアニジニウム＋GLU4。レプリカ A は
        # N3 が 2/2、B は N4 が 2/2 フレーム H 結合）—
        # 統合後の実測 Donor 行には N3 と N4 の両方が載るのに、
        # **A→B では N4 に、B→A では N3 に `candidate_not_observed`・
        # 占有率 0%** が付いた。真に未観測なのは N1 だけである。
        existing.point_feature_atoms |= group.point_feature_atoms
        # **`points` と同じ順を保つ**（添字で引くので、伸ばし方を間違えると
        # サブサイトのラベルがずれる。`point_fdef_flags` と同じ理由）。
        existing.point_atom_labels.extend(group.point_atom_labels)
        # **注釈は欠けているものだけ埋める。** 1 本目で作れなかった注釈
        # （`ligand_feature_env_smiles`）が 2 本目にあるなら拾う。
        # 同じ化学なので値は一致する。
        for name, value in group.extra.items():
            existing.extra.setdefault(name, value)
        # **未帰属の印は論理和で束ねる。** レビュー指摘 [P1]: 束ねて
        # いなかったので、同じ 2 本のレプリカでも**処理順を逆にすると
        # 必須点の化学型が変わった**（新形式を先にすると `R106–LEU506` の
        # Donor が検索に入り、旧形式を先にすると同じ行に
        # `identity_unresolved` が付いて Donor が外れ、別の Hydrophobe が
        # 入った。20 フレームのデータは同一）。どちらの順でも「1 本でも
        # 未帰属の観測があれば未帰属」に倒す。
        existing.identity_unresolved = existing.identity_unresolved or group.identity_unresolved


__all__ = ["merge_into"]
