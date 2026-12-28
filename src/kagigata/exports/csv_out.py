"""出力 CSV を書く。列の定義は `io/schema.py` が唯一の持ち主。

**但し書きをヘッダコメントに入れる。** 利用者は `score` を因果的に読むので、
README に書くだけでは足りない。CSV を直接開いた人にも届くようにする。
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..analysis.rank import RankedInteraction
from ..analysis.snapshot import redact_row, was_detected
from ..files import atomic_write
from ..io.columns import flag_names
from ..io.schema import (
    ANALYSIS_VERSION,
    CLAIMS,
    COLUMN_NAMES,
    COORD_FRAME,
    RANKING_VERSION,
    SNAPSHOT_CLAIMS,
    SNAPSHOT_SCORE_VERSION,
)
from ..io.vocabulary import SNAPSHOT_MODE
from ..pharm.mapping import mapping_for


def rows_for(
    ranked: list[RankedInteraction],
    *,
    source_mode: str,
    reference_pdb: str,
    n_poses: int,
    n_replicas: int,
    row_id: str,
) -> list[dict[str, Any]]:
    """`RankedInteraction` を CSV の行にする。サブサイトごとに 1 行。"""
    rows: list[dict[str, Any]] = []
    for item in ranked:
        mapping = mapping_for(item.group.interaction)
        subsites = item.cluster.subsites or []
        for index, subsite in enumerate(subsites or [None]):  # type: ignore[list-item]
            row: dict[str, Any] = dict.fromkeys(COLUMN_NAMES, "")
            row.update(
                {
                    "ID": row_id,
                    "tier": item.tier,
                    "rank": item.rank,
                    "rank_within_type": item.rank_within_type,
                    "rank_occupancy_only": item.rank_occupancy_only,
                    "score": item.score,
                    "score_profile": item.metrics.get("score_profile", "default"),
                    "interaction_id": _interaction_id(item, index),
                    "protein_chain": item.group.protein_chain,
                    "protein_resseq": item.group.protein_resseq,
                    # **挿入コードを出す。** 列はあったが埋めていなかったので、
                    # `113` と `113A` を見分けられなかった（レビュー指摘 [P1]）。
                    "protein_icode": item.group.protein_icode,
                    "protein_resname": item.group.protein_resname,
                    "interaction_type": item.group.interaction,
                    "interaction_subtype": mapping.subtype,
                    "interaction_direction": mapping.role,
                    # **点を計算した族を出す。** 対応表の族と違うことがある（疎水の
                    # `LumpedHydrophobe`）。座標と族名が食い違うと、kagiana が
                    # 候補分子から拾うフィーチャが別物になり、距離の条件が
                    # 成立しない。
                    # **サブサイトごとに判定する。** 束に 1 つのフラグを持たせると、
                    # 一致しなかった観測から作られたサブサイトにも複写される
                    # （レビュー指摘 [P1]: 酢酸イオンで真の Acceptor から
                    # 2.31 Å 離れた点が検索に採用された）。
                    "point_from_fdef": _subsite_from_fdef(item, subsite),
                    "pharmacophore_type": (
                        item.group.geometry_family or mapping.pharmacophore_type
                    ),
                    # **座標を出した fdef の型名。** 族名だけでは座標が決まらない
                    # （`PosN` は N 1 個、`Guanidine` は基全体で 1.2 Å 離れている）。
                    "point_definition": item.group.point_definition,
                    # **座標を決めた定義原子。** 「同じ点か」の判定に使う
                    # （低分子の `ligand_feature_id` は接触原子の対称クラスなので
                    # 座標を決めたフィーチャを識別できない）。
                    "point_atoms": _point_atoms(item, subsite),
                    # **候補の行が属する主の行。** 空なら主の行自身。
                    "candidate_of": _candidate_of(item),
                    "ligand_feature_id": item.group.ligand_feature_id,
                    "coord_frame": COORD_FRAME,
                    "dir_kind": str(mapping.direction),
                    "n_subsites": len(subsites),
                    "subsite_index": index,
                    "localized": item.cluster.localized,
                    "source_mode": source_mode,
                    "reference_pdb": reference_pdb,
                    "n_poses": n_poses,
                    "n_replicas": n_replicas,
                    "notes": mapping.note,
                }
            )
            _apply_metrics(row, item.metrics)
            _apply_extra(row, item.group.extra)
            if subsite is not None:
                row.update(
                    {
                        "x": round(float(subsite.centre[0]), 4),
                        "y": round(float(subsite.centre[1]), 4),
                        "z": round(float(subsite.centre[2]), 4),
                        "r68": subsite.r68_a,
                        "r90": subsite.r90_a,
                        "rmsf": subsite.spread_a,
                        "subsite_occupancy": round(subsite.fraction, 4),
                    }
                )
                # 群全体の指標よりも、この行が表すサブサイトの指標を優先する。
                _apply_metrics(row, getattr(subsite, "metrics", {}))
                # 注釈は群単位なので、局在する主峰に別の峰の警告を付けない。
                if row["localized"] and not item.cluster.localized:
                    row["flags"] = ";".join(
                        flag for flag in flag_names(row.get("flags")) if flag != "not_localized"
                    )
            _mark_candidate(row, item)
            # **保険。** 本線は `analyse_and_export` の `finalise` だが、
            # `rank_groups → rows_for` を直に呼ぶ経路があるので行の
            # `source_mode` を見てここでも落とす（候補の印が落ちた過去の
            # 壊れ方と同じ形で、入口が 2 つある）。
            redact_row(row)
            rows.append(row)
    return rows


def _mark_candidate(row: dict[str, Any], item: RankedInteraction) -> None:
    """候補の行に `flags` の印を付ける。

    **ここで付ける。** `analysis/annotate.py` の `flags` に混ぜるだけでは、
    注釈を通さずに `rank_groups` → `rows_for` と呼ぶ経路（テストと `rank`
    サブコマンドの一部）で印が落ちる。印が落ちると検索クエリが候補の点を
    必須条件に採り、**1 つの基を 2 箇所に置く条件**になる（実測: インドールの
    2 環の接触でクエリが 2 点から 4 点に増えた）。

    - `alternative_point_definition` — 同じ接触の別の座標定義。順位は主の行と同じ。
    - `candidate_not_observed` — その族の接触を 1 フレームも観測していない。
    """
    if item.group.candidate_of is None:
        return
    # **「観測されたか」をモードに依らない述語で決める。** スナップショットでは
    # `occupancy` を空にするので、占有率を直に読むと**全候補が未観測の印**を
    # 付けられ、検索クエリから実在の候補が静かに消える
    # （`query_points._unusable_reason` が `candidate_not_observed` を落とす）。
    observed = was_detected(row)
    mark = "alternative_point_definition" if observed else "candidate_not_observed"
    row["flags"] = ";".join([*flag_names(row.get("flags")), mark])


def _subsite_from_fdef(item: RankedInteraction, subsite: Any) -> bool:
    """そのサブサイトの点が **fdef 由来か**。

    `subsite.members` はこの塊に属する点の添字なので、束が点ごとに持つ
    フラグを引ける。**全ての点が fdef 由来のときだけ真**にする — 一部でも
    一致しない観測が混ざっていれば、中心は fdef の位置とずれる。

    サブサイトが無い（点が 1 つの塊）ときは束のフラグに落ちる。
    """
    flags = getattr(item.group, "point_fdef_flags", None)
    if not flags:
        return bool(getattr(item.group, "point_from_fdef", False))
    members = getattr(subsite, "members", None)
    if members is None:
        return all(flags)
    chosen = [flags[int(index)] for index in members if 0 <= int(index) < len(flags)]
    return bool(chosen) and all(chosen)


def _interaction_id(item: RankedInteraction, subsite: int) -> str:
    """再順位付けしても安定する識別子。

    **候補の行は座標の定義と定義原子まで入れる。** 入れないと、同じ相互作用の
    別の定義が主の行と**同じ ID** になる（実測: グアニジニウムで
    `A4-Cationic-c1-s0` が 2 行に付いた）。族と型だけでも足りない — 同じ
    `SingleAtomDonor` が別の原子に 3 つあると 3 行が同じ ID になる。
    ID は検索対応表と再順位付けの鍵なので、重なると行が取り違えられる。

    原子は**名前**で書く（番号は部分集合トポロジのもので、読み手が入力 PDB に
    戻せない）。
    """
    group = item.group
    base = (
        f"{group.protein_chain}{group.protein_resseq}{group.protein_icode}"
        f"-{group.interaction}-{group.ligand_feature_id}"
    )
    if group.candidate_of is not None:
        atoms = "|".join(sorted(set(group.point_atom_labels))) or "none"
        base = f"{base}-{group.geometry_family}.{group.point_definition or 'none'}.{atoms}"
    return f"{base}-s{subsite}"


def _point_atoms(item: RankedInteraction, subsite: Any) -> str:
    """**その行（サブサイト）の**座標を決めた定義原子のラベル。

    `subsite.members` はこの塊に属する点の添字なので、束が点ごとに持つラベルを
    引ける（`_subsite_from_fdef` と同じ仕組み）。

    **群のラベルを全サブサイトに書いてはいけない。** レビュー指摘 [P1]: 実測 —
    ヒドロキノンの O1 と O2 が 12/12 フレーム同時に H 結合し、相手残基だけが
    フレームごとに入れ替わる入力で、サブサイトは O1 側と O2 側に正しく分かれる
    のに**4 行とも `O1|O2`** になり、クエリが O1 の 1 点に潰れた。
    """
    labels = getattr(item.group, "point_atom_labels", None) or []
    members = getattr(subsite, "members", None)
    if members is not None:
        chosen = [labels[int(index)] for index in members if 0 <= int(index) < len(labels)]
    else:
        chosen = list(labels)
    return "|".join(sorted({label for label in chosen if label}))


def _candidate_of(item: RankedInteraction) -> str:
    """候補の行が属する**主の行の識別子**（サブサイトを除いた形）。

    **CSV から親を引けるようにするためにある。** レビュー指摘 [P2]:
    `kagigata rank` は CSV だけを見て順位を振り直すので、親が分からないと
    候補に独立の順位が付いた（実測 — 初回は Donor と未観測 PosN がともに
    1 位・0.948671 なのに、再順位付けで PosN だけ 2 位・0.098671 になった）。
    """
    if item.group.candidate_of is None:
        return ""
    chain, resseq, icode, feature, interaction = item.group.candidate_of
    return f"{chain}{resseq}{icode}-{interaction}-{feature}"


#: 指標の名前 → 出力列の名前。名前が違うものだけを書く。
_METRIC_COLUMNS = {
    "mean_distance_a": "mean_distance_a",
    "sd_distance_a": "sd_distance_a",
    "mean_angle_deg": "mean_angle_deg",
    "sd_angle_deg": "sd_angle_deg",
}


def _apply_metrics(row: dict[str, Any], metrics: dict[str, Any]) -> None:
    for name, value in metrics.items():
        column = _METRIC_COLUMNS.get(name, name)
        if column not in row:
            continue
        if value is None:
            row[column] = ""
        elif isinstance(value, float) and np.isnan(value):
            # NaN は「測っていない」の意味。空欄にする（NaN を書くと
            # 消費側が数値として読んで壊れる）。
            row[column] = ""
        elif isinstance(value, float):
            row[column] = round(value, 6)
        else:
            row[column] = value


def _apply_extra(row: dict[str, Any], extra: dict[str, Any]) -> None:
    for name, value in extra.items():
        if name in row:
            row[name] = value


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    """JSON 列はファイル境界で一度だけ符号化する。旧 CSV の再順位付けも通る。"""
    cells = {**row, "flags": json.dumps(flag_names(row.get("flags")), ensure_ascii=False)}
    runs = row.get("occupancy_per_run")
    if runs not in (None, ""):
        if isinstance(runs, str):
            try:
                runs = json.loads(runs)
            except ValueError:
                runs = ast.literal_eval(runs)  # 旧 CSV の辞書表記
        if not isinstance(runs, dict):
            raise ValueError("occupancy_per_run は run ごとの辞書が必要")
        cells["occupancy_per_run"] = json.dumps(runs, allow_nan=False, sort_keys=True)
    return cells


def write_csv(
    path: str | Path,
    rows: list[dict[str, Any]],
    *,
    analysis_version: str | None = None,
    source_mode: str = "",
) -> Path:
    """CSV を書く。先頭に但し書きのコメントを入れる。

    `analysis_version` を渡すとヘッダのその値を差し替える。**再順位付けは
    軌道を触らないので、解析版を上げてはいけない**（レビュー指摘 [P2]: 版 30 の
    CSV に `kagigata rank` を掛けるとヘッダが 31 になり、再解析していない結果が
    新版の解析済みとして表示された）。

    **但し書きは行の `source_mode` で選ぶ。** MD を流していない成果物に
    `CLAIMS`（「シミュレーション中でその接触がどれだけ持続的・再現的か」）を
    載せると文字通り嘘になる。`source_mode` 引数は**行が 0 件のとき**の保険で、
    行があるときは行の値が勝つ（`report` と `rank` はモードを引数で持たない）。

    **混在は拒否する。** 1 つのファイルに両方の行が入ると、どちらの但し書きを
    載せても片方について嘘になる。
    """
    target = Path(path)
    version = analysis_version or ANALYSIS_VERSION
    claims, version_line = _header_for(rows, source_mode, version)
    with atomic_write(target, newline="") as handle:
        handle.write("# kagigata pharmacophores.csv\n")
        handle.write(f"# {version_line}\n")
        handle.write(f"# coord_frame={COORD_FRAME}\n")
        for line in _wrap(claims, 92):
            handle.write(f"# {line}\n")
        writer = csv.DictWriter(handle, fieldnames=list(COLUMN_NAMES), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(_csv_row(row))
    return target


def _header_for(rows: list[dict[str, Any]], source_mode: str, version: str) -> tuple[str, str]:
    """(但し書きの本文, 版の行)。行のモードで選ぶ。"""
    modes = {str(row.get("source_mode") or "") for row in rows}
    modes.discard("")
    if not modes and source_mode:
        modes = {source_mode}
    if modes == {SNAPSHOT_MODE}:
        # **`ranking_version` を出さない。** `score` が空のファイルにあの版を
        # 書くのは「この順位付けの版を当てた」と主張することになる。
        # `analysis_version` は残す — 検出と帰属のコードは実際に使っているし、
        # 再出力の経路が「この成果物の帰属を信用してよいか」の判定に読む。
        return (
            SNAPSHOT_CLAIMS,
            f"analysis_version={version} "
            f"snapshot_score_version={SNAPSHOT_SCORE_VERSION} mode={SNAPSHOT_MODE}",
        )
    if SNAPSHOT_MODE in modes:
        raise ValueError(
            "スナップショットと MD の行を同じ CSV に混ぜられない"
            f"（見つかったモード: {', '.join(sorted(modes))}）。"
            "どちらの但し書きを載せても片方について嘘になる"
        )
    return CLAIMS, f"analysis_version={version} ranking_version={RANKING_VERSION}"


def _wrap(text: str, width: int) -> list[str]:
    """日本語の本文を幅で折る。単語境界が無いので文字数で切る。"""
    return [text[index : index + width] for index in range(0, len(text), width)] or [""]


__all__ = ["rows_for", "write_csv"]
