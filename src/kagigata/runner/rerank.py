"""**MD を再計算せずに**重みを変えて順位を付け直す（`kagigata rank`）。

`runner/postrun.py` から切り出してある（1 モジュール 600 行の上限）。
あちらは「終わった run に対する後処理」全体を持ち、ここはその中の
再順位付けだけを持つ。

## なぜ CSV から読み直せるのか

**`score_of` と `tier_of` が要求する入力はすべて出力の列にある**（実測で確認）:

    score_of : occupancy, reproducibility, md_ns_per_run, mean_lifetime_ns,
               geom_quality, rmsf
    tier_of  : occupancy_ci95_lo, occupancy

これは偶然ではなく、計画 §4.4 の「全ての入力指標を列として出す」という判断の
帰結である。**複合値だけを出していたら、重みを変える操作は MD のやり直しに
なっていた。**

## 候補の行

`analysis/candidates.py` が出す候補の行（同じ部位の別の座標定義・観測して
いない族）は、初回の順位付けで**主の行の順位とスコアを受け継ぐ**。ここも
同じ規則に従う — 親は `candidate_of` 列で引く。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..analysis.rank import TIER_ORDER, score_of, tier_of
from ..config.schema import Config
from ..io.schema import RANKING_VERSION
from .rank_outputs import publish_rank
from .reset import require_no_pending_reset
from .rows import find_rows, read_analysis_version, read_rows
from .rundir import exclusive_postrun


def _number(row: dict[str, Any], key: str) -> float | None:
    """列を数値にする。空欄は `None`（**0 にしてはいけない**）。

    `occupancy_ci95_lo` の空欄は「`n_eff` が足りず CI を出していない」の意味で、
    0 と混ぜるとティア判定が変わる。
    """
    value = row.get(key, "")
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _metrics_from_row(row: dict[str, Any]) -> dict[str, Any]:
    """CSV の行から `score_of` / `tier_of` が読む辞書を作る。"""
    metrics: dict[str, Any] = {
        "interaction_type": row.get("interaction_type", ""),
        "frame_verdict": row.get("frame_verdict", "GREEN"),
        "n_runs_observed": int(_number(row, "n_runs_observed") or 0),
        "occupancy_ci95_lo": _number(row, "occupancy_ci95_lo"),
        "rmsf": _number(row, "rmsf"),
    }
    for key in (
        "occupancy",
        "reproducibility",
        "md_ns_per_run",
        "mean_lifetime_ns",
        "geom_quality",
    ):
        metrics[key] = _number(row, key) or 0.0
    return metrics


def _contact_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("binding_mode_id") or ""), _interaction_key(row)


def _representatives(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """順位は相互作用単位。広がりには最も多く観測したサブサイトを使う。"""
    best = {}
    for row in rows:
        key = _contact_key(row)
        if key not in best or (_number(row, "subsite_occupancy") or 0.0) > (
            _number(best[key], "subsite_occupancy") or 0.0
        ):
            best[key] = row
    return best


@exclusive_postrun
def rerank(run_dir: str | Path, config: Config) -> dict[str, Any]:
    """**MD を再計算せずに**重みを変えて順位を付け直す。

    出力 CSV を書き換え、変わった行数を返す。`score_profile` と
    `ranking_version` も現在の設定のものに更新する（どの重みで出した表かが
    成果物の中で自己文書化される）。
    """
    changed_rows = 0
    touched: list[str] = []
    skipped: list[dict[str, Any]] = []
    outputs = find_rows(run_dir)
    for output in outputs:
        require_no_pending_reset(output.exports_dir.parent)
    for row_output in outputs:
        rows = read_rows(row_output.csv_path)
        if not rows:
            skipped.append({"row_id": row_output.row_id, "reason": "no_interactions"})
            continue
        # **元の解析版を保つ。** 再順位付けは軌道を触らないので、解析版が
        # 上がるのは嘘である（レビュー指摘 [P2]: 版 30 の CSV に掛けると
        # ヘッダが 31 になり、再解析したように見えた）。
        version = read_analysis_version(row_output.csv_path)
        scored: list[tuple[dict[str, Any], dict[str, Any], float | None, str]] = []
        representatives = _representatives(rows)
        for row in rows:
            metrics = _metrics_from_row(row)
            metrics["rmsf"] = _number(representatives[_contact_key(row)], "rmsf")
            score, components = score_of(metrics, config)
            scored.append((row, components, score, tier_of(metrics, config)))

        # **複合値を出せない成果物は書き換えない。**
        #
        # `score_of` が `None` を返すのは持続性の分母（`md_ns_per_run`）が
        # 無いときである。そのまま進むと `round(None, 6)` で落ちるか、
        # 0 点として並べ替えて**測っていない順位**を書き戻すことになる。
        # 触らずに理由を言う（`candidate_parent_unknown` と同じ扱い）。
        if any(entry[2] is None for entry in scored):
            skipped.append(
                {
                    "row_id": row_output.row_id,
                    "reason": "score_not_computable",
                    "n_rows": sum(1 for entry in scored if entry[2] is None),
                    "analysis_version": version,
                    "hint": (
                        "この成果物は軌道長（`md_ns_per_run` 列）を持たないので、"
                        "複合スコアの持続性成分が計算できない。MD を流していない"
                        "成果物（`source_mode=snapshot`）では複合スコアそのものが"
                        "定義されないため、`kagigata rank` の対象ではない"
                    ),
                }
            )
            continue

        # **結合モードごとに採番する。**
        #
        # 初回（`rank.py`）はモードごとに 1 から振るので、全行を一括で並べると
        # **別ポーズが同じ順位表を競い**、重みを変えずに呼んでも順位が変わる
        # （レビュー指摘 [P2]）。モードで分けてから並べる。
        by_mode: dict[str, list[tuple[dict[str, Any], dict[str, Any], float, str]]] = {}
        for entry in scored:
            by_mode.setdefault(str(entry[0].get("binding_mode_id") or ""), []).append(entry)

        # **候補の行は順位に並べない**（初回の `analysis/rank.py` と同じ規則）。
        #
        # レビュー指摘 [P2]: ここは CSV だけを見るので、候補が自分の
        # `interaction_id` と占有率 0 で採番されていた。実測 — 初回は Donor と
        # 同じ N 上の未観測 `PosN` がともに 1 位・0.948671 なのに、設定を変えずに
        # `kagigata rank` を掛けると **PosN だけ 2 位・0.098671** になった。
        # 親は `candidate_of` 列で引く（重みを変えたときも親の新しい値になる）。
        #
        # **鍵にポーズを含める。** レビュー指摘 [P2]: 親の ID はポーズ間で
        # 共通なので、含めないと**別のポーズのスコアを引き継ぐ**。実測 —
        # 同じ GLN5 への H 結合が pose_0 で 2/2・pose_1 で 1/2 フレームの入力で、
        # 初回は各ポーズの Donor と未観測 PosN が 0.948671 / 0.725 で揃うのに、
        # 設定を変えずに掛けると **pose_1 の PosN だけが pose_0 の 0.948671**
        # になった。
        candidates_by_parent: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]]
        candidates_by_parent = {}
        unresolved: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
        # 旧版の成果物（`candidate_of` 列が無い）で親を復元するための索引:
        # (ポーズ, 部位) → その部位の**実測の行**の鍵。
        primary_keys: dict[tuple[str, ...], set[str]] = {}
        primary_ids = set()
        for entry in scored:
            if _is_candidate(entry[0]):
                continue
            primary_keys.setdefault(_site_of(entry[0]), set()).add(_interaction_key(entry[0]))
            primary_ids.add(_contact_key(entry[0]))

        for mode, entries in list(by_mode.items()):
            primaries: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
            for entry in entries:
                parent = str(entry[0].get("candidate_of") or "")
                if not parent and _is_candidate(entry[0]):
                    # **親が書かれていない候補**（解析版 30 以前の成果物）。
                    # その部位に実測の行が 1 つだけなら、親は一意に決まる。
                    found = primary_keys.get(_site_of(entry[0])) or set()
                    parent = next(iter(found)) if len(found) == 1 else ""
                if parent and (mode, parent) not in primary_ids:
                    unresolved.append(entry)
                elif parent:
                    candidates_by_parent.setdefault((mode, parent), []).append((entry[0], entry[1]))
                elif _is_candidate(entry[0]):
                    # 復元できない。実測の行として採番してはいけない
                    # （レビュー指摘 [P2]）。
                    unresolved.append(entry)
                else:
                    primaries.append(entry)
            by_mode[mode] = primaries

        if unresolved:
            # **親を復元できない候補があるなら、この CSV は書き換えない。**
            #
            # 旧版の成果物には `candidate_of` 列が無い。独立の順位を振ると
            # 「観測していない候補」が実測の行として並び（実測: 未観測 PosN が
            # 2 位・0.098671）、さらに書き戻しで解析版が 31 に見える
            # （軌道を再解析していないのに）。触らずに理由を言う。
            skipped.append(
                {
                    "row_id": row_output.row_id,
                    "reason": "candidate_parent_unknown",
                    "n_candidates": len(unresolved),
                    "analysis_version": version,
                    "hint": (
                        "この成果物は候補の行の親（`candidate_of` 列）を持たない"
                        "解析版で作られている。`kagigata analyze --output <dir> "
                        "--reanalyze` で保存済みの軌道から解析をやり直すこと"
                    ),
                }
            )
            continue

        for entries in by_mode.values():
            # **ティア順 → スコア順。同点は `occupancy_ci95_lo` で解く**
            # （`rank.py` と同じ）。
            entries.sort(
                key=lambda item: (
                    TIER_ORDER.get(item[3], 9),
                    -item[2],
                    -(lo if (lo := _number(item[0], "occupancy_ci95_lo")) is not None else -1.0),
                    int(_number(item[0], "protein_resseq") or 0),
                    item[0].get("interaction_type", ""),
                )
            )
            # **採番の単位は「相互作用」で、行ではない。**
            #
            # レビュー指摘 [P2]: 初回（`rank.py`）は相互作用に順位を振り、
            # `exports/csv_out.py` がサブサイトごとに行を出すので、**同じ
            # 相互作用のサブサイト 2 行は同じ順位を持つ**（`[1,1,2]`）。
            # こちらが行を数えていたので `[1,2,3]` になり、**重みを変えずに
            # 呼んでも順位が変わった**。
            #
            # 相互作用の同定は `interaction_id` の `-s<サブサイト>` を落とした
            # もの（`_interaction_id` が作る安定な識別子）。
            by_type: dict[str, int] = {}
            ranks: dict[str, int] = {}
            within_type: dict[str, int] = {}
            # **候補は親の直後に置く**（初回の `analysis/rank.py` と同じ並び）。
            # 末尾にまとめると、`kagigata rank` を掛けるだけで成果物の行順が
            # 変わる（実測: 膜 run の候補 52 行が全部 CSV の末尾に動いた）。
            ordered: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
            pending: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
            previous = ""
            for row, components, score, tier in entries:
                key = _interaction_key(row)
                # **親のサブサイト行を全部置いたあとで候補を置く。** 1 行目の
                # 直後に置くと、サブサイトが 2 つある親で行順が解析時とずれる
                # （実測で突き合わせた）。
                if key != previous:
                    ordered.extend(pending)
                    pending = []
                    previous = key
                ordered.append((row, components, score, tier))
                if key not in ranks:
                    ranks[key] = len(ranks) + 1
                    interaction = row.get("interaction_type", "")
                    by_type[interaction] = by_type.get(interaction, 0) + 1
                    within_type[key] = by_type[interaction]
                before = (row.get("tier"), row.get("score"), row.get("rank"))
                row["tier"] = tier
                # **最初の解析と同じ書き方にする。** あちらは `round(value, 6)` の
                # 浮動小数をそのまま CSV に書く（`analysis/rank.py` → `csv_out.py`）
                # ので `1.0` になる。ここで `f"{value:.6f}"` にしていたため、
                # 値は同じなのに `1.000000` と出て、**成果物を文字列で突き合わせると
                # 全行が差分として見えた**（実測。再ランクしただけで S_occ /
                # S_rep / S_pers / S_geom が全行「変わった」ように見える）。
                row["score"] = str(round(score, 6))
                row["rank"] = str(ranks[key])
                row["rank_within_type"] = str(within_type[key])
                row["score_profile"] = config.ranking.profile
                row["ranking_version"] = RANKING_VERSION
                for name, value in components.items():
                    if name in row:
                        row[name] = str(round(value, 6))
                if before != (row["tier"], row["score"], row["rank"]):
                    changed_rows += 1
                # **候補は親の順位とスコアを受け継ぐ。** ティアは候補自身の
                # 占有率で決める（観測していない候補を `core` にしてはいけない）。
                for child, child_components in candidates_by_parent.pop(
                    (str(row.get("binding_mode_id") or ""), key), ()
                ):
                    was = (child.get("tier"), child.get("score"), child.get("rank"))
                    child["tier"] = tier_of(_metrics_from_row(child), config)
                    child["score"] = row["score"]
                    child["rank"] = row["rank"]
                    child["rank_within_type"] = row["rank_within_type"]
                    child["score_profile"] = config.ranking.profile
                    child["ranking_version"] = RANKING_VERSION
                    for name, value in child_components.items():
                        if name in child:
                            child[name] = str(round(value, 6))
                    if was != (child["tier"], child["score"], child["rank"]):
                        changed_rows += 1
                    # **走査の途中で `entries` に足してはいけない。** 候補自身が
                    # 主の行として採番される。親の行が尽きてから置く。
                    pending.append((child, child_components, score, str(child["tier"])))
            ordered.extend(pending)
            entries[:] = ordered

        scored = [entry for entries in by_mode.values() for entry in entries]

        publish_rank(
            Path(run_dir),
            row_output,
            [row for row, _c, _s, _t in scored],
            config,
            version,
        )
        touched.append(row_output.row_id)

    weights = {
        "occupancy": config.ranking.w_occupancy,
        "reproducibility": config.ranking.w_reproducibility,
        "persistence": config.ranking.w_persistence,
        "geometry": config.ranking.w_geometry,
        "precision": config.ranking.w_precision,
    }
    return {
        "reranked_rows": touched,
        # **触らなかった行とその理由。** 黙って素通りしない。
        "skipped_rows": skipped,
        "n_rows_changed": changed_rows,
        "score_profile": config.ranking.profile,
        "ranking_version": RANKING_VERSION,
        "weights": weights,
        # **重みの和を出す。** スコアは正規化していない重み付き和なので、
        # 和が 1 でなければ 0-1 の外に出る。読む人が尺度を誤解しないため。
        "weight_sum": round(sum(weights.values()), 6),
    }


def _interaction_key(row: dict[str, Any]) -> str:
    """同じ相互作用の行（サブサイトが違うだけ）を同じ鍵にする。

    `interaction_id` は `…-s<サブサイト>` で終わるので、そこを落とす
    （`exports/csv_out._interaction_id` が作っている形）。`interaction_id` が
    無い古い CSV のために、列からの組み立てにも落ちる。
    """
    identifier = str(row.get("interaction_id") or "")
    if identifier:
        head, separator, tail = identifier.rpartition("-s")
        if separator and tail.isdigit():
            return head
        return identifier
    return "|".join(
        str(row.get(name, ""))
        for name in ("protein_chain", "protein_resseq", "interaction_type", "ligand_feature_id")
    )


__all__ = ["rerank"]


def _is_candidate(row: dict[str, Any]) -> bool:
    """候補の行か（`flags` の印で見る）。`candidate_of` 列の無い旧版でも効く。"""
    flags = str(row.get("flags") or "")
    return "candidate_not_observed" in flags or "alternative_point_definition" in flags


def _site_of(row: dict[str, Any]) -> tuple[str, ...]:
    """候補と実測の行を結びつける単位: **ポーズ・相手の残基・リガンド側の部位。**"""
    return (
        str(row.get("binding_mode_id") or ""),
        str(row.get("protein_chain") or ""),
        str(row.get("protein_resseq") or ""),
        str(row.get("protein_icode") or ""),
        str(row.get("ligand_feature_id") or ""),
    )
