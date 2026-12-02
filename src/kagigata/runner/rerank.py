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
from ..exports import write_csv
from ..io.schema import RANKING_VERSION
from .rows import find_rows, read_rows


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
    }
    for key in (
        "occupancy",
        "reproducibility",
        "md_ns_per_run",
        "mean_lifetime_ns",
        "geom_quality",
        "rmsf",
    ):
        metrics[key] = _number(row, key) or 0.0
    return metrics


def rerank(run_dir: str | Path, config: Config) -> dict[str, Any]:
    """**MD を再計算せずに**重みを変えて順位を付け直す。

    出力 CSV を書き換え、変わった行数を返す。`score_profile` と
    `ranking_version` も現在の設定のものに更新する（どの重みで出した表かが
    成果物の中で自己文書化される）。
    """
    changed_rows = 0
    touched: list[str] = []
    for row_output in find_rows(run_dir):
        rows = read_rows(row_output.csv_path)
        if not rows:
            continue
        scored: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
        for row in rows:
            metrics = _metrics_from_row(row)
            score, components = score_of(metrics, config)
            scored.append((row, components, score, tier_of(metrics, config)))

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
        candidates_by_parent: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
        for mode, entries in list(by_mode.items()):
            primaries: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
            for entry in entries:
                parent = str(entry[0].get("candidate_of") or "")
                if parent:
                    candidates_by_parent.setdefault(parent, []).append((entry[0], entry[1]))
                else:
                    primaries.append(entry)
            by_mode[mode] = primaries

        for entries in by_mode.values():
            # **ティア順 → スコア順。同点は `occupancy_ci95_lo` で解く**
            # （`rank.py` と同じ）。
            entries.sort(
                key=lambda item: (
                    TIER_ORDER.get(item[3], 9),
                    -item[2],
                    -(_number(item[0], "occupancy_ci95_lo") or -1.0),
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
                for child, child_components in candidates_by_parent.pop(key, ()):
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

        # **親が見つからなかった候補も書き戻す**（行を落とさない）。
        for orphans in candidates_by_parent.values():
            by_mode.setdefault("", []).extend(
                (row, components, 0.0, str(row.get("tier") or "marginal"))
                for row, components in orphans
            )

        scored = [entry for entries in by_mode.values() for entry in entries]

        write_csv(row_output.csv_path, [row for row, _c, _s, _t in scored])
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
