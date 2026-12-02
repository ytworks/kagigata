"""検索点を**何が支持しているか**。フレーム集合と、記録の欠落の検出。

`query_points.py` から切り出してある（1 モジュール 600 行の上限）。
あちらは「どの行を点にするか」、こちらは「その点がどの (run, フレーム) で
成立していたか」と「それを確かめられたか」を決める。

**分けてあるのは、2 つを同じループでやったせいで欠陥が出たため**（レビュー
指摘 [P2]）。上位 K 点に達した時点で `break` していたので、点の追加と**支持
接触の収集が同時に打ち切られ**、同じクエリ CSV に対して共起数が変わった。
"""

from __future__ import annotations

from typing import Any

from .cooccurrence import (
    _frames_near,
    _row_key,
    _tolerance_of,
)

#: 占有率の軸が時間ブロックのときの区切り（`<run_id>:block<N>`）。
#: 1 レプリカでは再現性を時間ブロックで代用するので（`analysis/rank.py` の
#: `replicate_axis`）、`occupancy_per_run` の鍵は実 run ではなくこの形になる。
#: 記録側の `run_id` はブロックを持たないので、照合の前に畳む。
_BLOCK_MARK = ":block"


def runs_observed(row: dict[str, Any]) -> set[str]:
    """その接触を**観測した run**（`occupancy_per_run` が正のもの）。

    記録の欠落を run の単位で見るために要る（レビュー指摘 [P2]: 「どれか 1 本の
    run に記録があれば在る」と見なしていた）。

    値は `run` の経路では dict、`report` の経路では CSV 由来の文字列で来る。
    列が無い旧成果物では空集合を返す（run の単位では判定しない、という事実）。
    """
    raw: Any = row.get("occupancy_per_run")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return set()
        import ast
        import json

        try:
            raw = json.loads(text)
        except ValueError:
            # `rows_for` は Python の dict を文字にして CSV に入れる経路もある
            # （シングルクォート）。JSON として読めないならそちらで読む。
            try:
                raw = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return set()
    if not isinstance(raw, dict):
        return set()
    found: set[str] = set()
    for name, value in raw.items():
        try:
            positive = float(value) > 0.0
        except (TypeError, ValueError):
            continue
        if not positive:
            continue
        label = str(name)
        found.add(label.split(_BLOCK_MARK, 1)[0] if _BLOCK_MARK in label else label)
    return found


def frames_of(
    row: dict[str, Any],
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]],
) -> set[tuple[str, int]]:
    """**その行の座標**が成立していた (run, フレーム)。

    許容範囲の外の記録は数えない（同じ接触が別の場所で成立したフレームを
    混ぜない）。`frames_supporting` と「同時に成り立ったか」の判定が共有する。
    """
    try:
        centre = (float(row["x"]), float(row["y"]), float(row["z"]))
    except (KeyError, TypeError, ValueError):
        return set()
    entries = cooccurrence.get(_row_key(row))
    if not entries:
        return set()
    return _frames_near(entries, centre, _tolerance_of(row))


def frames_supporting(
    row: dict[str, Any],
    supporting: list[dict[str, Any]],
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]],
) -> tuple[set[tuple[str, int]], list[tuple[str, str]]]:
    """その点が成立していた (run, フレーム) と、**記録が欠けた (接触, run)**。

    `supporting` は**選点が適格と判断した行だけ**（代表自身を含む）。
    `select_points` が作る（`folded`）。

    ## なぜ和集合にするか（実測）

    レビュー指摘 [P2]: 1 点にまとめた接触のうち代表の行の記録だけを見ていたので、
    **代表の選び方で共起数が変わった**。同じ Phe7 の環重心をフレーム 0 では
    Tyr109、フレーム 1 では Phe110 との接触で検出し、別の Donor もフレーム 1 で
    検出した入力で、Tyr109 代表なら `n_frames_all_points=0`、Phe110 代表なら 1。

    ## なぜ「適格な行」だけを見るか（実測）

    レビュー指摘 [P2]: 全行から再集計していたので、**選点が除外した行**で点が
    支持された。Phe110 の行を `identity_unresolved`（原子の帰属が決まらない）に
    すると、選点の診断は正しく除外して共起 0 回なのに、公開レポートは同じ 2 点を
    「確認済み・共起 1 回」と報告した。

    ## なぜ run の単位で記録を見るか（実測）

    レビュー指摘 [P2]: 鍵に記録が 1 件でもあれば「在る」と見なしていた。
    2 レプリカ各 12 フレームでヒドロキノンの O1・O2 が両方とも全フレームで
    H 結合し、CSV の両行に `occupancy_per_run` が `rep0=1.0, rep1=1.0` と出る
    入力で、**片方の接触の `rep1` の記録だけ**を抜くと、`rep0` に同じ接触の
    記録があるので検査を通り、`cooccurrence_verified=true`・全体 12/24・
    `rep1` 0/12 と報告した。占有率が正の run に記録が無ければ、その接触と
    run を名指しする。

    **「その座標の近くに無い」ではなく「その run に 1 件も無い」で見る。**
    群が複数のサブサイトに割れていて、ある run ではもう一方のサブサイトに
    点があるだけ、という場合は記録は完全である。鍵にその run の記録が
    まるごと無いときだけ、欠落である。
    """
    found: set[tuple[str, int]] = set()
    missing: list[tuple[str, str]] = []
    for other in supporting or [row]:
        name = str(other.get("interaction_id") or "")
        entries = cooccurrence.get(_row_key(other))
        found |= frames_of(other, cooccurrence)
        recorded = {str(run) for run, _frame, _point in (entries or ())}
        absent = sorted(runs_observed(other) - recorded)
        if absent:
            missing.extend((name, run) for run in absent)
        elif not entries:
            # 記録がまるごと無く、run の単位でも判定できない（旧成果物）。
            missing.append((name, ""))
    return found, missing


def cooccurrence_support(
    chosen: list[dict[str, Any]],
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]] | None,
    min_cooccurring_frames: int,
    folded: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """書き出した点集合が**何フレームで同時に成立していたか**。

    **診断である。** 点を捨てる根拠ではない（レビュー指摘）。kagiana は全点一致を
    要求するので、同時に成立しない点を含むクエリはヒットが出にくい。それは
    消費側が知るべきことなので、数で渡す。

    記録が無い（`cooccurrence is None`）、または支持接触の記録が欠けているときは
    `verified=False` にして、確かめていないことを言う。**欠けた run の名前も
    返す**ので、呼び出し側はその run の数だけを空にできる（完全な run の
    測れた値は捨てない）。
    """
    if cooccurrence is None or not chosen:
        return {"verified": False, "reason": "共起の記録が無い", "n_frames_all_points": None}

    shared: set[tuple[str, int]] | None = None
    missing: list[tuple[str, str]] = []
    per_point: list[set[tuple[str, int]]] = []
    for row in chosen:
        # **畳んだ適格な行の記録も数える**（`frames_supporting` に実測）。
        frames, absent = frames_supporting(row, (folded or {}).get(id(row)) or [row], cooccurrence)
        per_point.append(frames)
        missing.extend(absent)
        shared = frames if shared is None else (shared & frames)

    if missing:
        # **1 件でも欠けたら確定値にしない。** 共起数は出さない（`None`）。
        return {
            "verified": False,
            "reason": "記録に無い接触がある",
            # 名前は「接触@run」。run が分からないときは接触の名前だけ。
            "missing": [f"{name}@{run}" if run else name for name, run in missing],
            # 空にすべき run。空文字（run が分からない）が混ざっていたら
            # 呼び出し側が全 run を空にする。
            "missing_runs": sorted({run for _name, run in missing}),
            "n_frames_all_points": None,
            "frames_per_point": per_point,
        }
    count = len(shared or set())
    return {
        "verified": True,
        "n_frames_all_points": count,
        # **公開レポートはこれを使う。** 再集計すると選点の判断（適格な行だけ、
        # 記録の欠落）と食い違う（レビュー指摘 [P2]）。
        "frames_per_point": per_point,
        # 全点が同時に成立したフレームがこの数に届かないなら、kagiana では
        # ヒットが出にくい（点を捨てずに、そう言う）。
        "meets_minimum": count >= min_cooccurring_frames,
        "min_cooccurring_frames": min_cooccurring_frames,
    }


__all__ = ["cooccurrence_support", "frames_of", "frames_supporting", "runs_observed"]
