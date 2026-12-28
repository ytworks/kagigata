"""検索点を**何が支持しているか**。フレーム集合・実原子・記録の欠落。

`query_points.py` から切り出してある（1 モジュール 600 行の上限）。
あちらは「どの座標を点にするか」、こちらは「その座標がどの (run, フレーム) で
どの原子によって成立していたか」と「それを確かめられたか」を決める。

**分けてあるのは、2 つを同じループでやったせいで欠陥が出たため**（レビュー
指摘 [P2]）。上位 K 点に達した時点で `break` していたので、点の追加と**支持
接触の収集が同時に打ち切られ**、同じクエリ CSV に対して共起数が変わった。

**中心は「採用した点」、記録は「その接触」。** この 2 つを混ぜると、別の場所で
成立したフレームを点の支持として数える（レビュー指摘 [P2]: リガンドが 7.5 Å
動いた後のフレームを数えて、実際には 0/12 の組を 4/12 と報告した）。
"""

from __future__ import annotations

from typing import Any

from ..io.vocabulary import SNAPSHOT_MODE
from .attribution import (
    Place,
    centre_of,
    defining_atoms,
    definitions_of,
    is_hydrogen_name,
    places_of,
)
from .cooccurrence import Occupancy, _row_key

#: 占有率の軸が時間ブロックのときの区切り（`<run_id>:block<N>`）。
#: 1 レプリカでは再現性を時間ブロックで代用するので（`analysis/rank.py` の
#: `replicate_axis`）、`occupancy_per_run` の鍵は実 run ではなくこの形になる。
#: 記録側の `run_id` はブロックを持たないので、照合の前に畳む。
_BLOCK_MARK = ":block"


def runs_named(row: dict[str, Any]) -> set[str]:
    """その行の `occupancy_per_run` が**名前を挙げている** run（値を問わない）。

    「この行はどの run の結果か」への答えである。**「この接触を観測した run」
    （`runs_observed`）とは別の問い**で、混ぜてはいけない。

    レビュー指摘 [P1]: ポーズへの所属判定に `runs_observed` を使っていたので、
    **接触が 0 回だった正常なレプリカが分母から落ちた**（実測: `rep0` で 12 回
    同時結合・`rep1` で 0 回の成果物を再出力すると、`per_run` から `rep1` が
    消えて「検証済み・12/12」になった。正しくは各 12/12 と 0/12、ポーズ全体で
    12/24）。
    """
    return _axis_runs(row, positive_only=False)


def runs_observed(row: dict[str, Any]) -> set[str]:
    """その接触を**観測した run**（`occupancy_per_run` が正のもの）。

    記録の欠落を run の単位で見るために要る（レビュー指摘 [P2]: 「どれか 1 本の
    run に記録があれば在る」と見なしていた）。

    値は `run` の経路では dict、`report` の経路では CSV 由来の文字列で来る。
    列が無い旧成果物では空集合を返す（run の単位では判定しない、という事実）。
    """
    return _axis_runs(row, positive_only=True)


def _axis_runs(row: dict[str, Any], *, positive_only: bool) -> set[str]:
    """`occupancy_per_run` の run 名。`positive_only` なら占有率が正のものだけ。

    1 レプリカでは軸が時間ブロック（`<run>:block<N>`）になるので実 run に畳む
    （記録側の `run_id` はブロックを持たない）。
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
        if positive_only:
            try:
                positive = float(value) > 0.0
            except (TypeError, ValueError):
                continue
            if not positive:
                continue
        label = str(name)
        found.add(label.split(_BLOCK_MARK, 1)[0] if _BLOCK_MARK in label else label)
    return found


def same_definition(left: dict[str, Any] | Place, right: dict[str, Any] | Place) -> bool | None:
    """2 行が**同じフィーチャ定義**を挙げているか。判定できなければ `None`。

    記録からフレームごとの定義原子が取れないとき（旧形式の記録、記録そのものが
    無い経路）の判断材料である。レビュー指摘 [P2]: 「両行に同一のフィーチャ定義が
    無ければ、融合部の原子を共有していても別の環」。
    """
    one, two = definitions_of(left), definitions_of(right)
    if not one or not two:
        return None
    return bool(one & two)


def same_place(left: Place, right: Place, *, by_definition: bool | None) -> bool:
    """2 つの座標が**同じフィーチャに担われた**か（＝1 点か）。

    `by_definition` は CSV の定義で見たときの答え（`None` は判定不能）。

    判定の順は 1 つだけ: **一緒に観測できたなら観測が決め、できないなら CSV の
    定義が決める**。観測が使えるのは「同じ (run, フレーム) に両方の座標が
    成立していた」ときで、そこで担った定義原子が同じなら 1 点、違えば 2 点。

    **完全な割り当てを渡すこと**（レビュー指摘 [P1]: 逐次に 2 行ずつ比べて
    畳んでいたので、共通フレームを持つ 3 本目の接触を後から読んでも**その統合は
    見直されなかった** — 反転するヒドロキノンで左右が 1 点に潰れ、共起 2/12 が
    報告されなかった）。`places_of` は鍵の全行から 1 回で作る。
    """
    matched = False
    for at in left.frames & right.frames:
        here, there = left.by_frame.get(at), right.by_frame.get(at)
        if here and there:
            # 一度でも異なる原子が同時に担えば、二つの場所が必要。
            if here != there:
                return False
            matched = True
    return matched or by_definition is not False


def frames_supporting(
    place: Place,
    occupancy: Occupancy,
) -> tuple[set[tuple[str, int]], list[tuple[str, str]], dict[str, frozenset[str]]]:
    """その点が成立していた (run, フレーム)、**記録が欠けた (接触, run)**、
    **所属が矛盾する run → ポーズ名**。

    フレームは `places_of` が作った割り当てをそのまま使う（同一性と同じもの。
    2 か所で別々に数えていたのが欠陥の根だった。レビュー指摘 [P1]）。

    ## なぜ畳んだ行の記録も数えるか（実測）

    レビュー指摘 [P2]: 1 点にまとめた接触のうち代表の行の記録だけを見ていたので、
    **代表の選び方で共起数が変わった**。同じ Phe7 の環重心をフレーム 0 では
    Tyr109、フレーム 1 では Phe110 との接触で検出した入力で、Tyr109 代表なら
    `n_frames_all_points=0`、Phe110 代表なら 1 になった。

    ## なぜ run 内の**覆い**で記録の欠落を見るか（実測）

    レビュー指摘 [P2] 2 巡。(1) 鍵に記録が 1 件でもあれば「在る」としていたので、
    2 レプリカ各 12 フレームで片方の接触の `rep1` の記録を**丸ごと**抜いても
    `cooccurrence_verified=true`・全体 12/24 と報告した。(2) run の単位にしても
    まだ足りず、`rep1` の**フレーム 11 の 1 行だけ**を抜くと検証済み・23/24 に
    なった。`present=False` の行も含めて「記録があるフレーム」を数え、
    **解析したフレームを覆っているか**で見る。
    """
    missing: list[tuple[str, str]] = []
    conflicts: dict[str, frozenset[str]] = {}
    definitions = definitions_of(place)
    for other in place.rows:
        name = str(other.get("interaction_id") or "")
        key = _row_key(other)
        observed = runs_observed(other)
        if other.get("source_mode") == SNAPSHOT_MODE:
            # 1 構造では occupancy_per_run は空欄。網羅性の宣言を直接照合する。
            observed = set(occupancy.analysed)
            if len(observed) != 1 or any(
                not run or occupancy.analysed[run] != 1 for run in observed
            ):
                missing.append((name, ""))
                conflicts.update(occupancy.conflicts(observed))
                continue
            if not occupancy.conflicts(observed):
                # 同じ鍵の接触重心では定義原子の記録を補えない。旧形式の
                # point_atoms 列が無い記録は残し、接触原子からの復元を試す。
                entries = [e for e in occupancy.entries(key) or [] if not e.contact_centroid]
                expected = definitions_of(other)
                found = {defining_atoms(entry, other) for entry in entries}
                if not entries or (any(found) and not expected.issubset(found)):
                    missing.append((name, next(iter(observed))))
                    continue
        # **所属が矛盾する run は別の理由。** 記録は揃っているので「欠落」では
        # ない（レビュー指摘 [P3]）。
        conflicts.update(occupancy.conflicts(observed))
        if observed:
            # **その点の定義原子を渡す。** 座標が読めなかった観測は、同じ接触の
            # 別の定義のものなら**この点の照合には関係しない**（レビュー指摘 [P2]:
            # 酢酸の二座観測で O2 の座標を空にすると O1 の点まで未検証になる／
            # 逆に O1 の座標が読めるので O2 の点が検証済みになる、の両方を避ける）。
            missing.extend(
                (name, run) for run in occupancy.runs_with_gaps(key, observed, definitions or None)
            )
        elif occupancy.entries(key) is None:
            # 記録がまるごと無く、run の単位でも判定できない（旧成果物）。
            missing.append((name, ""))
    return place.frames, missing, conflicts


def cooccurrence_support(
    chosen: list[Place],
    occupancy: Occupancy | None,
    min_cooccurring_frames: int,
) -> dict[str, Any]:
    """書き出した点集合が**何フレームで同時に成立していたか**。

    **診断である。** 点を捨てる根拠ではない（レビュー指摘）。kagiana は全点一致を
    要求するので、同時に成立しない点を含むクエリはヒットが出にくい。それは
    消費側が知るべきことなので、数で渡す。

    記録が無い、または支持接触の記録が欠けているときは `verified=False` にして、
    確かめていないことを言う。**欠けた run の名前も返す**ので、呼び出し側は
    その run の数だけを空にできる（完全な run の測れた値は捨てない）。
    """
    if occupancy is None or not chosen:
        return {"verified": False, "reason": "共起の記録が無い", "n_frames_all_points": None}

    shared: set[tuple[str, int]] | None = None
    missing: list[tuple[str, str]] = []
    conflicts: dict[str, frozenset[str]] = {}
    per_point: list[set[tuple[str, int]]] = []
    for place in chosen:
        # **畳んだ適格な行の記録も数える**（`frames_supporting` に実測）。
        frames, absent, clashing = frames_supporting(place, occupancy)
        per_point.append(frames)
        missing.extend(absent)
        conflicts.update(clashing)
        shared = frames if shared is None else (shared & frames)

    if missing or conflicts:
        # **1 件でも欠けたら確定値にしない。** 共起数は出さない（`None`）。
        return {
            "verified": False,
            "reason": "記録に無い接触がある" if missing else "run の所属が矛盾している",
            # 名前は「接触@run」。run が分からないときは接触の名前だけ。
            "missing": [f"{name}@{run}" if run else name for name, run in missing],
            # **所属が矛盾した run は別に出す。** 記録は揃っているので、
            # 「フレーム記録に無い」と説明してはいけない（レビュー指摘 [P3]）。
            "conflicting_runs": {run: sorted(modes) for run, modes in sorted(conflicts.items())},
            # 空にすべき run。空文字（run が分からない）が混ざっていたら
            # 呼び出し側が全 run を空にする。
            "missing_runs": sorted({run for _name, run in missing} | set(conflicts)),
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


__all__ = [
    "Place",
    "centre_of",
    "cooccurrence_support",
    "definitions_of",
    "frames_supporting",
    "is_hydrogen_name",
    "places_of",
    "runs_named",
    "runs_observed",
    "same_definition",
    "same_place",
]
