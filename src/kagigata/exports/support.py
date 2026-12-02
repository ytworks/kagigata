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

from .cooccurrence import (
    Occupancy,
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


def centre_of(row: dict[str, Any]) -> tuple[float, float, float] | None:
    """その行の座標。読めないときは `None`。"""
    try:
        return (float(row["x"]), float(row["y"]), float(row["z"]))
    except (KeyError, TypeError, ValueError):
        return None


def definitions_of(row: dict[str, Any]) -> set[frozenset[str]]:
    """その行の `point_atoms` が挙げる**フィーチャ定義**の集合。

    `|` は「この座標を担い得た定義の選択肢」、`+` は**1 つの定義**の構成原子。
    レビュー指摘 [P2]: 両方を潰して 1 つの原子集合にしていたので、**融合環が
    1 点に潰れた** — インドールの 5 員環と 6 員環は 2 原子を共有するので、
    原子の和集合で見ると素にならない。定義ごとの集合として持つ。
    """
    label = str(row.get("point_atoms") or "")
    found: set[frozenset[str]] = set()
    for definition in label.split("|"):
        atoms = frozenset(name for name in definition.split("+") if name.strip())
        if atoms:
            found.add(atoms)
    return found


def same_definition(left: dict[str, Any], right: dict[str, Any]) -> bool | None:
    """2 行が**同じフィーチャ定義**を挙げているか。判定できなければ `None`。

    記録からフレームごとの定義原子が取れないとき（旧形式の記録、記録そのものが
    無い経路）の判断材料である。レビュー指摘 [P2]: 「両行に同一のフィーチャ定義が
    無ければ、融合部の原子を共有していても別の環」。
    """
    one, two = definitions_of(left), definitions_of(right)
    if not one or not two:
        return None
    return bool(one & two)


def atoms_at(
    point: dict[str, Any],
    supporting: list[dict[str, Any]],
    occupancy: Occupancy,
    rival: tuple[float, float, float] | None = None,
) -> dict[tuple[str, int], frozenset[str]]:
    """**その点の座標**が成立していた (run, フレーム) → そこで使われた定義原子。

    中心と許容半径は `point`、記録は `supporting` の各接触の鍵から引く。

    `rival` を渡すと、**その座標の方が近い記録は数えない**。レビュー指摘 [P1]:
    支持フレームの許容幅（`r68` が空なら既定 1.5 Å）をそのまま使っていたので、
    1.318 Å 離れたピリダジンの N1 と N2 の記録が**両方とも両方の点に入り**、
    定義原子が同じ集合になって 1 点に潰れた。どちらの座標を支持した記録かは、
    近い方で決まる（等距離なら両方）。
    """
    middle = centre_of(point)
    if middle is None:
        return {}
    tolerance = _tolerance_of(point)
    found: dict[tuple[str, int], set[str]] = {}
    for other in supporting or [point]:
        for at, atoms, place in occupancy.near_with_points(_row_key(other), middle, tolerance):
            if rival is not None and _closer_to(place, rival, middle):
                continue
            found.setdefault(at, set()).update(atoms)
    return {at: frozenset(atoms) for at, atoms in found.items()}


def _closer_to(
    place: tuple[float, float, float],
    rival: tuple[float, float, float],
    middle: tuple[float, float, float],
) -> bool:
    """その記録が `middle` よりも `rival` に**近い**か（等距離は偽＝両方に数える）。"""
    to_rival = sum((place[axis] - rival[axis]) ** 2 for axis in range(3))
    to_middle = sum((place[axis] - middle[axis]) ** 2 for axis in range(3))
    return to_rival < to_middle


def carried_by_different_atoms(
    left: dict[tuple[str, int], frozenset[str]],
    right: dict[tuple[str, int], frozenset[str]],
) -> bool:
    """2 つの座標を**別の原子が**担ったか（＝別の点として出してよいか）。

    1 つの原子は同時に 2 箇所に居られないので、**同じ原子が担った 2 座標は
    1 つの点**である（元の「1 つの基を 2 箇所に置く条件は作れない」）。

    判定は 2 段。**一緒に観測できたならその観測が決め、できないなら原子が決める**:

    1. **両方が成立したフレームがあるなら、そこで定義原子が違うか。** 同じ座標に
       同じフィーチャが見えているだけ（トルエンの同じ環への C2 と C4 の接触。
       `point_atoms` はどちらも同じ 6 原子）なら一致するので 1 点になる。
       反転するヒドロキノンのように毎フレーム別々の酸素が担っていれば 2 点。
    2. **一度も一緒に成立していないなら、担った原子の集合が違うか。**
       レビュー指摘 [P2]: リガンドが 7.5 Å 平行移動した入力では、採用した
       2 座標は一度も同時に成立しない（0/12）が、担ったのは別々の酸素なので
       **2 点として書き、共起 0/12 と報告する**のが正しい。同じ原子が時系列で
       2 箇所を行き来しただけなら集合が一致するので 1 点になる。

    **「互いに素か」ではなく「違うか」で見る。** 融合環は原子を共有するが
    別のフィーチャである — インドールの 5 員環と 6 員環は 2 原子を共有するので、
    素かどうかで見ると 1 点に潰れる（別々の Phe に同時接触した実測で、2 つの
    環中心が 1 点になった）。問いは「**同じフィーチャが両方を担ったか**」であり、
    定義原子集合がそのフィーチャの同一性そのものである。

    原子名が記録に無いときは判定できないので偽（＝畳む。保守側）。
    """
    shared = set(left) & set(right)
    if shared:
        return any(left[at] and right[at] and left[at] != right[at] for at in sorted(shared))
    one: set[str] = set().union(*left.values()) if left else set()
    two: set[str] = set().union(*right.values()) if right else set()
    return bool(one) and bool(two) and one != two


def frames_supporting(
    point: dict[str, Any],
    supporting: list[dict[str, Any]],
    occupancy: Occupancy,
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

    ## なぜ run 内の**覆い**で記録の欠落を見るか（実測）

    レビュー指摘 [P2] 2 巡。(1) 鍵に記録が 1 件でもあれば「在る」としていたので、
    2 レプリカ各 12 フレームで片方の接触の `rep1` の記録を**丸ごと**抜いても
    `cooccurrence_verified=true`・全体 12/24 と報告した。(2) run の単位にしても
    まだ足りず、`rep1` の**フレーム 11 の 1 行だけ**を抜くと検証済み・23/24 に
    なった。`present=False` の行も含めて「記録があるフレーム」を数え、
    **解析したフレームを覆っているか**で見る。
    """
    middle = centre_of(point)
    if middle is None:
        return set(), [(str(point.get("interaction_id") or ""), "")]
    tolerance = _tolerance_of(point)
    found: set[tuple[str, int]] = set()
    missing: list[tuple[str, str]] = []
    for other in supporting or [point]:
        name = str(other.get("interaction_id") or "")
        key = _row_key(other)
        found |= set(occupancy.near(key, middle, tolerance))
        observed = runs_observed(other)
        if observed:
            # **その点の定義原子を渡す。** 座標が読めなかった観測は、同じ接触の
            # 別の定義のものなら**この点の照合には関係しない**（レビュー指摘 [P2]:
            # 酢酸の二座観測で O2 の座標を空にすると O1 の点まで未検証になる／
            # 逆に O1 の座標が読めるので O2 の点が検証済みになる、の両方を避ける）。
            missing.extend(
                (name, run)
                for run in occupancy.runs_with_gaps(key, observed, definitions_of(point))
            )
        elif occupancy.entries(key) is None:
            # 記録がまるごと無く、run の単位でも判定できない（旧成果物）。
            missing.append((name, ""))
    return found, missing


def cooccurrence_support(
    chosen: list[dict[str, Any]],
    occupancy: Occupancy | None,
    min_cooccurring_frames: int,
    folded: dict[int, list[dict[str, Any]]] | None = None,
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
    per_point: list[set[tuple[str, int]]] = []
    for row in chosen:
        # **畳んだ適格な行の記録も数える**（`frames_supporting` に実測）。
        frames, absent = frames_supporting(row, (folded or {}).get(id(row)) or [row], occupancy)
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


__all__ = [
    "atoms_at",
    "carried_by_different_atoms",
    "centre_of",
    "cooccurrence_support",
    "frames_supporting",
    "runs_observed",
]
