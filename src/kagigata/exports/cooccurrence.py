"""共起の判定と照合の鍵。**その点を必須条件にしてよいかを決める。**

`exports/kagiana_query.py` から切り出してある（1 モジュール約 600 行の上限）。

kagiana のクエリは**全点一致**を要求するので、同時に成立していない点を並べると
どの分子も満たせない。だから「同じフレームで一緒に出ていたか」を記録から
確かめる。確かめられない記録（結合モードや挿入コードの列が無い、帰属を直す前の
解析版）では順位順に出した点について未検証と明記する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, NamedTuple

from .ligand_atoms import float_of


def frame_number(value: Any) -> int | None:
    """フレーム番号。**有限で整数を表す値だけを受ける。** それ以外は `None`。

    レビュー指摘 [P3]: `int(float(...))` で丸めていたので、番号を
    `[0, 1, 2, 3.5]` にして 0 と 3.5 に成立記録を置くと **3.5 が 3 に変わり**、
    4 フレームの宣言と一致した扱いになって CSV の 25% が実測 50% になった。
    `inf` を混ぜると `OverflowError: cannot convert float infinity to integer` で
    `report` ごと停止した。

    **丸めない。落としもしない。** 落とすと数が変わるので、呼び出し側は
    「記録を信用しない」（推定に倒す）という扱いにする。
    """
    number = float_of(value)
    if number is None or not isfinite(number) or not float(number).is_integer():
        return None
    return int(number)


def _is_true(value: Any) -> bool:
    """CSV から読み直すと bool が文字列になる。`report --query` の経路。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


#: 共起を判定するときの座標の許容幅（Å）。`r68` が空の行に使う既定。
DEFAULT_COORD_TOLERANCE_A = 1.5


class Occupied(NamedTuple):
    """記録 1 行＝「その接触が、この run のこのフレームで、ここに、この原子で」。

    **原子名まで持つ。** レビュー指摘 [P1]: 同じフレームに 2 つの接触があっても
    **別の原子を使ったとは限らない**（ヒドロキノンの片側の酸素に A9 と A10 が
    同時に H 結合する）。「同じ点か」は実原子で決まるので、ここで捨ててはいけない。

    `atoms` は**その座標を決めた fdef フィーチャの定義原子**（記録の
    `point_atoms`）であって、ProLIF が返した接触原子ではない。レビュー指摘 [P1]
    2 巡目 — 接触原子で判定して両方向に誤った: トルエンの同じ環に C2 と C4 から
    接触すると接触原子が互いに素なので**同じ環中心に 2 点**を要求し（`RH6_6` は
    1 個）、中性酢酸の二座観測では 2 つの酸素の記録に**観測全体の `X2;X3` が
    共通で**書かれるので 2.30 Å 離れた 2 座標を 1 点に畳んだ。
    """

    run_id: str
    frame: int
    point: tuple[float, float, float]
    #: その座標を決めた fdef フィーチャの定義原子（記録の `point_atoms`）。
    #: この列を持たない旧記録では空。
    atoms: frozenset[str]
    #: ProLIF が返した接触原子（記録の `ligand_atoms`）。**定義原子とは別の量**で、
    #: `atoms` が空な旧記録から**単原子の定義を復元する**ためだけに使う
    #: （レビュー指摘 [P2]: 版 33 の Parquet にはフレームごとの原子名と座標が
    #: 残っているのに読んでいなかったので、反転するリガンドの Donor が 1 点に
    #: 潰れた）。
    contact_atoms: frozenset[str] = frozenset()
    #: 現行記録の空欄は接触原子の重心。列自体の無い旧記録と区別する。
    contact_centroid: bool = False


@dataclass(frozen=True)
class Occupancy:
    """記録の**失わない**投影。共起と同一性の判定はすべてこれを通す。

    以前は `dict[鍵, [(run, frame, 座標)]]` だけを作っていた。そこで捨てた
    2 つを、あとから代用物で推測していたのが欠陥の根だった（レビュー指摘 4 件）:

    - **実原子**（`atoms`）— 捨てたので「定義が 2 つ以上あるか」と「フレームが
      重なるか」で推測した。同じ酸素に 2 つの接触がある例で誤った。
    - **成立しなかったフレーム**（`recorded`）— `present=False` の行を落として
      いたので、「記録が 1 件でもあるか」でしか欠落を見られなかった。
      run 内の 1 フレームだけ記録を抜いても「検証済み」になった。
    """

    #: 鍵 → 成立した記録（`present=True` で座標が読めるもの）。
    occupied: dict[tuple[str, ...], list[Occupied]] = field(default_factory=dict)
    #: (鍵, run) → **何が起きたか分かる**フレーム。欠落の検出に使う。
    #:
    #: 入るのは「成立しなかった」（`present=False`）と「成立して座標が読めた」の
    #: 2 つだけ。**`present=True` で座標が空の行は入れない** — レビュー指摘 [P2]:
    #: 先に `recorded` へ入れてから座標を読めない観測を捨てていたので、
    #: A10 の `rep1`・フレーム 11 の座標だけを空にすると「検証済み・23/24」に
    #: なった。接触を観測しても座標を出せない形の行は出力形式が許しているので、
    #: **そのフレームは「分からない」**として扱う。
    recorded: dict[tuple[tuple[str, ...], str], frozenset[int]] = field(default_factory=dict)
    #: run → そのポーズで**解析したフレーム数**。
    #:
    #: **照合の基準は、照合対象とは独立した記録から取る**（レビュー指摘 [P2]）。
    #: 残った行から作っていたので、`rep1` のフレーム 5 を全接触の行から抜くと
    #: 分母も 23 に縮んで「検証済み・23/23」になった。解析時は解析側の宣言、
    #: 再出力時は同梱の `frames_coverage.json` を渡す。渡されないときだけ
    #: 記録から数える（その場合 run まるごとの欠落しか見えない）。
    analysed: dict[str, int] = field(default_factory=dict)
    #: (鍵, run) → **座標が読めなかった成立観測**（フレーム, その観測の定義原子）。
    #:
    #: レビュー指摘 [P2]: 「照合できたか」を鍵と run の単位で見ていたので、
    #: **同じ接触・同じフレームの別の観測**が代わりに照合済みにした。実測
    #: （酢酸の二座観測。同じ鍵・同じフレームに O1 と O2 の別々の座標行がある）—
    #: フレーム 11 の O2 行だけを座標 `null` にすると、O1 の座標が読めるので
    #: キー全体が照合済みになり「検証済み・11/12」と報告した。
    #: 観測の単位で持ち、**その点の定義原子に当たるものだけ**を欠測にする。
    unresolved: dict[tuple[tuple[str, ...], str], frozenset[tuple[int, frozenset[str]]]] = field(
        default_factory=dict
    )
    #: **所属が矛盾する run**（記録が複数の結合モードに現れたもの）。
    #:
    #: レビュー指摘 [P2]: 1 本の run に矛盾したポーズ名が付いた成果物で、
    #: その run に依存する共起を検証済みと報告していた。所属が決まらない記録は
    #: どちらのポーズのものとも言えないので、**分母には残したまま未検証に
    #: 落とす**（落とすと分母が検証対象から作り直され、もっと悪い）。
    contradictory: dict[str, frozenset[str]] = field(default_factory=dict)
    #: (鍵, run) → **結合モードを問わず**記録があるフレーム。
    #:
    #: 所属が矛盾する run の網羅性を見るために要る。モードで絞ると「どちらの
    #: ポーズの記録か決まらない」ものを落としてしまうので、矛盾した run では
    #: **全モードを合わせた**記録と宣言を照合する（レビュー指摘 [P3]: 矛盾した
    #: run の網羅性検査を飛ばしていたのに、診断文が「フレームが欠けているので
    #: はない」と**断定**していた。実際にフレーム 11 が欠けている入力でも
    #: そう出た）。
    recorded_any_mode: dict[tuple[tuple[str, ...], str], frozenset[int]] = field(
        default_factory=dict
    )
    #: 基準が独立した記録から来たか。来ていなければ欠落の検出は弱い。
    coverage_declared: bool = False

    def entries(self, key: tuple[str, ...]) -> list[Occupied] | None:
        """その接触の成立記録。無ければ `None`（「記録が無い」と「0 件」は別）。"""
        return self.occupied.get(key)

    def near(
        self,
        key: tuple[str, ...],
        centre: tuple[float, float, float],
        tolerance: float,
    ) -> dict[tuple[str, int], frozenset[str]]:
        """**その中心の許容幅の中で**成立した (run, frame) → 使われた原子。

        中心は**採用した点**のもの、記録は**その接触**のものを渡す。
        2 つを混ぜると、別の場所で成立したフレームを点の支持として数える
        （レビュー指摘 [P2]: リガンドが 7.5 Å 動いた後のフレームを数えて
        0/12 を 4/12 と報告した）。
        """
        found: dict[tuple[str, int], set[str]] = {}
        for at, atoms, _place in self.near_with_points(key, centre, tolerance):
            found.setdefault(at, set()).update(atoms)
        return {at: frozenset(atoms) for at, atoms in found.items()}

    def near_with_points(
        self,
        key: tuple[str, ...],
        centre: tuple[float, float, float],
        tolerance: float,
    ) -> list[tuple[tuple[str, int], frozenset[str], tuple[float, float, float]]]:
        """`near` と同じだが、**記録そのものの座標も返す**。

        呼び出し側が「この記録はどちらの点を支持したのか」を近さで決められる
        ようにする（レビュー指摘 [P1]: 許容幅の中の記録を全部足していたので、
        1.318 Å 離れた 2 つの点の定義原子が同じ集合になった）。
        """
        limit = tolerance * tolerance
        found: list[tuple[tuple[str, int], frozenset[str], tuple[float, float, float]]] = []
        for entry in self.occupied.get(key) or ():
            gap = sum((entry.point[axis] - centre[axis]) ** 2 for axis in range(3))
            if gap <= limit:
                found.append(((entry.run_id, entry.frame), entry.atoms, entry.point))
        return found

    def runs_with_gaps(
        self,
        key: tuple[str, ...],
        runs: set[str],
        definitions: set[frozenset[str]] | None = None,
    ) -> list[str]:
        """`runs` のうち、その接触の記録が**解析したフレームを覆っていない** run。

        レビュー指摘 [P2]: run 内に 1 件でも記録が残っていれば「在る」として
        いたので、同じ接触の 1 フレームだけ抜いても検証済みになった
        （2 レプリカ × 12 フレームで `rep1` のフレーム 11 だけを抜くと
        `cooccurrence_verified=true`・全体 23/24・`rep1` 11/12 と出た）。
        成立の有無を問わない `recorded` と比べるので、**接触していない
        フレームを「欠落」と誤認しない**。
        """
        gaps: list[str] = []
        for run in sorted(runs):
            total = int(self.analysed.get(run, 0))
            if run in self.contradictory:
                # **所属の矛盾そのものは別の理由**（`conflicts`）で報告する。
                # ただし網羅性は見る — 飛ばすと「欠けていない」と断定できない
                # のに診断文がそう言ってしまう（レビュー指摘 [P3]）。
                # モードで絞らない記録と宣言を照合する。
                if total > 0 and not set(range(total)) <= self.recorded_any_mode.get(
                    (key, run), frozenset()
                ):
                    gaps.append(run)
                continue
            if total <= 0:
                # その run を解析したという記録が無い。
                gaps.append(run)
                continue
            # **番号で照合する。** 個数だけ比べていたので、範囲外の番号が
            # 欠けた番号の代わりになった（レビュー指摘 [P2]: 宣言 0〜11 の
            # `rep1` でフレーム 5 の記録を番号 12 に変えると、12 種類あるので
            # 検査を通り「検証済み・23/24」になった）。
            if not set(range(total)) <= self.recorded.get((key, run), frozenset()):
                gaps.append(run)
                continue
            # **座標が読めなかった観測**がその点の定義原子に当たるなら、
            # そのフレームは照合できていない。
            blurred = self.unresolved.get((key, run)) or frozenset()
            if any(
                frame < total and (not atoms or definitions is None or atoms in definitions)
                for frame, atoms in blurred
            ):
                gaps.append(run)
        return gaps

    def conflicts(self, runs: set[str]) -> dict[str, frozenset[str]]:
        """`runs` のうち**所属が矛盾する** run → そこに付いていたポーズ名。

        記録は揃っているのに照合できない、という別の理由である。実際にフレームが
        欠けた場合と区別して報告する（レビュー指摘 [P3]: 同じ列に入れていたので、
        12 フレームが揃っている 2 接触を「フレーム記録に無い」と説明した）。
        """
        return {run: self.contradictory[run] for run in sorted(runs) if run in self.contradictory}


def cooccurrence_from_records(
    records: list[dict[str, Any]],
    binding_mode_id: str = "",
    frames_by_run: dict[str, int] | None = None,
) -> Occupancy:
    """記録から `Occupancy` を作る。**間引かない。**

    鍵は出力 CSV と同じ (鎖, 残基番号, 挿入コード, 相互作用種, リガンド
    フィーチャ)。成立した行は座標と原子名ごと `occupied` に、**成立の有無を
    問わず**何が起きたか分かるフレームは `recorded` に入る。解析したフレーム数は
    `frames_by_run`（解析側の宣言、または同梱の `frames_coverage.json`）から取る。

    レビュー指摘 [P1]: 鍵だけで照合していたので、**同じフィーチャの 2 つの
    サブサイトが同じフレーム集合を共有**していた。実測の反例 — Donor が前半
    60 フレームは x=0、後半 40 は x=6、Acceptor が前半だけ x=12 のとき、
    **同時に存在しない x=6 と x=12 が選ばれた**（鍵の上では Donor は
    0〜99 フレームに「ある」ので、Acceptor の 0〜59 と重なってしまう）。

    `binding_mode_id` を渡すと**そのポーズの記録だけ**を使う。渡さないと
    ポーズ間で照合表が流用され、`pose_1` で共起する 2 点があると `pose_0`
    にも 2 点が出る（同じ指摘の前半）。
    """
    occupied: dict[tuple[str, ...], list[Occupied]] = {}
    recorded: dict[tuple[tuple[str, ...], str], set[int]] = {}
    recorded_any_mode: dict[tuple[tuple[str, ...], str], set[int]] = {}
    unresolved: dict[tuple[tuple[str, ...], str], set[tuple[int, frozenset[str]]]] = {}
    seen_frames: dict[str, set[int]] = {}
    declared = {str(name): int(count) for name, count in (frames_by_run or {}).items() if count}
    # **所属が矛盾する run を先に見つける。** 1 本の run の記録が複数の結合
    # モードに現れたら、どちらのものとも言えない（レビュー指摘 [P2]）。
    contradictory = _contradictory_runs(records) if binding_mode_id else {}
    for record in records:
        # **モードを問わない記録**も作る（矛盾した run の網羅性に使う）。
        _remember_any_mode(record, declared, recorded_any_mode)
        if binding_mode_id:
            # **`None` を文字にしない。** parquet / CSV は欠けた列を `None` で
            # 埋めるので、`str(None)` = `"None"` が比較に乗ると全部外れ、
            # **点が黙って消える**。
            mode = record.get("binding_mode_id")
            if mode is None or str(mode) != binding_mode_id:
                continue
        key = _record_key(record)
        run_id = str(record.get("run_id") or "").strip()
        frame = frame_number(record.get("frame"))
        if frame is None:
            continue
        # **宣言はそのポーズの run を定める。** 宣言にある run だけを見る
        # （レビュー指摘 [P2]: 1 本の run に矛盾したポーズ名が付いた成果物で、
        # 別ポーズの run の記録が混ざって `pose_0` が 13/13 になった）。
        if declared and run_id not in declared:
            continue
        # **宣言の範囲外のフレームは数えない**（レビュー指摘 [P2]: 範囲外の
        # 番号が欠けた番号の代わりになっていた。観測数にも入っていた）。
        total = declared.get(run_id)
        if total is not None and not 0 <= frame < total:
            continue
        seen_frames.setdefault(run_id, set()).add(frame)
        atoms = _atoms_of(record.get("point_atoms"))
        if not _is_true(record.get("present")):
            # **成立しなかったことは「分かっている」。** 照合済みの不成立。
            recorded.setdefault((key, run_id), set()).add(frame)
            continue
        point = _finite_point(record)
        if point is None:
            # **成立したが座標が無い（または有限でない）。** そのフレームで
            # 採用座標を支持したかは判定できない（レビュー指摘 [P2]）。
            # 同じ鍵・同じフレームの別の観測に照合させないため、観測の単位で残す。
            unresolved.setdefault((key, run_id), set()).add((frame, atoms))
            continue
        # 成立して座標も読めた = そのフレームのことは分かっている。
        recorded.setdefault((key, run_id), set()).add(frame)
        occupied.setdefault(key, []).append(
            Occupied(
                run_id,
                frame,
                point,
                atoms,
                _atoms_of(record.get("ligand_atoms")),
                contact_centroid="point_atoms" in record and not atoms,
            )
        )
    return Occupancy(
        occupied=occupied,
        recorded={at: frozenset(frames) for at, frames in recorded.items()},
        unresolved={at: frozenset(items) for at, items in unresolved.items()},
        contradictory=contradictory,
        recorded_any_mode={at: frozenset(frames) for at, frames in recorded_any_mode.items()},
        # **基準は独立した記録から。** 無いときだけ記録から数える。
        analysed=declared or {run: len(frames) for run, frames in seen_frames.items()},
        coverage_declared=bool(declared),
    )


def _remember_any_mode(
    record: dict[str, Any],
    declared: dict[str, int],
    found: dict[tuple[tuple[str, ...], str], set[int]],
) -> None:
    """**結合モードを問わず**「何が起きたか分かるフレーム」を覚える。

    判定は `recorded` と同じ（不成立は照合済み、成立して座標が有限なら照合済み、
    座標が読めない成立は数えない）。モードだけを見ない。
    """
    run_id = str(record.get("run_id") or "").strip()
    frame = frame_number(record.get("frame"))
    if frame is None:
        return
    total = declared.get(run_id)
    if declared and run_id not in declared:
        return
    if total is not None and not 0 <= frame < total:
        return
    if _is_true(record.get("present")) and _finite_point(record) is None:
        return
    found.setdefault((_record_key(record), run_id), set()).add(frame)


def _contradictory_runs(records: list[dict[str, Any]]) -> dict[str, frozenset[str]]:
    """記録が**複数の結合モード**に現れる run。所属が決まらない。

    レビュー指摘 [P2]: `pose_1` の一部の記録の `binding_mode_id` だけを
    `pose_0` に変えた成果物で、その run に依存する共起を検証済みと報告した。
    **分母からは落とさない**（落とすと分母が検証対象から作り直される）。
    """
    modes: dict[str, set[str]] = {}
    for record in records:
        mode = record.get("binding_mode_id")
        run = str(record.get("run_id") or "")
        if mode is None or not str(mode).strip() or not run:
            continue
        modes.setdefault(run, set()).add(str(mode))
    return {run: frozenset(found) for run, found in modes.items() if len(found) > 1}


def _finite_point(record: dict[str, Any]) -> tuple[float, float, float] | None:
    """記録の座標。**有限でなければ `None`**（NaN を「読めた」にしない）。

    レビュー指摘 [P2]: `float("nan")` は変換に成功するので、`x` を NaN にした
    対照が「検証済み・23/24」になった。
    """
    try:
        point = (float(record.get("x")), float(record.get("y")), float(record.get("z")))
    except (TypeError, ValueError, OverflowError):
        return None
    return point if all(isfinite(value) for value in point) else None


def _atoms_of(value: Any) -> frozenset[str]:
    """記録の `point_atoms`（`;` 区切りの定義原子名）を集合にする。

    この列を持たない旧記録では空になる。空なら「同じ点か」を判定できないので、
    呼び出し側は畳む（保守側）。
    """
    if value is None:
        return frozenset()
    return frozenset(name.strip() for name in str(value).split(";") if name.strip())


def _cooccurrence_report(
    cooccurrence: Occupancy,
    chosen: list[dict[str, Any]],
    frames_per_point: list[set[tuple[str, int]]] | None = None,
    coord_tolerance_a: float | None = None,
) -> dict[str, Any]:
    """選んだ点が**どれだけ一緒に出たか**。run 別の共起率と支持 run 数。

    レビュー指摘: 同時出現が 1/1,000 でも 500/1,000 でも、出力は同じ
    「2 必須点・`cooccurrence_verified=true`」に見えていた。**希少な配座と
    繰り返し出た配座を区別できない**。クエリは全点一致を要求するので、
    「選んだ点すべてが同じフレームで成立した割合」を run ごとに出す。
    """
    if len(chosen) < 2:
        # 1 点のクエリに共起の概念は無い（全点一致は自明に満たされる）。
        return {"n_points": len(chosen), "n_runs_supporting": 0, "per_run": {}}
    # **畳んだ行の記録も数える。** 呼び出し側が計算して渡す（`frames_supporting`）。
    # 渡されないときは代表の行の記録だけで数える（旧来の経路）。
    if frames_per_point is None:
        frames_per_point = [
            set(
                cooccurrence.near(
                    _row_key(row),
                    (float(row["x"]), float(row["y"]), float(row["z"])),
                    _tolerance_of(row, coord_tolerance_a),
                )
            )
            for row in chosen
        ]
    together = set.intersection(*frames_per_point) if frames_per_point else set()
    any_point = set().union(*frames_per_point) if frames_per_point else set()
    # **解析したフレーム数は記録から数える。** レビュー指摘: 分母が「少なくとも
    # 1 点が出たフレーム」だったので、両点が同じ 500 フレームにだけ出る例が
    # `fraction=1.0` になり、**どちらも出なかった run は表示から抜けた**。
    # 条件付きの割合と、軌道全体でその配座が出た割合は別の量である。
    # **解析したフレームは `Occupancy` が持っている**（記録から 1 回だけ作る。
    # 以前はここで記録を数え直していた）。
    analysed = cooccurrence.analysed
    per_run: dict[str, dict[str, Any]] = {}
    for run_id in sorted(set(analysed) | {name for name, _frame in any_point}):
        observed = {frame for name, frame in any_point if name == run_id}
        both = {frame for name, frame in together if name == run_id}
        total = int(analysed.get(run_id, 0)) or len(observed)
        per_run[run_id] = {
            # 解析したフレーム数（成立していないフレームも含む）。
            "n_frames_analysed": total,
            "n_frames_any_point": len(observed),
            "n_frames_all_points": len(both),
            # **全解析フレームに対する割合。** これが「その配座がどれだけ
            # 出たか」。レビューの対照では 500/1,000 と 0/1,000。
            "fraction_of_analysed": round(len(both) / total, 6) if total else 0.0,
            # 少なくとも 1 点が出たフレームを分母にした**条件付き**の割合。
            "fraction_of_frames_with_any_point": (
                round(len(both) / len(observed), 6) if observed else 0.0
            ),
        }
    return {
        "n_points": len(chosen),
        # **支持する独立 run の数。** 1 本でしか一緒に出ていない組は、
        # 繰り返し出た配座とは言えない。
        "n_runs_supporting": sum(
            1 for entry in per_run.values() if entry["n_frames_all_points"] > 0
        ),
        "n_frames_all_points": len(together),
        "n_frames_analysed": sum(entry["n_frames_analysed"] for entry in per_run.values()),
        "per_run": per_run,
    }


#: **残基の帰属を直した解析版。** これより古い成果物の記録は、挿入コードの
#: 列を持っていても帰属そのものが誤っている（PPI リガンド側の挿入コードが
#: 無く、原子名も別残基のものが混ざる）。レビュー指摘 [P1]: 解析版 18 の
#: 成果物から入力に存在しない `L:LEU505` が検証済みの必須点として出た。
ATTRIBUTION_FIXED_IN = 20


def _version_is_recent(analysis_version: str) -> bool:
    """成果物の解析版が、帰属を直した版以降か。空（不明）なら False。"""
    try:
        return int(str(analysis_version).strip()) >= ATTRIBUTION_FIXED_IN
    except (TypeError, ValueError):
        return False


def _records_have_residue_ids(records: list[dict[str, Any]]) -> bool:
    """記録が**残基を一意に決める列**（挿入コード）を持っているか。

    レビュー指摘 [P1]: 挿入コード列を持たない旧形式（記録の形式 v5 以前）でも
    共起を「検証済み」としていた。実測 — `R:113` 前半 50・`R:120` 後半 50 の
    記録に `R:113A` 由来の Donor を後半 50 に足すと、`report --query` が
    **2 必須点・`cooccurrence_verified=true`・50/100** と報告した。対応表が
    指す `R:113` と `R:120` の真の共起は 0 である。

    **「列が無い」と「入力の挿入コードが空」を区別する。** 列があれば、値が
    すべて空でも（挿入コードを持たない入力なら当然そうなる）残基は一意に
    決まっている。列が無ければ区別できないので未検証に倒す。
    """
    if not any("protein_icode" in record for record in records):
        return False
    # **PPI のリガンド側も一意に決まること。** 受容体側だけ列があっても、
    # `L:505`（HIS）と `L:505A`（LEU）を区別できない記録では帰属が決まらない。
    ligand_side = any(str(record.get("ligand_resseq") or "").strip() for record in records)
    return (not ligand_side) or any("ligand_icode" in record for record in records)


def _records_have_modes(records: list[dict[str, Any]]) -> bool:
    """記録が `binding_mode_id` を持っているか。

    この列より前に作られた run では空になる。そのときはポーズに絞れないので
    共起を未検証として扱う（流用も「全部消す」もしない）。

    **`None` を文字にしてはいけない。** parquet / CSV は欠けた列を `None` で
    埋めるので、`str(None)` = `"None"` が「モードがある」と読まれ、
    照合で全部外れて**点が黙って消える**。

    **全ての記録が持っていることを要求する。** 1 件でも持っていれば「ある」と
    していたので、新旧の記録が混ざった成果物では、持っていない記録が
    `cooccurrence_from_records` のポーズ絞り込みで**黙って落ちる**。
    1 本の解析は全記録に同じ列を書くので、混ざっているのは成果物が壊れている
    ときだけである。そのときは未検証に倒すのが正しい。
    """
    if not records:
        return False
    return all(
        (value := record.get("binding_mode_id")) is not None and bool(str(value).strip())
        for record in records
    )


def _tolerance_of(row: dict[str, Any], default: float | None = None) -> float:
    """その点の座標の許容幅。`r68` があれば使う（出力が宣言している半径）。

    `r68` も `r90` も空なのは投入構造 1 つの成果物である（点群が無い）。その
    ときは**設定の宣言値**を使う（`snapshot.coord_tolerance_a`）。渡されなければ
    このモジュールの既定。
    """
    for name in ("r68", "r90"):
        value = row.get(name)
        try:
            radius = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if isfinite(radius) and radius > 0.0:
            return radius
    if default is not None and isfinite(default) and default > 0:
        return float(default)
    return DEFAULT_COORD_TOLERANCE_A


#: 共起の照合キー。**鎖を含める。**
#:
#: レビュー指摘 [P1]: 鎖が入っていなかったので、**A 鎖 189 番と B 鎖 189 番の
#: 同じフィーチャが同じ鍵になった**。A 鎖の Donor が前半だけ・Acceptor が
#: 後半だけでも、B 鎖 189 番が後半に接触していると、A 鎖の 2 点が
#: 「共起確認済み」になる。多量体の受容体では普通に起こる。
#: 共起の照合に使う列。**挿入コードを含める。**
#:
#: レビュー指摘 [P1]: 無かったので、同じ位置・同じ特徴の Donor が
#: `R:113` に前半 50 フレーム、`R:113A` に後半 50 フレームあると、記録側で
#: 両者が 1 つの鍵に混ざった。その結果、`R:120` の後半だけの Acceptor と
#: 「50 フレーム共起」と表示され、**実際の共起が 0 の 2 点が必須条件**に
#: なった（対応表は `R:113` と `R:120` を指す）。
_KEY_COLUMNS = (
    "protein_chain",
    "protein_resseq",
    "protein_icode",
    "interaction_type",
    "ligand_feature_id",
)


def _record_key(record: dict[str, Any]) -> tuple[str, ...]:
    """記録側の照合キー。**出力行側と同じ列**で作る。"""
    return tuple(_as_key(record.get(name)) for name in _KEY_COLUMNS)


def _as_key(value: Any) -> str:
    """`None` を `"None"` にしない（欠けた列は `None` で埋まる）。"""
    return "" if value is None else str(value)


def _row_key(row: dict[str, Any]) -> tuple[str, ...]:
    """出力行側の照合キー。**記録側と同じ列**で作る。"""
    return tuple(_as_key(row.get(name)) for name in _KEY_COLUMNS)


__all__ = [
    "ATTRIBUTION_FIXED_IN",
    "DEFAULT_COORD_TOLERANCE_A",
    "cooccurrence_from_records",
]
