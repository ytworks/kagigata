"""共起の判定と照合の鍵。**その点を必須条件にしてよいかを決める。**

`exports/kagiana_query.py` から切り出してある（1 モジュール約 600 行の上限）。

kagiana のクエリは**全点一致**を要求するので、同時に成立していない点を並べると
どの分子も満たせない。だから「同じフレームで一緒に出ていたか」を記録から
確かめる。確かめられない記録（結合モードや挿入コードの列が無い、帰属を直す前の
解析版）では**未検証に倒す** — 黙って複数点を出してはいけない。
"""

from __future__ import annotations

from typing import Any


def _is_true(value: Any) -> bool:
    """CSV から読み直すと bool が文字列になる。`report --query` の経路。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes")


#: 共起を判定するときの座標の許容幅（Å）。`r68` が空の行に使う既定。
DEFAULT_COORD_TOLERANCE_A = 1.5


def cooccurrence_from_records(
    records: list[dict[str, Any]],
    binding_mode_id: str = "",
) -> dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]]:
    """記録から「どの点がどの (run, frame) で、どこに成立したか」を作る。

    鍵は出力 CSV と同じ (残基番号, 相互作用種, リガンドフィーチャ)。値は
    `(run_id, frame, 座標)` の列で、**座標まで持つのが要点**である。

    レビュー指摘 [P1]: 鍵だけで照合していたので、**同じフィーチャの 2 つの
    サブサイトが同じフレーム集合を共有**していた。実測の反例 — Donor が前半
    60 フレームは x=0、後半 40 は x=6、Acceptor が前半だけ x=12 のとき、
    **同時に存在しない x=6 と x=12 が選ばれた**（鍵の上では Donor は
    0〜99 フレームに「ある」ので、Acceptor の 0〜59 と重なってしまう）。

    `binding_mode_id` を渡すと**そのポーズの記録だけ**を使う。渡さないと
    ポーズ間で照合表が流用され、`pose_1` で共起する 2 点があると `pose_0`
    にも 2 点が出る（同じ指摘の前半）。
    """
    occupied: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]] = {}
    for record in records:
        if not _is_true(record.get("present")):
            continue
        if binding_mode_id:
            # **`None` を文字にしない。** parquet / CSV は欠けた列を `None` で
            # 埋めるので、`str(None)` = `"None"` が比較に乗ると全部外れ、
            # **点が黙って消える**。
            mode = record.get("binding_mode_id")
            if mode is None or str(mode) != binding_mode_id:
                continue
        key = _record_key(record)
        try:
            frame = int(record.get("frame"))
            point = (
                float(record.get("x")),
                float(record.get("y")),
                float(record.get("z")),
            )
        except (TypeError, ValueError):
            continue
        occupied.setdefault(key, []).append((str(record.get("run_id", "")), frame, point))
    return occupied


def _frames_near(
    entries: list[tuple[str, int, tuple[float, float, float]]],
    centre: tuple[float, float, float],
    tolerance: float,
) -> set[tuple[str, int]]:
    """その座標の**許容幅の中で**成立していた (run, frame)。

    出力行の座標はサブサイトの中心なので、その近くで成立した観測だけを
    「この点が存在したフレーム」と数える。別のサブサイトのフレームを
    混ぜると、同時に存在しない点の組を共起と誤認する。
    """
    limit = tolerance * tolerance
    found: set[tuple[str, int]] = set()
    for run_id, frame, point in entries:
        gap = sum((point[axis] - centre[axis]) ** 2 for axis in range(3))
        if gap <= limit:
            found.add((run_id, frame))
    return found


def _cooccurrence_report(
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]],
    chosen: list[dict[str, Any]],
    records: list[dict[str, Any]] | None = None,
    binding_mode_id: str = "",
    frames_per_point: list[set[tuple[str, int]]] | None = None,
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
        frames_per_point = []
        for row in chosen:
            entries = cooccurrence.get(_row_key(row)) or []
            centre = (float(row["x"]), float(row["y"]), float(row["z"]))
            frames_per_point.append(_frames_near(entries, centre, _tolerance_of(row)))
    together = set.intersection(*frames_per_point) if frames_per_point else set()
    any_point = set().union(*frames_per_point) if frames_per_point else set()
    # **解析したフレーム数は記録から数える。** レビュー指摘: 分母が「少なくとも
    # 1 点が出たフレーム」だったので、両点が同じ 500 フレームにだけ出る例が
    # `fraction=1.0` になり、**どちらも出なかった run は表示から抜けた**。
    # 条件付きの割合と、軌道全体でその配座が出た割合は別の量である。
    analysed = _analysed_frames_by_run(records, binding_mode_id)
    per_run: dict[str, dict[str, Any]] = {}
    for run_id in sorted(set(analysed) | {name for name, _frame in any_point}):
        observed = {frame for name, frame in any_point if name == run_id}
        both = {frame for name, frame in together if name == run_id}
        total = len(analysed.get(run_id, set())) or len(observed)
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


def _analysed_frames_by_run(
    records: list[dict[str, Any]] | None, binding_mode_id: str
) -> dict[str, set[int]]:
    """run ごとに**解析したフレーム番号**（成立していないフレームも含む）。

    記録は成立・不成立の両方を書くので、そのポーズの行に出てくるフレーム番号が
    「解析した範囲」になる。
    """
    found: dict[str, set[int]] = {}
    for record in records or ():
        if binding_mode_id:
            mode = record.get("binding_mode_id")
            if mode is None or str(mode) != binding_mode_id:
                continue
        run_id = str(record.get("run_id") or "")
        try:
            found.setdefault(run_id, set()).add(int(record.get("frame")))
        except (TypeError, ValueError):
            continue
    return found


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


def _tolerance_of(row: dict[str, Any]) -> float:
    """その点の座標の許容幅。`r68` があれば使う（出力が宣言している半径）。"""
    for name in ("r68", "r90"):
        value = row.get(name)
        try:
            radius = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if radius > 0.0:
            return radius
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
