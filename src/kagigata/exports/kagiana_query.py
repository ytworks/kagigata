"""kagiana 用のファーマコフォアクエリ。

対になるツール [kagiana](https://github.com/ytworks/kagiana)（鍵穴）の
`pharm3d --pharmacophore` が読む形式そのままで書く:

    feature_type,X,Y,Z
    Donor,-3.606,0.408,0.856
    Acceptor,4.101,0.237,-0.398

**`feature_type` は RDKit の feature family 名でなければならない。** kagiana は
fdef が定義する族名を要求し、綴り違いは「ヒット 0 件」ではなく入力エラーになる。
だから `pharm/mapping.py` の語彙をそのまま使っている。

**kagiana は全点一致を要求する。** 点を多く出すとヒットが出なくなるので、上位 K 点に
絞る（既定 4）。全部出すのは「何にも一致しないクエリ」を作ることに等しい。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Final

from ..files import atomic_write
from ..io.schema import PHARMACOPHORE_TYPES

#: kagiana の feature-point CSV の列。
COLUMNS = ("feature_type", "X", "Y", "Z")

#: kagiana が読めない種。ハロゲンは fdef に族が無いので寄せ先を使う。
#: 寄せ方は `pharm/mapping.py` が持つ判断と揃える。
UNSUPPORTED: dict[str, str] = {}


def _rank_of(row: dict[str, Any]) -> int:
    """`rank` を整数にする。読めないものは末尾へ。

    `run` の経路では int、`report` の経路では CSV 由来の文字列で来る。
    **どちらでも同じ順序になる必要がある** — 文字列のまま並べると辞書順になり、
    1〜13 位の表で上位 4 点が 1・10・11・12 位になった（レビュー指摘 [P2]）。
    """
    value = row.get("rank")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 10**9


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
    frames_per_point: list[set[tuple[str, int]]] = []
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
    return any("protein_icode" in record for record in records)


def _records_have_modes(records: list[dict[str, Any]]) -> bool:
    """記録が `binding_mode_id` を持っているか。

    この列より前に作られた run では空になる。そのときはポーズに絞れないので
    共起を未検証として扱う（流用も「全部消す」もしない）。

    **`None` を文字にしてはいけない。** parquet / CSV は欠けた列を `None` で
    埋めるので、`str(None)` = `"None"` が「モードがある」と読まれ、
    照合で全部外れて**点が黙って消える**。
    """
    for record in records:
        value = record.get("binding_mode_id")
        if value is not None and str(value).strip():
            return True
    return False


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


def select_points(
    rows: list[dict[str, Any]],
    top_k: int,
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]]
    | None = None,
    min_cooccurring_frames: int = 1,
) -> list[dict[str, Any]]:
    """クエリに出す点を選ぶ。

    選び方は順位順で、**同じリガンドフィーチャから複数の点を出さない**。
    kagiana は全点一致を要求するので、**1 つの基を 2 箇所に置く条件**を出すと
    どの分子も満たせない（リガンドは 1 つの基を 2 箇所に置けない）。

    座標が信用できない点（）と、単一点として報告できない点
    （）も外す。
    """
    chosen: list[dict[str, Any]] = []
    seen_features: set[Any] = set()
    # 既に選んだ点が**すべて同時に**成立していたフレームの集合。
    shared: set[tuple[str, int]] | None = None
    # **順位は数値で並べる。** `report --query` は CSV から読み直すので
    # `rank` が文字列になり、辞書順だと 1, 10, 11, 12 が上位に来る
    # （実測: 1〜13 位の表を再出力すると上位 4 点が 1・10・11・12 位になった。
    # レビュー指摘 [P2]）。
    for row in sorted(rows, key=_rank_of):
        if row.get("x") in ("", None):
            continue
        if str(row.get("pharmacophore_type", "")) not in PHARMACOPHORE_TYPES:
            continue
        # **fdef の定義から出せなかった点は出さない。**
        #
        # レビュー指摘 [P1]: 出せないときは接触原子の重心に落ちるのに、族名は
        # 対応表のまま出ていた。実測 — フェノキシドには `BaseFeatures.fdef` の
        # `NegIonizable` が 0 件。kagiana は同じ fdef で候補分子のフィーチャを
        # 探すので、**その族が無い化学には原理的に当たらない点**を必須条件に
        # していた。接触は CSV に残す（実在する観測である）。ここで外すのは
        # 検索用の点だけ。
        if not _is_true(row.get("point_from_fdef")):
            continue
        # **座標が信用できない点は出さない。**
        #
        # `frame_verdict == RED` は参照座標系への重ね合わせが 2 Å 以上ずれて
        # いるという判定で、そのとき出力列の座標は信用しないと決めてある
        # （`docs/protocol.md`）。信用しない座標を**必須条件**として出すのは
        # 筋が通らない。`localized=False` は雲が単一点として報告できない
        # （多峰）という意味なので、こちらも 1 点では表せない。
        # **入力 PDB の残基に帰属できない点は出さない。**
        #
        # レビュー指摘 [P1]: 旧軌道で復元が「曖昧」として対応を外した原子に
        # 部分集合トポロジのラベルを付けたまま、第 3 必須点として
        # `LEU505.L:backbone`（入力に存在しない残基）を出していた。
        if "identity_unresolved" in str(row.get("flags") or ""):
            continue
        if str(row.get("frame_verdict", "")).upper() == "RED":
            continue
        if str(row.get("localized", "")).strip().lower() in ("false", "0", "no"):
            continue
        # **同じリガンドフィーチャから 2 点出さない。**
        #
        # レビュー指摘: 同一モード内でも点は共起しなければならない。kagiana は
        # 全点一致を要求するので、**1 つの基を 2 箇所に置く条件**を出すと、
        # どの分子も満たせない。以前は (残基, フィーチャ) の組で見ていたので、
        # 同じフィーチャが別の残基と組んだ 2 点が両方入れた — 時間的に交互に
        # 起きている接触でも、クエリでは同時に要求される。
        #
        # フィーチャ ID が空のときは「同じ基」と断定できないので、
        # (残基, フィーチャ) の組で見る従来の判定に落ちる。**空を全部同じ基と
        # 見なして 1 点に潰すほうが危ない**（出せる点を黙って捨てる）。
        feature = str(row.get("ligand_feature_id") or "")
        key: Any = feature if feature else (row.get("protein_resseq"), feature)
        if key in seen_features:
            continue
        # **既に選んだ全ての点と同時に成立したフレームがあること。**
        if cooccurrence is not None:
            entries = cooccurrence.get(_row_key(row))
            if entries is None:
                continue  # 記録に無い点は共起を確かめられないので出さない
            # **その座標の許容幅の中で**成立していたフレームだけを数える
            # （別のサブサイトのフレームを混ぜない。レビュー指摘 [P1]）。
            try:
                centre = (float(row["x"]), float(row["y"]), float(row["z"]))
            except (KeyError, TypeError, ValueError):
                continue
            tolerance = _tolerance_of(row)
            frames = _frames_near(entries, centre, tolerance)
            if not frames:
                continue  # その座標では一度も成立していない
            if shared is not None and len(shared & frames) < min_cooccurring_frames:
                continue
            shared = frames if shared is None else (shared & frames)
        seen_features.add(key)
        chosen.append(row)
        if len(chosen) >= top_k:
            break
    return chosen


#: 検索点から**元の接触**へ戻るための対応表の列。
#:
#: レビュー指摘: 検索 CSV は `feature_type,X,Y,Z` の 4 列なので、それ単独では
#: 元の接触を特定できない。4 列は kagiana の既存形式なので変えず、各行が
#: どの `interaction_id`・どの残基・どの構成原子に由来するかを**別の表**に出す。
#: `query_row` は検索 CSV のデータ行の番号（1 始まり）。
MAP_COLUMNS: Final[tuple[str, ...]] = (
    "query_row",
    "feature_type",
    "x",
    "y",
    "z",
    "interaction_id",
    "interaction_type",
    "interaction_subtype",
    "binding_mode_id",
    "subsite_index",
    "protein_chain",
    "protein_resseq",
    "protein_icode",
    "protein_resname",
    "protein_atoms",
    "ligand_feature_id",
    "ligand_atom_names",
    "ligand_chain",
    "ligand_resseq",
    # **リガンド側の挿入コードも出す。** PPI で `L:LEU505A` と `L:LEU505` を
    # 対応表から区別できるようにする（レビュー指摘 [P1]）。
    "ligand_icode",
    "ligand_resname",
)

#: 対応表の名前の先頭。**検索 CSV と同じ名前で始めない。**
#: `kagiana_query*.csv` を拾う消費側が対応表をクエリと取り違えないため。
MAP_PREFIX: Final[str] = "query_map"

#: クエリ CSV の名前の先頭（`kagiana_query.csv` / `kagiana_query.pose_0.csv`）。
QUERY_PREFIX: Final[str] = "kagiana_query"


def map_path_for(query_path: str | Path) -> Path:
    """検索 CSV に対応する対応表のパス。

    `kagiana_query.pose_0.csv` → `query_map.pose_0.csv`。ポーズごとの対応が
    名前で分かるようにしつつ、クエリの名前では始めない。
    """
    target = Path(query_path)
    name = target.name
    if name.startswith(QUERY_PREFIX):
        return target.with_name(MAP_PREFIX + name[len(QUERY_PREFIX) :])
    return target.with_name(f"{target.stem}_{MAP_PREFIX}.csv")


def write_query(
    path: str | Path,
    rows: list[dict[str, Any]],
    top_k: int = 4,
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]]
    | None = None,
) -> tuple[Path, int]:
    """クエリ CSV と**対応表**を書く。返すのは (パス, 書いた点の数)。

    対応表（`<名前>_map.csv`）は検索点から元の接触へ戻るためのもの。
    4 列の検索 CSV は kagiana の既存形式なので変えない。
    """
    target = Path(path)
    chosen = select_points(rows, top_k, cooccurrence)
    with atomic_write(target, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in chosen:
            writer.writerow(
                [
                    row["pharmacophore_type"],
                    f"{float(row['x']):.3f}",
                    f"{float(row['y']):.3f}",
                    f"{float(row['z']):.3f}",
                ]
            )
    with atomic_write(map_path_for(target), newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MAP_COLUMNS)
        for number, row in enumerate(chosen, start=1):
            writer.writerow(
                [
                    number,
                    row.get("pharmacophore_type", ""),
                    f"{float(row['x']):.3f}",
                    f"{float(row['y']):.3f}",
                    f"{float(row['z']):.3f}",
                    *(row.get(column, "") for column in MAP_COLUMNS[5:]),
                ]
            )
    return target, len(chosen)


__all__ = [
    "COLUMNS",
    "DEFAULT_COORD_TOLERANCE_A",
    "MAP_COLUMNS",
    "MAP_PREFIX",
    "QUERY_PREFIX",
    "cooccurrence_from_records",
    "map_path_for",
    "select_points",
    "write_query",
]


def write_queries_per_mode(
    exports_dir: Any,
    rows_by_pose: dict[int, list[dict[str, Any]]],
    *,
    top_k: int,
    records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """**結合モードごとに** kagiana のクエリを出す。

    レビュー指摘 [P1]: 全ポーズの行を 1 つの `write_query` に渡していた。
    順位はポーズごとに 1 から振り直されるので、上位 2 点に**別々のポーズの
    1 位**が入る。kagiana は全点一致を要求するので、**実際には共存しなかった点が
    同一分子への必須条件になる**。

    ポーズが 1 つなら従来どおり `kagiana_query.csv`。複数あるときは
    `kagiana_query.pose_<n>.csv` を出し、どれを使うかは利用者が決める
    （こちらが「正しいポーズ」を選んではいけない。それは MD が答える問いでは
    なく、利用者の仮説である）。
    """
    from pathlib import Path

    directory = Path(exports_dir)
    written: list[dict[str, Any]] = []
    poses = sorted(rows_by_pose)
    for pose_index in poses:
        rows = rows_by_pose[pose_index]
        if not rows:
            continue
        name = "kagiana_query.csv" if len(poses) == 1 else f"kagiana_query.pose_{pose_index}.csv"
        # **照合表はポーズごとに作る。** 共用すると `pose_1` で共起する 2 点が
        # あると `pose_0` にも 2 点が出る（レビュー指摘 [P1]）。
        #
        # 記録に `binding_mode_id` が無い（この列より前に作られた run）ときは
        # ポーズに絞れないので、**共起は未検証**として扱う（`None`）。
        # 黙って全ポーズの記録で照合すると流用になり、黙って空にすると
        # 点が全部消える。どちらでもなく「確かめていない」と言う。
        cooccurrence = None
        if (
            records is not None
            and _records_have_modes(records)
            # **残基を一意に決められない旧形式は未検証に倒す。**
            and _records_have_residue_ids(records)
        ):
            cooccurrence = cooccurrence_from_records(records, f"pose_{pose_index}")
        verified = cooccurrence is not None
        # **共起を確かめられないなら、複数の必須点を出さない。**
        #
        # レビュー指摘 [P1]: 旧形式（ポーズ列や挿入コード列が無い記録）でも
        # 2 必須点を出していた。クエリは全点一致を要求するので、同時に
        # 成立しているか確かめられない組を必須にしてはいけない。1 点なら
        # 共起の問いが立たないので出せる。
        path, n_points = write_query(
            directory / name,
            rows,
            top_k=top_k if verified else 1,
            cooccurrence=cooccurrence,
        )
        written.append(
            {
                "path": str(path),
                # **検索点から元の接触へ戻る対応表。** 4 列の検索 CSV だけでは
                # どの残基・どの原子の接触だったかを特定できない（レビュー指摘）。
                "map_path": str(map_path_for(path)),
                "binding_mode_id": f"pose_{pose_index}",
                "n_points": n_points,
                "top_k": top_k,
                # **共起を確かめたかを明示する。** 確かめていないクエリを
                # 確かめたものと同じに扱えない（レビュー指摘 [P1]）。
                "cooccurrence_verified": verified,
                # 未検証のときは**何が足りないか**を言う（黙って 1 点にしない）。
                "cooccurrence_note": (
                    ""
                    if verified
                    else (
                        "フレーム記録が結合モードか残基の挿入コードを持たないので、"
                        "点が同時に成立していたかを確かめられない。必須点は 1 点に"
                        "留める。複数点のクエリには "
                        "`kagigata analyze --output <dir> --reanalyze` で記録を"
                        "作り直すこと"
                    )
                ),
                # **どれだけ共起したかも出す。** レビュー指摘: 同時出現が
                # 1/1,000 でも 500/1,000 でも同じ「2 必須点・確認済み」に
                # 見えていた。希少な配座と繰り返し出た配座を区別できるように、
                # 組み合わせの run 別共起率と支持する独立 run 数を併記する。
                "cooccurrence": _cooccurrence_report(
                    cooccurrence,
                    select_points(rows, top_k, cooccurrence),
                    records,
                    f"pose_{pose_index}",
                )
                if verified
                else None,
            }
        )
    return written
