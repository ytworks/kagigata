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
from ..io.versions import ANALYSIS_VERSION
from ..io.vocabulary import SNAPSHOT_MODE
from .cooccurrence import (
    ATTRIBUTION_FIXED_IN,
    DEFAULT_COORD_TOLERANCE_A,
    Occupancy,
    _cooccurrence_report,
    _records_have_modes,
    _records_have_residue_ids,
    _version_is_recent,
    cooccurrence_from_records,
)

# **選び方は `query_points.py` が持つ。** ここは書き出しだけ。
# `input_atoms_of` と `select_points` は呼び出し側（テストを含む）が
# この名前で引いているので再輸出する（`__all__` に入れる）。
from .query_points import input_atoms_of, select_points
from .support import runs_named

#: kagiana の feature-point CSV の列。
COLUMNS = ("feature_type", "X", "Y", "Z")

#: kagiana が読めない種。ハロゲンは fdef に族が無いので寄せ先を使う。
#: 寄せ方は `pharm/mapping.py` が持つ判断と揃える。
UNSUPPORTED: dict[str, str] = {}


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
    # **座標系の信用度を点ごとに出す**（オーナー判断 2026-12-01）。
    # `frame_verdict` で点を落とすのをやめたので、代わりにここで名指しする。
    # RED は「参照座標系への重ね合わせが 2 Å 以上ずれている」という意味で、
    # 点は出るが座標はその分だけ疑わしい。
    "local_frame_rmsd",
    "frame_verdict",
    "coord_tolerance_a",
    "dir_kind",
    "direction_x",
    "direction_y",
    "direction_z",
    "dir_cone_halfangle_deg",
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
    cooccurrence: Occupancy | None = None,
    input_atoms: dict[tuple[str, int, str], tuple[str, set[str]]] | None = None,
    icode_trusted: bool = True,
    report: dict[str, Any] | None = None,
    coord_tolerance_a: float | None = None,
) -> tuple[Path, int]:
    """クエリ CSV と**対応表**を書く。返すのは (パス, 書いた点の数)。

    対応表（`<名前>_map.csv`）は検索点から元の接触へ戻るためのもの。
    4 列の検索 CSV は kagiana の既存形式なので変えない。

    `report` を渡すと `select_points` の内訳（何点が条件を満たし、どの理由で
    何点落ちたか）が書き戻る。呼び出し側はそれを `points_note` に出す。
    """
    target = Path(path)
    selection = report if report is not None else {}
    chosen = select_points(
        rows,
        top_k,
        cooccurrence,
        input_atoms=input_atoms,
        icode_trusted=icode_trusted,
        report=selection,
        coord_tolerance_a=coord_tolerance_a,
    )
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
                    *(
                        selection["radii_a"][number - 1]
                        if column == "coord_tolerance_a"
                        else row.get(column, "")
                        for column in MAP_COLUMNS[5:]
                    ),
                ]
            )
    return target, len(chosen)


#: `ATTRIBUTION_FIXED_IN` と `cooccurrence_from_records` は `cooccurrence.py`、
#: `input_atoms_of` と `select_points` は `query_points.py` からの**再輸出**。
#: `__all__` に入れないと ruff が未使用 import として削り、ここから引いている
#: 呼び出し側（テストを含む）が ImportError になる。
__all__ = [
    "ATTRIBUTION_FIXED_IN",
    "COLUMNS",
    "DEFAULT_COORD_TOLERANCE_A",
    "MAP_COLUMNS",
    "MAP_PREFIX",
    "QUERY_PREFIX",
    "cooccurrence_from_records",
    "input_atoms_of",
    "map_path_for",
    "select_points",
    "write_query",
]


def _empty_reason(*, unverifiable_old: bool, recent: bool) -> str:
    """1 点も出せなかったときの理由と次の操作。

    入力 PDB に無い原子を指す行しか残らなければ、そのまま出すより
    「再解析が要る」と言う。
    """
    if unverifiable_old:
        return (
            "帰属を直す前の解析版の成果物で、入力 PDB も読めないので点の由来を"
            "確定できない。入力 PDB を元の場所に戻すか、"
            "`kagigata analyze --output <dir> --reanalyze` で記録を作り直すこと"
        )
    if not recent:
        # **旧成果物では挿入コードが記録されていない。** 同じ鎖・番号に同名の
        # 候補が複数あると、どちらに帰属するか確定できない（レビュー指摘 [P1]:
        # 旧版の `L:PHE524, H;N` は入力の 524 と 524A のどちらとも照合が通る）。
        return (
            "帰属を直す前の解析版の成果物なので、挿入コードの違う同名残基"
            "（例 524 と 524A）のどちらに帰属するかを確定できない。"
            "`kagigata analyze --output <dir> --reanalyze` で記録を作り直すこと"
        )
    return (
        "入力 PDB の残基・原子に帰属できる点が無い。"
        "`kagigata analyze --output <dir> --reanalyze` で記録を作り直すこと"
    )


def _points_note(selection: dict[str, Any], *, top_k: int, empty_reason: str) -> str:
    """選択の内訳を 1 行にする。

    **残した数だけを出すのをやめる**（オーナーの要求仕様 2026-12-01）。
    `n_points` は残した数なので、それだけでは「出せる点が他に無かったのか、
    上限で切ったのか」が区別できない。満たした数・出した数・上限・落とした
    内訳を並べる。
    """
    parts: list[str] = []
    if empty_reason:
        parts.append(empty_reason)
    if selection:
        parts.append(
            f"行 {selection.get('n_rows', 0)} のうち形式を満たす点 "
            f"{selection.get('n_usable', 0)}、出した点 {selection.get('n_written', 0)}"
            f"（上限 {top_k}）"
        )
        rejected = selection.get("rejected") or {}
        if rejected:
            detail = "、".join(
                f"{name} {count}"
                for name, count in sorted(rejected.items(), key=lambda item: (-item[1], item[0]))
            )
            parts.append(f"落とした内訳: {detail}")
        if selection.get("relaxed"):
            parts.append(str(selection["relaxed"]))
    return "。".join(parts)


def _verification_of(
    cooccurrence: Any, selection: dict[str, Any]
) -> tuple[bool, list[str], dict[str, list[str]]]:
    """**書き出した点を照合できたか**、記録に無かった点、所属が矛盾した run。

    レビュー指摘: 判定が「共起の表を作れたか」だけだったので、
    **選んだ点の記録が無くても `cooccurrence_verified=true`** になっていた。
    実測 — 3 点のうち 1 点の記録を抜くと

        cooccurrence_verified: true
        cooccurrence.n_frames_all_points: 0
        cooccurrence_note: （空）

    になり、「照合して、一度も同時に成立しなかった」場合と**出力が同じ形**に
    なる。前者は「確かめた結果」、後者は「確かめられていない」で、クエリを
    読む側の判断が変わる。`select_points` 自身は
    `verified=False, reason="記録に無い点がある", missing=[…]` と正しく
    返していたので、その判定を使う。
    """
    if cooccurrence is None:
        return False, [], {}
    support = selection.get("cooccurrence_support") or {}
    missing = [str(name) for name in (support.get("missing") or ())]
    conflicts = {
        str(run): [str(mode) for mode in modes]
        for run, modes in (support.get("conflicting_runs") or {}).items()
    }
    return bool(support.get("verified")), missing, conflicts


def _cooccurrence_note(
    *,
    verified: bool,
    has_table: bool,
    missing: list[str],
    conflicts: dict[str, list[str]] | None = None,
) -> str:
    """共起を確かめられなかったときに、**何が足りないか**を言う。

    以前の文は「必須点は 1 点に留める」と書いていたが、**点は順位どおりに
    上位 K 点出すようになっている**（オーナー判断 2026-12-01、共起は診断）。
    文だけが古い状態で残っていた（レビュー指摘）。
    """
    if verified:
        return ""
    if not has_table:
        return (
            "フレーム記録が結合モードか残基の挿入コードを持たない、"
            "または成果物が帰属を直す前の解析版なので、"
            "点が同時に成立していたかを確かめられない。"
            "点は順位どおりに出しているが、kagiana は全点一致を要求するので"
            "同時に成立しない点が含まれているかもしれない。"
            "`kagigata analyze --output <dir> --reanalyze` で記録を作り直すこと"
        )
    parts: list[str] = []
    if missing:
        named = "、".join(missing)
        parts.append(
            f"書き出した点を支持する接触のうち {len(missing)} 件がフレーム記録に"
            f"無いので、同時に成立していたかを確かめられない（{named}）"
        )
    # **所属の矛盾は「記録に無い」とは別の理由。** レビュー指摘 [P3]: 同じ列に
    # 入れていたので、12 フレームが揃っている 2 接触を「フレーム記録に無い」と
    # 説明した。run 名と、その run に付いていた**両方のポーズ名**を言う。
    #
    # **「フレームが欠けているのではない」とは書かない**（レビュー指摘 [P3]
    # 2 巡目）。矛盾と実際の欠損は同じ run に同時に起こり得るので、断定すると
    # 嘘になる。欠損があれば上の `missing` が別に名指しする。
    for run, modes in (conflicts or {}).items():
        parts.append(
            f"run `{run}` の記録に結合モードが 2 つ以上付いている"
            f"（{'、'.join(modes)}）ので、どのポーズの記録か決まらない"
        )
    if not parts:
        parts.append("書き出した点の照合ができなかった（名前が取れない接触）")
    return (
        "。".join(parts)
        + "。**「確かめて 0 フレームだった」ではない**ので、共起の数は空にしてある。"
        "`kagigata analyze --output <dir> --reanalyze` で記録を作り直すこと"
    )


#: 共起の報告のうち、**照合できたときだけ意味がある**値。
#:
#: `n_frames_any_point` も入る（レビュー指摘 [P3]）。支持接触の記録が欠けると
#: **その接触が支持したフレームを数えられない**ので、残った値は下限にしかならない。
#: 実測 — フレーム 0 で Tyr109、フレーム 1 で Phe110 が同じ環を支持する入力で
#: Phe110 の記録だけを抜くと、共起数は正しく `null` なのに
#: `n_frames_any_point` は 1 と出た（完全な記録では 2）。
#:
#: `n_frames_analysed` は入らない。**記録全体から数える分母**なので、1 つの接触の
#: 記録が欠けても変わらない（上の例では 2 のまま正しい）。
_COUNTED_KEYS = (
    "n_frames_all_points",
    "n_frames_any_point",
    "fraction_of_analysed",
    "fraction_of_frames_with_any_point",
)


def _report_with_missing(
    report: dict[str, Any], missing: list[str], missing_runs: list[str]
) -> dict[str, Any]:
    """共起の報告に、**記録が欠けた (接触, run)** を添え、数えられない値を空にする。

    記録に無い接触は空集合として扱われるので、そのままでは **0 が「照合して
    一度も同時に成立しなかった」に見える**（レビュー指摘 [P2]: `verified=true`・
    `n_frames_all_points=0` を同時に返していた）。**数えられないものは空にする** —
    占有率の CI を出せないときに列を空にするのと同じ扱いである。

    **空にするのは影響した run だけ。** 記録が完全な run の数は測れているので
    捨てない（オーナーの要求仕様）。どの run が影響したか分からないとき
    （`occupancy_per_run` を持たない旧成果物）は全 run を空にする。
    """
    # **理由が「欠落」でなくても空にする。** 所属の矛盾（`missing_runs` にだけ
    # 現れる）でも照合できていないので、数は確定値にしてはいけない
    # （レビュー指摘 [P3]: 矛盾だけのときに数がそのまま出ていた）。
    if not missing and not missing_runs:
        return report
    blanked = {**report, "verified": False}
    if missing:
        blanked["missing_points"] = list(missing)
    for key in _COUNTED_KEYS:
        if key in blanked:
            blanked[key] = None
    # 空文字が混ざっていたら「どの run か分からない」なので全 run を空にする。
    affected = {run for run in missing_runs if run}
    blank_all = not affected or any(not run for run in missing_runs)
    blanked["per_run"] = {
        run: {
            name: (None if (blank_all or run in affected) and name in _COUNTED_KEYS else value)
            for name, value in entry.items()
        }
        for run, entry in (report.get("per_run") or {}).items()
    }
    blanked["n_runs_supporting"] = None
    return blanked


def _declared_for(
    mode: str,
    rows: list[dict[str, Any]],
    frames_by_mode: dict[str, dict[str, int]] | None,
    frames_by_run: dict[str, int] | None,
) -> dict[str, int] | None:
    """そのポーズの**解析フレーム数の宣言**（run → フレーム数）。

    1. 解析側／新形式の網羅性の記録がポーズごとに宣言していれば、それを使う。
    2. 無ければ、**そのポーズの行が名指す run**（`occupancy_per_run`）に
       全 run の宣言を当てる。

    2 が要るのは、旧形式（`runs_by_mode` を持たない）の成果物でも**分母を
    失わない**ため。レビュー指摘 [P2]: 所属が復元できない run を宣言から
    落としていたので、後段が残った記録から分母を作り直し、**誤った値を検証済み**
    と報告した（記録を丸ごと欠損させた対照では `n_frames_analysed` が 0 に
    なった）。行は記録が欠けても残るので、**所属は行から分かる**。
    """
    declared = (frames_by_mode or {}).get(mode)
    if declared:
        return dict(declared)
    if not frames_by_run:
        return None
    if rows and rows[0].get("source_mode") == SNAPSHOT_MODE:
        return dict(frames_by_run)  # 1 ポーズのみ。occupancy_per_run は常に空。
    named: set[str] = set()
    for row in rows:
        # **占有率 0 の run も名前は挙がる。** 接触が 0 回だった正常なレプリカを
        # 分母から落としてはいけない（レビュー指摘 [P1]）。
        named |= runs_named(row)
    found = {run: count for run, count in frames_by_run.items() if run in named}
    return found or None


def write_queries_per_mode(
    exports_dir: Any,
    rows_by_pose: dict[int, list[dict[str, Any]]],
    *,
    top_k: int,
    records: list[dict[str, Any]] | None = None,
    #: 成果物の解析版（出力 CSV のヘッダから）。空ならいまの版とみなす。
    #: **帰属を直した版より古い成果物からは検証済みの必須点を作らない。**
    analysis_version: str = "",
    frames_by_mode: dict[str, dict[str, int]] | None = None,
    frames_by_run: dict[str, int] | None = None,
    #: 点群が無い成果物で共起の照合に使う許容幅（`snapshot.coord_tolerance_a`）。
    #: `r68` が空の行にだけ効く。
    coord_tolerance_a: float | None = None,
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
            # **帰属を直した版より古い成果物も未検証に倒す**（列はあっても
            # 帰属そのものが誤っている。レビュー指摘 [P1]）。
            and _version_is_recent(analysis_version or str(ANALYSIS_VERSION))
        ):
            cooccurrence = cooccurrence_from_records(
                records,
                f"pose_{pose_index}",
                # **照合の基準は照合対象から作らない**（レビュー指摘 [P2]）。
                # 解析時は解析側の宣言、再出力時は同梱の
                # `frames_coverage.json`。無ければ記録から数えるしかない。
                #
                # **そのポーズの run だけ**を渡す。全 run を渡すと別ポーズの
                # run が 0/12 として分母に入る（各 12/12 が 12/24 になった）。
                frames_by_run=_declared_for(
                    f"pose_{pose_index}", rows, frames_by_mode, frames_by_run
                ),
            )
        # `verified` は書き出した点を照合したあとに決める（`_verification_of`）。
        # **表が作れたことと、選んだ点を照合できたことは別である。**
        # **入力 PDB の原子表。** 行の `reference_pdb` が入力を指している。
        # 読めないときは `None`（照合しない）。
        input_atoms = input_atoms_of(str(rows[0].get("reference_pdb") or ""))
        # **古い成果物で照合もできないなら、1 点も出さない。**
        #
        # レビュー指摘 [P1]: 記録済みの PDB パスを読めなくすると、旧成果物の
        # 誤った点（`LEU113, CB;CE2`）が再び出た。帰属を直す前の版は帰属そのものが
        # 誤っているので、照合できないなら候補を確定できない。
        recent = _version_is_recent(analysis_version or str(ANALYSIS_VERSION))
        unverifiable_old = not recent and input_atoms is None
        # **何点が条件を満たし、何点落ちたかを受け取る。** 残した数だけでは
        # 「出せる点が他に無かったのか、上限で切ったのか」が区別できない。
        selection: dict[str, Any] = {}
        path, n_points = write_query(
            directory / name,
            [] if unverifiable_old else rows,
            top_k=top_k,
            cooccurrence=cooccurrence,
            input_atoms=input_atoms,
            # **帰属を直す前の版の挿入コードは信用しない**（レビュー指摘 [P1]）。
            icode_trusted=recent,
            report=selection,
            # **割り当ての段にも宣言半径を渡す**（レビュー指摘 2 巡目 [P2]）。
            # 下の `_cooccurrence_report` だけに渡していたので、絵には届くのに
            # **検索クエリの共起判定が 1.5 Å のまま**だった。
            coord_tolerance_a=coord_tolerance_a,
        )
        # **選んだ点を照合できたかで判定する**（レビュー指摘）。
        verified, missing, conflicts = _verification_of(cooccurrence, selection)
        # **選び直さない。** 公開レポートは**書き出したその点とフレーム集合**を
        # 使う（`write_query` に渡した `selection` から引く）。
        #
        # レビュー指摘 [P2]: ここで `select_points` を呼び直し、共起も全行から
        # 数え直していたので、選点が除外した行（`identity_unresolved` など）で
        # 点が支持され、選点の診断が「共起 0 回」なのに公開レポートが同じ 2 点を
        # 「確認済み・共起 1 回」と報告した。**計算する場所を 1 つにする** —
        # 選び方を変えたときにレポートと CSV がずれる経路自体を無くす。
        support = selection.get("cooccurrence_support") or {}
        chosen_points = list(selection.get("chosen") or [])
        # `frames_per_point` は `chosen` と同じ順（同じループで積む）。
        frames_per_point = support.get("frames_per_point")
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
                # **残した数だけでなく、落とした数と理由も言う。**
                # 0 点のときは「再解析が要る」まで言う（`_empty_reason`）。
                "points_note": _points_note(
                    selection,
                    top_k=top_k,
                    empty_reason=(
                        ""
                        if n_points
                        else _empty_reason(unverifiable_old=unverifiable_old, recent=recent)
                    ),
                ),
                # 未検証のときは**何が足りないか**を言う。
                "cooccurrence_note": _cooccurrence_note(
                    verified=verified,
                    has_table=cooccurrence is not None,
                    missing=missing,
                    conflicts=conflicts,
                ),
                # **どれだけ共起したかも出す。** レビュー指摘: 同時出現が
                # 1/1,000 でも 500/1,000 でも同じ「2 必須点・確認済み」に
                # 見えていた。希少な配座と繰り返し出た配座を区別できるように、
                # 組み合わせの run 別共起率と支持する独立 run 数を併記する。
                #
                # **表が作れたなら、点の 1 つが記録に無くても数は出す。**
                # 測れた分を捨てない（オーナーの要求仕様）。記録に無かった点は
                # `missing_points` に名前で出すので、「照合して 0 フレーム」と
                # 「照合できていない」を機械が区別できる。
                "cooccurrence": _report_with_missing(
                    # **解析したフレームは `Occupancy` が持っている**ので、
                    # 記録とポーズをもう一度渡さない（数え直す経路を無くす）。
                    _cooccurrence_report(
                        cooccurrence,
                        chosen_points,
                        frames_per_point=frames_per_point,
                        coord_tolerance_a=coord_tolerance_a,
                    ),
                    missing,
                    [str(run) for run in (support.get("missing_runs") or ())],
                )
                if cooccurrence is not None
                else None,
            }
        )
    return written
