"""投入構造 1 つの成果物が、測っていない数値を出さないこと。

**1 フレームでも計算は通る。問題はどれも最良の値が出ることである。** 実測
（クランビン ＋ ベンザミジンのスナップショット 48 行、潰す処理を入れる前）:

| 列 | 出ていた値 | それが意味すること |
|---|---|---|
| `occupancy_ci95_lo` | 0.05 | ベルヌーイ試行 1 回の厳密下限 |
| `ci_method` | `exact_bound` | Clopper–Pearson を計算したと読める文字列 |
| `reproducibility` | 1.0 | 1 回の観測から得た再現性の**最大値** |
| `S_prec` | 1.0 | `rmsf = 0` から出る位置精度の**最大値** |
| `mean_lifetime_ns` | 0.01 | 走っていない MD の保存間隔から作られた数 |
| `localized` | true | 多峰性を検めずに「単一点でよい」と言う |
| `ligand_rmsd_from_start_a` | 0.0 | 「ポーズは動かなかった」と読める |
| `tier` | supporting | 上の 0.05 が門を通した結果（全行一様） |

放っておくと**スナップショットの行が MD の行より良く見える**。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, ClassVar

import pytest

from kagigata.analysis.snapshot import (
    DETECTED_COLUMN,
    MD_ONLY_FLAGS,
    redact_row,
    strip_md_flags,
    was_detected,
)
from kagigata.exports.csv_out import write_csv
from kagigata.io.claims import CLAIMS, SNAPSHOT_CLAIMS
from kagigata.io.schema import COLUMN_NAMES
from kagigata.io.single_frame import BLANK, MEASURED, REDEFINED, classify
from kagigata.io.vocabulary import SNAPSHOT_MODE

#: 1 フレームが実際に出していた値。**修正前の実測そのもの。**
DEGENERATE: dict[str, str] = {
    "tier": "supporting",
    "rank": "1",
    "rank_within_type": "1",
    "rank_occupancy_only": "1",
    "score": "0.6",
    "score_profile": "default",
    "occupancy": "1.0",
    "occupancy_strict": "1.0",
    "occupancy_ci95_lo": "0.05",
    "occupancy_ci95_hi": "1.0",
    "n_eff": "1.0",
    "tau_int_ns": "0.0",
    "reproducibility": "1.0",
    "reproducibility_basis": "runs",
    "n_runs_observed": "1",
    "n_runs_analysed": "1",
    "n_time_blocks": "1.0",
    "ci_basis": "zero_failure_exact",
    "ci_method": "exact_bound",
    "n_events": "1",
    "n_events_raw": "1",
    "mean_lifetime_ns": "0.01",
    "lifetime_is_lower_bound": "True",
    "lifetime_horizon_ns": "0.01",
    "censored_fraction": "1.0",
    "occupancy_first_half": "0.0",
    "occupancy_second_half": "0.0",
    "geom_quality": "1.0",
    "r68": "0.0",
    "r90": "0.0",
    "rmsf": "0.0",
    "localized": "True",
    "subsite_occupancy": "1.0",
    "pocket_state_id": "state_0",
    "n_pocket_states_observed": "1",
    "frame_verdict": "GREEN",
    "local_frame_rmsd": "0.0",
    "protein_in_rigid_core": "True",
    "protein_sidechain_rmsf": "0.0",
    "ligand_rmsd_from_start_a": "0.0",
    "ligand_rmsd_second_half_a": "0.0",
    "box_excursion_a": "0.0",
    "zero_contact_fraction": "0.0",
    "md_ns_per_run": "100.0",
    "n_replicas": "1",
    "S_occ": "1.0",
    "S_rep": "1.0",
    "S_pers": "0.0001",
    "S_geom": "1.0",
    "S_prec": "1.0",
}

#: 1 構造でも本当に測れる値。**潰しすぎていないことを見るために使う。**
MEASURABLE: dict[str, str] = {
    "ID": "sm1",
    "interaction_id": "ARG17-Hydrophobic-c0-s0",
    "protein_chain": "A",
    "protein_resseq": "17",
    "protein_resname": "ARG",
    "protein_atoms": "CB;CG",
    "interaction_type": "Hydrophobic",
    "pharmacophore_type": "LumpedHydrophobe",
    "point_atoms": "C4+C5+C6",
    "point_from_fdef": "True",
    "x": "11.7597",
    "y": "9.1",
    "z": "7.2",
    "coord_frame": "input_pdb",
    "direction_x": "0.1",
    "dir_kind": "none",
    "mean_distance_a": "3.99611",
    "ambiguous_protonation_nearby": "False",
    "rebuilt_region": "False",
    "n_frames_analyzed": "1",
    "binding_mode_id": "pose_0",
    "subsite_index": "0",
    "n_subsites": "1",
    "n_poses": "1",
    "reference_pdb": "tests/data/receptor.pdb",
}


def snapshot_row(**overrides: Any) -> dict[str, Any]:
    """スナップショットの 1 行（潰す前の状態）。"""
    row = dict.fromkeys(COLUMN_NAMES, "")
    row.update(DEGENERATE)
    row.update(MEASURABLE)
    row["source_mode"] = SNAPSHOT_MODE
    row.update(overrides)
    return row


def md_row(**overrides: Any) -> dict[str, Any]:
    row = snapshot_row(**overrides)
    row["source_mode"] = "ppi"
    return row


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader([line for line in handle if not line.startswith("#")]))


# --------------------------------------------------------------------------
# 分類そのもの
# --------------------------------------------------------------------------
def test_every_column_is_classified_exactly_once() -> None:
    """**3 つの分類が列を分割すること。** 重なりも漏れもない。"""
    names = set(COLUMN_NAMES)
    assert MEASURED | set(REDEFINED) | BLANK == names
    assert not MEASURED & set(REDEFINED)
    assert not MEASURED & BLANK
    assert not set(REDEFINED) & BLANK


def test_the_counts_are_frozen() -> None:
    """**件数を固定する。** 1 つ動かすには判断が要る。

    列を足した人は `MEASURED` か `REDEFINED` に入れるか、`blank` に落ちることを
    選ぶかを決めなければならない。**既定が `blank`** なので、判断を忘れた列は
    未獲得の数値を漏らすのではなく消える（倒れる方向を固定してある）。
    """
    assert (len(MEASURED), len(REDEFINED), len(BLANK)) == (47, 13, 60)
    assert len(COLUMN_NAMES) == 120


def test_a_new_column_defaults_to_blank() -> None:
    """宣言に無い名前は `blank`。"""
    assert classify("まだ無い列") == "blank"


def test_every_redefined_column_says_what_changed() -> None:
    """**意味が変わる列は、何に変わったかを書く。** 空の説明を許さない。"""
    for name, reason in REDEFINED.items():
        assert reason.strip(), name


# --------------------------------------------------------------------------
# 潰す
# --------------------------------------------------------------------------
def test_no_snapshot_row_carries_a_tier_or_a_score() -> None:
    row = snapshot_row()
    redact_row(row)
    for name in ("tier", "score", "score_profile", "S_occ", "S_rep", "S_pers", "S_geom", "S_prec"):
        assert row[name] == "", name


def test_no_snapshot_row_carries_a_confidence_interval() -> None:
    """**0.05 の下限を 1 度も出さない。** ベルヌーイ試行 1 回の統計量である。"""
    row = snapshot_row()
    redact_row(row)
    for name in (
        "occupancy",
        "occupancy_strict",
        "occupancy_ci95_lo",
        "occupancy_ci95_hi",
        "n_eff",
        "tau_int_ns",
        "ci_basis",
        "ci_method",
        "n_time_blocks",
    ):
        assert row[name] == "", name


def test_no_snapshot_row_carries_a_lifetime_or_a_reproducibility() -> None:
    row = snapshot_row()
    redact_row(row)
    for name in (
        "mean_lifetime_ns",
        "median_lifetime_ns",
        "lifetime_is_lower_bound",
        "lifetime_horizon_ns",
        "censored_fraction",
        "n_events",
        "n_events_raw",
        "reproducibility",
        "reproducibility_basis",
        "n_runs_observed",
        "n_runs_analysed",
    ):
        assert row[name] == "", name


def test_no_snapshot_row_claims_the_pose_did_not_move() -> None:
    """**最も危険な漏れ。** 0.0 は「動かなかった」ではなく「動く機会が無かった」。"""
    row = snapshot_row()
    redact_row(row)
    assert row["ligand_rmsd_from_start_a"] == ""
    assert row["ligand_rmsd_second_half_a"] == ""


def test_no_snapshot_row_claims_a_recovered_coordinate_frame() -> None:
    """**重ね合わせをしていないので GREEN は何も検めていないものへの合格証。**

    `0.0000` は算術的には真で認識的には空（偽の精度）。どちらも出さない。
    """
    row = snapshot_row()
    redact_row(row)
    assert row["frame_verdict"] == ""
    assert row["local_frame_rmsd"] == ""


def test_no_snapshot_row_claims_it_checked_for_multiple_modes() -> None:
    """`localized=true` は「検めた」を含意する。1 点では検査が走らない。"""
    row = snapshot_row()
    redact_row(row)
    assert row["localized"] == ""
    assert row["n_subsites"] == "1", "1 は「分けるものが無かった」として残す"


def test_redaction_blanks_every_column_the_schema_says_to_blank() -> None:
    """**宣言から回す。** 手で並べた一覧だと、足した列が漏れる。"""
    row = snapshot_row()
    redact_row(row)
    filled = [name for name in BLANK if str(row.get(name, "")).strip()]
    assert filled == [], filled


def test_redaction_keeps_every_measured_column() -> None:
    """**潰しすぎを捕まえる。** 空にするのは測っていない列だけである。"""
    row = snapshot_row()
    redact_row(row)
    for name, value in MEASURABLE.items():
        assert str(row[name]).strip() == value, name


def test_redaction_is_idempotent() -> None:
    """**2 つの入口があるので、何度呼んでも同じ結果になること。**"""
    once = snapshot_row()
    redact_row(once)
    twice = dict(once)
    redact_row(twice)
    assert twice == once


def test_redaction_leaves_md_rows_alone() -> None:
    """**MD の行は 1 つも触らない。** だから既存の数値が動かない。"""
    row = md_row()
    before = dict(row)
    redact_row(row)
    assert row == before


# --------------------------------------------------------------------------
# 検出の事実
# --------------------------------------------------------------------------
def test_detection_survives_the_redaction() -> None:
    """**空にする前に取り出すこと。** 順序を逆にすると全行 `False` になる（実測）。"""
    observed = snapshot_row(occupancy="1.0")
    redact_row(observed)
    assert observed[DETECTED_COLUMN] is True

    unobserved = snapshot_row(occupancy="0.0")
    redact_row(unobserved)
    assert unobserved[DETECTED_COLUMN] is False


def test_the_candidate_mark_does_not_read_a_blanked_occupancy() -> None:
    """**候補の印が占有率を直に読むと、検索クエリから実在の候補が消える。**

    `query_points._unusable_reason` が `candidate_not_observed` の行を落とすので、
    全候補が未観測の印を付けられると実在の候補まで落ちる。
    """
    row = snapshot_row(occupancy="1.0")
    redact_row(row)
    assert row["occupancy"] == ""
    # 潰したあとでも「観測された」と答えること。
    assert was_detected(row) is True


@pytest.mark.parametrize("flag", sorted(MD_ONLY_FLAGS))
def test_md_only_flags_are_stripped(flag: str) -> None:
    """**空にした列について主張する印を残さない。**

    `lifetime_mostly_censored` は 1 フレームでは**全行に必ず付く**（1 つの
    エピソードが最初と最後のフレームに触るので定義上すべて打ち切り）。
    """
    row = snapshot_row(flags=f"{flag};alternative_point_definition")
    redact_row(row)
    assert row["flags"] == "alternative_point_definition"


def test_stripping_flags_keeps_the_order_and_the_rest() -> None:
    assert strip_md_flags("a;lifetime_mostly_censored;b") == "a;b"
    assert strip_md_flags("") == ""
    assert strip_md_flags(None) == ""


# --------------------------------------------------------------------------
# 但し書きと版の行
# --------------------------------------------------------------------------
def test_a_snapshot_csv_carries_the_snapshot_claims(tmp_path: Path) -> None:
    """**MD の但し書きを載せない。** あの最初の節は文字通り嘘になる。"""
    row = snapshot_row()
    redact_row(row)
    path = write_csv(tmp_path / "out.csv", [row])
    text = path.read_text(encoding="utf-8")

    assert SNAPSHOT_CLAIMS[:40] in text.replace("\n# ", "").replace("# ", "")
    assert "シミュレーション中でその接触がどれだけ持続的" not in text


def test_an_md_csv_still_carries_the_md_claims(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "out.csv", [md_row()])
    text = path.read_text(encoding="utf-8").replace("\n# ", "").replace("# ", "")

    assert CLAIMS[:40] in text
    assert SNAPSHOT_CLAIMS[:40] not in text


def test_a_snapshot_header_names_the_mode_and_drops_the_ranking_version(
    tmp_path: Path,
) -> None:
    """**`score` が空のファイルに `ranking_version` を書かない。**

    書くと「この順位付けの版を当てた」と主張することになる。`analysis_version` は
    残す（検出と帰属のコードは実際に使っている）。
    """
    row = snapshot_row()
    redact_row(row)
    path = write_csv(tmp_path / "out.csv", [row])
    header = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#")
    ]
    version_line = next(line for line in header if "analysis_version" in line)

    assert "mode=snapshot" in version_line
    assert "ranking_version" not in version_line


def test_an_md_header_keeps_the_ranking_version(tmp_path: Path) -> None:
    path = write_csv(tmp_path / "out.csv", [md_row()])
    header = [
        line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#")
    ]
    version_line = next(line for line in header if "analysis_version" in line)

    assert "ranking_version" in version_line
    assert "mode=snapshot" not in version_line


def test_mixing_snapshot_and_md_rows_is_refused(tmp_path: Path) -> None:
    """**どちらの但し書きを載せても片方について嘘になる。**"""
    with pytest.raises(ValueError, match="混ぜられない"):
        write_csv(tmp_path / "out.csv", [snapshot_row(), md_row()])


def test_a_snapshot_csv_never_contains_the_statistics_vocabulary(tmp_path: Path) -> None:
    """**ファイル全体の文字列検査。** 予期しない経路からの漏れを捕まえるのはこれ。

    列ごとの検査は「その列を見ている」ことが前提だが、こちらは**どこから漏れても**
    捕まる。`0.05` は信頼区間の下限、`exact_bound` は Clopper–Pearson を計算した
    と読める文字列、`supporting` はティアである。
    """
    row = snapshot_row()
    redact_row(row)
    body = "\n".join(
        line
        for line in write_csv(tmp_path / "out.csv", [row]).read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    )
    # ヘッダ行（列名）は残るので、値の行だけを見る。
    values = body.splitlines()[1]

    for leaked in ("exact_bound", "zero_failure_exact", "supporting", "marginal", "0.05", "GREEN"):
        assert leaked not in values, leaked


def test_the_snapshot_row_still_has_its_coordinates(tmp_path: Path) -> None:
    """**座標は主成果物である。** 潰す処理がここを消したら意味が無い。"""
    row = snapshot_row()
    redact_row(row)
    written = read_rows(write_csv(tmp_path / "out.csv", [row]))[0]

    assert written["x"] == "11.7597"
    assert written["coord_frame"] == "input_pdb"
    assert written["pharmacophore_type"] == "LumpedHydrophobe"
    assert written["point_atoms"] == "C4+C5+C6"
    assert written["snapshot_detected"] == "True"


# --------------------------------------------------------------------------
# 絵が嘘をつかないこと
#
# **2 件は空ページになる破損だった**（実測）。絵は数値より強く信じられるので、
# 何が測定で何が骨組みかを間違えると最も高くつく（`docs/protocol.md` §7）。
# --------------------------------------------------------------------------
def _viewer_data(
    rows: list[dict[str, Any]],
    tmp_path: Path,
    mode: str,
    *,
    coord_tolerance_a: float | None = None,
) -> dict[str, Any]:
    from kagigata.exports.viewer_html import build_data

    reference = tmp_path / "ref.pdb"
    reference.write_text(
        "ATOM      1  N   ALA A   1      11.000   9.000   7.000  1.00  0.00           N\nEND\n",
        encoding="utf-8",
    )
    return build_data(
        rows,
        reference_pdb=reference,
        ligand_sdfs={},
        source_mode=mode,
        row_id="r1",
        analysis_version="42",
        coord_tolerance_a=coord_tolerance_a,
    )


# --------------------------------------------------------------------------
# 宣言した許容半径が絵に届くこと（レビュー指摘 [P2]）
# --------------------------------------------------------------------------
def test_the_declared_radius_comes_from_the_setting(tmp_path: Path) -> None:
    """**`snapshot.coord_tolerance_a` が絵に届くこと。**

    レビュー指摘 [P2]: 設定を 3.0 にしても球は既定の 1.5 Å のままだった。
    **効かない設定は、効くと読まれるぶん無いより悪い。**
    """
    from kagigata.exports.pymol_out import write_pymol

    row = snapshot_row()
    data = _viewer_data([row], tmp_path, SNAPSHOT_MODE, coord_tolerance_a=3.0)
    assert data["default_radius_a"] == 3.0

    path = write_pymol(
        tmp_path / "p.pml", [row], "ref.pdb", single_frame=True, coord_tolerance_a=3.0
    )
    text = path.read_text(encoding="utf-8")
    assert "宣言値 3.0 Å" in text, "見出しが設定と違う半径を名乗っている"
    assert "1.5" not in text.split("pseudoatom")[0], "既定値が見出しに残っている"


def test_the_declared_radius_falls_back_to_the_default(tmp_path: Path) -> None:
    """渡されなければこのモジュールの既定（対照）。

    **現在の既定で埋めてはいけない場所がある** — `report` は設定を持たない
    古い run では `None` を渡すので、受け手側が既定を決める。
    """
    from kagigata.exports.cooccurrence import DEFAULT_COORD_TOLERANCE_A

    data = _viewer_data([snapshot_row()], tmp_path, SNAPSHOT_MODE)
    assert data["default_radius_a"] == DEFAULT_COORD_TOLERANCE_A


def test_md_keeps_its_own_radius(tmp_path: Path) -> None:
    """**MD の絵は変わらない。** あちらは `r68` を測っているので宣言値を使わない。"""
    data = _viewer_data([md_row()], tmp_path, "ppi", coord_tolerance_a=3.0)
    assert data["default_radius_a"] == 0.5


def test_the_viewer_shows_every_point_when_there_is_no_tier(tmp_path: Path) -> None:
    """**本命の退行。** ティアが空だと全点が濾されて空ページになっていた。

    JS の濾過をここで再現する: `point.tier` が空なら濾さない、
    `point.occupancy` が `null` なら濾さない。
    """
    row = snapshot_row()
    redact_row(row)
    data = _viewer_data([row], tmp_path, SNAPSHOT_MODE)

    points = data["points"]
    assert len(points) == 1
    point = points[0]
    assert point["tier"] == "", "ティアは空のまま（偽のティアを作らない）"
    assert point["occupancy"] is None, "占有率は null（0 ではない）"
    # 濾過の規則（`viewer_assets.JS`）をそのまま当てる。
    assert not point["tier"] or point["tier"] in ("core", "supporting", "marginal")
    assert point["occupancy"] is None or point["occupancy"] > 0


def test_the_viewer_filter_does_not_drop_unmeasured_values() -> None:
    """**JS の規則そのものを固定する。** 空のティアと `null` の占有率で濾さない。"""
    from kagigata.exports import viewer_assets

    js = viewer_assets.JS
    assert "if (point.tier && tiers.indexOf(point.tier) < 0)" in js, (
        "空のティアで濾すと、投入構造 1 つの成果物が空ページになる"
    )
    assert "if (point.occupancy !== null) {" in js, "null を 0 に畳むと点が隠れる"


def test_the_viewer_does_not_claim_a_verdict_for_a_snapshot(tmp_path: Path) -> None:
    """**`UNKNOWN` を出さない。** あの注記は循環する（「空の列を見ろ」と言う）。"""
    row = snapshot_row()
    redact_row(row)
    data = _viewer_data([row], tmp_path, SNAPSHOT_MODE)

    assert data["frame_verdict"] == "SINGLE_FRAME"
    assert data["local_frame_rmsd"] is None
    assert "local_frame_rmsd 列を見ること" not in data["verdict_note"]
    assert "重ね合わせをしていない" in data["verdict_note"]
    # **GREEN を名乗らないこと。** 本文は「0 でも GREEN でもない」と否定するので、
    # 文字列の有無ではなく**主張しているか**を見る。
    assert "GREEN でもない" in data["verdict_note"]
    assert "frame_verdict は GREEN" not in data["verdict_note"]


def test_the_viewer_carries_the_snapshot_claims_and_the_declared_radius(
    tmp_path: Path,
) -> None:
    row = snapshot_row()
    redact_row(row)
    data = _viewer_data([row], tmp_path, SNAPSHOT_MODE)

    assert data["claims"] == SNAPSHOT_CLAIMS
    assert data["ranking_version"] == "なし", "順位を出していないのに版を名乗らない"
    assert data["default_radius_a"] == 1.5, "点群が無いので検索クエリの宣言値で描く"


def test_the_viewer_keeps_its_md_behaviour(tmp_path: Path) -> None:
    """**MD の成果物では何も変わらない。**"""
    data = _viewer_data([md_row()], tmp_path, "ppi")

    assert data["frame_verdict"] == "GREEN"
    assert data["claims"] == CLAIMS
    assert data["default_radius_a"] == 0.5
    assert data["points"][0]["tier"] == "supporting"


def test_localized_is_three_valued(tmp_path: Path) -> None:
    """**空は「検めていない」。** `False` に畳むと全点が小さく薄く描かれる。"""
    blank = snapshot_row()
    redact_row(blank)
    assert _viewer_data([blank], tmp_path, SNAPSHOT_MODE)["points"][0]["localized"] is None

    spread = md_row(localized="False")
    assert _viewer_data([spread], tmp_path, "ppi")["points"][0]["localized"] is False


def test_the_pymol_script_gives_every_point_its_own_name(tmp_path: Path) -> None:
    """**実測した欠陥。** 順位が空だと名前が衝突し、48 点が数個に潰れた。

    PyMOL は同名の疑似原子を上書きするので、絵から点が消える。
    """
    from kagigata.exports.pymol_out import write_pymol

    rows = []
    for index in range(4):
        row = snapshot_row(x=str(10.0 + index), protein_resname="ARG", protein_resseq="17")
        redact_row(row)
        rows.append(row)
    text = write_pymol(tmp_path / "out.pml", rows, "ref.pdb", single_frame=True).read_text(
        encoding="utf-8"
    )

    names = [
        line.split(",")[0].removeprefix("pseudoatom ").strip()
        for line in text.splitlines()
        if line.startswith("pseudoatom ") and "_dir" not in line
    ]
    assert len(names) == len(set(names)) == 4, names


def test_the_pymol_script_does_not_draw_everything_as_marginal(tmp_path: Path) -> None:
    """**絵が「ここには core が無い」と言ってはいけない。**

    ティアが空のとき `transparency_of` の既定は `marginal` 相当（0.7）なので、
    全点がいちばん弱い段の符号化で描かれていた。
    """
    from kagigata.exports.colours import TRANSPARENCY
    from kagigata.exports.pymol_out import write_pymol

    row = snapshot_row()
    redact_row(row)
    text = write_pymol(tmp_path / "out.pml", [row], "ref.pdb", single_frame=True).read_text(
        encoding="utf-8"
    )

    assert f"sphere_transparency, {TRANSPARENCY['marginal']}," not in text
    assert "group tier_," not in text, "`tier_` という名前の群を作らない"
    assert "group pharmacophores," in text
    # 半径は宣言値（0.5 の予備値ではない）。
    assert "sphere_scale, 1.500," in text
    assert "半径は測定ではない" in text


def test_the_pymol_header_still_describes_the_md_encoding(tmp_path: Path) -> None:
    from kagigata.exports.pymol_out import write_pymol

    text = write_pymol(tmp_path / "out.pml", [md_row()], "ref.pdb").read_text(encoding="utf-8")

    assert "球の半径は r68" in text
    assert "半径は測定ではない" not in text


def test_the_viewer_table_does_not_show_columns_it_cannot_fill() -> None:
    """**空の列を表に出さない。** 4 列が空欄の表は壊れて見える。

    投入構造 1 つでは占有率・寿命・ティア・`r68` がすべて空なので、測った列
    （幾何スコア・strict 充足・覆った面積）に差し替える。**新しい測定は増やさない** —
    どちらの並びも `DATA.points` に既に在る鍵だけを使う。
    """
    from kagigata.exports import viewer_assets

    js = viewer_assets.JS
    assert "var COLUMNS = DATA.single_frame ? SNAPSHOT_COLUMNS : MD_COLUMNS;" in js
    # MD の並びは変えない。
    for title in ("占有率", "寿命 (ns)", "ティア"):
        assert title in js, title
    # スナップショットの並びは測った列を出す。
    for title in ("幾何スコア", "strict 充足", "覆った面積"):
        assert title in js, title


def test_the_viewer_point_carries_the_measured_columns(tmp_path: Path) -> None:
    """表に出す値が点に入っていること（`DATA_KEYS` の双方向照合と同じ趣旨）。"""
    row = snapshot_row(snapshot_score="0.7", Q_strict="1.0", contact_buried_a2="6.8")
    redact_row(row)
    point = _viewer_data([row], tmp_path, SNAPSHOT_MODE)["points"][0]

    assert point["score"] == 0.7
    assert point["strict"] == 1.0
    assert point["buried"] == 6.8


def test_the_viewer_rank_falls_back_to_the_selection_order(tmp_path: Path) -> None:
    """**`rank` が空なら `snapshot_rank`。** 0 のまま並べると表の既定が崩れる。"""
    row = snapshot_row(snapshot_rank="3")
    redact_row(row)
    assert row["rank"] == ""
    assert _viewer_data([row], tmp_path, SNAPSHOT_MODE)["points"][0]["rank"] == 3


def test_a_single_observation_has_no_spread(tmp_path: Path) -> None:
    """**観測が 1 つなら `sd_distance_a` を出さない。**

    原子対の組み合わせの標準偏差なので、観測が 1 つだと必ず 0.0 になる。あれは
    「ばらつきが無い」ではなく「ばらつきを測る 2 点目が無い」である
    （`sigma_within_run` が 1 点では空になるのと同じ理屈）。
    実測で 48 行のうち 8 行が 0.0 を出していた。
    """
    from kagigata.analysis.snapshot import finalise
    from kagigata.config.schema import Config

    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]

    class _Cluster:
        subsites: ClassVar[list[Any]] = []

    class _Record:
        strict = True
        distance_a = 4.0
        angle_deg = float("nan")

    class _Group:
        interaction = "Hydrophobic"
        records: ClassVar[list[Any]] = [_Record()]

    class _Item:
        group = _Group()
        cluster = _Cluster()

    row = snapshot_row(sd_distance_a="0.0", sd_angle_deg="0.0")
    finalise([row], [_Item()], config=config)

    assert row["n_pair_observations"] == 1
    assert row["sd_distance_a"] == "", "1 観測で「ばらつき 0」を出してはいけない"
    assert row["sd_angle_deg"] == ""


def test_two_observations_keep_their_spread(tmp_path: Path) -> None:
    """**逆向きも守る。** 2 つ以上あれば測った値である。"""
    from kagigata.analysis.snapshot import finalise
    from kagigata.config.schema import Config

    class _Cluster:
        subsites: ClassVar[list[Any]] = []

    class _Record:
        strict = True
        distance_a = 4.0
        angle_deg = float("nan")

    class _Group:
        interaction = "Hydrophobic"
        records: ClassVar[list[Any]] = [_Record(), _Record()]

    class _Item:
        group = _Group()
        cluster = _Cluster()

    row = snapshot_row(sd_distance_a="0.2")
    finalise([row], [_Item()], config=Config(resources={"gpu_ids": "6,7"}))  # type: ignore[arg-type]

    assert row["n_pair_observations"] == 2
    assert row["sd_distance_a"] == "0.2"


# --------------------------------------------------------------------------
# 来歴がモードごとの主張を書くこと（レビュー指摘 [P2]）
# --------------------------------------------------------------------------
def test_the_provenance_picks_the_formula_by_mode() -> None:
    """**MD と投入構造 1 つで別の式・別のクレーム・別の版を書く。**

    出力 CSV のヘッダ・`schema output-csv`・来歴の 3 箇所に同じ区別を置く
    という設計なのに、来歴だけがモードを見ていなかった。
    """
    from kagigata.config.schema import Config
    from kagigata.exports.sidecar import build_provenance
    from kagigata.io.schema import RANKING_VERSION

    config = Config(resources={"gpu_ids": "6,7"})  # type: ignore[arg-type]
    common: dict[str, Any] = {
        "inputs": {},
        "versions": {},
        "seeds": {},
        "gpu_uuids": [],
    }

    snapshot = build_provenance(config, mode=SNAPSHOT_MODE, **common)
    assert "ranking_version" not in snapshot
    assert snapshot["snapshot_score_version"]
    assert "Q_geom" in snapshot["score_formula"]["expression"]
    assert "投入した 1 つの構造" in snapshot["claims"]

    md = build_provenance(config, mode="ppi", **common)
    assert md["ranking_version"] == RANKING_VERSION
    assert "snapshot_score_version" not in md
    assert "occupancy" in md["score_formula"]["expression"]
    assert "シミュレーション中" in md["claims"]
    # **MD の来歴は 1 文字も変わらない。** 事前重みの注記まで含めて同じ。
    assert md["score_formula"]["interaction_prior"] == config.ranking.interaction_prior
    assert set(md["score_formula"]["weights"]) == {
        "w_occupancy",
        "w_reproducibility",
        "w_persistence",
        "w_geometry",
        "w_precision",
    }


# --------------------------------------------------------------------------
# 宣言した許容半径が**検索クエリの共起判定**にも届くこと（レビュー指摘 2 巡目）
# --------------------------------------------------------------------------
def test_the_declared_radius_reaches_the_query_assignment() -> None:
    """**絵に届けるだけでは足りない。**

    レビュー指摘 2 巡目 [P2]: HTML と PyMOL には 3.0 Å が届くのに、検索クエリの
    共起判定は 1.5 Å のままだった。`attribution.Place.radius` が
    `_tolerance_of(rows[0])` を既定で呼んでいて、**そこが記録の割り当てを
    決めている**（`frames_per_point`）。

    ここでは記録を点から **2.0 Å** 離して置く（`r68` は空。投入構造 1 つの形）:

    - 1.5 Å では届かないので共起 0
    - 3.0 Å では届くので共起 1

    どちらも同じになるなら、設定が割り当てに効いていない。
    """
    from kagigata.exports.kagiana_query import cooccurrence_from_records, select_points

    def row(rank: int, interaction: str, feature: str, x: float) -> dict[str, Any]:
        return {
            "rank": rank,
            "snapshot_rank": rank,
            "pharmacophore_type": "Donor" if interaction == "HBDonor" else "Acceptor",
            "point_from_fdef": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
            # **空にする。** 投入構造 1 つでは点群が無いので `r68` は出ない。
            # ここが空であることが、宣言半径が使われる条件そのものである。
            "r68": "",
            "protein_resseq": 189 if interaction == "HBDonor" else 220,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "frame_verdict": "",
            "localized": "",
            "source_mode": SNAPSHOT_MODE,
        }

    def record(interaction: str, feature: str, x: float) -> dict[str, Any]:
        return {
            "run_id": "rep0",
            "frame": 0,
            "binding_mode_id": "pose_0",
            "protein_resseq": 189 if interaction == "HBDonor" else 220,
            "interaction_type": interaction,
            "ligand_feature_id": feature,
            "present": True,
            "x": x,
            "y": 0.0,
            "z": 0.0,
        }

    rows = [row(1, "HBDonor", "c0", 0.0), row(2, "HBAcceptor", "c1", 10.0)]
    # **片方の記録を 2.0 Å 動かす。** 1.5 Å の外、3.0 Å の内。
    records = [record("HBDonor", "c0", 2.0), record("HBAcceptor", "c1", 10.0)]
    cooccurrence = cooccurrence_from_records(records)

    counted = {}
    for tolerance in (1.5, 3.0):
        report: dict[str, Any] = {}
        select_points(
            rows,
            top_k=4,
            cooccurrence=cooccurrence,
            report=report,
            coord_tolerance_a=tolerance,
        )
        counted[tolerance] = report["cooccurrence_support"]["n_frames_all_points"]

    assert counted[1.5] == 0, f"1.5 Å で 2.0 Å 離れた記録を拾っている（{counted}）"
    assert counted[3.0] == 1, f"3.0 Å を指定しても割り当てに届いていない（{counted}）"


def test_the_declared_radius_does_not_reach_md_rows(tmp_path: Path) -> None:
    """**snapshot 専用の半径を MD の行に渡さない**（レビュー指摘 3 巡目 [P2]）。

    `snapshot.coord_tolerance_a` は「点群が無いので `r68` が空」という前提の
    ための値である。MD の行にも渡していたので、**`r68` と `r90` がどちらも 0 の
    MD の点がこの値を採り**、MD の設定と軌道が同じでも共起判定が変わり得た
    （実測: 5-HT1B–エルゴタミンの 1 フレームで、1.5 Å なら 4 点共起 1/1、
    0.00001 Å なら同じ 4 点で 0/1）。共有の設定ファイルに書いた snapshot の
    項目が MD の結果に入ってはいけない。

    `_tolerance_of` の既定への後退が MD の以前の挙動である。
    """
    from kagigata.exports.cooccurrence import DEFAULT_COORD_TOLERANCE_A, _tolerance_of

    # `r68` も `r90` も 0 の MD の行（実在する。測ったが広がりが無かった点）。
    md = {"r68": "0.0", "r90": "0.0"}

    # snapshot では宣言値を使う。
    assert _tolerance_of(md, 3.0) == 3.0
    # MD では渡さない（`None`）ので、このモジュールの既定に後退する。
    assert _tolerance_of(md, None) == DEFAULT_COORD_TOLERANCE_A

    # ビューアも同じ分かれ方をする（MD は測った半径の予備値 0.5）。
    assert (
        _viewer_data([md_row()], tmp_path, "ppi", coord_tolerance_a=3.0)["default_radius_a"] == 0.5
    )


def test_report_does_not_hand_the_snapshot_radius_to_an_md_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """**配線まで検める。** `_tolerance_of` は前から既定を持つので、問題は
    「誰が値を渡すか」だった（レビュー指摘 3 巡目 [P2]）。

    `report --query` が MD の行にも `config.snapshot.coord_tolerance_a` を
    渡していた。渡す側を捕まえて、MD の行では `None` になることを固定する。
    """
    from kagigata import jsonio
    from kagigata.runner import postrun

    captured: dict[str, Any] = {}

    def spy(*_args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        captured["seen"] = kwargs.get("coord_tolerance_a")
        return []

    def write_run(mode: str) -> Path:
        root = tmp_path / mode
        exports = root / "rows" / "r1" / "exports"
        exports.mkdir(parents=True)
        (root / "resolved_config.yaml").write_text(
            "snapshot:\n  coord_tolerance_a: 3.0\n", encoding="utf-8"
        )
        with (exports / "pharmacophores.csv").open("w", newline="", encoding="utf-8") as handle:
            handle.write(f"# kagigata pharmacophores.csv\n# analysis_version=1 mode={mode}\n")
            csv.DictWriter(handle, fieldnames=list(COLUMN_NAMES)).writeheader()
        return root

    original = postrun.write_queries_per_mode
    postrun.write_queries_per_mode = spy  # type: ignore[assignment]
    try:
        for mode, expected in ((SNAPSHOT_MODE, 3.0), ("ppi", None)):
            captured.clear()
            jsonio.reset_for_tests()
            postrun.report(write_run(mode), query=True)
            capsys.readouterr()
            assert captured["seen"] == expected, (
                f"mode={mode} に渡した半径が {captured['seen']}（期待 {expected}）"
            )
    finally:
        postrun.write_queries_per_mode = original  # type: ignore[assignment]
