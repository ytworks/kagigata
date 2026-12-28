"""出力 CSV の**列そのもの**の型と、正直さ・文脈の列群。

`io/schema.py` から切り出した（1 モジュール 600 行の上限）。並びと全体の組み立ては
あちらが持つ。ここにあるのは「1 列とは何か」（`Column` / `_c`）と、
**順位付けに使っていない列** — この数字をどこまで信じてよいかを伝える列
（`HONESTY`）と、どの条件で出した結果かを示す列（`CONTEXT`）である。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final, Literal

from .vocabulary import SOURCE_MODES

DType = Literal["string", "int", "float", "bool", "json"]


def flag_names(value: object) -> list[str]:
    """内部表現と旧 CSV のセミコロン区切り、現行 CSV の JSON 配列を受ける。"""
    flags = value or []
    if isinstance(flags, str):
        if flags.lstrip().startswith("["):
            flags = json.loads(flags)
        else:
            flags = [mark.strip() for mark in flags.split(";") if mark.strip()]
    if not isinstance(flags, list) or not all(isinstance(mark, str) for mark in flags):
        raise ValueError("flags は文字列の配列が必要")
    return flags


@dataclass(frozen=True)
class Column:
    """出力 CSV の1列。"""

    name: str
    dtype: DType
    group: str
    description: str
    unit: str | None = None
    #: 人間が最初に見る列。`--format text` と要約表示はこれだけを見せる。
    core: bool = False
    #: 値が無いことがある列（低分子モードでの PPI 専用列など）。
    nullable: bool = False

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "dtype": self.dtype,
            "group": self.group,
            "description": self.description,
            "core": self.core,
            "nullable": self.nullable,
        }
        if self.unit:
            payload["unit"] = self.unit
        return payload


# --------------------------------------------------------------------------
# 語彙
# --------------------------------------------------------------------------
def _c(
    name: str,
    dtype: DType,
    group: str,
    description: str,
    unit: str | None = None,
    *,
    core: bool = False,
    nullable: bool = False,
) -> Column:
    return Column(name, dtype, group, description, unit, core, nullable)


# --------------------------------------------------------------------------
# 列（この並びが出力の並び）
# --------------------------------------------------------------------------

HONESTY: Final[tuple[Column, ...]] = (
    _c("protein_in_rigid_core", "bool", "honesty", "この残基が重ね合わせの剛直コアに入っているか"),
    _c(
        "protein_sidechain_rmsf",
        "float",
        "honesty",
        "タンパク質側側鎖のゆらぎ。大きいと位置が緩い",
        "Å",
    ),
    _c(
        "rebuilt_region",
        "bool",
        "honesty",
        "PDBFixer が再構築した領域に紐づくか。真なら観測値のように扱わない",
    ),
    _c(
        "ambiguous_protonation_nearby",
        "bool",
        "honesty",
        "近傍に滴定可能な残基があるか。**プロトン化の誤りは Donor と Acceptor を反転させる**",
        core=True,
    ),
    _c("n_frames_analyzed", "int", "honesty", "この行の統計に使ったフレーム数"),
    _c(
        "point_from_fdef",
        "bool",
        "honesty",
        "点の座標を fdef の定義（原子と重み）から出せたか。"
        "false の行は接触としては実在するが、**検索クエリには出さない** — "
        "kagiana は同じ fdef で候補分子のフィーチャを探すので、その族が fdef に"
        "無い化学（例: フェノキシドの NegIonizable）には原理的に当たらない",
    ),
    _c(
        "flags",
        "json",
        "honesty",
        "品質上の注意（文字列の JSON 配列）。印が無いときは []",
        nullable=True,
    ),
    _c("notes", "string", "honesty", "人間向けの但し書き", nullable=True),
    # **ポーズの挙動。測定であって判定ではない**（計画 §5）。棄却は無いので、
    # この値がいくつでも行は出る。読み手がこれを見て自分で重みを付ける。
    # どの列も「その行に寄与した run の最悪値」で、記録が無ければ空。
    _c(
        "ligand_rmsd_from_start_a",
        "float",
        "honesty",
        "**投入ポーズから**のリガンド重原子 RMSD（対称性補正済み）。"
        "基準が投入ポーズか最初の保存フレームかは `provenance.json` の "
        "`rmsd_reference` に出る。大きい行は「別の場所へ移った配座から出た点」である",
        "Å",
        nullable=True,
    ),
    _c(
        "ligand_rmsd_second_half_a",
        "float",
        "honesty",
        "後半 50% の平均リガンド重原子 RMSD（対称性補正済み）。"
        "`ligand_rmsd_from_start_a` と**別の量** — 投入ポーズの近くで暴れている "
        "run と、別の場所で静止している run を区別する",
        "Å",
        nullable=True,
    ),
    _c(
        "box_excursion_a",
        "float",
        "honesty",
        "リガンド重心がドッキングボックスの面から外へ出た距離。内側なら 0。"
        "ボックスを記録していない run では空",
        "Å",
        nullable=True,
    ),
    _c(
        "zero_contact_fraction",
        "float",
        "honesty",
        "相互作用が 1 件も出なかったフレームの割合。"
        "大きい行は「接触が切れている時間が長い軌道から出た点」である",
        nullable=True,
    ),
)

CONTEXT: Final[tuple[Column, ...]] = (
    _c(
        "source_mode",
        "string",
        "context",
        f"入力のモード。{'/'.join(SOURCE_MODES)}。**`snapshot` は MD を流していない** — "
        "統計の列は空で、主張できることは CSV ヘッダの但し書きに出る",
    ),
    _c("md_ns_per_run", "float", "context", "1 run あたりの MD の長さ", "ns"),
    _c("n_poses", "int", "context", "MD を流したポーズの数"),
    _c("n_replicas", "int", "context", "1 ポーズあたりのレプリカ数"),
    _c("reference_pdb", "string", "context", "座標系の基準にした入力 PDB"),
)

# --------------------------------------------------------------------------
# 投入構造 1 つのときだけ埋まる列
#
# **MD の行では空である。** どの列が何を名乗れるかの表は `io/single_frame.py`。
# 列を末尾に足すのは、既存の 110 列の位置を動かさないため（出力 CSV の列順は
# 公開している契約で、名前で凍結してある）。
# --------------------------------------------------------------------------
SNAPSHOT: Final[tuple[Column, ...]] = (
    _c(
        "snapshot_detected",
        "bool",
        "snapshot",
        "この接触が投入構造 1 つで presence のカットオフを満たしたか。"
        "**時間の情報ではない**（`occupancy` は空である）。候補の行の印"
        "（`alternative_point_definition` / `candidate_not_observed`）はこの列で決まる",
        core=True,
        nullable=True,
    ),
    _c(
        "snapshot_score",
        "float",
        "snapshot",
        "**幾何的完全性のヒューリスティック**（0-1）。重要度でも親和性でも占有率でも"
        "持続性でもない。**MD の run が出した `score` と同じ尺度で比べてはいけない** — "
        "入力も式も版定数も違う。別の受容体のスナップショットとも比べられない"
        "（`Q_burial` は受容体に固有）。式と重みは `snapshot_score_version` と "
        "`provenance.json` に記録",
        core=True,
        nullable=True,
    ),
    _c(
        "snapshot_score_profile",
        "string",
        "snapshot",
        "使った重み組の識別子（`snapshot.profile`）",
        nullable=True,
    ),
    _c(
        "snapshot_rank",
        "int",
        "snapshot",
        "kagiana のクエリが上位 K 点を埋める**選択順**。**重要度の順位ではない** — "
        "種をまたいだ順位付けは支持できない（`docs/protocol.md`）。これが要るのは "
        "`output.kagiana_top_k` が全順序を要求するためで、空だと上位 K が"
        "「CSV の先頭 K 行」に静かに変わる",
        nullable=True,
    ),
    _c(
        "snapshot_rank_within_type",
        "int",
        "snapshot",
        "同じ `interaction_type` の中での `snapshot_score` の順位。"
        "**種をまたぐ比較よりこちらが確か**",
        core=True,
        nullable=True,
    ),
    _c(
        "Q_geom",
        "float",
        "snapshot",
        "窓の中心度。presence と strict のカットオフの**間**で測った距離・角度の位置"
        "（0 = presence の端、1 = strict の中以上）。距離と角度の**弱い方**を採る。"
        "新しい閾値を 1 つも発明していない — 使うのは出荷済みの 2 セットだけ",
        nullable=True,
    ),
    _c(
        "Q_strict",
        "float",
        "snapshot",
        "strict のカットオフも満たした原子対の割合。**フレーム数ではなく原子対の数**で"
        "測るので 1 構造でも階調がある（`occupancy_strict` と `geom_quality` は"
        "フレームを単位にするので空になる）",
        nullable=True,
    ),
    _c(
        "Q_burial",
        "float",
        "snapshot",
        "相手残基を覆った面積を `snapshot.burial_saturate_a2` で飽和させた値。"
        "**絶対面積で測る** — 相対値は実測で順位を反転させた（元の露出が 6.4 Å² の"
        "残基が 1.0 になり、7 倍の面積を覆われた残基が 0.43 になった）",
        nullable=True,
    ),
    _c(
        "contact_buried_a2",
        "float",
        "snapshot",
        "相手残基の SASA のうちリガンドが覆った面積（`Q_burial` の素の値）。"
        "受容体のみと複合体の Shrake–Rupley の差",
        "A^2",
        nullable=True,
    ),
    _c(
        "n_pair_observations",
        "int",
        "snapshot",
        "この接触を支えた原子対の観測数（`count=True` で全組み合わせが残る）。"
        "`Q_strict` の素の分母。**スコアには入らない** — 線形に入れると、環の疎水"
        "接触（1 フレームで最大 12 対）が常に H 結合（1 対）に勝つ",
        nullable=True,
    ),
)
