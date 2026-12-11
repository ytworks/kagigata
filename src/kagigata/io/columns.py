"""出力 CSV の**列そのもの**の型と、正直さ・文脈の列群。

`io/schema.py` から切り出した（1 モジュール 600 行の上限）。並びと全体の組み立ては
あちらが持つ。ここにあるのは「1 列とは何か」（`Column` / `_c`）と、
**順位付けに使っていない列** — この数字をどこまで信じてよいかを伝える列
（`HONESTY`）と、どの条件で出した結果かを示す列（`CONTEXT`）である。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from .vocabulary import SOURCE_MODES

DType = Literal["string", "int", "float", "bool", "json"]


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
    _c("flags", "json", "honesty", "品質上の注意（配列）", nullable=True),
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
)
