"""投入構造 1 つのとき、出力 CSV の各列が何を名乗れるか。

**3 つに分ける。**

| 分類 | 意味 |
|---|---|
| `measured` | そのまま出せる。1 構造で本当に測った値である |
| `redefined` | 出すが**意味が違う**。宣言して読み手に渡す |
| `blank` | 空にする。**空は「測っていない」であって 0 ではない** |

## なぜ「計算できるから出す」が駄目か

1 フレームでも計算は通る。問題は、**どれも最良の値が出る**ことである（実測、
クランビン ＋ ベンザミジンのスナップショット 48 行）:

| 列 | 1 フレームで出る値 | それが意味すること |
|---|---|---|
| `occupancy_ci95_lo` | **0.05** | ベルヌーイ試行 1 回の厳密下限。スナップショットは試行ではない |
| `ci_method` | `exact_bound` | Clopper–Pearson を計算したと読める文字列 |
| `reproducibility` | **1.0** | 1 回の観測から得た再現性の**最大値** |
| `S_prec` | **1.0** | `rmsf = 0` から出る位置精度の**最大値** |
| `mean_lifetime_ns` | **0.01** | 走っていない MD の `save_interval_ps` だけから作られた数 |
| `localized` | **true** | 多峰の雲を捕まえる列が、検めずに「単一点でよい」と言う |
| `ligand_rmsd_from_start_a` | **0.0** | 「ポーズは置いた場所から動かなかった」と読める |
| `tier` | `supporting` | 上の 0.05 が門を通した結果。全行が一様にこれになる |

放っておくと**スナップショットの行が MD の行より良く見える**。だから潰す。

## 置き場と倒れる方向

`io` に置いてあるのは、`schema output-csv` が公開できる層だからである
（`analysis` は `io` より上なので、あちらに置くと自己記述から見えない）。

**既定は `blank`**（`MEASURED` と `REDEFINED` の差集合で作る）。あとで判断せずに
足された列は、未獲得の数値を漏らすのではなく**消える**。倒れる方向を
「主張しない側」に固定する。件数は単体テストで固定してあるので、列を足した人は
どちらかに入れる判断を迫られる。
"""

from __future__ import annotations

from typing import Final, Literal

from .schema import COLUMN_NAMES

SingleFrame = Literal["measured", "redefined", "blank"]

#: そのまま出せる列。**1 構造で本当に測った値。**
#:
#: ファーマコフォアの種別・座標の定義原子・向き・残基の同一性・形式電荷由来の
#: 注記は、どれもフレームごとの幾何と化学から出るので 1 構造で成立する。
#: 低分子の形では**MD 経路より確か**でさえある（結合次数と形式電荷が SDF 由来で、
#: 推測したトポロジからの推定ではない）。
#:
#: PPI 専用の列（`ligand_chain` … `terminal_residue`）も `measured` に入れる。
#: あれらが低分子の形で空になるのは**モードの軸**（配位子が 1 残基の低分子か、
#: 鎖か）であって 1 フレームの軸ではない。**2 つの軸を直交させておく**のが要点で、
#: 混ぜると形を足すたびに分類をやり直すことになる。
MEASURED: Final[frozenset[str]] = frozenset(
    {
        # 識別
        "ID",
        "interaction_id",
        # タンパク質側
        "protein_chain",
        "protein_resseq",
        "protein_icode",
        "protein_resname",
        "protein_atoms",
        # 相互作用
        "interaction_type",
        "interaction_subtype",
        "interaction_direction",
        # ファーマコフォア（PPI 専用列を含む。上の但し書き）
        "pharmacophore_type",
        "ligand_feature_id",
        "point_definition",
        "point_atoms",
        "candidate_of",
        "ligand_feature_env_smiles",
        "ligand_atom_names",
        "ligand_chain",
        "ligand_resseq",
        "ligand_icode",
        "ligand_resname",
        "ligand_group",
        "backbone_mediated",
        "ligand_res_rel_burial",
        "secondary_structure",
        "terminal_residue",
        # 幾何のうち 1 構造で決まるもの
        "coord_frame",
        "direction_x",
        "direction_y",
        "direction_z",
        "dir_kind",
        # 正直さのための列。**スナップショットではより重要になる。**
        # 緩める MD が無いので、建て直した側鎖も仮定したプロトン化もそのまま結果に出る。
        "rebuilt_region",
        "ambiguous_protonation_nearby",
        "point_from_fdef",
        "flags",
        "notes",
        # 文脈
        "reference_pdb",
        # **スナップショット専用の列。** 1 構造で測った値そのものなので
        # `measured` である。差集合で `BLANK` に落ちると、検出の事実や幾何スコアを
        # 運ぶ列が自分で消えることになる（一度そうなった）。
        "snapshot_detected",
        "snapshot_score",
        "snapshot_score_profile",
        "snapshot_rank",
        "snapshot_rank_within_type",
        "Q_geom",
        "Q_strict",
        "Q_burial",
        "contact_buried_a2",
        "n_pair_observations",
    }
)

#: 出すが**意味が違う**列。何に変わったかを宣言する。
REDEFINED: Final[dict[str, str]] = {
    "x": "点群の平均ではなく、その 1 構造での座標そのもの",
    "y": "点群の平均ではなく、その 1 構造での座標そのもの",
    "z": "点群の平均ではなく、その 1 構造での座標そのもの",
    "mean_distance_a": "時間平均ではなく、1 構造の中の原子対の組み合わせの平均",
    "sd_distance_a": "時間のゆらぎではなく、原子対の組み合わせのばらつき",
    "mean_angle_deg": "時間平均ではなく、1 構造の中の原子対の組み合わせの平均",
    "sd_angle_deg": "時間のゆらぎではなく、原子対の組み合わせのばらつき",
    "binding_mode_id": "MD が見つけた結合モードではなく、投入したポーズ（常に pose_0）",
    "subsite_index": "常に 0。クラスタリングで分かれた塊の番号ではない",
    "n_subsites": "常に 1。**雲が単峰だったのではなく、点が 1 つで分けるものが無かった**",
    "n_frames_analyzed": "常に 1。統計の列が空である理由を一目で与える錨",
    "source_mode": "`snapshot`。**MD を流していない**",
    "n_poses": "常に 1。探索したポーズ数ではなく、投入した構造 1 つ",
}

#: 空にする列。**空は「測っていない」であって 0 ではない。**
#: `MEASURED` と `REDEFINED` の差集合で作る（既定が `blank` になる）。
BLANK: Final[frozenset[str]] = frozenset(COLUMN_NAMES) - MEASURED - frozenset(REDEFINED)


def classify(name: str) -> SingleFrame:
    """その列が 1 構造で何を名乗れるか。"""
    if name in MEASURED:
        return "measured"
    if name in REDEFINED:
        return "redefined"
    return "blank"


def payload() -> dict[str, object]:
    """自己記述に出す形（`schema output-csv`）。"""
    return {
        "note": (
            "投入構造 1 つ（source_mode=snapshot）のときの各列の扱い。"
            "blank は「測っていない」であって 0 ではない"
        ),
        "measured": sorted(MEASURED),
        "redefined": dict(sorted(REDEFINED.items())),
        "blank": sorted(BLANK),
        "counts": {
            "measured": len(MEASURED),
            "redefined": len(REDEFINED),
            "blank": len(BLANK),
        },
    }


__all__ = ["BLANK", "MEASURED", "REDEFINED", "SingleFrame", "classify", "payload"]
