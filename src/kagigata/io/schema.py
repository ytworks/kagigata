"""出力 CSV の列と、フレーム単位の生記録の形。**他の全モジュールがこれを対象に書く。**

ここが唯一の定義であり、`kagigata schema output-csv` はこのモジュールから生成される。
単体テストが列の並びを凍結し、`schema output-csv` の内容と一致することを検査するので、
自己記述が嘘をつけない。

## なぜ列がこれだけ多いのか

スコアは物理量ではない。「シミュレーション中でその接触がどれだけ持続的・再現的か」の
順位であって、結合自由エネルギーへの寄与の測定ではない。利用者は `score` を因果的に
読んでしまうので、**順位付けに使った全ての量を独立した列として出し、式にバージョンを
付ける**。複合値は利便性であり、**列こそが成果物**。

人間が要点を読めるように `core=True` の列に印を付けてある。
`--format text` や要約表示はそちらだけを見せ、CSV には全部書く。

## 列を追加・変更するとき

1. `COLUMNS` に足す（並びが出力の並び）。
2. 数値が変わる変更なら `ANALYSIS_VERSION` / `RANKING_VERSION` を上げる。
3. `tests/unit/test_output_schema.py` の凍結リストを更新する。更新せずに通るなら、
   そのテストは何も守っていない。
"""

from __future__ import annotations

from typing import Final

from .claims import CLAIMS, SNAPSHOT_CLAIMS
from .columns import CONTEXT, HONESTY, SNAPSHOT, Column, _c
from .versions import ANALYSIS_VERSION, RANKING_VERSION, SNAPSHOT_SCORE_VERSION
from .vocabulary import (
    DIRECTION_KINDS,
    FRAME_VERDICTS,
    INTERACTION_TYPES,
    PHARMACOPHORE_TYPES,
    SOURCE_MODES,
    TIERS,
)

COORD_FRAME: Final = "input_pdb"

_IDENTITY: Final[tuple[Column, ...]] = (
    _c("ID", "string", "identity", "入力 CSV の ID。行の帰属先", core=True),
    _c("tier", "string", "identity", f"重要度の段階。{'/'.join(TIERS)}", core=True),
    _c("rank", "int", "identity", "ティア内の総合順位。便宜のための値", core=True),
    _c(
        "rank_within_type",
        "int",
        "identity",
        "同じ interaction_type の中での順位。**種をまたぐ比較よりこちらが確か**",
        core=True,
    ),
    _c("rank_occupancy_only", "int", "identity", "占有率だけで並べた順位。スコアの効き方を見る用"),
    _c(
        "score",
        "float",
        "identity",
        "複合スコア。式は score_profile と provenance に記録",
        core=True,
    ),
    _c("score_profile", "string", "identity", "使った重みの識別子。既定は 'default'"),
    _c("interaction_id", "string", "identity", "グルーピングキーのハッシュ。再順位付けで安定"),
)

_PROTEIN: Final[tuple[Column, ...]] = (
    _c("protein_chain", "string", "protein", "タンパク質側の鎖", core=True),
    _c("protein_resseq", "int", "protein", "タンパク質側の残基番号（入力 PDB の番号）", core=True),
    _c("protein_icode", "string", "protein", "挿入コード。無ければ空", nullable=True),
    _c("protein_resname", "string", "protein", "タンパク質側の残基の種類", core=True),
    _c("protein_atoms", "string", "protein", "関与したタンパク質側の原子名（セミコロン区切り）"),
)

_INTERACTION: Final[tuple[Column, ...]] = (
    _c(
        "interaction_type",
        "string",
        "interaction",
        "相互作用の種類（ProLIF のクラス名）",
        core=True,
    ),
    _c(
        "interaction_subtype",
        "string",
        "interaction",
        "下位種。PiStacking の FaceToFace / EdgeToFace は環の置き方が違うので潰さない",
        nullable=True,
    ),
    _c(
        "interaction_direction",
        "string",
        "interaction",
        "どちら側が供与するか。ProLIF の命名はリガンド側視点なので、その明示",
    ),
)

_PHARMACOPHORE: Final[tuple[Column, ...]] = (
    _c(
        "pharmacophore_type",
        "string",
        "pharmacophore",
        f"リガンドが提供すべきもの。RDKit の feature family 名（{'/'.join(PHARMACOPHORE_TYPES)}）"
        "。kagiana がそのまま読める語彙",
        core=True,
    ),
    _c(
        "ligand_feature_id",
        "string",
        "pharmacophore",
        "リガンド側フィーチャの同一性。対称等価原子は畳む",
    ),
    _c(
        "point_definition",
        "string",
        "pharmacophore",
        "座標を出した fdef フィーチャの型名（`PosN` / `Guanidine` / `RH6_6` など）。"
        "**族名だけでは座標が決まらない** — グアニジニウムの `PosIonizable` には "
        "単原子 `PosN` と基全体 `Guanidine` があり 1.2 Å 違う。同じ "
        "(相手, 種, ligand_feature_id) で型名が違う行は**同じ接触の別の座標定義**で、"
        "順位も同じ。kagiana はどちらで照合するかを選ぶ。空なら fdef 由来でない",
        nullable=True,
    ),
    _c(
        "point_atoms",
        "string",
        "pharmacophore",
        "座標を決めた fdef フィーチャの**定義原子**（原子名を `+` で繋いだラベル。"
        "複数の定義から点が出た行は `|` で並ぶ）。**同じ点かどうかはこれで決まる** — "
        "低分子の `ligand_feature_id` は接触原子の対称クラスなので、座標を決めた"
        "フィーチャを識別できない（トルエンの環の C2 と C4 の接触は ID が分かれるが"
        "同じ環重心、ヒドロキノンの 2 つの OH は同じ ID だが 5.49 Å 離れた別の点）。"
        "検索クエリは `(族, これ)` が同じ行から 1 点だけ出す",
        nullable=True,
    ),
    _c(
        "candidate_of",
        "string",
        "pharmacophore",
        "この行が**候補**なら、属する主の行の識別子（`interaction_id` から "
        "`-s<サブサイト>` を除いた形）。空なら主の行そのもの。候補は順位とスコアを"
        "主の行から受け継ぐので、`kagigata rank` で重みを変えたときもここから親を"
        "引いて同じ値にする。`flags` の `alternative_point_definition` / "
        "`candidate_not_observed` と対になる",
        nullable=True,
    ),
    _c(
        "ligand_feature_env_smiles",
        "string",
        "pharmacophore",
        "そのフィーチャの化学環境（SMILES）",
        nullable=True,
    ),
    _c(
        "ligand_atom_names",
        "string",
        "pharmacophore",
        "代表フレームでの原子名（セミコロン区切り）",
        nullable=True,
    ),
    # --- 以下は PPI モード専用。低分子モードでは空 ---
    _c("ligand_chain", "string", "pharmacophore", "PPI: リガンド側の鎖", nullable=True),
    _c("ligand_resseq", "int", "pharmacophore", "PPI: リガンド側の残基番号", nullable=True),
    _c(
        "ligand_icode",
        "string",
        "pharmacophore",
        "PPI: リガンド側の挿入コード。無ければ空。**これが無いと `505` と "
        "`505A` が同じリガンドフィーチャになる**",
        nullable=True,
    ),
    _c(
        "ligand_resname",
        "string",
        "pharmacophore",
        "PPI: リガンド側の残基の種類。模倣すべき残基",
        nullable=True,
    ),
    _c(
        "ligand_group",
        "string",
        "pharmacophore",
        "PPI: その残基の官能基（例 guanidinium）",
        nullable=True,
    ),
    _c(
        "backbone_mediated",
        "bool",
        "pharmacophore",
        "PPI: 主鎖が担っているか（側鎖なら置換可能性が高い）",
        nullable=True,
    ),
    _c(
        "ligand_res_rel_burial",
        "float",
        "pharmacophore",
        "PPI: その残基の相対埋没度",
        nullable=True,
    ),
    _c(
        "secondary_structure",
        "string",
        "pharmacophore",
        "PPI: リガンド側残基の二次構造",
        nullable=True,
    ),
    _c(
        "terminal_residue",
        "bool",
        "pharmacophore",
        "PPI: 末端残基か。ほつれが偽の一過性接触を生む",
        nullable=True,
    ),
)

_GEOMETRY: Final[tuple[Column, ...]] = (
    _c("x", "float", "geometry", "ファーマコフォアがあるべき位置", "Å", core=True),
    _c("y", "float", "geometry", "同上", "Å", core=True),
    _c("z", "float", "geometry", "同上", "Å", core=True),
    _c(
        "coord_frame",
        "string",
        "geometry",
        f"座標系。常に '{COORD_FRAME}'（入力 PDB の座標系）。定数だが、座標系の"
        "取り違えが最大のリスクなので成果物の中に明記する",
        core=True,
    ),
    _c(
        "r68",
        "float",
        "geometry",
        "点群の 68 パーセンタイル半径。許容半径として使う",
        "Å",
        core=True,
    ),
    _c("r90", "float", "geometry", "点群の 90 パーセンタイル半径", "Å"),
    _c("rmsf", "float", "geometry", "位置のゆらぎ（RMSF）", "Å"),
    _c("sigma_within_run", "float", "geometry", "run 内のばらつき", "Å"),
    _c(
        "sigma_between_run",
        "float",
        "geometry",
        "run 間の中心のばらつき。1 本では空",
        "Å",
        nullable=True,
    ),
    _c("anisotropy", "float", "geometry", "点群の非等方性。1 に近いほど一方向に伸びている"),
    _c("cov_axis1_x", "float", "geometry", "点群の第1主軸", nullable=True),
    _c("cov_axis1_y", "float", "geometry", "同上", nullable=True),
    _c("cov_axis1_z", "float", "geometry", "同上", nullable=True),
    _c("direction_x", "float", "geometry", "方向ベクトル。環の法線や H 結合の向き", nullable=True),
    _c("direction_y", "float", "geometry", "同上", nullable=True),
    _c("direction_z", "float", "geometry", "同上", nullable=True),
    _c("dir_kind", "string", "geometry", f"方向の種類。{'/'.join(DIRECTION_KINDS)}"),
    _c(
        "dir_cone_halfangle_deg",
        "float",
        "geometry",
        "方向のばらつき（円錐の半角）",
        "deg",
        nullable=True,
    ),
    _c(
        "local_frame_rmsd",
        "float",
        "geometry",
        "ポケット局所フィットの平均 RMSD。座標の品質",
        "Å",
        core=True,
    ),
    _c(
        "frame_verdict",
        "string",
        "geometry",
        f"参照座標系の信頼度。{'/'.join(FRAME_VERDICTS)}。RED の行は座標を信用しない",
        core=True,
    ),
)

_SUBSITE: Final[tuple[Column, ...]] = (
    _c(
        "binding_mode_id",
        "string",
        "subsite",
        "結合モード。収束していないポーズをまたいでプールしない",
    ),
    _c("subsite_index", "int", "subsite", "サブサイトの番号。点群が多峰なら分割する"),
    _c("n_subsites", "int", "subsite", "同じキーで見つかったサブサイトの数"),
    _c("subsite_occupancy", "float", "subsite", "このサブサイトが占める割合"),
    _c(
        "localized",
        "bool",
        "subsite",
        "単一点として報告できるか。偽なら平均点に意味が無い（多峰の雲を平均すると、"
        "フィーチャが一度も存在しない座標を出してしまう）",
        core=True,
    ),
    _c("pocket_state_id", "string", "subsite", "ポケットの構造状態。ループが動いた場合に分かれる"),
    _c("n_pocket_states_observed", "int", "subsite", "観測されたポケット構造状態の数"),
)

_METRICS: Final[tuple[Column, ...]] = (
    _c("occupancy", "float", "metrics", "成立したフレームの割合（run 等重み）", core=True),
    _c(
        "occupancy_strict",
        "float",
        "metrics",
        "厳しいカットオフでの占有率。`occupancy` との差が**結果のカットオフ感度**",
    ),
    _c(
        "occupancy_ci95_lo",
        "float",
        "metrics",
        "95% 下限。推定方法と独立標本の根拠は ci_method と ci_basis に記録する",
        core=True,
        nullable=True,
    ),
    _c("occupancy_ci95_hi", "float", "metrics", "同 95% 上限", nullable=True),
    _c(
        "tau_int_ns",
        "float",
        "metrics",
        "指標系列の積分自己相関時間。定数列では空",
        "ns",
        nullable=True,
    ),
    _c(
        "n_eff",
        "float",
        "metrics",
        "有効サンプル数。**素朴な i.i.d. ブートストラップは CI を約10倍狭くする**ので、"
        "ここを見て信頼区間の意味を判断する",
        core=True,
    ),
    _c("reproducibility", "float", "metrics", "run 間の再現性（0-1）", core=True),
    _c(
        "reproducibility_basis",
        "string",
        "metrics",
        "再現性を測った軸。`runs` = 独立レプリカ間（本来の意味）。"
        "`time_blocks` = 1 本の軌道を時間で割ったブロック間（`md.replicas: 1` のとき）。"
        "**`time_blocks` の保証は弱い**: 同じ軌道から来るので初期条件依存性を検出できず、"
        "1 本では run 間の標準偏差は測れない",
        core=True,
    ),
    _c(
        "n_runs_observed",
        "int",
        "metrics",
        "この相互作用が観測された run の数（run 内 occupancy >= 0.1）。"
        "`reproducibility_basis` が `time_blocks` のときは**ブロックの数**",
    ),
    _c(
        "n_runs_analysed",
        "int",
        "metrics",
        "解析した**実 run** の数。**棄却という概念は無いので、落ちた run は無い**。"
        "`reproducibility_basis` が `time_blocks` でも、ここは実 run の数である"
        "（ブロック数は `n_time_blocks`）",
    ),
    _c(
        "n_time_blocks",
        "float",
        "metrics",
        "独立標本として数えた**物理時間ブロック**の数"
        "（`analysis.independent_block_ns` で割った長さ）。"
        "**フレーム数ではない** — 保存間隔を細かくしても増えない。"
        "信頼区間の `n_eff` は物理時間、実 run 数、自己相関と推定方法で決まる",
        nullable=True,
    ),
    _c(
        "occupancy_between_run_sd",
        "float",
        "metrics",
        "実 run 間の占有率の標本標準偏差。1 本では空",
        nullable=True,
    ),
    _c(
        "occupancy_per_run",
        "json",
        "metrics",
        "run ごとの占有率（`{run_id: 値}`）。**区間が空のときにここを見る。**"
        "独立 run が少ないと run 間のばらつきの精度を評価できないので区間を"
        "出さないが（レビュー指摘 [P1]: 独立 2 本で被覆率 2/4 だった）、"
        "割れているかどうかはこの列で分かる",
        nullable=True,
    ),
    _c(
        "ci_basis",
        "string",
        "metrics",
        "`occupancy_ci95_lo/hi` の**根拠**。"
        "`within_run_time_blocks`（run 1 本。run 内の時間ブロック）／"
        "`nested_run_then_block`（外側 run・内側ブロックの二段）／"
        "`zero_failure_exact`（全 run が同じ定数。ゼロ失敗の厳密境界）／"
        "`between_run_only`（run ごとに定数で値が違う）／"
        "**空なら区間を出していない**",
        nullable=True,
    ),
    _c(
        "ci_method",
        "string",
        "metrics",
        "`occupancy_ci95_lo/hi` の**計算方法**（根拠とは別の事実）。"
        "`percentile_bootstrap` / `exact_bound`（ゼロ失敗の厳密境界）／"
        "`run_bootstrap` / `exact_binomial_degenerate_resample`"
        "（再標本化が退化したので標本数だけから出した）",
        nullable=True,
    ),
    _c(
        "n_events_raw",
        "int",
        "metrics",
        "フリッカーフィルタ前のイベント数。カットオフのちらつきを含む",
    ),
    _c(
        "n_events",
        "int",
        "metrics",
        "フリッカーフィルタ後のイベント数。**フィルタ無しでは 10-100 倍に膨らむ**",
    ),
    _c(
        "mean_lifetime_ns",
        "float",
        "metrics",
        "平均寿命（Kaplan-Meier）。**打ち切り寿命の素朴な平均は最も強い相互作用を"
        "系統的に不利にする**ので右打ち切りを扱う",
        "ns",
        core=True,
    ),
    _c(
        "median_lifetime_ns",
        "float",
        "metrics",
        "寿命の中央値（Kaplan-Meier）。**生存曲線が 0.5 に届かなければ空欄**"
        "（打ち切りが多い＝強い相互作用ほど届かない。空欄は「測れなかった」で、"
        "0 とは違う）",
        "ns",
        nullable=True,
    ),
    _c(
        "lifetime_is_lower_bound",
        "bool",
        "metrics",
        "`mean_lifetime_ns` が**制限平均**か（生存曲線が 0 に届いていない）。"
        "true なら真の平均はこれ以上で、`lifetime_horizon_ns` までの面積である。"
        "**打ち切りが多い＝強い相互作用ほど true になる**ので、false の行と"
        "同じ数字として比べてはいけない",
    ),
    _c(
        "lifetime_horizon_ns",
        "float",
        "metrics",
        "`mean_lifetime_ns` の**積分上限**。`lifetime_is_lower_bound` が true の"
        "ときは、この時刻までの制限平均であって真の平均ではない"
        "（観測期間を超える平均を確定値として出さないため）",
        "ns",
        nullable=True,
    ),
    _c(
        "censored_fraction",
        "float",
        "metrics",
        "右打ち切りされた区間の割合。1 に近いと寿命は下限値",
    ),
    _c("occupancy_first_half", "float", "metrics", "前半の占有率。後半との差が収束の目安"),
    _c(
        "occupancy_second_half",
        "float",
        "metrics",
        "後半の占有率。前半と大きく違う行は MD 途中で形成・破壊された = 未収束",
    ),
    _c("geom_quality", "float", "metrics", "幾何の品質。strict の窓の中心にどれだけ寄っているか"),
    _c("mean_distance_a", "float", "metrics", "距離の平均", "Å", core=True),
    _c("sd_distance_a", "float", "metrics", "距離の標準偏差", "Å"),
    _c(
        "mean_angle_deg",
        "float",
        "metrics",
        "角度の平均。角度項を持たない種では空",
        "deg",
        nullable=True,
    ),
    _c("sd_angle_deg", "float", "metrics", "角度の標準偏差", "deg", nullable=True),
    _c("S_occ", "float", "metrics", "スコアの占有率成分"),
    _c("S_rep", "float", "metrics", "スコアの再現性成分"),
    _c("S_pers", "float", "metrics", "スコアの持続性成分"),
    _c("S_geom", "float", "metrics", "スコアの幾何成分"),
    _c("S_prec", "float", "metrics", "スコアの位置精度成分"),
)

#: 出力 CSV の全列。**この並びが出力の並び。**
COLUMNS: Final[tuple[Column, ...]] = (
    _IDENTITY
    + _PROTEIN
    + _INTERACTION
    + _PHARMACOPHORE
    + _GEOMETRY
    + _SUBSITE
    + _METRICS
    + HONESTY
    + CONTEXT
    # **末尾に足す。** 既存の列の位置を動かさない（列順は公開している契約）。
    + SNAPSHOT
)

#: 列名だけの組。CSV のヘッダであり、テストが凍結する対象。
COLUMN_NAMES: Final[tuple[str, ...]] = tuple(column.name for column in COLUMNS)

#: 人間が最初に見る列。要約表示はこれだけ見せる。
CORE_COLUMN_NAMES: Final[tuple[str, ...]] = tuple(column.name for column in COLUMNS if column.core)

#: 名前から列を引く。
BY_NAME: Final[dict[str, Column]] = {column.name: column for column in COLUMNS}


from .contract import output_csv_schema  # noqa: E402

__all__ = [
    "ANALYSIS_VERSION",
    "BY_NAME",
    "CLAIMS",
    "COLUMNS",
    "COLUMN_NAMES",
    "COORD_FRAME",
    "CORE_COLUMN_NAMES",
    "DIRECTION_KINDS",
    "FRAME_VERDICTS",
    "INTERACTION_TYPES",
    "PHARMACOPHORE_TYPES",
    "RANKING_VERSION",
    "SNAPSHOT_CLAIMS",
    "SNAPSHOT_SCORE_VERSION",
    "SOURCE_MODES",
    "TIERS",
    "Column",
    "output_csv_schema",
]
