"""出力 CSV の列と、フレーム単位の生記録の形。**他の全モジュールがこれを対象に書く。**

ここが唯一の定義であり、`kagigata schema output-csv` はこのモジュールから生成される。
単体テストが列の並びを凍結し、`schema output-csv` の内容と一致することを検査するので、
自己記述が嘘をつけない。

## なぜ列がこれだけ多いのか

スコアは物理量ではない。「シミュレーション中でその接触がどれだけ持続的・再現的か」の
順位であって、結合自由エネルギーへの寄与の測定ではない。利用者は `score` を因果的に
読んでしまうので、**順位付けに使った全ての量を独立した列として出し、式にバージョンを
付ける**。複合値は利便性であり、**列こそが成果物**。

ただし 90 列を人間が横に読むのは無理なので、`core=True` の列に印を付けてある。
`--format text` や要約表示はそちらだけを見せ、CSV には全部書く。

## 列を追加・変更するとき

1. `COLUMNS` に足す（並びが出力の並び）。
2. 数値が変わる変更なら `ANALYSIS_VERSION` / `RANKING_VERSION` を上げる。
3. `tests/unit/test_output_schema.py` の凍結リストを更新する。更新せずに通るなら、
   そのテストは何も守っていない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

#: 解析の版。フレームから指標を作る過程が変わって数値が動いたら上げる。
#:
#: 5 — 空だった 6 列を埋めるようにし、**π スタッキングを有効にした**
#: （F2F / E2F がカットオフ表に無く、全 run で 1 件も検出されていなかった）。
#: 同じ軌道から出る相互作用の種類と件数が変わる。
#:
#: 4 — `ligand_atom_names` を埋めるようにした（列だけあって空だった）。
#: 併せて run をまたぐ原子名の合流を直した（2 本目以降の run でだけ関与した
#: 原子が落ちていた。`protein_atoms` も同じ）。
#:
#: 3 — 定数列（全フレーム成立／不成立）の扱いを変えた。以前は τ = n として
#: n_eff を 1 に落としていたため、**100% 成立する接触が CI を持てず `core` に
#: 入れなかった**（99.83% のものより下になる）。ゼロ失敗の厳密な下限
#: （Clopper-Pearson の片側）に替えたので、該当する行の CI とティアが変わる。
#:
#: 2 — 形式電荷を残基名の表から**化学ベースの規則**に替えた
#: （`analysis/charges.py`）。核酸骨格・チオラート・リン酸エステル・スルホン酸・
#: フェノラートに電荷が付くようになったので、**同じ軌道から出る `Anionic` /
#: `Cationic` の件数が変わる**。実測で 1BNA の 1 本鎖が 0 → −11。
ANALYSIS_VERSION: Final = "5"

#: 順位付けの版。スコア式・重み・ティアの境界が変わったら上げる。
#:
#: 2 — `reproducibility` を測る軸が設定で変わるようになった
#: （`md.replicas: 1` のとき時間ブロックで代用。`analysis/rank.py` の
#: `replicate_axis`）。式と重みは同じだが**入力の意味が変わる**ので、
#: 同じ軌道でも `reproducibility` と `sigma_between_run` と順位が動く。
RANKING_VERSION: Final = "2"

#: `coord_frame` 列に入る唯一の値。定数を列に持つのはコストがゼロで、
#: 本プロダクト最大のリスク（座標系の取り違え）が成果物の中で自己文書化されるため。
COORD_FRAME: Final = "input_pdb"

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
#: `tier` に入る値。**主たる出力はこれと `rank_within_type`。**
#: 固定電荷力場は π スタッキングとカチオン–π を系統的に過小安定化し塩橋を過大安定化
#: するので、種をまたいだ全順序は科学的に支持できない。
TIERS: Final[tuple[str, ...]] = ("core", "supporting", "marginal")

#: `pharmacophore_type` に入る値。**RDKit の feature family 名**であることが要点で、
#: これにより出力が kagiana の `pharm3d --pharmacophore` にそのまま渡る。
#: 独自の HBD/HBA にしてはいけない。
PHARMACOPHORE_TYPES: Final[tuple[str, ...]] = (
    "Donor",
    "Acceptor",
    "Aromatic",
    "Hydrophobe",
    "PosIonizable",
    "NegIonizable",
    "ZnBinder",
)

#: `dir_kind` に入る値。方向の平均化の仕方が違う。
#: `polar` は通常のベクトル平均。`axial`（環の法線）は**単純なベクトル平均をしては
#: いけない** — 裏返る環が打ち消し合ってゼロになるので、配向テンソルの主軸を取る。
DIRECTION_KINDS: Final[tuple[str, ...]] = ("polar", "axial", "none")

#: `frame_verdict` に入る値。参照座標系の信頼度で、座標列の品質フラグ。
#: GREEN < 1.0 Å, AMBER < 2.0 Å, RED はそれ以上（ポケット局所フィットの RMSD）。
FRAME_VERDICTS: Final[tuple[str, ...]] = ("GREEN", "AMBER", "RED")

#: 採用する ProLIF の相互作用。既定セットの `VdWContact` は**入れない**
#: （ほぼ常に成立し、型を持たないキーが数百出て順位付けを埋める）。
#: `WaterBridge` も既定オフで、有効時は別ファイルに出す。
INTERACTION_TYPES: Final[tuple[str, ...]] = (
    "Hydrophobic",
    "HBDonor",
    "HBAcceptor",
    "PiStacking",
    "FaceToFace",
    "EdgeToFace",
    "Cationic",
    "Anionic",
    "CationPi",
    "PiCation",
    "XBDonor",
    "XBAcceptor",
    "MetalDonor",
    "MetalAcceptor",
)

#: 入力のモード。1つのスキーマで両モードを賄い、PPI 専用列は低分子では空にする。
SOURCE_MODES: Final[tuple[str, ...]] = ("small-molecule", "ppi")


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
    _c("protein_atoms", "string", "protein", "関与したタンパク質側の原子名（カンマ区切り）"),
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
        "代表フレームでの原子名（カンマ区切り）",
        nullable=True,
    ),
    # --- 以下は PPI モード専用。低分子モードでは空 ---
    _c("ligand_chain", "string", "pharmacophore", "PPI: リガンド側の鎖", nullable=True),
    _c("ligand_resseq", "int", "pharmacophore", "PPI: リガンド側の残基番号", nullable=True),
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
        "run 間の中心のばらつき。**これを落とすと位置の不確かさを 2-3 倍過小評価する**",
        "Å",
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
        "移動ブロックブートストラップの 95% 下限。n_eff < 10 では空",
        core=True,
        nullable=True,
    ),
    _c("occupancy_ci95_hi", "float", "metrics", "同 95% 上限", nullable=True),
    _c("tau_int_ns", "float", "metrics", "指標系列の積分自己相関時間", "ns"),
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
        "str",
        "metrics",
        "再現性を測った軸。`runs` = 独立レプリカ間（本来の意味）。"
        "`time_blocks` = 1 本の軌道を時間で割ったブロック間（`md.replicas: 1` のとき）。"
        "**`time_blocks` の保証は弱い**: 同じ軌道から来るので初期条件依存性を検出できず、"
        "`sigma_between_run` は真の run 間σを過小評価する",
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
        "n_runs_qc_pass", "int", "metrics", "品質管理を通った run の数。棄却された run は除外される"
    ),
    _c("occupancy_between_run_sd", "float", "metrics", "run 間の占有率の標準偏差"),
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
    _c("median_lifetime_ns", "float", "metrics", "寿命の中央値（Kaplan-Meier）", "ns"),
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

_HONESTY: Final[tuple[Column, ...]] = (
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
    _c("flags", "json", "honesty", "品質上の注意（配列）", nullable=True),
    _c("notes", "string", "honesty", "人間向けの但し書き", nullable=True),
)

_CONTEXT: Final[tuple[Column, ...]] = (
    _c("source_mode", "string", "context", f"入力のモード。{'/'.join(SOURCE_MODES)}"),
    _c("md_ns_per_run", "float", "context", "1 run あたりの MD の長さ", "ns"),
    _c("n_poses", "int", "context", "MD を流したポーズの数"),
    _c("n_replicas", "int", "context", "1 ポーズあたりのレプリカ数"),
    _c("reference_pdb", "string", "context", "座標系の基準にした入力 PDB"),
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
    + _HONESTY
    + _CONTEXT
)

#: 列名だけの組。CSV のヘッダであり、テストが凍結する対象。
COLUMN_NAMES: Final[tuple[str, ...]] = tuple(column.name for column in COLUMNS)

#: 人間が最初に見る列。90 列を横に読むのは無理なので要約表示はこれだけ見せる。
CORE_COLUMN_NAMES: Final[tuple[str, ...]] = tuple(column.name for column in COLUMNS if column.core)

#: 名前から列を引く。
BY_NAME: Final[dict[str, Column]] = {column.name: column for column in COLUMNS}


def output_csv_schema() -> dict[str, object]:
    """`kagigata schema output-csv` が出す内容。

    手書きの表ではなくこのモジュールから作るので、実装とずれ得ない。
    """
    return {
        "title": "kagigata pharmacophores.csv",
        "analysis_version": ANALYSIS_VERSION,
        "ranking_version": RANKING_VERSION,
        "coord_frame": COORD_FRAME,
        "row_meaning": (
            "1行 = (結合モード, タンパク質残基, 相互作用の種類, リガンドフィーチャ, サブサイト)。"
            "ティア順、次にスコア順に並ぶ"
        ),
        "claims": CLAIMS,
        "vocabularies": {
            "tier": list(TIERS),
            "pharmacophore_type": list(PHARMACOPHORE_TYPES),
            "dir_kind": list(DIRECTION_KINDS),
            "frame_verdict": list(FRAME_VERDICTS),
            "interaction_type": list(INTERACTION_TYPES),
            "source_mode": list(SOURCE_MODES),
        },
        "columns": [column.to_payload() for column in COLUMNS],
        "column_names": list(COLUMN_NAMES),
        "core_column_names": list(CORE_COLUMN_NAMES),
    }


#: 出力に必ず添える但し書き。CSV のヘッダコメント、`provenance.json`、
#: `schema output-csv` の3箇所に同じ本文が入る。
#: 利用者は `score` を因果的に読んでしまうので、1箇所に書くだけでは足りない。
CLAIMS: Final[str] = (
    "このスコアが順位付けるのは、シミュレーション中でその接触がどれだけ持続的・"
    "再現的かである。これは結合自由エネルギーへの寄与の測定ではなく、エネルギー項は"
    "一切含まれていない（MM-GBSA はスコープ外）。埋没した荷電相互作用が占有率 60% でも、"
    "占有率 95% の疎水接触より重要なことは普通にある。固定電荷力場は π スタッキングと"
    "カチオン–π を系統的に過小安定化し塩橋を過大安定化するので、種をまたいだ順位付けは"
    "支持できない（rank_within_type を見ること）。また 20 ns × 3 レプリカはループの"
    "再配置を分解できない。複合値は利便性であり、列こそが成果物である。"
)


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
    "SOURCE_MODES",
    "TIERS",
    "Column",
    "output_csv_schema",
]
