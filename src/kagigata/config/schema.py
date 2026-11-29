"""設定のモデルと既定値。

**設定モデルは `extra="forbid"`。** 綴りを間違えた鍵は黙って無視されるのではなく
失敗する。黙って無視されると、設定したつもりの値が効いていないまま 5 日の計算が走る。
（結果モデルは逆に `extra="allow"`。出力に鍵が増えても消費側が壊れないように。
ankyra の規約。）

既定値の根拠を `description` に書くのは、`kagigata schema config` がそれを運ぶため。
AI エージェントにも人間にも、設定の意味を知るのにソースを読ませない。

`docs/configuration.md` はこのモジュールから生成し、単体テストで byte 一致を保つ
（cuFEP の規約）。まだ未作成。
"""

from __future__ import annotations

from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------
# ProLIF の相互作用カットオフ
#
# 2セット定義する。`presence` がティア分けを駆動し、`strict` が geom_quality を
# 駆動する。両者の占有率の差が**結果のカットオフ感度**そのもので、それを出すか
# どうかが「再現可能な解析」と「誰も記録していない閾値に結論が静かに依存した解析」の
# 分かれ目になる。
#
# 値は ProLIF の既定を出発点にし、strict はそれより厳しくしている。
# **全て明示的に渡す**（既定に委ねない）。既定は版で動く。
# --------------------------------------------------------------------------
PRESENCE_CUTOFFS: Final[dict[str, dict[str, Any]]] = {
    "Hydrophobic": {"distance": 4.5},
    "HBDonor": {"distance": 3.5, "DHA_angle": (130, 180)},
    "HBAcceptor": {"distance": 3.5, "DHA_angle": (130, 180)},
    "Cationic": {"distance": 4.5},
    "Anionic": {"distance": 4.5},
    "CationPi": {"distance": 4.5, "angle": (0, 30)},
    "PiCation": {"distance": 4.5, "angle": (0, 30)},
    "XBDonor": {"distance": 3.5, "AXD_angle": (130, 180), "XAR_angle": (80, 140)},
    "XBAcceptor": {"distance": 3.5, "AXD_angle": (130, 180), "XAR_angle": (80, 140)},
    "MetalDonor": {"distance": 2.8},
    "MetalAcceptor": {"distance": 2.8},
}

STRICT_CUTOFFS: Final[dict[str, dict[str, Any]]] = {
    "Hydrophobic": {"distance": 4.0},
    "HBDonor": {"distance": 3.2, "DHA_angle": (140, 180)},
    "HBAcceptor": {"distance": 3.2, "DHA_angle": (140, 180)},
    "Cationic": {"distance": 4.0},
    "Anionic": {"distance": 4.0},
    "CationPi": {"distance": 4.2, "angle": (0, 20)},
    "PiCation": {"distance": 4.2, "angle": (0, 20)},
    "XBDonor": {"distance": 3.3, "AXD_angle": (150, 180), "XAR_angle": (80, 140)},
    "XBAcceptor": {"distance": 3.3, "AXD_angle": (150, 180), "XAR_angle": (80, 140)},
    "MetalDonor": {"distance": 2.5},
    "MetalAcceptor": {"distance": 2.5},
}


class _Block(BaseModel):
    """設定ブロックの共通のしつけ。綴り違いを失敗にする。"""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Resources(_Block):
    """計算資源。GPU プールと2つのワーカープール。"""

    gpu_ids: str | None = Field(
        default=None,
        description=(
            "使う GPU（例 '6,7'）。番号または UUID の接頭辞。**既定値は無く、未指定なら"
            "拒否する。** もっともらしい '0,1' という既定は、このマシンで実際に走っている"
            "別ジョブに正面衝突する。`kagigata doctor` が空きを一覧する。"
            "CUDA_VISIBLE_DEVICES はプールを選ばず、見える範囲を狭めるだけ"
        ),
    )
    jobs_per_gpu: int = Field(
        default=1,
        ge=1,
        le=16,
        description=(
            "1枚の GPU に同時に載せる MD ジョブ数。**既定 1。** VRAM は制約ではない"
            "（50k 原子系は 96 GB のうち 1-2 GB）。真の制約は SM の競合で、MPS 無しでは"
            "並行 CUDA コンテキストがタイムスライスして各ジョブが約 45-50% の速度になり、"
            "スループットの利得はほぼ無い。2 以上にするには mps=true が要る"
        ),
    )
    mps: bool = Field(
        default=False,
        description=(
            "NVIDIA MPS を使うか。**既定 false。** MPS デーモンはマシン全体のグローバル"
            "状態で、このマシンでは既に別ジョブ（cuFEP）が独自の pipe ディレクトリで"
            "動かしている。クライアントのクラッシュが他テナントに影響し得る"
        ),
    )
    allow_busy_gpus: bool = Field(
        default=False,
        description=(
            "他ジョブが載った GPU を使うか。**既定 false で、使うと拒否される**"
            "（相手の PID を名指しした構造化エラー）。true にしたことはマニフェストに残る"
        ),
    )
    min_free_vram_gb: float = Field(
        default=8.0, gt=0, description="1ジョブに要ると見込む空き VRAM。これを下回る GPU は拒否"
    )
    max_foreign_utilization_pct: float = Field(
        default=20.0, ge=0, le=100, description="他ジョブが載っているとみなす使用率の閾値"
    )
    numa_pin: bool = Field(
        default=True,
        description=(
            "MD ジョブを自 GPU の NUMA ノードの CPU に固定するか。128 コア / 8 GPU の"
            "この構成では無料の性能"
        ),
    )


class Docking(_Block):
    """ドッキング。AutoDock Vina 1.2.7 の Python バインディングを使う（CPU のみ）。"""

    engine: Literal["vina"] = Field(default="vina", description="ドッキングエンジン")
    scoring: Literal["vina", "vinardo", "ad4"] = Field(
        default="vina", description="Vina のスコア関数"
    )
    exhaustiveness: int = Field(default=32, ge=1, description="Monte-Carlo の試行回数")
    n_poses: int = Field(
        default=20, ge=1, description="Vina に保持させるポーズ数。ここから top_n を選ぶ"
    )
    top_n: int = Field(
        default=4,
        ge=1,
        description=(
            "MD に回すポーズ数（上位 N）。**1 行あたりの計算時間をほぼ決める値**"
            "（top_n × replicas ジョブ）。既定 4 はオーナーの判断。"
            "**N 本は別々の結合仮説であって、同じ仮説のレプリカではない。** "
            "`pose_rmsd_cluster_a`（2.0 Å）でクラスタリングした代表から採るので、"
            "スコア上位をそのまま採って**MD 予算の大半が同じポーズの再計算になる**"
            "のを避けている。解析は `binding_mode_id` ごとに分けて行い、"
            "異なるポーズをプールしない（混ぜると**どの軌道でも真でないキメラの"
            "ファーマコフォア**が出る）。したがってポーズを増やしても"
            "`reproducibility` は独立レプリカの意味にはならない（`md.replicas` 参照）"
        ),
    )
    pose_rmsd_cluster_a: float = Field(
        default=2.0,
        gt=0,
        description=(
            "ポーズのクラスタリング閾値。**スコア上位 N をそのまま使ってはいけない** —"
            "近接重複が多く、MD 予算の大半が同じポーズの再計算になる。クラスタごとに"
            "最良を採ることで、N 本の MD が別々の結合仮説を検証する。これが"
            "reproducibility を意味のある指標にする条件でもある"
        ),
    )
    workers: int = Field(
        default=16, ge=1, description="ドッキングの CPU ワーカー数。GPU プールとは独立"
    )
    threads_per_worker: int = Field(
        default=4,
        ge=1,
        description=(
            "1ワーカーが使う Vina のスレッド数。**Vina の既定 cpu=0 は『全コアを使う』**"
            "なので、必ず明示する。既定のまま 8 ワーカー回すと 128 コアに約 1024 "
            "スレッドを張ってスラッシングする"
        ),
    )
    cpu_budget: int | None = Field(
        default=None,
        description=(
            "workers × threads_per_worker の上限。既定は利用可能コア数の半分"
            "（共有マシンなので余裕を残す）。超えると設定読み込み時に拒否する"
        ),
    )
    max_box_volume_a3: float = Field(
        default=64_000.0,
        gt=0,
        description=(
            "ドッキングボックスの体積上限（40³ 相当）。`compute_vina_maps` のマップは"
            "RAM に載り体積に比例するので、ワーカーを OOM させる前に入力検証で落とす"
        ),
    )


class Prep(_Block):
    """受容体・配位子・系の準備。"""

    ph: float = Field(
        default=7.4,
        description=(
            "PDBFixer のプロトン化 pH。**これは結果ではなく仮定である。**"
            "His の誤りやリガンドのタウトマーの誤りは Donor と Acceptor を反転させ、"
            "他のあらゆる誤差源を支配する。採用した状態は provenance に記録し、"
            "滴定可能な結合サイト残基は出力列でフラグする"
        ),
    )
    keep_waters: bool = Field(
        default=False,
        description=("結晶水を保持するか。既定 false。true にすると軌道のディスクが約 10 倍になる"),
    )
    ligand_forcefield: Literal["openff", "gaff2"] = Field(
        default="openff", description="配位子の力場。失敗時は gaff2 にフォールバックする"
    )


class Membrane(_Block):
    """膜タンパク質のための脂質二重膜。既定は無効。

    設定の形は cuFEP の `MembraneConfig` に倣った（あちらの `prep/membrane.py` と
    `prep/orient.py` を取り込む前提）。ただし kagigata には alchemical leg が無いので、
    そのための項目（`complex_leg`, `water`）は落としてある。

    **自動判定しない。** 膜タンパク質かどうかを構造から推測すると、外したときに
    「なぜか結果が変わる」という最悪の形で間違える。利用者が決める。
    """

    enabled: bool = Field(
        default=False,
        description=(
            "脂質二重膜を作るか。**既定 false で、自動判定はしない。** 膜タンパク質か"
            "どうかを推測して外すと、利用者が気付けない形で結果が変わる"
        ),
    )
    orientation: Literal["auto", "input", "slab", "memembed"] = Field(
        default="auto",
        description=(
            "膜面の決め方。auto = 組み込みの手法のうち2つ以上が一致することを要求する、"
            "input = PDB が既に配向済み（膜法線が z、膜中心が z=0）、"
            "または手法を名前で1つ指定。**OPM/PDBTM から取った構造なら input が確実**"
        ),
    )
    lipid: str = Field(default="POPC", description="脂質の種類")
    lipid_forcefield: str = Field(default="amber19/lipid21.xml", description="脂質の力場")
    padding_nm: float = Field(default=1.5, gt=0, description="膜面内方向のパディング（nm）")
    equilibration_ns: float = Field(
        default=10.0,
        gt=0,
        description=(
            "二重膜の平衡化の長さ。**水系の平衡化（1 ns）より長く要る** — 脂質の"
            "再配列は遅く、短いと膜の面積が落ち着かないまま本番に入る。"
            "1 ポーズあたり 1 回で済む（レプリカ間で共有できる）"
        ),
    )
    exclude_lipid_interactions: bool = Field(
        default=True,
        description=(
            "脂質との相互作用を出力から除くか。既定 true。脂質はリガンドの周りに"
            "大量にあり、設計の制約にはならない接触で順位付けが埋まる。"
            "false にすると `pharmacophore_type` を持たない行として出る"
        ),
    )


class MD(_Block):
    """MD。既定は 3 レプリカ × 20 ns。"""

    backend: Literal["cupotential", "openmm"] = Field(
        default="cupotential",
        description=(
            "計算バックエンド。**既定は cuPotential**（NVIDIA の OpenMM プラグイン）。"
            "この箱での実測で stock OpenMM の約 2.9 倍（49k 原子系で 3200 対 1100 "
            "ns/day）、エネルギーは 0.1% 以内で一致した。プラグインが使えない環境では "
            "openmm にフォールバックする（`doctor` が両方を検査する）。"
            "cuPotential は early access なので、版を固定して出力に記録する"
        ),
    )
    ns: float = Field(
        default=100.0,
        gt=0,
        description=(
            "1 run のプロダクション長。既定 100 ns はオーナーの判断で、予算をレプリカ数"
            "ではなく 1 本の長さに寄せたもの。20 ns では**ループや側鎖の再配置を分解"
            "できない**ので、遅い事象を見るにはこちらが要る。実測スループット"
            "（cuPotential、49k 原子で 3300 ns/day）なら 1 GPU で約 45 分"
        ),
    )
    replicas: int = Field(
        default=1,
        ge=1,
        description=(
            "**1 ポーズあたりの**レプリカ数。既定 1 はオーナーの判断で、予算を"
            "レプリカ数ではなく 1 本の長さ（`md.ns` 既定 100）に寄せたもの。"
            "**`docking.top_n`（既定 4）で増やすのはレプリカではなくポーズ**なので、"
            "ここを 1 にすると**どの結合仮説も軌道が 1 本**になる。何を失うか:\n"
            "- `reproducibility` が独立な軌道間の一致ではなくなる。"
            "  `analysis.reproducibility_blocks`（既定 3）で**時間ブロック**に代用し、"
            "  出力の `reproducibility_basis` 列に `time_blocks` と出る\n"
            "- `sigma_between_run` が計算できない（空のまま）。位置の不確かさは"
            "  `sigma_within_run` だけになり、単独では 2–3 倍の過小評価\n"
            "- 初期条件依存性が検出できない。1 つの基底に捕まった軌道を"
            "  「再現性が高い」と報告しうる\n"
            "2 以上にすれば、どの指標も本来の意味に戻る"
        ),
    )
    equilibration_ns: float = Field(
        default=1.1,
        gt=0,
        description=(
            "平衡化の合計の長さ。`stages/md.py` の `EQUILIBRATION_STAGES`"
            "（拘束 10 → 2 → 0 kcal/mol/Å² を 0.1 / 0.4 / 0.6 ns）に比例配分される。"
            "既定 1.1 はその段の合計そのもので、**この設定を足す前と同じ挙動**。"
            "膜があるときは代わりに `membrane.equilibration_ns`（既定 10）を使う"
            "（脂質の再配列は遅い）。\n"
            "**設定にした理由**: 以前は固定値で、唯一の抜け道が膜の経路だけだった。"
            "4 fs 刻みで 275,000 ステップ相当なので、CPU で短い本番だけ試したい"
            "テストが平衡化の全額を払っていた（実測で 1 件が単体スイートの 97% ="
            "1,089 秒を占めていた）。科学的な量なので設定にあるのが本来正しい"
        ),
    )
    independent_equilibration: bool = Field(
        default=True,
        description=(
            "レプリカごとに独立に平衡化するか。**共有平衡化から分岐させると"
            "reproducibility が同語反復に膨れる**ので既定 true"
        ),
    )
    temperature_k: float = Field(default=300.0, gt=0, description="温度")
    timestep_fs: float = Field(
        default=4.0, gt=0, description="積分の刻み。溶質への HMR 適用を前提にした値"
    )
    hmr_solute_only: bool = Field(
        default=True,
        description=(
            "HMR を溶質のみに適用するか。**水に適用してはいけない** — 水の再配向が"
            "約 1.5 倍遅くなり、水媒介の解析が壊れる"
        ),
    )
    save_interval_ps: float = Field(
        default=10.0,
        gt=0,
        description=(
            "フレーム保存間隔。統計には 20 ps でも足りるが、**寿命とイベント数の分解能は"
            "保存間隔が床になる**（100 ps 保存で平均寿命を報告するのは無意味）。"
            "部分集合化によりディスクが律速でなくなったので細かく取り、統計は n_eff で"
            "正しく割り引く"
        ),
    )
    padding_a: float = Field(default=10.0, gt=0, description="溶媒箱のパディング")
    salt_molar: float = Field(default=0.15, ge=0, description="NaCl 濃度")
    keep_cutoff_a: float = Field(
        default=10.0,
        gt=0,
        description=(
            "軌道に保存する範囲。リガンドからこの距離以内の残基**全体**を保存し、水は"
            "保存しない。約 1,400 原子になり全系の約 35 分の 1。ProLIF は 6.0 Å しか"
            "要らないので 10 Å は広いカットオフでの再解析のための余白"
        ),
    )


class Frame(_Block):
    """参照座標系への復元。**本プロダクトの中核で、最大のリスク。**"""

    rigid_core_cutoff_a: float = Field(
        default=8.0,
        gt=0,
        description=(
            "剛直コアに入れる残基の範囲（リガンドからの距離）。**全タンパク質主鎖で"
            "フィットするとポケットが 1-1.5 Å 無警告で滑る**ので局所にする"
        ),
    )
    backbone_only: bool = Field(
        default=True,
        description=(
            "剛直コアを主鎖重原子のみにするか。**側鎖を入れてはいけない**"
            "（ポケットの動きが座標系を回す）。リガンドを入れたら測定そのものが壊れる"
        ),
    )
    pooled_core: bool = Field(
        default=True,
        description=(
            "剛直コアを全 run プールで一度決めるか。**run ごとに決めると"
            "sigma_between_run が無意味になる**"
        ),
    )
    verdict_green_a: float = Field(
        default=1.0, gt=0, description="フィット RMSD がこれ未満なら frame_verdict=GREEN"
    )
    verdict_amber_a: float = Field(
        default=2.0, gt=0, description="これ未満なら AMBER、以上なら RED（座標を信用しない）"
    )
    pocket_state_min_fraction: float = Field(
        default=0.20,
        gt=0,
        le=1,
        description=(
            "ポケット構造状態として別に報告する下限。ポケットが複数状態を取るとき、"
            "単一の平均点を出すのは誤り"
        ),
    )


class Analysis(_Block):
    """ProLIF による相互作用の検出と、点群の統計。"""

    vicinity_cutoff_a: float = Field(
        default=6.0, gt=0, description="ProLIF が見る近傍の範囲。cuFEP と同じ値"
    )
    count_all_combinations: bool = Field(
        default=True,
        description=(
            "ProLIF の count=True。**既定の false は残基ペア×相互作用あたり最初の原子"
            "組み合わせだけを保持するため、別のリガンド基が同じ相互作用を満たしている"
            "事実が静かに失われ、ファーマコフォア帰属が壊れる**"
        ),
    )
    stride: int = Field(default=1, ge=1, description="解析時のフレーム間引き。1 は全フレーム")
    n_jobs: int | None = Field(default=None, description="ProLIF の並列数。既定は自動")
    water_bridge: bool = Field(
        default=False,
        description="水媒介相互作用を検出するか。既定 false（水の保存が要り、ディスクが増える）",
    )
    bootstrap_resamples: int = Field(
        default=1000, ge=100, description="移動ブロックブートストラップのリサンプル回数"
    )
    min_n_eff_for_ci: float = Field(
        default=10.0,
        gt=0,
        description=(
            "信頼区間を出す下限の有効サンプル数。これを下回ったら**CI を空にする**。"
            "偽の精度を出さないため"
        ),
    )
    flicker_frames: int = Field(
        default=1,
        ge=0,
        description=(
            "イベントの連結で無視する脱落フレーム数。**フィルタ無しの素朴な計数は"
            "カットオフのちらつきを測っていて、イベント数が 10-100 倍に膨らむ**"
        ),
    )
    reproducibility_blocks: int = Field(
        default=3,
        ge=1,
        description=(
            "**`md.replicas: 1` のときに再現性を測る時間ブロック数。** "
            "`tier_of` は `n_runs_observed >= 2` を要求するので、代用が無いと"
            "1 レプリカでは**全ての相互作用が `marginal` になる**（ティアは主たる出力）。"
            "レプリカが 2 本以上あるときは使われない。"
            "**保証は独立レプリカより弱い**: 同じ 1 本の軌道から来るので初期条件依存性を"
            "検出できず、`sigma_between_run` は真の run 間σを過小評価する。検出できるのは"
            "非定常性（遅いドリフト、終盤の 1 回の遷移）で、長い 1 本で最も危ないのはそこ。"
            "どちらの軸で測ったかは出力の `reproducibility_basis` 列に出る。"
            "1 にすると代用しない（1 レプリカなら全部 marginal になる）"
        ),
    )
    subsite_min_fraction: float = Field(
        default=0.20, gt=0, le=1, description="サブサイトとして分割する下限の点の割合"
    )
    subsite_min_separation_a: float = Field(
        default=2.0, gt=0, description="サブサイトとして分けるのに要する重心間距離"
    )


class Ranking(_Block):
    """重要度の順位付け。"""

    w_occupancy: float = Field(default=0.40, ge=0, description="占有率の重み")
    w_reproducibility: float = Field(default=0.25, ge=0, description="再現性の重み")
    w_persistence: float = Field(default=0.15, ge=0, description="持続性の重み")
    w_geometry: float = Field(default=0.10, ge=0, description="幾何品質の重み")
    w_precision: float = Field(default=0.10, ge=0, description="位置精度の重み")
    tier_core_ci_lo: float = Field(
        default=0.5, ge=0, le=1, description="core ティアに要る occupancy_ci95_lo の下限"
    )
    tier_supporting_occupancy: float = Field(
        default=0.2, ge=0, le=1, description="supporting ティアに要る occupancy の下限"
    )
    interaction_prior: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "相互作用種ごとの事前重み。**既定は空 = 全種 1.0。** cuFEP の "
            "INTERACTION_WEIGHTS（stacking 0.1、Hydrophobic は項目すら無い）を流用しては"
            "いけない。あれは Boresch 拘束のアンカー残基選択用に調整されたもので、"
            "ファーマコフォア重要度の事前分布ではない。流用すると疎水・芳香ファーマコフォアが"
            "系統的に沈み、MDM2-p53 の正解（Phe19/Trp23/Leu26）を自分で埋めてしまう"
        ),
    )
    profile: str = Field(default="default", description="この重み組の識別子。出力列に入る")


class QualityControl(_Block):
    """ポーズと界面の品質管理。棄却した run は理由付きで記録し、黙って捨てない。"""

    max_ligand_rmsd_a: float = Field(
        default=4.0,
        gt=0,
        description=(
            "後半 50% の平均リガンド RMSD の上限。超えた run を棄却する。"
            "**対称性補正済みの RMSD を使う** — 反転するフェニルが 1.5 Å のドリフトに"
            "見えて偽の棄却を起こす"
        ),
    )
    box_margin_a: float = Field(
        default=5.0, gt=0, description="リガンド重心がボックス＋この距離を出たら棄却"
    )
    max_zero_contact_fraction: float = Field(
        default=0.20,
        gt=0,
        le=1,
        description=(
            "接触ゼロのフレームの許容割合。これを超えたら棄却。放置すると、その run の"
            "相互作用が『本当に存在しない』として扱われ、**全占有率を静かに引き下げる**"
        ),
    )


class Output(_Block):
    """出力と保持。"""

    keep: Literal["all", "analysis", "results"] = Field(
        default="analysis",
        description=(
            "保持レベル。all は全部（約 260 MB/行）、analysis は再開用の全系状態を捨てる、"
            "results は軌道を捨てて parquet と出力を残す（約 5 MB/行）"
        ),
    )
    kagiana_top_k: int = Field(
        default=4,
        ge=1,
        description=(
            "kagiana 用クエリに出す点の数。**kagiana は全点一致を要求する**ので、"
            "多く出すとヒットが出なくなる"
        ),
    )
    pymol_script: bool = Field(
        default=True,
        description=(
            "PyMOL スクリプトを出すか。既定 true。**行数あたりの QC 価値が最も高い**出力で、"
            "座標系の取り違えを 10 秒で目視判定できる"
        ),
    )


class Retention(_Block):
    """ディスクの見張り。4ユーザと共有していて書き込み中に空きが尽き得る。"""

    min_free_gb: float = Field(
        default=20.0,
        gt=0,
        description=(
            "確保し続ける空き容量。**各 MD ジョブの投入前に検査する**。run の開始時だけでは"
            "足りない（共有ファイルシステムなので途中で消える）"
        ),
    )
    max_project_gb: float = Field(
        default=20.0, gt=0, description="1 run ディレクトリの上限。投入時に見積って超えたら拒否"
    )
    decimate_after_analysis: bool = Field(
        default=True,
        description=(
            "解析後に軌道を間引くか（10 ps → 100 ps、約 10 分の 1）。統計は全て "
            "frames.parquet から再計算できる。別の検出スキームで再解析する場合のみ"
            "元の軌道が要るので、これは意図したトレードオフ"
        ),
    )


class Config(BaseModel):
    """kagigata の設定の全体。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = Field(
        default=0,
        description=(
            "乱数の種。ジョブごとの種はここから導出し、**導出された全ての種を"
            "マニフェストに記録する**。種無しの RNG をどこにも置かない"
        ),
    )
    resources: Resources = Field(default_factory=Resources)
    docking: Docking = Field(default_factory=Docking)
    prep: Prep = Field(default_factory=Prep)
    md: MD = Field(default_factory=MD)
    membrane: Membrane = Field(default_factory=Membrane)
    frame: Frame = Field(default_factory=Frame)
    analysis: Analysis = Field(default_factory=Analysis)
    ranking: Ranking = Field(default_factory=Ranking)
    qc: QualityControl = Field(default_factory=QualityControl)
    output: Output = Field(default_factory=Output)
    retention: Retention = Field(default_factory=Retention)

    @model_validator(mode="after")
    def _check_consistency(self) -> Config:
        if self.resources.jobs_per_gpu > 1 and not self.resources.mps:
            raise ValueError(
                "resources.jobs_per_gpu > 1 には resources.mps=true が要る。"
                "MPS 無しでは並行 CUDA コンテキストがタイムスライスしてスループットが"
                "上がらない。MPS はマシン全体のグローバル状態なので、意図して有効にすること"
            )
        if self.membrane.enabled and self.md.backend == "cupotential":
            raise ValueError(
                "membrane.enabled=true と md.backend=cupotential は組み合わせられない。"
                "md.backend: openmm にすること。"
                "実測で cuPotential 0.3.5 が膜系（35,208 原子、POPC 108 残基）の"
                "平衡化の最初の段で CUDA_ERROR_LAUNCH_FAILED (719) を出して落ちた"
                "（プラグイン自身のカーネルが死んだと報告する）。同じ系が stock OpenMM では"
                "完走する。ここで拒否するのは、35,000 原子の系を組んで GPU を掴んでから"
                "落ちるより先に言うため。プラグインが直れば外せる"
            )
        if self.docking.top_n > self.docking.n_poses:
            raise ValueError(
                f"docking.top_n ({self.docking.top_n}) が docking.n_poses "
                f"({self.docking.n_poses}) より多い。Vina が保持しないポーズは選べない"
            )
        if self.frame.verdict_green_a >= self.frame.verdict_amber_a:
            raise ValueError(
                "frame.verdict_green_a は frame.verdict_amber_a より小さくなければならない"
            )
        return self

    def dump(self) -> dict[str, Any]:
        """マニフェストに書く形。"""
        return self.model_dump(mode="json")


__all__ = [
    "MD",
    "PRESENCE_CUTOFFS",
    "STRICT_CUTOFFS",
    "Analysis",
    "Config",
    "Docking",
    "Frame",
    "Membrane",
    "Output",
    "Prep",
    "QualityControl",
    "Ranking",
    "Resources",
    "Retention",
]
