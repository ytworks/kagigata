"""設定ブロック。`Config` の各フィールドの型。

**`extra="forbid"`。** 綴りを間違えた鍵は黙って無視されるのではなく失敗する。
黙って無視されると、設定したつもりの値が効いていないまま長い計算が走る。

既定値の根拠を `description` に書くのは、`kagigata schema config` がそれを運ぶため。
AI エージェントにも人間にも、設定の意味を知るのにソースを読ませない。

`config/schema.py` から切り出した（あちらは `Config` の組み立てと検証だけを持つ）。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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
    chain_break_a: float = Field(
        default=2.0,
        gt=0,
        description=(
            "連続残基の C(i)–N(i+1) 距離がこれを超えたら鎖の切断とみなす（Å）。"
            "**番号の飛びでは判定しない。** 実在のペプチド結合は 1.33 Å、"
            "実測した未観測領域の切断は 9.6–14.6 Å で、4 構造で誤検出 0。"
            "検出した切断は鎖を分けて終端処理する。**この検査が無いと、力場が"
            "11.66 Å のペプチド結合を張ったまま `createSystem` が成功し、"
            "最小化で両断片が 1.34 Å まで引き寄せられる**（7JQD で実測）"
        ),
    )
    cap_breaks_within_a: float = Field(
        default=10.0,
        ge=0,
        description=(
            "切断端がリガンド・結合部位からこの距離（Å）以内なら、中性キャップ"
            "（ACE / NME）を置く。超えていれば荷電末端（OXT / NH3+）にする。"
            "既定 10 Å の根拠は ProLIF の最長カットオフが約 6 Å で、"
            "100 ns の側鎖・ループの動きに余裕を見ること。**荷電末端を結合"
            "ポケットの隣に置くと偽の Anionic / Cationic が出る**（実測で GPCR の"
            "切断端はペプチドから 4–7 Å に来る）。0 にすると常に荷電末端"
        ),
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
    keep_all_solute: bool = Field(
        default=False,
        description=(
            "溶質（水とイオン以外）を**全部**保存するか。`keep_cutoff_a` は調製時の"
            "距離で範囲を決めるので、**あとからポケットに入る残基は解析に存在しない**"
            "（実測: 調製時 12 Å の残基が次のフレームで 3 Å でも、10 Å 保存では両方"
            "欠落）。可動部を持つ系ではこれを有効にする。ディスクは約 35 倍になる"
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
    independent_block_ns: float = Field(
        default=10.0,
        gt=0,
        description=(
            "**独立標本 1 個と見なす物理時間（ns）。** 自己相関が推定できない列"
            "（全フレーム成立など）で、独立標本数をここから数える。\n"
            "**フレーム数で数えてはいけない。** 以前はフレーム数をブロック長の下限で"
            "割っていたので、**保存間隔を細かくするだけで下限が 1 に近づいた**"
            "（実測: 全期間 ON の 10 ns 軌道を 10 ps 保存で n_eff=100、"
            "95% 下限 0.970。物理は何も変わっていない）。時間で数えれば保存頻度に"
            "依らない。\n"
            "既定 10 ns は、側鎖の再配置がだいたい分解される長さを取った。"
            "厳しくしたいなら大きくする（区間が広くなる）"
        ),
    )
    min_runs_for_between_run_ci: int = Field(
        default=5,
        ge=2,
        description=(
            "**run 間のばらつきを含む区間**と称するのに要る独立 run の数。"
            "これ未満では run 内の時間ブロックに基づく区間として出し、"
            "`ci_basis` 列でそう言う。独立 2 本では run 間の精度を評価できない"
            "（実測: 各 run が等確率で 90% か 10% を取るモデルで被覆率 2/4）。"
            "区間自体を消さないのは、`core` ティアが区間の下限を要求するため —"
            "消すと**レプリカを増やした人だけ core が出ない**という逆転が起きる"
        ),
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
    """ポーズと界面の挙動。**測って記録するだけで、run を落とすことはしない。**

    棄却という概念は無い（計画 §5）。ここの 3 つは**報告のための目安**で、
    超えた基準は出力 CSV の `flags` に `pose_drifted` として出る。測定値そのものは
    `ligand_rmsd_from_start_a` などの列に出る。**どの値でも行は消さない。**
    """

    max_ligand_rmsd_a: float = Field(
        default=4.0,
        gt=0,
        description=(
            "リガンド RMSD の目安。超えた run は `pose_drifted` として記録する。"
            "**対称性補正済みの RMSD を使う** — 反転するフェニルが 1.5 Å のドリフトに"
            "見える"
        ),
    )
    box_margin_a: float = Field(
        default=5.0,
        gt=0,
        description="リガンド重心がボックス＋この距離を出たら `pose_drifted` として記録する",
    )
    max_zero_contact_fraction: float = Field(
        default=0.20,
        gt=0,
        le=1,
        description=(
            "接触ゼロのフレームの割合の目安。超えたら `pose_drifted` として記録する。"
            "割合そのものは `zero_contact_fraction` 列に出る"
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
