"""解析が持ち回すデータ構造。**グルーピングキーがここで決まる。**

キーは `(鎖, 残基番号, 相互作用種, リガンドフィーチャ)`。リガンドフィーチャを
入れるのが要点で、入れないと 1 つの残基を叩く 2 つの別の基が平均され、
**その間の何も無い点**が出る（計画 §3.3）。

`FrameRecord` は観測単位の生記録で、`frames.parquet` の 1 行になる。
**観測を単位にする**のは、同一フレームに複数の原子対があっても全部残すため
（辞書で潰すと 2 件目が消える）。

`analysis/rank.py` から切り出してある（1 モジュール 600 行の上限）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..stats.cluster import ClusterResult


@dataclass(frozen=True)
class FrameRecord:
    """**1 観測**ぶんの生記録。`frames.parquet` の 1 行になる。

    レビュー指摘 [P1]: 以前は `(run, frame)` を鍵にした辞書から書いていたので、
    (a) 距離と角度が常に空で、(b) **同一 run・同一フレームに 2 つの原子対が
    あると最後の 1 件だけが残った**。`gc --level results` はファイルの存在だけで
    XTC を消すので、消えたあとに幾何統計を再現できない — 「統計は全てここから
    再計算できる」（計画 §1.3）が嘘になっていた。

    だから**観測を単位にする**。同じフレームに何件あっても全部残る。
    """

    run_id: str
    frame: int
    distance_a: float
    angle_deg: float
    strict: bool
    #: 参照座標系に戻した点。定義できない観測では None。
    point: tuple[float, float, float] | None
    #: 関与した原子名（部分集合トポロジ）。別のカットオフでの再解析に要る。
    protein_atoms: str = ""
    ligand_atoms: str = ""
    #: **その点の座標を決めた fdef フィーチャの定義原子**（`;` 区切り）。
    #:
    #: `ligand_atoms`（ProLIF が返した接触原子）とは別の量である。レビュー指摘
    #: [P1]: 「同じ点か」の判定に接触原子を使っていたので両方向に誤った —
    #: トルエンの同じ環に C2 と C4 から接触すると**接触原子が互いに素**なので
    #: 同じ環中心に 2 点を要求し（`RH6_6` は 1 個で、正しくは 1 点）、中性酢酸の
    #: 二座観測では 2 つの酸素の記録に**観測全体の `X2;X3` が共通で**書かれるので
    #: 2.30 Å 離れた 2 座標を 1 点に畳んだ。
    #: 問いは「**そのフレームでこの座標を決めたのはどの原子か**」なので、
    #: それをここに残す。fdef 由来でない点では空。
    point_atoms: str = ""
    observation_id: int | None = None
    angles: tuple[tuple[str, float], ...] = ()
    point_index: int | None = None


@dataclass
class GroupedObservations:
    """同じグルーピングキーに属する観測の束。

    キーは (鎖, 残基番号, 相互作用種, リガンドフィーチャ)。**リガンドフィーチャを
    入れるのが要点** — 入れないと、1 つの残基を叩く 2 つの別の基が平均され、
    その間の何も無い点が出る。
    """

    protein_chain: str
    protein_resseq: int
    protein_resname: str
    interaction: str
    ligand_feature_id: str
    #: 挿入コード。**鍵の一部**（`113` と `113A` を混ぜないため）。
    #: 既定を持つのは、鍵に入れる前に作られたテストと互換にするため。
    protein_icode: str = ""
    #: 入力 PDB の残基に帰属できない観測を含むか。**必須点から外す印。**
    identity_unresolved: bool = False
    #: run ごとの成立／不成立の列。**run を混ぜない**（run 等重みにするため）。
    series_by_run: dict[str, np.ndarray] = field(default_factory=dict)
    #: 参照座標系に戻した点。
    points: list[np.ndarray] = field(default_factory=list)
    #: run ごとの点。**`sigma_between_run` を出すために分けて持つ。**
    #: run 内のばらつきだけを位置の不確かさとして報告すると 2–3 倍過小評価する
    #: （計画 §1.3）。混ぜてしまうと分離できないので、ここで分けておく。
    points_by_run: dict[str, list[np.ndarray]] = field(default_factory=dict)
    #: 方向ベクトル（定義できる種のみ）。
    directions: list[np.ndarray] = field(default_factory=list)
    point_directions: list[np.ndarray | None] = field(default_factory=list)
    point_runs: list[str] = field(default_factory=list)
    point_definitions: list[str] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)
    angles: list[float] = field(default_factory=list)
    #: **観測単位の生記録。** `frames.parquet` の素。`distances` / `angles` と
    #: 重複するが、あちらは集計用の平坦な列で、こちらは (run, frame) に紐づく。
    #: 紐づけが無いと「どのフレームのどの原子対が何 Å だったか」が復元できず、
    #: 軌道を消したあとで別のカットオフを当てられない。
    records: list[FrameRecord] = field(default_factory=list)
    #: strict でも成立したフレーム数。
    #: strict でも成立した **(run, frame)** の集合。
    #:
    #: **件数ではなく集合で持つ。** 以前は組み合わせごとに `+= 1` していたので、
    #: 同一フレームに strict な原子対が 2 組あると `occupancy_strict` が 2.0 に
    #: なった（占有率が 1 を超えるという不可能な値。レビュー指摘 [P1]）。
    #: フレームを単位にすれば `0 <= strict <= presence <= 1` が構造的に保たれる。
    strict_frames: set[tuple[str, int]] = field(default_factory=set)

    @property
    def n_strict(self) -> int:
        """strict でも成立したフレーム数（組み合わせ数ではない）。"""
        return len(self.strict_frames)

    #: タンパク質側で関与した原子名。`backbone_mediated` の判定に使う
    #: （主鎖が媒介する H 結合は側鎖の改変では消せないので、設計上の意味が違う）。
    protein_atom_names: set[str] = field(default_factory=set)
    #: リガンド側で関与した原子名。**低分子モードの出力列 `ligand_atom_names`。**
    #:
    #: どの原子がそのファーマコフォアを作っているかは、設計上そのまま使う情報で
    #: ある（「この窒素を外せるか」の答えが変わる）。タンパク質側は
    #: `protein_atom_names` で出していたのに、リガンド側は列だけあって
    #: 空のままだった。
    ligand_atom_names: set[str] = field(default_factory=set)
    #: `points_by_run` の各点がどのフレームのものか。
    #:
    #: **`frames.parquet` に座標を書くのに要る**（点は観測の順に積むだけなので、
    #: 点の本数から成立フレームを逆算すると合わない。点が定義できない観測が
    #: あるため）。一度「消費者が無い」として外したが、フレーム単位の生記録を
    #: 書くようになって消費者ができた。
    frames_by_run: dict[str, list[int]] = field(default_factory=dict)
    #: リガンド側で関与した原子の番号（部分集合トポロジ）。
    #: `ligand_feature_env_smiles` を作るのに要る（名前では分子の中の位置が決まらない）。
    ligand_atom_indices: set[int] = field(default_factory=set)
    #: 補助情報（PPI のリガンド側残基など）。
    extra: dict[str, Any] = field(default_factory=dict)
    #: 点の座標を**実際に計算した** fdef の族。対応表の族と違うことがある。
    #:
    #: 疎水接触がそれで、fdef は `Hydrophobe` を**原子 1 個**、環や脂肪鎖の
    #: 全体を `LumpedHydrophobe` として定義している。点が飛ばないよう後者を
    #: 使うので、**出力する族名もそちらにしないとクエリが成立しない** —
    #: kagiana は同じ族名のフィーチャを候補分子に探し、点の**距離**で照合する
    #: ので、族が違えば比べる相手が違う（`analysis/grouping.py` に経緯）。
    geometry_family: str = ""
    #: 点を **fdef のフィーチャから**出せたか。
    #:
    #: レビュー指摘 [P1]: 出せないときは接触原子の重心に落ちるが、そのとき
    #: `pharmacophore_type` は対応表の族名（例 `NegIonizable`）のまま出ていた。
    #: 実測 — **フェノキシドには `BaseFeatures.fdef` の `NegIonizable` が
    #: 0 件**（あるのは `Aromatic` / `Hydrophobe` / `LumpedHydrophobe` だけ）。
    #: kagiana は同じ fdef で候補分子のフィーチャを探すので、その族が無い
    #: 化学には**原理的に当たらない点**を必須条件として出していたことになる。
    #:
    #: 接触そのものは実在するので行は残す。**検索用の点から外す**のが正しい。
    point_from_fdef: bool = False
    #: 点を決めた fdef フィーチャの **(族, 原子集合)**（番号は部分集合トポロジ）。
    #:
    #: **族名だけでは座標が決まらない。** グアニジニウムの `PosIonizable` には
    #: 単原子の `PosN`（N 1 個）と `Guanidine`（基全体）があり、どちらの定義で
    #: 点を置くかで **1.2 Å** 変わる。kagiana は同じ fdef で候補分子を探すので、
    #: どちらで照合すべきかは消費側が知るべき情報である。
    #: `provenance.json` の `ligand_features` に出る（出力列は変えない）。
    point_feature_atoms: set[tuple[str, tuple[int, ...]]] = field(default_factory=set)
    #: 点を出した fdef フィーチャの**型名**（`PosN` / `Guanidine` / `RH6_6` …）。
    #: 出力列 `point_definition`。族名だけでは座標が決まらないので列に出す。
    point_definition: str = ""
    #: `points` と**同じ順**で、その点を出した fdef フィーチャの定義原子
    #: （原子名を `+` で繋いだラベル）。出力列 `point_atoms`。
    #:
    #: **これが「同じ点か」を決める。** レビュー指摘: 低分子の
    #: `ligand_feature_id` は**接触原子の対称クラス**なので、座標を決めた RDKit
    #: フィーチャを識別できない。実測 — トルエンの環の C2 と C4 が別残基と疎水
    #: 接触すると ID は `c2` / `c4` に分かれるが**同じ環重心**、ヒドロキノンの
    #: 2 つの OH（5.49 Å 離れて同時に成立）は**どちらも `c0`**。定義原子で見れば
    #: 前者は 1 点・後者は 2 点になる。
    #:
    #: **群ではなく点の単位で持つ。** レビュー指摘 [P1]: 群に 1 つの集合として
    #: 持たせ、それを全サブサイトの行に書いていたので、ヒドロキノンの O1 と O2 が
    #: サブサイトに分かれても**4 行とも `O1|O2`** になり、クエリが 1 点に潰れた。
    #: `point_fdef_flags` と同じく添字で引く（`subsite.members`）。
    point_atom_labels: list[str] = field(default_factory=list)
    #: 候補の行なら、どの主の行に属するか（相手・部位・種）。
    #:
    #: **順位を主の行から受け継ぐ印。** 同じ部位の別の座標定義や、観測されて
    #: いない族の行が、独立な発見として順位に並ぶのを防ぐ
    #: （`analysis/candidates.py` に経緯）。
    candidate_of: tuple[Any, ...] | None = None
    #: `points` と同じ順で、**その点が fdef 由来か**。
    #:
    #: レビュー指摘 [P1]: 束に 1 つのフラグしか持っていなかったので、
    #: **1 つの観測が fdef に一致すれば、一致しなかった観測から作られた
    #: サブサイトまで `point_from_fdef=true` になった**。実測 — 酢酸イオンの
    #: 2 つの酸素は両方 ProLIF の `HBAcceptor` に一致するが fdef の
    #: `Acceptor` は 1 つだけで、もう一方のサブサイトの中心は真の Acceptor から
    #: **2.31 Å** 離れていた。それでも検索に採用されていた。
    #:
    #: サブサイトごとに判定するため、点の単位で持つ。
    point_fdef_flags: list[bool] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, int, str, str, str, str]:
        """run をまたいで束ねる鍵。**検出時のグルーピング鍵と同じ列で作る。**

        レビュー指摘 [P1]: `protein_icode` が無かったので、検出直後は別群
        だった `R:LEU113 CB` と `R:TYR113A CE2` が**順位付けの直前に再統合**
        された（12 行が 11 行になり、検索対応表に `LEU113, CB;CE2` が出た。
        1 本の run でも起きる）。検出・run 統合・最終クエリで同じ識別子を使う。

        **候補の行は最後の要素で分ける。** 候補は相互作用種を主の行と共有する
        ことがあるので（同じ接触の別の座標定義）、分けないと run の統合で
        **主の行に候補の点が混ざる**。実測（グリコフォリン A の膜 run、
        2 レプリカ）— POP102 ↔ TYR93 の疎水接触で、主の行の中心が
        **0.39 Å 動き、順位が 33 位から 36 位に落ちた**。主の行の鍵は
        空文字なので、**候補を足す前と完全に同じ**になる（実測で確認した）。

        **定義原子まで入れる。** 族と型だけでは足りない — 同じ `SingleAtomDonor`
        が別の原子に 3 つあると 1 つの鍵に潰れる。実測（グアニジニウム＋GLU4 の
        12 フレーム、3 個の N すべてで塩橋を 1 フレーム検出）— CSV が
        **3 個の N の重心 (−2.3178, 15.0228, 11.0952 Å) に Donor を 1 行だけ**
        出した。レプリカを分けると統合の順序で行が増えたり消えたりした。
        """
        return (
            self.protein_chain,
            self.protein_resseq,
            self.protein_icode,
            self.interaction,
            self.ligand_feature_id,
            "" if self.candidate_of is None else self.candidate_tag,
        )

    @property
    def candidate_tag(self) -> str:
        """候補の行を区別する印: **族・型・定義原子**。主の行では空。"""
        if self.candidate_of is None:
            return ""
        atoms = ",".join(
            str(index) for _family, found in sorted(self.point_feature_atoms) for index in found
        )
        return f"{self.geometry_family}:{self.point_definition}:{atoms}"


@dataclass
class RankedInteraction:
    """順位付けが終わった 1 件。出力 CSV の 1 行に対応する。"""

    group: GroupedObservations
    metrics: dict[str, Any]
    cluster: ClusterResult
    tier: str = "marginal"
    #: 複合スコア。**`None` は「出せなかった」**（持続性の分母が無い入力）。
    #: 0.0 で埋めない — 0 点は「最下位と同点」という測っていない主張になる。
    score: float | None = 0.0
    rank: int = 0
    rank_within_type: int = 0
    rank_occupancy_only: int = 0
