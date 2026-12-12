"""ステージの定義。

3つのユースケースは**頭部だけが違い、解析の段を共有する**:

    A:  prep_receptor → prep_ligand → dock → select_poses ─┐
                                                            ├→ build_systems → md ─┐
    B:  prep_complex → split_chains → single_pose ─────────┘                        │
                                                                                    ├→ fingerprint
    C:  prep_snapshot → single_frame ──────────────────────────────────────────────┘  → rank
                                                                                      → pharmacophore
                                                                                      → report

接合が綺麗なのは、どの頭部も `list[PoseSpec]` を出し、下流がどれが走ったか知らない
からである。DAG を制御フローではなくデータとして持つのも同じ理由で、
「解析の段を共有する」が構造として見えるようにしてある。

**C（スナップショット）は `build_systems` と `md` を通らない。** MD を流さないので
GPU を使うステージが 1 つも無く、`stages_for` もそれを返さない — 返すと `status` が
永遠に来ないステージを「未了」として見せ続ける。

各ステージは**どの設定ブロックに依存するか**を宣言する。これが再開判定の基礎になる
（`manifest.py`）。ここで大事なのは `resources` がどのステージの依存にも入っていない
ことで、**使う GPU を変えても結果は無効にならない**。同じ計算を別のカードで走らせた
だけで全部やり直すのは馬鹿げている。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ..inputs.rows import Mode


@dataclass(frozen=True)
class Stage:
    """1つのステージ。"""

    name: str
    description: str
    #: このステージの出力を左右する設定ブロック。再開判定に使う。
    config_blocks: tuple[str, ...]
    #: GPU を使うか。使うものだけがスケジューラのキューに乗る。
    uses_gpu: bool = False
    #: 行ごとに分かれるか（偽なら run 全体で1回）。
    per_row: bool = True


#: 低分子モードの頭部。
_HEAD_SMALL_MOLECULE: Final[tuple[Stage, ...]] = (
    Stage(
        "prep_receptor",
        "受容体を整える（水素付加、プロトン化、鎖の選択、PDBQT 化）",
        ("prep",),
    ),
    Stage(
        "prep_ligand",
        "SMILES から 3D 配座を作り、力場を割り当てて PDBQT 化する",
        ("prep",),
    ),
    Stage(
        "dock",
        "Vina でドッキングする。受容体＋ボックスのグループ単位でマップを再利用する",
        ("prep", "docking"),
    ),
    Stage(
        "select_poses",
        "上位ポーズを RMSD でクラスタリングして選ぶ。"
        "スコア順に採ると近接重複ばかりで、MD 予算の大半が同じ仮説の再計算になる",
        ("docking",),
    ),
)

#: PPI モードの頭部。
_HEAD_PPI: Final[tuple[Stage, ...]] = (
    Stage(
        "prep_complex",
        "複合体を整える（水素付加、プロトン化、補因子の保持）",
        ("prep",),
    ),
    Stage(
        "split_chains",
        "リガンド側と受容体側に分ける",
        ("prep",),
    ),
    Stage(
        "single_pose",
        "入力構造そのものを唯一のポーズとして扱う",
        ("prep",),
    ),
)

#: スナップショットモードの頭部。**MD も溶媒化も最小化もしない。**
_HEAD_SNAPSHOT: Final[tuple[Stage, ...]] = (
    Stage(
        "prep_snapshot",
        "受容体に水素を付け、配置済みの配位子と 1 つのトポロジにまとめる"
        "（溶媒化も力場も箱も最小化も無い。重原子は 1 原子も動かさない）",
        ("prep",),
    ),
    Stage(
        "single_frame",
        "そのトポロジを 1 フレームの軌道として扱う",
        ("prep",),
    ),
)

#: MD を流すモードだけが通る段。
_TAIL_MD: Final[tuple[Stage, ...]] = (
    Stage(
        "build_systems",
        "溶媒化して力場を割り当て、OpenMM の系を作る",
        ("prep", "md"),
    ),
    Stage(
        "md",
        "ポーズ × レプリカを独立ジョブとして GPU プールに投入する",
        ("prep", "md"),
        uses_gpu=True,
    ),
)

#: 全モード共通の解析の段。**未証明の設計はここに集まっている。**
_TAIL_ANALYSIS: Final[tuple[Stage, ...]] = (
    Stage(
        "fingerprint",
        "参照座標系に重ね合わせ、ProLIF で相互作用を拾ってフレーム単位の記録を作る",
        ("md", "frame", "analysis"),
    ),
    Stage(
        "rank",
        "指標を集計してティアと順位を付ける",
        ("analysis", "ranking", "qc"),
    ),
    Stage(
        "pharmacophore",
        "点群からファーマコフォアの位置・方向・広がりを出し、サブサイトに分ける",
        ("frame", "analysis"),
    ),
    Stage(
        "report",
        "CSV・sidecar・PyMOL スクリプト・kagiana クエリを書く",
        ("output",),
        per_row=False,
    ),
)

#: MD を流すモードの尾部。**この並びは変えない**（既存のテストが固定している）。
_TAIL: Final[tuple[Stage, ...]] = _TAIL_MD + _TAIL_ANALYSIS


def stages_for(mode: Mode) -> tuple[Stage, ...]:
    """そのモードで走るステージを順に返す。

    **スナップショットは `build_systems` も `md` も返さない。** 返すと `status` が
    永遠に来ない GPU のステージを「未了」として見せ続けることになる。
    """
    if mode == "snapshot":
        return _HEAD_SNAPSHOT + _TAIL_ANALYSIS
    head = _HEAD_SMALL_MOLECULE if mode == "small-molecule" else _HEAD_PPI
    return head + _TAIL


#: 名前 → ステージ。全モードの全ステージ。
STAGES: Final[dict[str, Stage]] = {
    stage.name: stage for stage in (*_HEAD_SMALL_MOLECULE, *_HEAD_PPI, *_HEAD_SNAPSHOT, *_TAIL)
}

#: 尾部のステージ名。「共有されている」ことをテストで固定するために公開する。
TAIL_STAGE_NAMES: Final[tuple[str, ...]] = tuple(stage.name for stage in _TAIL)

#: 解析の段のステージ名。**スナップショットもここは同じものを通る。**
ANALYSIS_TAIL_STAGE_NAMES: Final[tuple[str, ...]] = tuple(stage.name for stage in _TAIL_ANALYSIS)


def downstream_of(mode: Mode, name: str) -> tuple[str, ...]:
    """そのステージより後ろのステージ名。

    設定が変わったときに**下流だけ**を無効にするために使う。上流をやり直さないのが
    肝で、MD をやり直さずに順位付けだけ変えられるのはこれがあるから。
    """
    order = [stage.name for stage in stages_for(mode)]
    if name not in order:
        return ()
    return tuple(order[order.index(name) + 1 :])


__all__ = [
    "ANALYSIS_TAIL_STAGE_NAMES",
    "STAGES",
    "TAIL_STAGE_NAMES",
    "Stage",
    "downstream_of",
    "stages_for",
]
