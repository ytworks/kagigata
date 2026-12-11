"""出力列に入る**値の語彙**。`io/schema.py` の列定義と対になる。

ここを独自の語彙にすると出力が対になるツールに渡らなくなる
（`pharmacophore_type` は RDKit の feature family 名でなければならない）。
変えるときは `tests/unit/test_output_schema.py` が fdef 自身と突き合わせる。

`io/schema.py` から切り出してある（1 モジュール 600 行の上限）。
"""

from __future__ import annotations

from typing import Final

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
    # fdef が環や脂肪鎖**全体**として定義する疎水フィーチャ。`Hydrophobe` は
    # 原子 1 個なので、環の疎水接触で使うと点がフレームごとに縁を回る。
    # kagiana も同じ fdef を使うので、この族名のまま読める。
    "LumpedHydrophobe",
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

#: 入力のモード。1つのスキーマで全モードを賄い、PPI 専用列は低分子では空にする。
#:
#: **`snapshot` は MD を流していない。** 他の 2 つとは「どれだけ軌道を積んだか」の
#: 違いではなく、**時間の情報が 1 つも無い**という違いである。したがって占有率・
#: 信頼区間・寿命・再現性・ティア・`score` の列は空になり、何を主張できるかは
#: 出力 CSV のヘッダに入る但し書きが別の本文を名乗る。
SOURCE_MODES: Final[tuple[str, ...]] = ("small-molecule", "ppi", "snapshot")

#: MD を流さないモードの名前。**文字列を散らさない。**
#: 列の扱い・但し書きの本文・絵の符号化がこの値で分岐するので、綴りを 1 か所に置く。
SNAPSHOT_MODE: Final = "snapshot"
