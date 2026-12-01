"""ProLIF の相互作用カットオフ。**2 セット定義する。**

`presence` がティア分けを駆動し、`strict` が `geom_quality` を駆動する。
両者の占有率の差が**結果のカットオフ感度**そのもので、それを出すかどうかが
「再現可能な解析」と「誰も記録していない閾値に結論が静かに依存した解析」の
分かれ目になる。

値は ProLIF の既定を出発点にし、strict はそれより厳しくしている。
**全て明示的に渡す**（既定に委ねない）。既定は版で動く。

`config/schema.py` から切り出した。モデルではなくデータであり、
`schema.py` が 600 行の上限に当たったときの自然な継ぎ目だった。
"""

from __future__ import annotations

from typing import Any, Final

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
    # **芳香環の積み重なり。F2F と E2F を別に取る。**
    #
    # ProLIF の `PiStacking` は両者の合成だが、**環の置き方が違うので潰すと
    # 設計指示が失われる**（計画 §1.3）。したがって合成版は使わず、下位種を
    # 別の相互作用として有効にし、`interaction_subtype` に出す。
    #
    # **有効にしていなかったので、検証した全系で π スタッキングが 1 件も
    # 出ていなかった**（実測）。MDM2–p53 のように芳香サブサイトが正解の系で、
    # 正解の一部を検出できていなかったことになる。
    #
    # 値は ProLIF の既定（F2F 5.5 Å / 面の角 0-35° / 法線-重心の角 0-33°、
    # E2F 6.5 Å / 50-90° / 0-30° / 交差半径 1.5 Å）。
    "FaceToFace": {"distance": 5.5, "plane_angle": (0, 35), "normal_to_centroid_angle": (0, 33)},
    "EdgeToFace": {
        "distance": 6.5,
        "plane_angle": (50, 90),
        "normal_to_centroid_angle": (0, 30),
        "intersect_radius": 1.5,
    },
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
    # strict は距離を詰め、面の角を狭める（他の種と同じ方針）。
    "FaceToFace": {"distance": 4.5, "plane_angle": (0, 25), "normal_to_centroid_angle": (0, 25)},
    "EdgeToFace": {
        "distance": 5.5,
        "plane_angle": (60, 90),
        "normal_to_centroid_angle": (0, 22),
        "intersect_radius": 1.5,
    },
    "MetalDonor": {"distance": 2.5},
    "MetalAcceptor": {"distance": 2.5},
}
