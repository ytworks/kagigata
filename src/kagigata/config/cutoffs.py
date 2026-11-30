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
