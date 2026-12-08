"""ファーマコフォア種の**色とティアの透明度。ここが唯一の表。**

視覚出力が 2 つ以上になった時点で、色の表を 2 か所に持つと静かに食い違う。
PyMOL スクリプトとノートブック（py3Dmol）で同じ点が別の色に出ると、
**どちらが正しいか読み手には分からない**。だから種ごとに「PyMOL の色名」と
「CSS の色」を 1 行で並べて持ち、両方の出力がここから読む。

**単体テストが `PHARMACOPHORE_TYPES` との網羅性を検査する。** これが要る理由は
実際の欠陥があったため — `LumpedHydrophobe` が表に無く、`COLOURS.get(..., "white")`
が働いて**疎水接触の主役が白い球で描かれていた**（実測: `runs/ff-verify` の
rank 1 が `LumpedHydrophobe`）。語彙に種を足したときに色を足し忘れると、
出力は落ちずに「既定の色」に倒れるので、機械に数えさせるしかない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from ..io.vocabulary import PHARMACOPHORE_TYPES, TIERS


@dataclass(frozen=True)
class Colour:
    """1 つのファーマコフォア種の色。**同じ色を 2 つの語彙で言う。**"""

    #: PyMOL の色名（`color <name>, <object>`）。
    pymol: str
    #: CSS / 3Dmol.js の色（`#rrggbb`）。py3Dmol は CSS の色名も受けるが、
    #: **16 進で書く** — 色名の解釈はブラウザに依るので、PyMOL と同じ色に
    #: 見えることを保証できない。
    css: str


#: 種 → 色。**慣例に寄せる**（ドナー = 青、アクセプタ = 赤、疎水 = 黄、芳香 = 緑）。
#: 16 進は PyMOL のその色名の RGB に合わせてある（`marine` = 0.0/0.5/1.0 など）。
COLOURS: Final[dict[str, Colour]] = {
    "Donor": Colour("blue", "#0000ff"),
    "Acceptor": Colour("red", "#ff0000"),
    "Aromatic": Colour("green", "#00ff00"),
    "Hydrophobe": Colour("yellow", "#ffff00"),
    # **環や脂肪鎖**全体の疎水フィーチャ。`Hydrophobe`（原子 1 個）と**別の色**に
    # する。同じ接触から両方の行が出るので（基の重心と構成原子の 2 通りの座標
    # 定義）、同じ色だと重なった球が 1 つに見えて「どちらの定義の点か」が
    # 絵から読めない。`Hydrophobe` の黄に対して橙にする。
    "LumpedHydrophobe": Colour("orange", "#ff8000"),
    "PosIonizable": Colour("marine", "#0080ff"),
    "NegIonizable": Colour("salmon", "#ff8080"),
    "ZnBinder": Colour("purple", "#800080"),
}

#: 表に無い種の色。**語彙を足して色を足し忘れたとき**に出るので、
#: 目立つ色にしてテストでも捕まえる（白は背景に溶けて気付けなかった）。
FALLBACK: Final[Colour] = Colour("magenta", "#ff00ff")

#: ティア → 透明度（0 = 不透明）。`core` をはっきり見せる。
TRANSPARENCY: Final[dict[str, float]] = {"core": 0.0, "supporting": 0.4, "marginal": 0.7}

#: 表に無いティアの透明度。
DEFAULT_TRANSPARENCY: Final[float] = 0.7


def colour_of(pharmacophore_type: str) -> Colour:
    """その種の色。知らない種は `FALLBACK`（目立つ色）。"""
    return COLOURS.get(str(pharmacophore_type), FALLBACK)


def transparency_of(tier: str) -> float:
    """そのティアの透明度。知らないティアは最も薄い。"""
    return TRANSPARENCY.get(str(tier), DEFAULT_TRANSPARENCY)


def opacity_of(tier: str) -> float:
    """そのティアの**不透明度**（py3Dmol は透明度ではなくこちらを受ける）。"""
    return round(1.0 - transparency_of(tier), 3)


__all__ = [
    "COLOURS",
    "DEFAULT_TRANSPARENCY",
    "FALLBACK",
    "PHARMACOPHORE_TYPES",
    "TIERS",
    "TRANSPARENCY",
    "Colour",
    "colour_of",
    "opacity_of",
    "transparency_of",
]
