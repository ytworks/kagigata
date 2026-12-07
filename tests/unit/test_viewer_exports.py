"""視覚出力（PyMOL の色・2D 相互作用図・3D ノートブック）。**CPU のみ。**

ここが守るのは「絵が嘘をつかないこと」である。数値の検査は
`test_tail_integration.py` と `test_output_schema.py` が持つ。絵に固有の
壊れ方は 3 つあり、どれも落ちずに静かに起きる:

1. 種を語彙に足して色を足し忘れる → 既定の色に倒れる（白い球は背景に溶けた）
2. 残基ラベルが潰れる → 挿入コードと負の残基番号が別の残基に化ける
3. ノートブックが開けない JSON になる → Jupyter が黙って「壊れています」と言う
"""

from __future__ import annotations

from kagigata.exports import colours
from kagigata.io.vocabulary import PHARMACOPHORE_TYPES, TIERS


# --------------------------------------------------------------------------
# 色の網羅性
# --------------------------------------------------------------------------
def test_every_pharmacophore_type_has_a_colour() -> None:
    """**語彙の全種に色がある。**

    修正前のコードでは `LumpedHydrophobe` が表に無く、`COLOURS.get(..., "white")`
    が働いて**疎水接触の主役が白い球**で描かれていた（実測で、低分子の run の
    rank 1 がその種）。色が無いことは例外にならず既定の色に倒れるので、
    機械に数えさせるしかない。
    """
    missing = [name for name in PHARMACOPHORE_TYPES if name not in colours.COLOURS]
    assert not missing, f"色の無いファーマコフォア種: {missing}"


def test_the_pymol_and_css_tables_cover_the_same_types() -> None:
    """**PyMOL の色名と CSS の色は 1 行で対になっている。**

    2 つの表に分けると片方だけに種が足され、同じ点が PyMOL とノートブックで
    別の色に出る。そうなると、どちらが正しいか読み手には分からない。
    """
    for name, entry in colours.COLOURS.items():
        assert entry.pymol, f"{name} に PyMOL の色名が無い"
        assert entry.css.startswith("#"), f"{name} の CSS 色が 16 進でない: {entry.css!r}"
        assert len(entry.css) == 7, f"{name} の CSS 色の桁が違う: {entry.css!r}"


def test_distinguishable_hydrophobe_colours() -> None:
    """**`Hydrophobe` と `LumpedHydrophobe` は別の色。**

    同じ疎水接触から 2 通りの座標定義（構成原子と基の重心）で行が出るので、
    同じ色だと重なった球が 1 つに見え、どちらの定義の点か絵から読めない。
    """
    assert colours.COLOURS["Hydrophobe"].css != colours.COLOURS["LumpedHydrophobe"].css
    assert colours.COLOURS["Hydrophobe"].pymol != colours.COLOURS["LumpedHydrophobe"].pymol


def test_an_unknown_type_is_loud_not_invisible() -> None:
    """知らない種は**目立つ色**にする。白は背景に溶けて気付けなかった。"""
    fallback = colours.colour_of("NotAFamily")
    assert fallback == colours.FALLBACK
    assert fallback.pymol not in {"white", "grey80"}


def test_every_tier_has_an_opacity() -> None:
    """ティアの語彙と透明度の表が対応する。"""
    missing = [tier for tier in TIERS if tier not in colours.TRANSPARENCY]
    assert not missing, f"透明度の無いティア: {missing}"
    # core がいちばん濃い（絵の主張の強さがティアと一致する）。
    assert colours.opacity_of("core") > colours.opacity_of("supporting")
    assert colours.opacity_of("supporting") > colours.opacity_of("marginal")


def test_the_pymol_script_uses_the_shared_table() -> None:
    """PyMOL スクリプトの色は共有の表から来る（2 か所に持たない）。"""
    from kagigata.exports import pymol_out

    projected = dict(pymol_out.COLOURS)
    transparency = dict(pymol_out.TRANSPARENCY)
    assert projected == {name: entry.pymol for name, entry in colours.COLOURS.items()}
    assert transparency == colours.TRANSPARENCY
