"""2D 相互作用図に差し込む帯。**表示だけで、何にも依存しない。**

`lignetwork.py` から切り出した（あちらが 600 行の上限に当たったとき、
依存を持たないこの部分が唯一の無害な継ぎ目だった — `records_for` と
`write_lignetwork` を分けると循環 import になる）。

帯が要るのは、**HTML だけを受け取った人**のためである。JSON の記録には
「推定値である」「占有率ではない」と書いてあっても、図を開いた人はそれを見ない。
"""

from __future__ import annotations

#: レビュー指摘 [P2]: JSON には `estimated_occupancy=true` が入るのに、図には
#: 何も出ていなかった。**HTML だけ受け取った人には実測値に見える。**
ESTIMATE_BANNER = (
    '<div style="padding:10px 14px;background:#fffaf0;color:#b7791f;'
    'font:13px sans-serif;border-bottom:1px solid #e2d8c3">'
    "<strong>辺の太さに推定値を含みます。</strong>"
    "フレーム単位の記録から原子ごとに分けられなかった辺には、"
    "その接触の群全体の占有率を使っています。"
    "</div>"
)


#: **投入構造 1 つの図。** 太さを占有率と読ませない。
#:
#: 辺の太さは prolif が `weight * 6` で描くので、1 フレームでは全辺が同じ太さに
#: なる。それ自体は正しいが、**説明文が「太さは占有率」と言っていると嘘になる**
#: （占有率を測っていない）。図だけを受け取った人のために帯で言う。
#: 警告色にしない — MD を流していないことは異常ではなく、この図の前提である。
SINGLE_FRAME_BANNER = (
    '<div style="padding:10px 14px;background:#f5f8ff;color:#2d3748;'
    'font:13px sans-serif;border-bottom:1px solid #d8dee9">'
    "<strong>MD を流していない 1 構造の図です。</strong>"
    "辺の太さは一定で、占有率ではありません（時間の情報が無いので測っていない）。"
    "辺が在ることは、その原子とその残基のあいだに presence のカットオフを満たす"
    "接触が投入構造にあったことだけを意味します。ラベルの距離は"
    "その 1 構造の原子対の平均です。"
    "</div>"
)


def with_banner(html: str, banner: str) -> str:
    """帯を差し込む。**自分が書いた HTML の文字列操作**に留める。

    prolif の内部には触らない（版が動いた日に壊れる）。`<body>` の直後に
    足すだけなので、あちらの描画には関係しない。
    """
    if not banner:
        return html
    marker = "<body>"
    if marker not in html:
        return banner + html
    return html.replace(marker, marker + "\n" + banner, 1)


__all__ = ["ESTIMATE_BANNER", "SINGLE_FRAME_BANNER", "with_banner"]
