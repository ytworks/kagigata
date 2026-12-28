"""自己完結ビューアの**ページを組む**。`viewer_html.py` から切り出し（600 行の上限）。

あちらは「どんなデータを埋めるか」、ここは「そのデータをどう HTML にするか」。
`viewer_assets.py` が骨（HTML / CSS / JS）を持ち、ここがそれを埋める。
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from ..io.vocabulary import PHARMACOPHORE_TYPES, TIERS
from . import viewer_assets as assets
from .colours import colour_of


def _checkbox(group: str, value: str, *, checked: bool, swatch: str = "") -> str:
    mark = " checked" if checked else ""
    dot = f'<span class="swatch" style="background:{swatch}"></span>' if swatch else ""
    return (
        f'        <label><input type="checkbox" data-group="{group}" '
        f'value="{html.escape(value)}"{mark}> {dot}{html.escape(value)}</label>'
    )


def _network_section(data: dict[str, Any], exports_dir: Path) -> str:
    """2D 図の節。**HTML をページの中に埋め込む**（`iframe srcdoc`）。"""
    frames: list[str] = []
    for mode in sorted(data["lignetwork"]):
        record = data["lignetwork"][mode]
        path = str(record.get("path") or "")
        if not path:
            frames.append(
                f"<p>{html.escape(mode)}: 図を書いていない — "
                f"{html.escape(str(record.get('note') or ''))}</p>"
            )
            continue
        source = Path(path)
        if not source.is_file():
            source = exports_dir / Path(path).name
        if not source.is_file():
            frames.append(f"<p>{html.escape(mode)}: {html.escape(path)} が読めない</p>")
            continue
        text = source.read_text(encoding="utf-8", errors="replace")
        # **推定値ならその旨を図の上に出す**（レビュー指摘 [P2]）。
        # 「太さが占有率」とだけ書くと、群の値を実測値として読まれる。
        estimated = bool(record.get("estimated_occupancy"))
        caption = (
            "辺の太さは<strong>推定値</strong>（フレーム単位の記録から原子ごとに"
            "分けられなかったので、その接触の群全体の占有率を使っている）"
            if estimated
            else "辺 1 本が 1 つの端点で、<strong>太さは成立フレームの割合</strong>"
        )
        if data["single_frame"]:
            estimated = False
            caption = "投入した 1 構造で検出した接触を示す。<strong>辺の太さは一定</strong>"
        frames.append(
            f"<h2>{html.escape(mode)}</h2>"
            + ('<div class="banner AMBER">推定値を含む図です。</div>' if estimated else "")
            + f'<p class="meta">{caption}。図を右クリックすると画像として保存できる。'
            f"元のファイル: <code>{html.escape(Path(path).name)}</code></p>"
            f'<iframe class="net" srcdoc="{html.escape(text, quote=True)}"></iframe>'
        )
    if not frames:
        return (
            "<p>2D 相互作用図は低分子だけ。PPI ではリガンドの分子"
            "（<code>ligand.sdf</code>）が無く、ProLIF の LigNetwork は"
            "それを要求する。</p>"
        )
    return "\n".join(frames)


def _notes_section(data: dict[str, Any]) -> str:
    if not data["notes"]:
        return "<p>落としたものは無い。</p>"
    items = "".join(
        f"<li>{html.escape(str(note['reason']))} — "
        f"<code>{html.escape(str(note['what']))}</code></li>"
        for note in data["notes"]
    )
    return f'<ul class="notes">{items}</ul>'


def render_page(data: dict[str, Any], exports_dir: Path) -> str:
    """埋め込むデータからページの文字列を作る。"""
    present_types = {point["type"] for point in data["points"]}
    # **語彙の順に並べる**（出た種だけを出す。全部出すと押せない箱が並ぶ）。
    type_boxes = (
        "\n".join(
            _checkbox("type", name, checked=True, swatch=colour_of(name).css)
            for name in PHARMACOPHORE_TYPES
            if name in present_types
        )
        or '        <p class="meta">点が無い。</p>'
    )
    tier_boxes = "\n".join(_checkbox("tier", tier, checked=True) for tier in TIERS)
    pose_options = "".join(
        f'<option value="{html.escape(pose)}">{html.escape(pose)}</option>'
        for pose in data["poses"]
    )
    return assets.PAGE % {
        "title": html.escape(f"kagigata — {data['row_id']}"),
        "heading": html.escape(f"kagigata — {data['row_id']} のファーマコフォア"),
        "row_id": html.escape(data["row_id"]),
        "source_mode": html.escape(data["source_mode"] or "（不明）"),
        "coord_frame": html.escape(data["coord_frame"]),
        "analysis_version": html.escape(str(data["analysis_version"])),
        "score_version": (
            "幾何スコア版 " + html.escape(str(data["snapshot_score_version"]))
            if data["single_frame"]
            else "順位付け版 " + html.escape(str(data["ranking_version"]))
        ),
        "hide_md": " hidden" if data["single_frame"] else "",
        "about": assets.SNAPSHOT_ABOUT if data["single_frame"] else assets.MD_ABOUT,
        "reference_source": html.escape(data["reference"]["source"] or "（記録なし）"),
        "frame_verdict": html.escape(data["frame_verdict"]),
        "verdict_note": html.escape(data["verdict_note"]),
        "pose_options": pose_options,
        "tier_boxes": tier_boxes,
        "type_boxes": type_boxes,
        "threedmol_url": assets.THREEDMOL_URL,
        "network": _network_section(data, exports_dir),
        "notes": _notes_section(data),
        "claims": html.escape(data["claims"]),
        "css": assets.CSS,
        "js": assets.JS,
        # **スクリプトを閉じ得る綴りを逃がす。** `</script>` はページを途中で
        # 終わらせ、`<!--` は HTML のスクリプトデータの状態遷移を起こす。
        # PDB にも SDF にも出ない綴りだが、出たらページ全体が壊れる。
        "data": json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"),
    }


__all__ = ["render_page"]
