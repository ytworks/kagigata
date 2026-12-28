"""ビューアの**見た目**: スタイルシートとページの骨組み。

`viewer_assets.py` から切り出した（あちらが 600 行の上限に当たったとき、
切れ目はここだった）。線の引き方は**データ契約を持つかどうか**である:

- あちら（`viewer_assets.py`）は `DATA_KEYS` と JS。**この 2 つは対になっている**
  — 単体テストが「JS が読む鍵」と「データが持つ鍵」を双方向に照合するので、
  離すと片方だけ変えて絵が静かに壊れる経路ができる。
- こちら（CSS とページのテンプレート）はデータ契約を持たない。

**`%` を書かないこと。** `PAGE` は `%` 書式で埋めるので、CSS や本文に裸の `%` が
あると衝突する（単体テストが固定している）。
"""

from __future__ import annotations

from typing import Final

CSS: Final[str] = """\
:root {
  --bg: #ffffff; --fg: #1a1a1a; --muted: #666; --line: #d8d8d8;
  --panel: #f6f6f6; --accent: #2b6cb0;
  --green: #2f855a; --amber: #b7791f; --red: #c53030;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 14px/1.6 -apple-system, "Hiragino Kaku Gothic ProN", "Noto Sans JP", sans-serif;
}
header { padding: 12px 16px; border-bottom: 1px solid var(--line); }
h1 { font-size: 17px; margin: 0 0 4px; }
.meta { color: var(--muted); font-size: 12px; }
.meta code { background: var(--panel); padding: 1px 4px; border-radius: 3px; }
.banner { padding: 10px 16px; font-size: 13px; border-bottom: 1px solid var(--line); }
.banner.GREEN { background: #f0fff4; color: var(--green); }
.banner.AMBER { background: #fffaf0; color: var(--amber); }
.banner.RED { background: #fff5f5; color: var(--red); font-weight: 600; }
/* **投入構造 1 つ。警告色にしない** — MD を流していないことは異常ではなく、
   この成果物の前提である。読み飛ばされない程度に目立たせるだけにする。 */
.banner.SINGLE_FRAME { background: #f5f8ff; color: var(--fg); }
nav { display: flex; gap: 2px; padding: 8px 16px 0; border-bottom: 1px solid var(--line); }
nav button {
  border: 1px solid var(--line); border-bottom: none; background: var(--panel);
  padding: 6px 14px; cursor: pointer; font: inherit; border-radius: 4px 4px 0 0;
}
nav button[aria-selected="true"] { background: var(--bg); font-weight: 600; }
.tab { display: none; padding: 16px; }
.tab.active { display: block; }
.layout { display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
.controls { width: 250px; flex: 0 0 250px; }
.controls fieldset {
  border: 1px solid var(--line); border-radius: 5px; margin: 0 0 12px; padding: 8px 10px;
}
.controls legend { font-size: 12px; font-weight: 600; color: var(--muted); padding: 0 4px; }
.controls label { display: block; font-size: 13px; cursor: pointer; }
.swatch {
  display: inline-block; width: 11px; height: 11px; border-radius: 50%;
  vertical-align: -1px; margin-right: 4px; border: 1px solid rgba(0,0,0,.25);
}
#stage { flex: 1 1 520px; min-width: 420px; }
#viewer {
  width: 100%; height: 620px; position: relative;
  border: 1px solid var(--line); border-radius: 5px; background: #fbfbfb;
}
#fallback { padding: 24px; color: var(--red); font-size: 13px; display: none; }
.actions { margin-top: 8px; display: flex; gap: 8px; align-items: center; }
button.action {
  font: inherit; padding: 5px 12px; cursor: pointer;
  border: 1px solid var(--line); border-radius: 4px; background: var(--panel);
}
#count { color: var(--muted); font-size: 12px; }
table { border-collapse: collapse; width: 100%; font-size: 12px; }
th, td { border-bottom: 1px solid var(--line); padding: 4px 6px; text-align: left; }
th { background: var(--panel); cursor: pointer; white-space: nowrap; }
tbody tr { cursor: pointer; }
tbody tr:hover { background: #eef5fb; }
tbody tr.on { background: #ddeaf6; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.faint { color: var(--muted); }
.claims { max-width: 62em; color: var(--muted); font-size: 12px; }
iframe.net { width: 100%; height: 620px; border: 1px solid var(--line); border-radius: 5px; }
ul.notes { max-width: 62em; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #15171a; --fg: #e8e8e8; --muted: #9aa0a6; --line: #343840;
    --panel: #1e2126; --accent: #7cb3e8;
    --green: #68d391; --amber: #f6c667; --red: #fc8181;
  }
  :root:not([data-theme="light"]) #viewer { background: #1a1d21; }
  :root:not([data-theme="light"]) .banner.GREEN { background: #16251c; }
  :root:not([data-theme="light"]) .banner.AMBER { background: #2a2113; }
  :root:not([data-theme="light"]) .banner.RED { background: #2d1718; }
  :root:not([data-theme="light"]) .banner.SINGLE_FRAME { background: #1a1f2b; }
  :root:not([data-theme="light"]) tbody tr:hover { background: #22303d; }
  :root:not([data-theme="light"]) tbody tr.on { background: #2b3f52; }
}
"""


SNAPSHOT_ABOUT: Final[str] = """
    <li>入力構造の座標と、そこで検出した接触を重ねている。時間変化は測っていない。</li>
    <li>球の半径は共起の照合に使う許容幅。表の選択順は幾何スコアから決める。</li>
    <li>未観測の候補は既定で隠している。表示すると薄い球になる。</li>
"""

MD_ABOUT: Final[str] = """
    <li><strong>骨組みは入力構造で、MD の代表フレームではない。</strong>
      ファーマコフォアの座標は MD 全体の統計だが、受容体として描いているのは入力 PDB、
      低分子として描いているのは<strong>投入したドッキングポーズ</strong>である。
      MD 中にどれだけ動いたかは <code>ligand_rmsd_from_start_a</code> 列で見ること。</li>
    <li><strong><code>localized</code> が false の点は平均点に意味が無い</strong>
      （多峰の雲を平均すると、フィーチャが一度も存在しない座標が出る）。
      小さく薄い球で描いてある。</li>
    <li><strong>占有率 0 の行は一度も成立しなかった候補。</strong>
      既定では出さない。出すときは<strong>測っていない制約</strong>だと知って見ること。</li>
"""

PAGE: Final[str] = """\
<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(title)s</title>
<style>
%(css)s
</style>
</head>
<body>
<header>
  <h1>%(heading)s</h1>
  <div class="meta">
    行 <code>%(row_id)s</code> ・ %(source_mode)s ・
    座標系 <code>%(coord_frame)s</code>（入力 PDB の座標系） ・
    解析版 %(analysis_version)s ・ %(score_version)s ・
    参照 <code>%(reference_source)s</code>
  </div>
</header>

<div class="banner %(frame_verdict)s">%(verdict_note)s</div>

<nav>
  <button data-tab="three" aria-selected="true">3D</button>
  <button data-tab="net">2D 相互作用図</button>
  <button data-tab="about">記録と但し書き</button>
</nav>

<section id="tab-three" class="tab active">
  <div class="layout">
    <div class="controls">
      <fieldset>
        <legend>結合モード</legend>
        <select id="pose">%(pose_options)s</select>
        <p class="meta">順位はモードの中でだけ意味がある。重ねると別の仮説が混ざる。</p>
      </fieldset>
      <fieldset%(hide_md)s>
        <legend>ティア</legend>
%(tier_boxes)s
      </fieldset>
      <fieldset>
        <legend>ファーマコフォアの種</legend>
%(type_boxes)s
      </fieldset>
      <fieldset>
        <legend>絞り込み</legend>
        <div%(hide_md)s><label>占有率 &ge; <output id="occval">0.00</output><br>
          <input type="range" id="occ" min="0" max="1" step="0.05" value="0" style="width:100%%">
        </label></div>
        <label><input type="checkbox" id="candidates" checked>
          同じ接触の別の座標定義も出す</label>
        <label><input type="checkbox" id="unobserved">
          一度も成立しなかった候補も出す</label>
        <label><input type="checkbox" id="labels"> ラベルを全点に出す</label>
      </fieldset>
    </div>
    <div id="stage">
      <div id="viewer"></div>
      <div id="fallback">
        <strong>3Dmol.js を読み込めなかったので 3D が出ない。</strong>
        3D は表示のときに <code>%(threedmol_url)s</code> を読む。
        <strong>下の表は読める</strong>（点と指標はページに埋め込んである）。
        <strong>2D 図は別の依存先</strong>（vis-network）なので、こちらが
        読めなくても 2D は出ることがある。2D タブを見ること。
      </div>
      <div class="actions">
        <button class="action" id="reset">全体に戻す</button>
        <button class="action" id="png">PNG で保存</button>
        <span id="count"></span>
      </div>
    </div>
  </div>
  <p class="meta" style="margin-top:12px">
    <strong>点がポケットの中にあるかを見ること。</strong>
    表の行を押すとその点に寄る。
  </p>
  <table><thead id="thead"></thead><tbody id="tbody"></tbody></table>
</section>

<section id="tab-net" class="tab">
  <div id="net-offline" class="banner AMBER" style="display:none">
    <strong>2D 図を描けていない。</strong>
    2D は描画のときに <code>unpkg.com</code> から vis-network を読む
    （3D の 3Dmol.js とは<strong>別の依存先</strong>）。オフラインの端末で
    初めて開くと、表と 3D は出ても 2D だけが出ない。
  </div>
%(network)s
</section>

<section id="tab-about" class="tab">
  <h2>この絵の限界</h2>
  <ul class="notes">
%(about)s
  </ul>
  <h2>記録</h2>
  %(notes)s
  <h2>スコアが主張できること、できないこと</h2>
  <p class="claims">%(claims)s</p>
</section>

<script src="%(threedmol_url)s"></script>
<script>window.KAGIGATA_DATA = %(data)s;</script>
<script>
%(js)s
</script>
</body>
</html>
"""

__all__ = ["CSS", "MD_ABOUT", "PAGE", "SNAPSHOT_ABOUT"]
