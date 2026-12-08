"""自己完結ビューアの HTML・CSS・JavaScript。**`viewer_html.py` から切り出し**（600 行の上限）。

あちらは「どのデータを埋めるか」、ここは「ブラウザで何が起きるか」。

## なぜ run に依らない定数か

**この JS は全ての run で同一である。** run ごとに変わるのは埋め込む JSON
だけなので、JS の正しさは**一度確かめれば済む**（per-run のリスクではない）。
逆に言えば、CI が縛らなければならないのは**データの形**である:
`DATA_KEYS` が JS の読む鍵を宣言し、単体テストが「JS がその鍵を参照している」と
「生成したデータがその鍵を持っている」の両方を検査する。これで、片方だけを
変えて絵が静かに壊れる経路を塞ぐ。

## 3Dmol.js は CDN から読む

同梱しない（イメージもリポジトリも配布物を増やさない判断）。読めなかったときは
**黙って空の枠を出さず**、何が起きたかと対処をページ上に書く。
"""

from __future__ import annotations

from typing import Final

#: 3Dmol.js の取得元。**版を固定する**（描画と選択の意味が版で動く）。
THREEDMOL_URL: Final[str] = "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js"

#: 埋め込む JSON が持たなければならない鍵。**JS が読むものと 1 対 1。**
#: 単体テストが両側を照合する（片方だけ変えると絵が静かに壊る）。
DATA_KEYS: Final[tuple[str, ...]] = (
    "row_id",
    "source_mode",
    "coord_frame",
    "analysis_version",
    "ranking_version",
    "frame_verdict",
    "local_frame_rmsd",
    "verdict_note",
    "claims",
    "reference",
    "ligands",
    "receptor_chains",
    "ligand_chains",
    "residues",
    "residues_not_in_reference",
    "residues_with_undecided_chain",
    "points",
    "poses",
    "colours",
    "fallback_colour",
    "opacity",
    "notes",
    "lignetwork",
)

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
  :root:not([data-theme="light"]) tbody tr:hover { background: #22303d; }
  :root:not([data-theme="light"]) tbody tr.on { background: #2b3f52; }
}
"""

JS: Final[str] = """\
"use strict";

// kagigata のビューア。**DATA は run ごとに変わる唯一の部分**で、この JS は
// どの run でも同一である（だから正しさは一度確かめれば済む）。
var DATA = window.KAGIGATA_DATA;
var viewer = null;
var shapes = [];
var labels = [];
var selectedId = null;

function byId(id) { return document.getElementById(id); }

function fmt(value, digits) {
  if (value === null || value === undefined || value !== value) { return ""; }
  return Number(value).toFixed(digits);
}

// ---- 絞り込み -------------------------------------------------------------
function checkedValues(name) {
  var found = [];
  var boxes = document.querySelectorAll('input[data-group="' + name + '"]:checked');
  for (var i = 0; i < boxes.length; i++) { found.push(boxes[i].value); }
  return found;
}

function selectedPoints() {
  var pose = byId("pose").value;
  var tiers = checkedValues("tier");
  var types = checkedValues("type");
  var minOcc = Number(byId("occ").value);
  var showCandidates = byId("candidates").checked;
  var showUnobserved = byId("unobserved").checked;
  return DATA.points.filter(function (point) {
    if (point.pose !== pose) { return false; }
    if (tiers.indexOf(point.tier) < 0) { return false; }
    if (types.indexOf(point.type) < 0) { return false; }
    if (!showCandidates && point.candidate) { return false; }
    var occupancy = point.occupancy === null ? 0 : point.occupancy;
    if (!showUnobserved && occupancy <= 0) { return false; }
    if (occupancy < minOcc) { return false; }
    return true;
  });
}

// ---- 3D -------------------------------------------------------------------
function colourOf(point) {
  return DATA.colours[point.type] || DATA.fallback_colour;
}

function buildModels() {
  viewer.removeAllModels();
  var models = 0;
  if (DATA.reference.text) {
    viewer.addModel(DATA.reference.text, "pdb");
    viewer.setStyle({model: 0}, {cartoon: {color: "#d9d9d9", opacity: 0.7}});
    for (var i = 0; i < DATA.ligand_chains.length; i++) {
      // PPI では相手鎖が「リガンド」。入力 PDB に入っているので色を変えるだけ。
      viewer.setStyle({model: 0, chain: DATA.ligand_chains[i]},
                      {cartoon: {color: "#5fa8d3"}});
    }
    models = 1;
  }
  var sdf = DATA.ligands[byId("pose").value];
  if (sdf) {
    // 低分子は入力 PDB に無いので別モデルとして重ねる。
    viewer.addModel(sdf, "sdf");
    viewer.setStyle({model: models}, {stick: {colorscheme: "cyanCarbon", radius: 0.16}});
    models += 1;
  }
  return models;
}

function serialsFor(points) {
  var wanted = {};
  for (var i = 0; i < points.length; i++) {
    var entry = DATA.residues[points[i].residue];
    if (!entry) { continue; }
    for (var j = 0; j < entry.serials.length; j++) { wanted[entry.serials[j]] = true; }
  }
  return Object.keys(wanted).map(Number);
}

function draw() {
  var points = selectedPoints();
  byId("count").textContent =
    points.length + " 点を表示（全 " + DATA.points.length + " 行）";
  renderTable(points);
  if (!viewer) { return; }

  buildModels();
  for (var i = 0; i < shapes.length; i++) { viewer.removeShape(shapes[i]); }
  shapes = [];
  viewer.removeAllLabels();
  labels = [];

  // **接触残基は原子の通し番号で選ぶ。** 残基番号で選ぶと挿入コードを
  // 区別できず、113 の選択が 113A も掴む（番号は kagigata が解いてある）。
  var serials = serialsFor(points);
  if (DATA.reference.text && serials.length) {
    viewer.addStyle({model: 0, serial: serials}, {stick: {color: "#8c8c8c"}});
  }

  var withLabels = byId("labels").checked;
  for (var k = 0; k < points.length; k++) {
    var point = points[k];
    var colour = colourOf(point);
    var opacity = DATA.opacity[point.tier];
    if (opacity === undefined) { opacity = 0.3; }
    var radius = point.r68 > 0 ? point.r68 : 0.5;
    var chosen = selectedId === point.id;
    shapes.push(viewer.addSphere({
      center: {x: point.x, y: point.y, z: point.z},
      // localized が false の点は平均点に意味が無いので小さく薄く描く。
      radius: point.localized ? Math.max(radius, 0.25) : 0.2,
      color: chosen ? "#ff00ff" : colour,
      opacity: point.localized ? opacity : Math.min(opacity, 0.25)
    }));
    if (point.direction) {
      // **軸（環の法線）は両側に出す。** `dir_kind=axial` は正負が等価な軸で、
      // 固有ベクトルの符号は物理的な向きを表さない。片側だけに矢印を出すと、
      // 環の一方の面が選ばれたように見える。`polar` は片向きで正しい。
      var signs = point.dir_kind === "axial" ? [1, -1] : [1];
      for (var s = 0; s < signs.length; s++) {
        shapes.push(viewer.addArrow({
          start: {x: point.x, y: point.y, z: point.z},
          end: {x: point.x + signs[s] * 2 * point.direction[0],
                y: point.y + signs[s] * 2 * point.direction[1],
                z: point.z + signs[s] * 2 * point.direction[2]},
          radius: 0.08, color: colour,
          // 軸は先端を細くしない（向きを主張しないため）。
          mid: point.dir_kind === "axial" ? 1.0 : 0.75
        }));
      }
    }
    if (withLabels || chosen) {
      viewer.addLabel(point.label, {
        position: {x: point.x, y: point.y, z: point.z},
        backgroundColor: colour, backgroundOpacity: 0.7,
        fontColor: "white", fontSize: 10
      });
    }
  }
  if (selectedId !== null) {
    for (var f = 0; f < points.length; f++) {
      if (points[f].id === selectedId) { focusOn(points[f]); break; }
    }
  }
  viewer.render();
}

function focusOn(point) {
  // **`center()` は原子の選択条件を取る**（座標ではない）。MD の平均座標に置いた
  // 球は原子ではないので座標を渡しても選択が空になり、**カメラが原点へ飛んだ**。
  // そこでその座標に見えない原子を 1 つ置き、それを選んで中心にする。
  //
  // **モデルの番号は `addModel()` の戻り値から取る。** `getNumModels()` は
  // 3Dmol 2.4.2 に無く、呼ぶと TypeError でカメラが動かない（レビュー指摘 [P2]）。
  //
  // **`center()` だけを呼ぶ。** `zoomTo()` と `zoom()` のアニメーションを同時に
  // 始めると遠ざかる（同指摘）。倍率は変えず、中心だけを動かす。
  //
  // **アニメーションを付けない。** 移動中に別の行を選ぶと 2 つの 300 ms
  // アニメーションが重なり、最終位置が目標からずれた（実測で
  // `(-22.75, -9.50, -7.00)` の目標に対し `(-22.20, -11.08, -7.33)`。
  // リセットでも同じずれが出た。レビュー指摘 [P2]）。即座に中心を更新すれば
  // 重なりようがない。
  if (!viewer) { return; }
  var xyz = "1\\n\\nC " + point.x + " " + point.y + " " + point.z + "\\n";
  var model = viewer.addModel(xyz, "xyz");
  if (!model || typeof model.getID !== "function") { return; }
  var id = model.getID();
  viewer.setStyle({model: id}, {});  // 何も描かない（中心にするためだけの原子）
  viewer.center({model: id});
}

function resetView() {
  selectedId = null;
  draw();
  if (!viewer) { return; }
  var serials = serialsFor(selectedPoints());
  if (DATA.reference.text && serials.length) {
    viewer.zoomTo({model: 0, serial: serials});
  } else {
    viewer.zoomTo();
  }
  viewer.render();
}

// ---- 表 -------------------------------------------------------------------
var sortKey = "rank";
var sortAsc = true;

var COLUMNS = [
  {key: "rank", title: "順位", num: true},
  {key: "tier", title: "ティア"},
  {key: "type", title: "種"},
  {key: "residue", title: "相手残基"},
  {key: "interaction", title: "相互作用"},
  {key: "occupancy", title: "占有率", num: true, digits: 2},
  {key: "r68", title: "r68 (Å)", num: true, digits: 2},
  {key: "distance", title: "距離 (Å)", num: true, digits: 2},
  {key: "lifetime", title: "寿命 (ns)", num: true, digits: 2},
  {key: "atoms", title: "リガンド原子"}
];

function renderTable(points) {
  var sorted = points.slice().sort(function (a, b) {
    var left = a[sortKey], right = b[sortKey];
    if (left === null || left === undefined) { return 1; }
    if (right === null || right === undefined) { return -1; }
    if (left === right) { return a.rank - b.rank; }
    return (left < right ? -1 : 1) * (sortAsc ? 1 : -1);
  });
  // **セルの中身は textContent で入れる。** 保存済み CSV の文字列
  // （`ligand_atom_names` や残基名）を連結して innerHTML に渡すと、そこに
  // 含まれる HTML が**共有先でページを開いたときにマークアップとして解釈される**。
  // 色見本は要素として別に作る。
  var thead = byId("thead");
  var tbody = byId("tbody");
  thead.textContent = "";
  tbody.textContent = "";

  var headRow = document.createElement("tr");
  for (var c = 0; c < COLUMNS.length; c++) {
    var th = document.createElement("th");
    th.setAttribute("data-sort", COLUMNS[c].key);
    var mark = COLUMNS[c].key === sortKey ? (sortAsc ? " \\u25b2" : " \\u25bc") : "";
    th.textContent = COLUMNS[c].title + mark;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);

  for (var i = 0; i < sorted.length; i++) {
    var point = sorted[i];
    var tr = document.createElement("tr");
    tr.setAttribute("data-id", String(point.id));
    if (selectedId === point.id) { tr.className = "on"; }
    for (var j = 0; j < COLUMNS.length; j++) {
      var column = COLUMNS[j];
      var value = point[column.key];
      var text = column.digits !== undefined ? fmt(value, column.digits)
                                             : (value === null ? "" : String(value));
      var td = document.createElement("td");
      td.className = (column.num ? "num" : "") + (point.candidate ? " faint" : "");
      if (column.key === "type") {
        var swatch = document.createElement("span");
        swatch.className = "swatch";
        swatch.style.background = colourOf(point);
        td.appendChild(swatch);
      }
      td.appendChild(document.createTextNode(text));
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

// ---- 組み立て -------------------------------------------------------------
function attach() {
  var inputs = document.querySelectorAll("input, select");
  for (var i = 0; i < inputs.length; i++) {
    inputs[i].addEventListener("change", function () { selectedId = null; draw(); });
  }
  byId("occ").addEventListener("input", function () {
    byId("occval").textContent = Number(byId("occ").value).toFixed(2);
  });
  byId("reset").addEventListener("click", resetView);
  byId("png").addEventListener("click", function () {
    if (!viewer) { return; }
    var link = document.createElement("a");
    link.href = viewer.pngURI();
    link.download = DATA.row_id + "-pharmacophores.png";
    link.click();
  });
  byId("thead").addEventListener("click", function (event) {
    var key = event.target.getAttribute("data-sort");
    if (!key) { return; }
    if (key === sortKey) { sortAsc = !sortAsc; } else { sortKey = key; sortAsc = true; }
    draw();
  });
  byId("tbody").addEventListener("click", function (event) {
    var row = event.target.closest("tr");
    if (!row) { return; }
    var id = Number(row.getAttribute("data-id"));
    selectedId = selectedId === id ? null : id;
    draw();  // 選んだ点へは draw() の中で寄る（モデルを組み直すので順序が要る）
  });
  var tabs = document.querySelectorAll("nav button");
  for (var t = 0; t < tabs.length; t++) {
    tabs[t].addEventListener("click", function (event) {
      var name = event.target.getAttribute("data-tab");
      var all = document.querySelectorAll("nav button");
      for (var a = 0; a < all.length; a++) {
        all[a].setAttribute("aria-selected", all[a].getAttribute("data-tab") === name);
      }
      var panes = document.querySelectorAll(".tab");
      for (var p = 0; p < panes.length; p++) {
        panes[p].className = "tab" + (panes[p].id === "tab-" + name ? " active" : "");
      }
      if (name === "three" && viewer) { viewer.render(); }
      if (name === "net") { checkNetworkFrames(); }
    });
  }
}

function checkNetworkFrames() {
  // **2D 図も描画時に unpkg から vis-network を読む**（3D とは依存先が別）。
  // オフラインだと表は読めるのに 2D が出ないので、タブの上でそう言う。
  var warning = byId("net-offline");
  if (!warning) { return; }
  var frames = document.querySelectorAll("iframe.net");
  var broken = 0;
  for (var i = 0; i < frames.length; i++) {
    try {
      // srcdoc の iframe は親と同じ出自なので中を見られる。見られない環境
      // （file:// の制限など）では分からないので、そのときは何も主張しない。
      var inner = frames[i].contentWindow;
      if (inner && inner.document.readyState === "complete" &&
          typeof inner.vis === "undefined") {
        broken += 1;
      }
    } catch (error) {
      return;
    }
  }
  warning.style.display = broken ? "block" : "none";
}

function start() {
  attach();
  if (typeof window.$3Dmol === "undefined") {
    // **黙って空の枠を出さない。** 何が起きたかと対処を書く。
    byId("fallback").style.display = "block";
    byId("viewer").style.display = "none";
    draw();
    checkNetworkFrames();
    return;
  }
  viewer = window.$3Dmol.createViewer(byId("viewer"), {backgroundAlpha: 0});
  resetView();
}

window.addEventListener("load", start);
"""

#: ページの骨。`%(name)s` を `viewer_html.py` が埋める。
#: **`%` は書式指定なので、CSS と JS の中に素の `%` を置かないこと。**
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
    解析版 %(analysis_version)s ・ 順位付け版 %(ranking_version)s ・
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
      <fieldset>
        <legend>ティア</legend>
%(tier_boxes)s
      </fieldset>
      <fieldset>
        <legend>ファーマコフォアの種</legend>
%(type_boxes)s
      </fieldset>
      <fieldset>
        <legend>絞り込み</legend>
        <label>占有率 &ge; <output id="occval">0.00</output><br>
          <input type="range" id="occ" min="0" max="1" step="0.05" value="0" style="width:100%%">
        </label>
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
    外に飛んでいれば参照座標系の復元が壊れている（数値では気付けない壊れ方で、
    だからこの絵がある）。表の行を押すとその点に寄る。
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
    <li><strong>骨組みは入力構造で、MD の代表フレームではない。</strong>
      ファーマコフォアの座標は MD 全体の統計だが、受容体として描いているのは入力 PDB、
      低分子として描いているのは<strong>投入したドッキングポーズ</strong>である。
      MD 中にどれだけ動いたかは <code>ligand_rmsd_from_start_a</code> 列で見ること。</li>
    <li><strong><code>localized</code> が false の点は平均点に意味が無い</strong>
      （多峰の雲を平均すると、フィーチャが一度も存在しない座標が出る）。
      小さく薄い球で描いてある。</li>
    <li><strong>占有率 0 の行は一度も成立しなかった候補。</strong>
      既定では出さない。出すときは<strong>測っていない制約</strong>だと知って見ること。</li>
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


__all__ = ["CSS", "DATA_KEYS", "JS", "PAGE", "THREEDMOL_URL"]
