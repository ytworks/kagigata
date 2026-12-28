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

# **CSS とページの骨組みは `viewer_skin.py` にある**（行数の上限で切り出した。
# 線は「データ契約を持つか」で、`DATA_KEYS` と JS は対なのでここに残す）。
# ここから再公開し続ける — `viewer_page.py` が `assets.CSS` / `assets.PAGE` で引く。
from .viewer_skin import CSS, MD_ABOUT, PAGE, SNAPSHOT_ABOUT

#: 3Dmol.js の取得元。**版を固定する**（描画と選択の意味が版で動く）。
THREEDMOL_URL: Final[str] = "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js"

#: 埋め込む JSON が持たなければならない鍵。**JS が読むものと 1 対 1。**
#: 単体テストが両側を照合する（片方だけ変えると絵が静かに壊る）。
DATA_KEYS: Final[tuple[str, ...]] = (
    "row_id",
    "source_mode",
    # **点の半径の予備値（Å）。** 点群が無い成果物では `r68` が空なので、
    # 検索クエリが使う宣言値をページが持って描く。
    "default_radius_a",
    # **投入構造 1 つか。** 表の列と帯の文言がこれで変わる。
    "single_frame",
    "coord_frame",
    "analysis_version",
    "ranking_version",
    "snapshot_score_version",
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
    // **測っていない値では濾さない。** 空のティアを「どのティアでもない」と
    // 読むと、投入構造 1 つの成果物では全点が消える（実測で空ページになった）。
    // MD の成果物にとっても改善で、ティアの記録が無い行が静かに消えなくなる。
    if (point.tier && tiers.indexOf(point.tier) < 0) { return false; }
    if (types.indexOf(point.type) < 0) { return false; }
    if (!showCandidates && point.candidate) { return false; }
    if (!showUnobserved && point.snapshot_detected === false) { return false; }
    // **`null` は「測っていない」。** 0 と同じに畳むと、占有率の無い点が
    // 「一度も成立しなかった候補」の扱いで隠れる（真実と逆の意味の箱を
    // 押させることになる）。
    if (point.occupancy !== null) {
      if (!showUnobserved && point.occupancy <= 0) { return false; }
      if (point.occupancy < minOcc) { return false; }
    }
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
  var metals = ["Zn", "Mg", "Ca", "Fe", "Mn", "Cu", "Na", "K", "Co", "Ni"];
  metals = metals.concat(metals.map(function (elem) { return elem.toUpperCase(); }));
  if (DATA.reference.text) {
    viewer.addModel(DATA.reference.text, "pdb");
    viewer.setStyle({model: 0}, {cartoon: {color: "#d9d9d9", opacity: 0.7}});
    for (var i = 0; i < DATA.ligand_chains.length; i++) {
      // PPI では相手鎖が「リガンド」。入力 PDB に入っているので色を変えるだけ。
      viewer.setStyle({model: 0, chain: DATA.ligand_chains[i]},
                      {cartoon: {color: "#5fa8d3"}});
    }
    // 単原子の金属には cartoon も stick もない。
    viewer.addStyle({model: 0, elem: metals}, {sphere: {scale: 0.45}});
    models = 1;
  }
  var sdf = DATA.ligands[byId("pose").value];
  if (sdf) {
    // 低分子は入力 PDB に無いので別モデルとして重ねる。
    viewer.addModel(sdf, "sdf");
    viewer.setStyle({model: models}, {stick: {colorscheme: "cyanCarbon", radius: 0.16}});
    viewer.addStyle({model: models, elem: metals}, {sphere: {scale: 0.45}});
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
    if (opacity === undefined) { opacity = 0.65; }
    if (point.snapshot_detected === false || point.occupancy === 0) { opacity = 0.2; }
    // **半径の予備値はページが持つ。** 点群が無い成果物（投入構造 1 つ）では
    // `r68` が空なので、検索クエリが使う宣言値を描く — 0.5 Å の予備値だと
    // 「許容半径はこれ」という読みと食い違う。
    var radius = point.r68 > 0 ? point.r68 : DATA.default_radius_a;
    var chosen = selectedId === point.id;
    shapes.push(viewer.addSphere({
      center: {x: point.x, y: point.y, z: point.z},
      // **`false` だけを「平均点に意味が無い」と読む。** `null` は
      // 「多峰性を検めていない」（1 点では検査が走らない）なので、小さく薄く
      // 描くと検めた結果のように見える。
      radius: DATA.single_frame ? radius : (point.localized === false ? 0.2 : Math.max(radius, 0.25)),
      color: chosen ? "#ff00ff" : colour,
      opacity: point.localized === false ? Math.min(opacity, 0.25) : opacity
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

// **空の列を表に出さない。** 投入構造 1 つでは占有率・寿命・ティア・r68 が
// すべて空なので、そのまま出すと 4 列が空欄の表になる（読み手は壊れたと思う）。
// 代わりに測った列を出す。**どちらの並びも `DATA.points` の鍵だけを使う**
// （新しい測定を増やさない）。
var MD_COLUMNS = [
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

var SNAPSHOT_COLUMNS = [
  {key: "rank", title: "選択順", num: true},
  {key: "type", title: "種"},
  {key: "residue", title: "相手残基"},
  {key: "interaction", title: "相互作用"},
  {key: "score", title: "幾何スコア", num: true, digits: 3},
  {key: "strict", title: "strict 充足", num: true, digits: 2},
  {key: "buried", title: "覆った面積 (Å²)", num: true, digits: 1},
  {key: "distance", title: "距離 (Å)", num: true, digits: 2},
  {key: "atoms", title: "リガンド原子"}
];

var COLUMNS = DATA.single_frame ? SNAPSHOT_COLUMNS : MD_COLUMNS;

function renderTable(points) {
  var sorted = points.slice().sort(function (a, b) {
    var left = a[sortKey], right = b[sortKey];
    if (left === right) {
      if (a.rank === b.rank) { return a.id - b.id; }
      if (a.rank === null) { return 1; }
      if (b.rank === null) { return -1; }
      return a.rank - b.rank;
    }
    if (left === null || left === undefined) { return 1; }
    if (right === null || right === undefined) { return -1; }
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
__all__ = ["CSS", "DATA_KEYS", "JS", "MD_ABOUT", "PAGE", "SNAPSHOT_ABOUT", "THREEDMOL_URL"]
