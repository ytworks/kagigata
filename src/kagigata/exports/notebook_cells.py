"""3D ノートブックのセルの中身。**`notebook.py` から切り出してある**（600 行の上限）。

あちらは「何を複製して、どんな JSON を組むか」、ここは「ノートブックに入る
Python のソース」。

## なぜセルがただの定数か

**データを 1 か所に持つため。** ノートブックは実行時に `pharmacophores.csv` と
`viewer/viewer.json` を読むので、成果物の数値はノートブックの中に複製されない。
だからセルのソースは run に依らず同じで、定数で足りる。利用者が色や絞り込みを
書き換えても、数値はずれない。

## なぜ読めるコードを置くか（kagigata の関数を呼ばないか）

ノートブックの値は「開いて、直せる」ことである。`kagigata.exports` の関数を
呼ぶだけのセルにすると、色を変えたい利用者が製品のソースを書き換えることに
なる。だから py3Dmol の呼び出しはここに素で書く。

**公式イメージには py3Dmol も Jupyter も入っていない**（ロックを触らない判断）。
このノートブックは利用者の Jupyter で開くもので、CI では実行しない。
"""

from __future__ import annotations

from typing import Final

#: 先頭の説明。`{...}` は `notebook.py` が埋める。
INTRO: Final[str] = """\
# {title}

**kagigata が出したファーマコフォアを、標的とリガンドに重ねて見る。**

| | |
|---|---|
| 行 | `{row_id}`（`{source_mode}`） |
| 座標系 | `{coord_frame}` — **入力 PDB の座標系**。だから入力構造にそのまま重ねられる |
| 参照構造 | `{reference_source}` |
| 解析版 / 順位付け版 | `{analysis_version}` / `{ranking_version}` |
| `frame_verdict` | **{frame_verdict}** |

## 何を見るか

**点がポケットの中にあるか。** 外に飛んでいれば参照座標系の復元が壊れている
（`local_frame_rmsd` と `frame_verdict` の列も見ること）。これが数値では
気付けない壊れ方で、だからこの絵がある。

{verdict_note}

## 読むときの但し書き

{claims}

## 要るもの

このノートブックは **py3Dmol** を使う。公式イメージには入っていないので、
開く環境に入れること:

```
pip install py3Dmol
```

**py3Dmol は表示時に 3Dmol.js を、2D 図は vis-network を、どちらも CDN から
読む。** ネットワークの無い環境では図が出ない（セルはエラーにならず、
空の枠が出る）。
"""

#: 絵に映る構造についての但し書き。**MD の代表フレームではない。**
LIMITS: Final[str] = """\
## 限界（絵を信じる前に）

- **映っている構造は入力 PDB とドッキングポーズで、MD の代表フレームではない。**
  ファーマコフォアの座標は MD 全体の統計（平均と広がり）だが、骨組みとして
  描いているのは入力構造である。リガンドが MD 中にどれだけ動いたかは
  `ligand_rmsd_from_start_a` と `ligand_rmsd_second_half_a` の列で見ること。
- **`localized` が false の行は平均点に意味が無い**（多峰の雲を平均すると、
  フィーチャが一度も存在しない座標が出る）。薄く細い球で描いてあるので、
  そのまま設計の制約にしないこと。
- **占有率 0 の行は一度も成立しなかった候補**（`candidate_not_observed`）。
  既定では描かない。`SHOW_UNOBSERVED = True` で出せるが、**測っていない制約**
  であることを忘れないように。
- スコアが順位付けるのは持続性と再現性であって、結合自由エネルギーへの寄与では
  ない。種をまたいだ順位は支持できない（`rank_within_type` を見ること）。
"""

#: 2D 図の節の説明。
LIGNETWORK_INTRO: Final[str] = """\
## 2D 相互作用図（LigPlot 風）

**辺の太さが占有率**（シミュレーション中でその接触が成立していたフレームの割合）。
1 本の辺が出力 CSV の主の行 1 行に対応する。

ProLIF の `LigNetwork` は**対話的な HTML** を作るもので、画像ファイルを書く
機能を持たない（`save_png()` はノートブックの中でブラウザに
ダウンロードさせる仕組みで、CLI からは使えない）。だから:

- `{html_name}` … ブラウザで開ける HTML（`exports/` に置いてある）
- 下のセル … この場で描き、その次のセルで PNG として落とす
"""

#: py3Dmol の読み込み。
IMPORTS: Final[str] = '''\
import io
import json
import pathlib

import pandas as pd

try:
    import py3Dmol
except ModuleNotFoundError as error:  # pragma: no cover - 利用者の環境
    raise ModuleNotFoundError(
        "py3Dmol が無い。`pip install py3Dmol` で入れること"
        "（公式イメージには入っていない。ロックを触らない判断のため）"
    ) from error

# **ノートブックと同じディレクトリを見る。** Jupyter は作業ディレクトリを
# ノートブックの場所にするので、これで `exports/` を指す。別の場所から
# 開いたときはここを書き換える。
HERE = pathlib.Path.cwd()

VIEWER = json.loads((HERE / "viewer" / "viewer.json").read_text(encoding="utf-8"))


def read_rows(path):
    """出力 CSV を読む。**先頭の `#` 行だけを飛ばす。**

    `pd.read_csv(comment="#")` は値の中の `#` でも切るので使わない
    （`flags` と `notes` に入り得る）。製品側の読み方と同じにしてある。
    """
    with open(path, encoding="utf-8") as handle:
        body = "".join(line for line in handle if not line.startswith("#"))
    return pd.read_csv(io.StringIO(body))


POINTS = read_rows(HERE / "pharmacophores.csv")
print(f"{len(POINTS)} 行、ポーズ {sorted(POINTS['binding_mode_id'].unique())}")
print(POINTS.groupby(["tier", "pharmacophore_type"]).size())
'''

#: 絞り込みの変数。**ここを書き換えて再実行するのが使い方。**
FILTERS: Final[str] = """\
# ----------------------------------------------------------------------
# 絞り込み。**ここを書き換えて下のセルを再実行する。**
# ----------------------------------------------------------------------

# **ポーズ（結合モード）。** 順位はポーズの中でだけ意味がある。別のポーズを
# 重ねると**別の仮説を重ねる**ことになるので、既定は 1 つだけ。
POSE = "pose_0"

# 出すティア。`core` がはっきり、`marginal` が薄く描かれる。
TIERS = ["core", "supporting", "marginal"]

# この占有率より下の点を出さない（0.0 なら全部）。
MIN_OCCUPANCY = 0.0

# **同じ接触の別の座標定義**も出すか（`candidate_of` が埋まっている行）。
# グアニジニウムの `PosN`（単原子）と `Guanidine`（基全体）は 1.2 Å 違うので、
# 両方見ると「どの定義で照合するか」を選べる。
SHOW_ALTERNATIVE_DEFINITIONS = True

# **一度も成立しなかった候補**（占有率 0、`candidate_not_observed`）も出すか。
# 既定は出さない — 測っていない制約を絵にすると、あるものとして読まれる。
SHOW_UNOBSERVED = False

# ラベルを出すティア。全部出すと文字で埋まって構造が見えない。
LABEL_TIERS = ["core"]


def selected(points):
    chosen = points[points["binding_mode_id"] == POSE]
    chosen = chosen[chosen["tier"].isin(TIERS)]
    chosen = chosen[chosen["occupancy"].fillna(0.0) >= MIN_OCCUPANCY]
    if not SHOW_ALTERNATIVE_DEFINITIONS:
        chosen = chosen[chosen["candidate_of"].isna()]
    if not SHOW_UNOBSERVED:
        chosen = chosen[chosen["occupancy"].fillna(0.0) > 0.0]
    # 座標の無い行は描けない（点が定義できなかった接触）。
    return chosen.dropna(subset=["x", "y", "z"])


SHOWN = selected(POINTS)
print(f"{len(SHOWN)} 点を描く（全 {len(POINTS)} 行のうち）")
if len(SHOWN) == 0:
    # **空の絵の理由を言う。** いちばん多いのは POSE の取り違えで、
    # そのポーズに行が無いだけのことがある。
    print("描く点が無い。あるポーズ:", sorted(POINTS["binding_mode_id"].unique()))
    print(f"いまの POSE={POSE!r} / TIERS={TIERS} / MIN_OCCUPANCY={MIN_OCCUPANCY}")
"""

#: 3D の組み立て。
VIEW: Final[str] = """\
# ----------------------------------------------------------------------
# 3D。標的 ＋ リガンド ＋ ファーマコフォア。
# ----------------------------------------------------------------------
RECEPTOR_COLOUR = "#d9d9d9"
LIGAND_COLOUR = "#5fa8d3"
CONTACT_COLOUR = "#8c8c8c"

# 種 → 色、ティア → 不透明度。**表は kagigata が持つ**（PyMOL スクリプトと
# 同じ色でなければ、どちらが正しいか分からない）。書き換えれば変わる。
COLOURS = VIEWER["colours"]
OPACITY = VIEWER["opacity"]


def build_view(points, width=950, height=700):
    view = py3Dmol.view(width=width, height=height)

    # --- model 0: 参照構造（入力 PDB そのもの。座標系の基準） ---
    # **無いこともある。** CSV の `reference_pdb` は相対パスなので、`report` を
    # 別の作業ディレクトリから叩くと外れる（理由は `VIEWER["notes"]`）。
    # そのときは点だけを描く — 座標は CSV にあるので絵は成立する。
    models = 0
    if VIEWER["reference"]["path"]:
        reference = (HERE / VIEWER["reference"]["path"]).read_text(encoding="utf-8")
        view.addModel(reference, "pdb")
        view.setStyle({"model": 0}, {"cartoon": {"color": RECEPTOR_COLOUR, "opacity": 0.7}})
        models = 1

        # PPI では相手鎖が「リガンド」。入力 PDB に入っているので色を変えるだけ。
        for chain in VIEWER["ligand_chains"]:
            view.setStyle({"model": 0, "chain": chain}, {"cartoon": {"color": LIGAND_COLOUR}})
    else:
        print("参照構造が無いので点だけを描く:", VIEWER["notes"])

    # --- 接触している残基を棒で出す ---
    # **原子の通し番号で選ぶ。** 残基番号で選ぶと挿入コードを区別できず、
    # `113` の選択が `113A` も掴む（PyMOL スクリプトで実際に直した欠陥）。
    # 番号は kagigata が参照 PDB を読んで解いてある。
    serials = sorted(
        {
            serial
            for label in set(points["_residue_label"])
            for serial in VIEWER["residues"].get(label, {}).get("serials", [])
        }
    )
    if serials:
        view.addStyle({"model": 0, "serial": serials}, {"stick": {"color": CONTACT_COLOUR}})

    # --- 低分子のリガンド（入力 PDB に無いので別モデル） ---
    ligand = VIEWER["ligands"].get(POSE)
    if ligand:
        view.addModel((HERE / ligand["path"]).read_text(encoding="utf-8"), "sdf")
        view.setStyle({"model": models}, {"stick": {"colorscheme": "cyanCarbon", "radius": 0.16}})

    # --- ファーマコフォア ---
    for _, point in points.iterrows():
        colour = COLOURS.get(point["pharmacophore_type"], VIEWER["fallback_colour"])
        opacity = OPACITY.get(point["tier"], 0.3)
        radius = float(point["r68"]) if point["r68"] == point["r68"] else 0.5
        localized = str(point["localized"]).strip().lower() == "true"
        view.addSphere(
            {
                "center": {"x": float(point["x"]), "y": float(point["y"]), "z": float(point["z"])},
                # **`localized` が false の点は小さく薄く描く。** 平均点に意味が
                # 無い行なので、同じ大きさで出すと同じ確かさに見える。
                "radius": max(radius, 0.25) if localized else 0.2,
                "color": colour,
                "opacity": opacity if localized else min(opacity, 0.25),
            }
        )
        # 方向のある種（H 結合の向き、環の法線）は矢印も出す。
        if point["direction_x"] == point["direction_x"]:
            start = {"x": float(point["x"]), "y": float(point["y"]), "z": float(point["z"])}
            view.addArrow(
                {
                    "start": start,
                    "end": {
                        axis: start[axis] + 2.0 * float(point[f"direction_{axis}"])
                        for axis in ("x", "y", "z")
                    },
                    "radius": 0.08,
                    "color": colour,
                }
            )
        if point["tier"] in LABEL_TIERS:
            view.addLabel(
                f"#{point['rank']} {point['pharmacophore_type']} {point['_residue_label']}"
                f" occ={point['occupancy']:.2f}",
                {
                    "position": {
                        "x": float(point["x"]),
                        "y": float(point["y"]),
                        "z": float(point["z"]),
                    },
                    "backgroundColor": colour,
                    "backgroundOpacity": 0.65,
                    "fontColor": "white",
                    "fontSize": 10,
                },
            )

    # **ポケットに寄せる。** 全体に合わせると点が小さすぎて見えない。
    if serials:
        view.zoomTo({"model": 0, "serial": serials})
    else:
        view.zoomTo()
    return view


VIEW = build_view(SHOWN)
VIEW.show()
"""

#: 残基ラベルを行に足す。**綴りを組み立てずに引く。**
RESIDUE_LABEL: Final[str] = """\
# **ラベルを作らずに引く。** 綴りを 2 か所で組むと（`ASP113A.A` に挿入コードを
# 入れ忘れるなど）、照合表の鍵と食い違って**接触残基の棒が静かに出なくなる**。
# kagigata が行ごとに解いて `viewer.json` に入れてある。
POINTS["_residue_label"] = POINTS["interaction_id"].map(VIEWER["row_residue"])
unmapped = int(POINTS["_residue_label"].isna().sum())
if unmapped:
    print(f"注意: {unmapped} 行に残基ラベルが無い（`viewer.json` が古い可能性）")
print(f"接触残基 {len(VIEWER['residues'])} 個:", sorted(VIEWER["residues"])[:20])
if VIEWER["residues_not_in_reference"]:
    # 参照 PDB に無い残基（膜は系の組み立て時に足すので、脂質の接触は
    # 入力 PDB に相手が居ない）。点は描けるが棒は出ない。
    print("参照 PDB に無い残基:", VIEWER["residues_not_in_reference"])
"""

#: 凡例。
LEGEND: Final[str] = """\
from IPython.display import HTML

rows = "".join(
    f'<tr><td style="background:{css};width:2em"></td><td><code>{name}</code></td></tr>'
    for name, css in VIEWER["colours"].items()
)
tiers = "".join(
    f"<tr><td><code>{tier}</code></td><td>不透明度 {value}</td></tr>"
    for tier, value in VIEWER["opacity"].items()
)
HTML(
    "<table><tr><th colspan=2>ファーマコフォアの種</th></tr>"
    + rows
    + "</table><table><tr><th colspan=2>ティア</th></tr>"
    + tiers
    + "</table>"
)
"""

#: 2D 図（低分子のみ）。
LIGNETWORK: Final[str] = """\
# ----------------------------------------------------------------------
# 2D 相互作用図。**辺の太さが占有率。**
# ----------------------------------------------------------------------
from kagigata.exports.lignetwork import read_ligand, records_for, build_network

# **そのポーズの配位子が無いこともある**（POSE を書き換えたとき）。
if POSE not in VIEWER["ligands"]:
    raise KeyError(
        f"{POSE} の配位子（ligand.sdf）が複製されていない。"
        f"あるのは {sorted(VIEWER['ligands'])}"
    )

ligand = read_ligand(HERE / VIEWER["ligands"][POSE]["path"])
drawn = records_for(
    POINTS[POINTS["binding_mode_id"] == POSE].to_dict("records"),
    ligand,
    min_occupancy=VIEWER["lignetwork_min_occupancy"],
)
print(f"{len(drawn.edges)} 本の辺")
for item in drawn.dropped:
    print("落とした:", item["reason"], "—", item["what"])

# **出す辺が無い状態は設定で起こり得る**（閾値を上げた、候補の行しか無い）。
# そのときは図を組まずにそう言う。
NETWORK = build_network(drawn, ligand) if drawn.edges else None
if NETWORK is None:
    print("出す辺が無いので描かない。VIEWER['lignetwork_min_occupancy'] を下げて試すこと")
else:
    NETWORK.display()
"""

#: PNG として落とすセル。**CLI から PNG は出せない**ので、ここが唯一の経路。
SAVE_PNG: Final[str] = """\
# **これが PNG を得る唯一の経路。** `LigNetwork.save_png()` は
# `canvas.toDataURL()` をブラウザにダウンロードさせる JavaScript で、
# ノートブックの外（CLI）からは使えない。上のセルを実行した後に実行すること。
if NETWORK is None:
    print("図が無いので保存できない（上のセルを見ること）")
else:
    NETWORK.save_png()
"""


__all__ = [
    "FILTERS",
    "IMPORTS",
    "INTRO",
    "LEGEND",
    "LIGNETWORK",
    "LIGNETWORK_INTRO",
    "LIMITS",
    "RESIDUE_LABEL",
    "SAVE_PNG",
    "VIEW",
]
