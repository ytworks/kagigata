"""自己完結の 3D ビューア（1 枚の HTML）。**ブラウザで開くだけ。**

PyMOL スクリプトと同じ役目（座標系の取り違えを目で捕まえる）だが、3 つ違う:

1. **低分子のリガンドが映る。** `.pml` は入力 PDB だけを読むので、入力 PDB に
   存在しない低分子は現在の視覚出力に一切映らない。ここでは
   `pose_<n>/system/ligand.sdf`（ドッキングポーズ、入力座標系）を重ねる。
2. **何も入れずに開ける。** 構造も点も**ページの中に埋め込む**ので、
   ファイル 1 つで完結する（隣のファイルも、Python も、Jupyter も要らない）。
3. **その場で絞り込める。** ティア・種・占有率・ポーズを押して切り替えられ、
   表の行を押すとその点に寄る。

## なぜ notebook をやめたか

オーナー判断（2026-12-08）: 「HTML でできるなら notebook である必要はない」。
notebook は開く側に `pip install py3Dmol` と Jupyter を要求し、セルを順に
実行させる。HTML なら**ダブルクリックで開く**。利用者にとっての負担が違う。

## 何が埋め込まれ、何が外から来るか

| もの | どこから |
|---|---|
| 参照構造（入力 PDB）・配位子の SDF | **ページの中**（文字列として埋め込む） |
| ファーマコフォアの点と指標 | **ページの中**（JSON として埋め込む） |
| 2D 相互作用図 | **ページの中**（`iframe srcdoc`。元の HTML も別に残す） |
| 3Dmol.js | CDN（同梱しない。読めなければページ上でそう言う） |

座標が埋め込みなので、**成果物を移しても動く**（CSV の `reference_pdb` は
相対パスで作業ディレクトリに依る、という弱点がここで消える）。

## 接触残基は原子の通し番号で選ぶ

3Dmol の選択で残基番号を使うと**挿入コードを区別できない**（`resi 113` が
`113A` も掴む。PyMOL スクリプトでは `resi 113A` と書いて直した [P1] 欠陥）。
そこで参照 PDB をここで読んで `(鎖, 残基番号, 挿入コード)` を原子の通し番号に
解き、ページは `serial` で選ぶ。`serial` は 3Dmol の文書にある選択項目で、
PDB の 7-11 桁をそのまま読む（実測で 3Dmol のパーサを確認）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..files import atomic_write, sha256_of
from ..inputs.pdb_atoms import selected_atoms
from ..io.schema import CLAIMS, COORD_FRAME, SNAPSHOT_CLAIMS
from ..io.vocabulary import SNAPSHOT_MODE, TIERS
from .colours import COLOURS, FALLBACK, opacity_of
from .cooccurrence import DEFAULT_COORD_TOLERANCE_A
from .ligand_atoms import float_of, normalise_pdb_chain, residue_label, text_of
from .viewer_page import render_page

#: 成果物の名前。
VIEWER_NAME = "pharmacophores.html"

#: `frame_verdict` ごとの注意書き。**RED は座標を信用しない。**
#:
#: レビュー指摘 [P2]: ここに閾値（「1.0 Å 未満」）を書いていたが、閾値は設定で
#: 動く（`frame.verdict_green_a` / `verdict_amber_a`）。`verdict_green_a=1.5` なら
#: RMSD 1.4 Å は GREEN なのに「1.0 Å 未満」と表示した。**閾値を書かず、記録された
#: 判定と実測の RMSD を出す。**
VERDICT_NOTES = {
    "GREEN": (
        "frame_verdict は GREEN。ポケット局所フィットの RMSD が run の GREEN の"
        "閾値を下回っており、座標はそのまま設計の制約に使える。"
    ),
    "AMBER": (
        "frame_verdict は AMBER。300 K の主鎖の熱運動がこの範囲に入るので、"
        "剛直な界面でも AMBER になる（実測で陽性対照の barnase が 1.1391 Å）。"
        "おおむね使えるが、1〜2 Å の食い違いを前提に読むこと。"
    ),
    "RED": (
        "frame_verdict は RED。この行の座標は信用しないこと。点がポケットの外に"
        "見えても、それは参照座標系の復元がずれているということで、点の位置の"
        "情報ではない。"
    ),
    # **判定が 1 件も無い成果物を GREEN と断定しない**（レビュー指摘 [P2]）。
    "UNKNOWN": (
        "frame_verdict が記録されていない。参照座標系の品質を確かめられないので、"
        "**座標をそのまま設計の制約に使う前に `local_frame_rmsd` 列を見ること。**"
    ),
    # **投入構造 1 つ。** `UNKNOWN` を出してはいけない — あの注記は
    # 「`local_frame_rmsd` 列を見ること」と言うが、その列も空なので**循環する**
    # （実測でそうなった）。ここでは言葉でより強い真を言う。
    "SINGLE_FRAME": (
        "**投入した 1 つの構造をそのまま解析している（MD なし）。** 座標は入力 PDB の"
        "座標そのもので、重ね合わせをしていないので frame_verdict と "
        "local_frame_rmsd は空である — 0 でも GREEN でもない。球の半径も測定では"
        "ない（点群が無いので r68 は空。検索クエリが使う宣言値で描いてある）。"
        "占有率・寿命・再現性・信頼区間・ティアの列は空で、**ポーズが動かなかった"
        "ことの証拠ではない**。"
    ),
}

#: 点 1 つに持たせる列。**使う列だけを埋め込む**（全列を入れるとページが
#: 重くなり、何を読んでいるかも曖昧になる）。
_POINT_COLUMNS = (
    "rank",
    "tier",
    "occupancy",
    "r68",
    "localized",
    "interaction_type",
    "pharmacophore_type",
    "point_definition",
    "mean_distance_a",
    "mean_lifetime_ns",
    "snapshot_score",
    "snapshot_rank",
    "snapshot_detected",
    "Q_strict",
    "contact_buried_a2",
    "ligand_atom_names",
    "binding_mode_id",
    "candidate_of",
)


def _reference_model(pdb_text: str) -> str:
    """3Dmol の既定の altloc 選択に依存せず、解析に使った位置を表示する。"""
    lines = pdb_text.splitlines(keepends=True)
    selected = set(selected_atoms(lines))
    model = []
    for index, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            model.append(line)
            break
        if line.startswith(("ATOM  ", "HETATM")):
            if index not in selected:
                continue
            line = line[:16] + " " + line[17:]
        model.append(line)
    return "".join(model)


def atom_serials_by_residue(pdb_text: str) -> tuple[dict[str, list[int]], int]:
    """参照 PDB の `(鎖, 残基番号, 挿入コード)` → 原子の通し番号。

    **桁の切り方を 3Dmol に合わせる**（実測でパーサを確認）: 通し番号は
    7-11 桁、鎖は 22 桁、残基番号は 23-26 桁、挿入コードは 27 桁。
    ここがずれると存在しない番号を選んで棒が出ない。

    **最初のモデルだけを読む。** NMR の構造は `MODEL` が複数あり、通し番号が
    モデルごとに振り直される。3Dmol が最初に見せるのも先頭モデルである。

    返すのは `(対応表, 通し番号が読めなかった原子の数)`。
    """
    serials: dict[str, list[int]] = {}
    unreadable = 0
    for line in pdb_text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            serial = int(line[6:11])
        except ValueError:
            # hybrid-36 など桁あふれの綴り。番号で選べないので数えて報告する。
            unreadable += 1
            continue
        # **PDB の鎖欄だけを解析と同じ規則で正規化する**（空欄 → `A`）。
        # CSV 側では正規化しない — レビュー指摘 [P2]: `ASP113` が鎖 A と B の
        # 両方にある参照構造に鎖欄が空の旧 CSV を渡すと、警告なしで鎖 A に
        # 棒が付いた。CSV の空欄は「帰属が記録されていない」であって「鎖 A」ではない。
        label = residue_label(
            line[17:20].strip(),
            line[22:26].strip(),
            line[26:27],
            normalise_pdb_chain(line[21:22]),
        )
        serials.setdefault(label, []).append(serial)
    return serials, unreadable


def _direction_of(row: dict[str, Any]) -> list[float] | None:
    components = [float_of(row.get(f"direction_{axis}")) for axis in ("x", "y", "z")]
    if any(value is None for value in components):
        return None
    return [float(value) for value in components]  # type: ignore[arg-type]


def _boolean(value: Any) -> bool | None:
    """空は None（検めていない）。"""
    text = text_of(value).lower()
    if text in ("true", "false"):
        return text == "true"
    return None


def _point_of(index: int, row: dict[str, Any], label: str) -> dict[str, Any] | None:
    """1 行を点にする。座標が無い行は `None`（描けない）。"""
    centre = [float_of(row.get(axis)) for axis in ("x", "y", "z")]
    if any(value is None for value in centre):
        return None
    occupancy = float_of(row.get("occupancy"))
    # **順位は `rank` か `snapshot_rank`。** 投入構造 1 つでは前者が空で、
    # 0 のまま並べると表の既定の並びが崩れる。
    rank = float_of(row.get("rank"))
    if rank is None:
        rank = float_of(row.get("snapshot_rank"))
    rank_label = f"#{int(rank)} " if rank is not None else ""
    detected = _boolean(row.get("snapshot_detected"))
    if detected is None and "candidate_not_observed" in text_of(row.get("flags")):
        detected = False
    return {
        "id": index,
        "x": centre[0],
        "y": centre[1],
        "z": centre[2],
        "r68": float_of(row.get("r68")) or 0.0,
        "rank": int(rank) if rank is not None else None,
        "snapshot_detected": detected,
        "tier": text_of(row.get("tier")),
        "type": text_of(row.get("pharmacophore_type")),
        "interaction": text_of(row.get("interaction_type")),
        "definition": text_of(row.get("point_definition")),
        "residue": label,
        "pose": text_of(row.get("binding_mode_id")) or "pose_0",
        "occupancy": occupancy,
        "distance": float_of(row.get("mean_distance_a")),
        "lifetime": float_of(row.get("mean_lifetime_ns")),
        # **投入構造 1 つで測った列。** MD の行では空になる（表には出ない）。
        "score": float_of(row.get("snapshot_score")),
        "strict": float_of(row.get("Q_strict")),
        "buried": float_of(row.get("contact_buried_a2")),
        "atoms": text_of(row.get("ligand_atom_names")),
        # **空は `None`（「多峰性を検めていない」）。** `False` に畳むと、
        # 1 点しか無い成果物の全点が「平均点に意味が無い」として小さく薄く描かれ、
        # 検めた結果のように見える。
        "localized": _boolean(row.get("localized")),
        # **方向の種類。** `axial`（環の法線）は正負が等価な軸なので、矢印を
        # 片側だけに出すと環の一方の面が選ばれたように見える（レビュー指摘 [P2]）。
        "dir_kind": text_of(row.get("dir_kind")),
        "candidate": bool(text_of(row.get("candidate_of"))),
        "direction": _direction_of(row),
        "label": (
            f"{rank_label}{text_of(row.get('pharmacophore_type'))} {label}"
            + (f" occ={occupancy:.2f}" if occupancy is not None else "")
        ),
    }


def _serials_for(
    label: str, row: dict[str, Any], serials: dict[str, list[int]]
) -> tuple[list[int], list[str]]:
    """その残基の原子の通し番号。**鎖が決まらないときは空と候補の鎖を返す。**

    レビュー指摘 [P2]: 鎖欄が空の旧 CSV を、`ASP113` が鎖 A と B の両方にある
    参照構造に当てると、**警告なしで鎖 A に棒が付いた**（PDB の空欄を `A` に
    する規則を CSV 側にも当てていた）。CSV の空欄は「帰属が記録されていない」
    であって「鎖 A」ではない。

    - 行に鎖があれば、そのラベルで引く（従来どおり）。
    - 行に鎖が無ければ、鎖を外した綴りで候補を探す。**1 つなら使い、
      複数なら使わずに候補を返す**（推測で片方に付けない）。
    """
    if label in serials:
        return sorted(serials[label]), []
    if text_of(row.get("protein_chain")):
        return [], []
    # 鎖の記録が無い行。鎖だけが違う候補を探す。
    candidates = {key.rsplit(".", 1)[1]: key for key in serials if key.rsplit(".", 1)[0] == label}
    if len(candidates) == 1:
        return sorted(serials[next(iter(candidates.values()))]), []
    return [], sorted(candidates)


def _worst_verdict(rows: list[dict[str, Any]]) -> str:
    """最悪の `frame_verdict`。**1 件も無ければ `UNKNOWN`。**

    レビュー指摘 [P2]: 既定が `GREEN` だったので、判定が記録されていない成果物を
    「品質は良い」と断定していた。無いことは良いことではない。
    """
    order = {"GREEN": 0, "AMBER": 1, "RED": 2}
    found = [text_of(row.get("frame_verdict")) for row in rows]
    return max(
        (verdict for verdict in found if verdict in order),
        key=lambda verdict: order[verdict],
        default="UNKNOWN",
    )


def _worst_fit_rmsd(rows: list[dict[str, Any]]) -> float | None:
    """記録された `local_frame_rmsd` の最大値。**実測値を帯に出すため。**"""
    values = [float_of(row.get("local_frame_rmsd")) for row in rows]
    measured = [value for value in values if value is not None]
    return max(measured) if measured else None


def _chains_of(rows: list[dict[str, Any]], column: str) -> list[str]:
    return sorted({text_of(row.get(column)) for row in rows} - {""})


def build_data(
    rows: list[dict[str, Any]],
    *,
    reference_pdb: str | Path,
    ligand_sdfs: dict[str, Path],
    source_mode: str,
    row_id: str,
    lignetwork: dict[str, Any] | None = None,
    analysis_version: str = "",
    ranking_version: str = "",
    snapshot_score_version: str = "",
    expected_sha256: frozenset[str] = frozenset(),
    coord_tolerance_a: float | None = None,
) -> dict[str, Any]:
    """ページに埋め込む JSON。**鍵は `viewer_assets.DATA_KEYS` と 1 対 1。**

    `analysis_version` / `ranking_version` は**その成果物を作った版**。
    空なら「不明」と出す（レビュー指摘 [P2]: 現在の定数を書いていたので、
    解析版 18 の CSV から作ったページが「解析版 42」と自称した）。

    `expected_sha256` は解析時に記録した参照 PDB のハッシュ**の集合**（ポーズごと）。
    1 つなら照合する（レビュー指摘 [P1]）。**2 つ以上なら矛盾しているので
    照合できず、重ね合わせを止める**（レビュー指摘 [P2] 2 巡目: 矛盾する記録を
    空として扱っていたので、どちらにも一致しない 3 つ目の PDB が GREEN で
    埋め込まれた）。
    """
    notes: list[dict[str, Any]] = []
    reference = Path(reference_pdb)
    pdb_text = ""
    actual_sha = sha256_of(reference) if text_of(reference_pdb) and reference.is_file() else ""
    if not text_of(reference_pdb):
        # **そもそも記録が無い**（行が 0 の成果物など）。「見つからない」と
        # 書くと存在しないパスを探したように読めるので、区別する。
        notes.append(
            {
                "reason": "出力 CSV に参照 PDB が記録されていない"
                "（行が 0 件の成果物など）。構造を埋め込んでいないので、"
                "点とリガンドだけを描く",
                "what": "",
            }
        )
    elif not reference.is_file():
        # **無い参照は推測しない。** CSV の値は相対パスで、`report` を別の
        # 作業ディレクトリから叩くと外れる。点だけを描き、理由をページに出す。
        notes.append(
            {
                "reason": f"参照 PDB {reference} が見つからない"
                "（CSV の値は相対パスで、作業ディレクトリに依る）。"
                "構造を埋め込んでいないので、点だけを描く",
                "what": str(reference),
            }
        )
    elif len(expected_sha256) > 1:
        # **記録が矛盾していたら照合できない**（レビュー指摘 [P2]）。
        # 空として扱うと、どちらにも一致しない 3 つ目の PDB が GREEN で
        # 埋め込まれた。照合できないなら重ねない。
        notes.append(
            {
                "reason": "ポーズごとに記録された参照 PDB のハッシュが矛盾している。"
                "どれが解析時の構造か決められないので、**重ね合わせを止めた**",
                "what": sorted(value[:12] + "…" for value in expected_sha256),
            }
        )
    elif expected_sha256 and actual_sha not in expected_sha256:
        # **差し替えられた構造に古い点を重ねない**（レビュー指摘 [P1]）。
        # 実測の壊れ方: 参照原子の X を 11 Å から 71 Å に動かすと、点は 11 Å の
        # ままで**ページは警告なしの GREEN** だった。重ね合わせを止める。
        recorded = next(iter(expected_sha256))
        notes.append(
            {
                "reason": f"参照 PDB {reference} の中身が解析時と違う"
                f"（記録 {recorded[:12]}… / 現在 {actual_sha[:12]}…）。"
                "点は解析時の構造から出ているので、**この PDB に重ねると数 Å ずれる**。"
                "構造を埋め込んでいないので、点だけを描く",
                "what": str(reference),
            }
        )
    else:
        pdb_text = _reference_model(reference.read_text(encoding="utf-8", errors="replace"))
    serials, unreadable = atom_serials_by_residue(pdb_text)
    if unreadable:
        notes.append(
            {
                "reason": "通し番号が読めない原子があった（桁あふれの綴り）。"
                "その原子は接触残基の棒に出ない",
                "what": f"{unreadable} 原子",
            }
        )

    points: list[dict[str, Any]] = []
    residues: dict[str, dict[str, Any]] = {}
    #: 参照 PDB には在るが鎖が決まらなかった残基（「参照に無い」とは別の事実）。
    undecided: set[str] = set()
    skipped = 0
    for index, row in enumerate(rows):
        label = residue_label(
            row.get("protein_resname"),
            row.get("protein_resseq"),
            row.get("protein_icode"),
            row.get("protein_chain"),
        )
        point = _point_of(index, row, label)
        if point is None:
            skipped += 1
            continue
        points.append(point)
        if label not in residues:
            found, ambiguous = _serials_for(label, row, serials)
            residues[label] = {"serials": found, "n_atoms": len(found)}
            if ambiguous:
                # **「参照に無い」とは別に扱う**（レビュー指摘）。参照 PDB には
                # 在るのに鎖が決まらないので、両方を並べると矛盾して見える。
                undecided.add(label)
                notes.append(
                    {
                        "reason": "出力 CSV に鎖の帰属が無く、参照 PDB の複数の鎖に"
                        "同じ残基がある。**どの鎖か決められないので棒を出さない**"
                        "（点は描く）",
                        "what": f"{label} → 鎖 {ambiguous}",
                    }
                )
    if skipped:
        notes.append(
            {"reason": "座標の無い行（点を定義できなかった接触）", "what": f"{skipped} 行"}
        )
    # **鎖が決まらなかった残基は「参照に無い」に入れない。** ページ上で
    # 「複数の鎖に存在」と「参照 PDB に無い」が同時に出ていた（レビュー指摘）。
    missing = sorted(
        label
        for label, entry in residues.items()
        if not entry["serials"] and label not in undecided
    )
    if missing and pdb_text:
        notes.append(
            {
                "reason": "参照 PDB に無い残基（膜は系の組み立て時に足すので、"
                "脂質の接触は入力 PDB に相手が居ない）。点は描けるが棒は出ない",
                "what": missing,
            }
        )

    ligands: dict[str, str] = {}
    for mode, sdf in sorted(ligand_sdfs.items()):
        path = Path(sdf)
        if not path.is_file():
            notes.append({"reason": f"{mode} の ligand.sdf が無い", "what": str(sdf)})
            continue
        ligands[mode] = path.read_text(encoding="utf-8", errors="replace")

    # **ポーズは行と埋め込んだ SDF の和にする**（レビュー指摘 [P2]）。
    # 点が 1 つも出なかったポーズでも、どの位置のリガンドを解析したかは見たい。
    poses = sorted({point["pose"] for point in points} | set(ligands)) or ["pose_0"]
    single_frame = source_mode == SNAPSHOT_MODE
    verdict = "SINGLE_FRAME" if single_frame else _worst_verdict(rows)
    fit_rmsd = None if single_frame else _worst_fit_rmsd(rows)
    note = VERDICT_NOTES.get(verdict, "")
    if fit_rmsd is not None:
        note += f"（記録された local_frame_rmsd の最大は {fit_rmsd:.4f} Å）"
    return {
        "row_id": row_id,
        "source_mode": source_mode,
        "coord_frame": COORD_FRAME,
        # **その成果物を作った版を出す。** 現在の定数を書くと、古い CSV から
        # 作ったページが新しい版を自称する（レビュー指摘 [P2]）。
        "analysis_version": analysis_version or "不明",
        # **順位付けの版は、順位を出していない成果物では名乗らない。**
        "ranking_version": ("なし" if single_frame else (ranking_version or "不明")),
        "snapshot_score_version": (snapshot_score_version or "不明") if single_frame else None,
        # **点群が無い成果物では、検索クエリが使う宣言値で球を描く。**
        # 0.5 Å の予備値だと「許容半径はこれ」という読みと食い違う。
        # **設定の許容半径を使う**（レビュー指摘 [P2]: `snapshot.coord_tolerance_a`
        # を 3.0 にしても絵は 1.5 のままだった。設定が効かない設定は、
        # 効くと読まれるぶん無いより悪い）。
        "default_radius_a": (
            (DEFAULT_COORD_TOLERANCE_A if coord_tolerance_a is None else float(coord_tolerance_a))
            if single_frame
            else 0.5
        ),
        "single_frame": single_frame,
        "frame_verdict": verdict,
        "verdict_note": note,
        "local_frame_rmsd": fit_rmsd,
        "claims": SNAPSHOT_CLAIMS if single_frame else CLAIMS,
        "reference": {
            "text": pdb_text,
            "source": str(reference) if text_of(reference_pdb) else "",
            "sha256": actual_sha,
            "expected_sha256": sorted(expected_sha256),
        },
        "ligands": ligands,
        "receptor_chains": _chains_of(rows, "protein_chain"),
        "ligand_chains": _chains_of(rows, "ligand_chain"),
        "residues": residues,
        "residues_not_in_reference": missing,
        "residues_with_undecided_chain": sorted(undecided),
        "points": points,
        "poses": poses,
        "colours": {name: entry.css for name, entry in COLOURS.items()},
        "fallback_colour": FALLBACK.css,
        "opacity": {tier: opacity_of(tier) for tier in TIERS},
        "notes": notes,
        "lignetwork": lignetwork or {},
    }


def write_viewer_html(
    exports_dir: str | Path,
    rows: list[dict[str, Any]],
    *,
    reference_pdb: str | Path,
    ligand_sdfs: dict[str, Path] | None = None,
    source_mode: str = "",
    row_id: str = "",
    lignetwork: dict[str, Any] | None = None,
    analysis_version: str = "",
    ranking_version: str = "",
    snapshot_score_version: str = "",
    expected_sha256: frozenset[str] = frozenset(),
    coord_tolerance_a: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    """自己完結の HTML を書く。返すのは `(パス, 記録)`。"""
    directory = Path(exports_dir)
    data = build_data(
        rows,
        reference_pdb=reference_pdb,
        ligand_sdfs=ligand_sdfs or {},
        source_mode=source_mode,
        row_id=row_id,
        lignetwork=lignetwork,
        analysis_version=analysis_version,
        ranking_version=ranking_version,
        snapshot_score_version=snapshot_score_version,
        expected_sha256=expected_sha256,
        coord_tolerance_a=coord_tolerance_a,
    )
    target = directory / VIEWER_NAME
    with atomic_write(target) as handle:
        handle.write(render_page(data, directory))
    record = {
        "path": str(target),
        "bytes": target.stat().st_size,
        "frame_verdict": data["frame_verdict"],
        "n_points": len(data["points"]),
        "n_residues": len(data["residues"]),
        "residues_not_in_reference": data["residues_not_in_reference"],
        "residues_with_undecided_chain": data["residues_with_undecided_chain"],
        "poses": data["poses"],
        "analysis_version": data["analysis_version"],
        "ranking_version": data["ranking_version"],
        "reference": {
            "source": data["reference"]["source"],
            "sha256": data["reference"]["sha256"],
            "expected_sha256": sorted(expected_sha256),
            "embedded": bool(data["reference"]["text"]),
        },
        "ligands_embedded": sorted(data["ligands"]),
        "notes": data["notes"],
        "note": (
            "ブラウザで開くだけ（構造も点も埋め込み）。3Dmol.js は表示時に CDN から"
            "読むので、読めない環境では 3D が出ない（表と 2D 図は出る）"
        ),
    }
    if data["single_frame"]:
        record["snapshot_score_version"] = data["snapshot_score_version"]
    return target, record


__all__ = [
    "VERDICT_NOTES",
    "VIEWER_NAME",
    "atom_serials_by_residue",
    "build_data",
    "render_page",
    "write_viewer_html",
]
