"""低分子の 2D 相互作用図（ProLIF の `LigNetwork`）。**占有率が辺の太さになる。**

LigPlot 風の図で、「どの残基がリガンドのどの原子と話しているか」を平面で見せる。
3D のページが「点がポケットの中にあるか」を見るためのものに対し、こちらは
**どの残基が相手か**を一覧するためのもの。

**辺がどの原子に付くかは `ligand_atoms.py` が決める**（600 行の上限で切り出した。
規則がレビューで 3 巡したので、占有率・重複・HTML の関心と混ぜない）。

## 何が画像で、何が画像でないか（実測、prolif 2.2.3）

- `LigNetwork.save(path)` が書くのは **HTML**。表示時に
  `https://unpkg.com/vis-network@9.0.4/...` を読むので、**見るときにネットワークが要る**。
- `LigNetwork.save_png()` は**サーバ側で PNG を書かない**。docstring に
  "Not available outside of a notebook" とあり、実体は `canvas.toDataURL()` を
  `link.click()` でブラウザにダウンロードさせる JavaScript である。

## `from_fingerprint` を使わない理由

`fp.ifp` が埋まっていない（`analysis/fingerprint.py` は `generate()` をフレーム
ごとに呼ぶだけ）という理由もあるが、**決定的なのはラベル**。あの経路の残基ラベルは
部分集合トポロジ由来で、挿入コードが落ち負の残基番号が 9999 になる場所である
（`PROGRESS.md`: `R:LEU113` と `L:TYR113A` が 1 行に混ざった [P1]）。
`identity_of` で直した帰属を、**利用者が見る図に**戻すことになる。

代わりに `LigNetwork(df, mol)` に DataFrame を直接渡す。`_make_interactions` は
protein ノードの `label` に**渡した文字列をそのまま**使い、`ResidueId.from_string`
は残基型の色を引くためだけに使う（実測）。辺の太さは `weight * 6`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..files import atomic_write
from .ligand_atoms import (
    DONOR_INTERACTIONS,
    MIN_RING_ATOMS,
    PI_INTERACTIONS,
    atom_indices_by_name,
    definition_atoms,
    float_of,
    key_atoms,
    names_of,
    protein_label,
    read_ligand,
    residue_label,
    text_of,
)


@dataclass
class Drawn:
    """2D 図に何を出して、何を落としたか。**落とした理由を必ず残す。**

    黙って消さないのはこのリポジトリの規約（オーナーの要求仕様 2026-12-01）。
    残基が 1 つ消えた図は、消えたことが分からないと「相互作用が無かった」と読める。
    """

    #: 出した辺（残基ラベル・種・リガンド原子・占有率・距離）。
    edges: list[dict[str, Any]] = field(default_factory=list)
    #: 落とした行。`{"reason": ..., "what": ...}`。
    dropped: list[dict[str, Any]] = field(default_factory=list)
    #: 2D 座標をポーズの立体配座に合わせられたか。
    used_pose_coordinates: bool = False
    #: **占有率を推定で出した辺があるか。** フレーム記録が無いと原子ごとに
    #: 分けられないので、群の値をそのまま使う（図にその旨を出す）。
    estimated_occupancy: bool = False

    def payload(self) -> dict[str, Any]:
        """記録に書ける形。"""
        residues = sorted({str(edge["protein"]) for edge in self.edges})
        reasons: dict[str, int] = {}
        for item in self.dropped:
            reasons[str(item["reason"])] = reasons.get(str(item["reason"]), 0) + 1
        return {
            "n_edges": len(self.edges),
            "n_residues": len(residues),
            "residues": residues,
            "interactions": sorted({str(edge["interaction"]) for edge in self.edges}),
            "edges": self.edges,
            "used_pose_coordinates": self.used_pose_coordinates,
            "estimated_occupancy": self.estimated_occupancy,
            "n_dropped": len(self.dropped),
            "dropped_by_reason": reasons,
            "dropped": self.dropped,
        }


def ligand_label(molecule: Any) -> str:
    """ligand ノードの残基ラベル。**分子から取る。**

    `LigNetwork` は `ResidueId.from_atom` で分子の残基を集め、df の `ligand` 段が
    **その集合に無いとタンパク質側のノードとして描く**。SDF は残基情報を持たない
    ので実測では `UNK0` になる。値は表示されないので、**分子と df で一致すること
    だけ**が要件である（だから分子から読む。固定文字列を置くと、将来 SDF に
    残基情報が入った日に配位子が受容体の残基として描かれる）。
    """
    from prolif.residue import ResidueId

    labels = [str(ResidueId.from_atom(atom)) for atom in molecule.GetAtoms()]
    if not labels:
        raise ValueError("配位子に原子が無い")
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return max(sorted(counts), key=lambda label: counts[label])


def _group_key(row: dict[str, Any]) -> tuple[str, str, str]:
    """フレーム記録と出力 CSV の行を突き合わせる鍵（束の同定）。"""
    return (
        protein_label(row),
        text_of(row.get("interaction_type")),
        text_of(row.get("ligand_feature_id")),
    )


def _record_key(record: dict[str, Any]) -> tuple[str, str, str]:
    return (
        residue_label(
            record.get("protein_resname"),
            record.get("protein_resseq"),
            record.get("protein_icode"),
            record.get("protein_chain"),
        ),
        text_of(record.get("interaction_type")),
        text_of(record.get("ligand_feature_id")),
    )


def occupancy_index(records: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """フレーム記録を束ごとに畳む。**原子ごとの占有率を出すための索引。**

    束ごとに `{run: {"n": 解析フレーム数, "hits": {定義原子の集合: フレーム集合}}}`。
    記録は**成立しなかったフレームも書いてある**（`io/frames.frame_rows`）ので、
    分母はこの記録だけで決まる（別のファイルを読まなくてよい）。
    """
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in records:
        key = _record_key(record)
        runs = index.setdefault(key, {})
        run = runs.setdefault(str(record.get("run_id") or ""), {"frames": set(), "hits": {}})
        frame = int(float_of(record.get("frame")) or 0)
        run["frames"].add(frame)
        if not bool(record.get("present")):
            continue
        atoms = frozenset(names_of(record.get("point_atoms"), ";"))
        run["hits"].setdefault(atoms, set()).add(frame)
    return index


def _measured_occupancy(
    row: dict[str, Any],
    index: dict[tuple[str, str, str], dict[str, Any]],
) -> float | None:
    """**その行の定義原子が成立したフレーム**から占有率を出す。無ければ `None`。

    レビュー指摘 [P1] 2 巡。1 巡目は `occupancy × subsite_occupancy` にしたが、
    **`subsite_occupancy` は観測点数の割合**で、同じフレームから複数の点が出る。
    実測の反例 — O1 と O6 が **12/12 フレームで同時に**接触する入力では各点が
    半分の割合になり、どちらの辺も 50% と表示された（正しくは各 100%）。
    だから**フレームを原子ごとに重複除去して数える**。

    **run 等重みにする**（計画 §4.1）。CSV の `occupancy` と同じ重み付けで
    なければ、同じ成果物の中に 2 つの占有率の定義ができる。
    """
    runs = index.get(_group_key(row))
    if not runs:
        return None
    definition = frozenset(definition_atoms(row))
    per_run: list[float] = []
    for run in runs.values():
        total = len(run["frames"])
        if not total:
            continue
        if definition:
            frames = run["hits"].get(definition, set())
        else:
            # 定義原子が無い行（fdef 由来でない点）は束として数える。
            frames = set()
            for hit in run["hits"].values():
                frames |= hit
        per_run.append(len(frames) / total)
    if not per_run:
        return None
    return sum(per_run) / len(per_run)


def _ligand_atoms_for(
    row: dict[str, Any], interaction: str, molecule: Any, by_name: dict[str, int]
) -> tuple[tuple[int, ...], str | None]:
    """その行のリガンド原子番号の並び。駄目なときは `(空, 理由)`。

    **接触原子を先に残し、定義原子はサブサイトの識別に使う**（レビュー指摘 [P2]
    2 巡目）。1 巡目は「単原子の定義を優先」にしたが、C–Br の `XBDonor` は
    `ligand_atom_names=Br2;C1` に対して `point_atoms=C1` なので C1 だけが残り、
    **占有率 100% の辺が「鍵になる原子が無い」で除外された**。`HBDonor` でも、
    CSV に記録された H7 を落として最初の隣接水素 H6 に辺が付いた。

    並べ替えは `ligand_atoms.key_atoms` が **prolif 自身のパターン**で行う
    （元素の一覧を手で持つと検出側と食い違う。フルオロメタンの F が
    `HBAcceptor` なのに描画側の一覧に F が無くて辺が 0 本になった）。
    """
    definition = definition_atoms(row)
    contacts = names_of(row.get("ligand_atom_names"), ";")
    if interaction in PI_INTERACTIONS:
        # 環の重心を計算させるので**環の全原子**が要る。接触原子（環のうち
        # 触った 1〜2 個）では重心が環の中心にならない。
        names = definition or contacts
    else:
        # **接触原子だけを使い、定義原子で並べ替える。**
        #
        # 足してはいけない（`LumpedHydrophobe` の定義は環の全原子なので、辺が
        # 触っていない原子まで抱え込む）。捨ててもいけない（サブサイトに分かれた
        # 行が同じ並びになり、`atoms[0]` が同じ原子を指す）。だから**接触原子の
        # 中で定義原子を先に出す** — O1 の行は `(O1, O6)`、O6 の行は `(O6, O1)` に
        # なり、prolif が描く `atoms[0]` が行ごとに分かれる。
        first = [name for name in definition if name in contacts]
        names = first + [name for name in contacts if name not in first]
    if not names:
        return (), "リガンド側の原子名が空"

    indices: list[int] = []
    unknown: list[str] = []
    for name in names:
        index = by_name.get(name.upper())
        if index is None:
            unknown.append(name)
        elif index not in indices:
            indices.append(index)
    if unknown:
        # **推測で埋めない。** 名前が分子に無いなら、原子の並びか命名規則が
        # 変わったということで、別の原子を指すより落ちるほうがよい。
        return (), f"分子に無い原子名: {','.join(sorted(unknown))}"

    if interaction in PI_INTERACTIONS:
        if len(indices) < MIN_RING_ATOMS:
            return (), f"環の重心に要る原子が足りない（{len(indices)} < {MIN_RING_ATOMS}）"
        return tuple(indices), None

    defined = {by_name[name.upper()] for name in definition if name.upper() in by_name}
    matched = key_atoms(interaction, indices, defined, molecule)
    if matched is not None:
        return matched, None
    if interaction in DONOR_INTERACTIONS and len(indices) < 2:
        # `atoms[1]` が描かれる種で原子が 1 つだと prolif が IndexError になる。
        return (), f"{interaction} の描画原子を決められない（原子が 1 つ）"
    # パターンに当たらない種（`Hydrophobic` など）は CSV の原子をそのまま使う。
    return tuple(indices), None


def _without_colliding_centroids(edges: list[dict[str, Any]], drawn: Drawn) -> list[dict[str, Any]]:
    """同じ `(残基, 種)` に向かう π の辺を 1 本に絞る。**絵が嘘をつくのを防ぐ。**

    レビュー指摘 [P2]: prolif 2.2.3 の `_make_interactions` は環の重心ノードの
    ID を `f"centroid({リガンド}, {残基}, {種})"` で作り、**原子集合を含めない**。
    ビフェニルの 2 環がそれぞれ同じ `PHE10.A` と `FaceToFace` 接触する入力では、
    2 行目の座標が 1 行目を上書きし、**両方の辺が同じ環を指した**。

    **固定した版ではこれを正しく描けない。** ID を分ける手段が無く（ラベルも色も
    凡例もあの文字列から引かれる）、内部を書き換えるのは版が動いた日に壊れる。
    だから**間違った絵を出す代わりに、占有率が高い環だけを描いて落とした環を
    記録に残す**。落ちた環は記録を読めば分かるが、間違った環は絵から分からない。
    """
    kept: list[dict[str, Any]] = []
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for edge in edges:
        if edge["interaction"] not in PI_INTERACTIONS:
            kept.append(edge)
            continue
        key = (str(edge["protein"]), str(edge["interaction"]))
        rival = best.get(key)
        if rival is None:
            best[key] = edge
            continue
        loser, winner = (
            (rival, edge) if float(edge["weight"]) > float(rival["weight"]) else (edge, rival)
        )
        best[key] = winner
        drawn.dropped.append(
            {
                "reason": "同じ残基・同じ種に向かう別の環（prolif 2.2.3 は重心ノードを"
                "(リガンド, 残基, 種) で作るので区別できない。占有率の高い環を描いた）",
                "what": f"{key[0]} {key[1]} 原子 {loser['atoms']}",
                "occupancy": loser["weight"],
            }
        )
    kept.extend(best[key] for key in sorted(best))
    return sorted(kept, key=lambda edge: (str(edge["protein"]), str(edge["interaction"])))


def records_for(
    rows: list[dict[str, Any]],
    molecule: Any,
    *,
    min_occupancy: float = 0.1,
    frame_records: list[dict[str, Any]] | None = None,
) -> Drawn:
    """出力 CSV の行から `LigNetwork` の DataFrame の素を作る。

    **主の行だけを使う**（`candidate_of` が空）。候補の行は同じ接触の別の座標
    定義で、2D 図では同じ辺になるので重ねる意味が無い（実測で、低分子の run は
    80 行中 70 行が候補）。

    `frame_records` を渡すと**原子ごとに成立フレームを数えて**占有率を出す。
    渡さないと群の占有率をそのまま使い、`estimated_occupancy` を立てる
    （図にその旨を出す。レビュー指摘 [P1]）。
    """
    by_name = atom_indices_by_name(molecule)
    ligand = ligand_label(molecule)
    index = occupancy_index(frame_records or [])
    drawn = Drawn()
    seen: dict[tuple[str, str, tuple[int, ...], str], dict[str, Any]] = {}
    n_candidates = 0

    for row in rows:
        if text_of(row.get("candidate_of")):
            n_candidates += 1
            continue
        interaction = text_of(row.get("interaction_type"))
        label = protein_label(row)
        occupancy = _measured_occupancy(row, index)
        if occupancy is None:
            # **記録が無いので原子ごとに分けられない。** 群の値を使い、
            # 推定であることを記録と図に出す。
            occupancy = float_of(row.get("occupancy"))
            if occupancy is not None:
                drawn.estimated_occupancy = True
        if occupancy is None or occupancy < min_occupancy:
            drawn.dropped.append(
                {
                    "reason": f"占有率が {min_occupancy} 未満（または未測定）",
                    "what": f"{label} {interaction}",
                    "occupancy": occupancy,
                }
            )
            continue
        indices, problem = _ligand_atoms_for(row, interaction, molecule, by_name)
        if problem is not None:
            drawn.dropped.append(
                {"reason": problem, "what": f"{label} {interaction}", "occupancy": occupancy}
            )
            continue

        # **鍵に定義原子も入れる。** 接触原子が同じでもサブサイトが違えば
        # 別の辺である（定義原子が接触原子に無い場合はここだけが区別する）。
        key = (label, interaction, indices, "+".join(sorted(definition_atoms(row))))
        entry = {
            "ligand": ligand,
            "protein": label,
            "interaction": interaction,
            "components": "ligand_protein",
            "atoms": indices,
            "distance": float_of(row.get("mean_distance_a")) or 0.0,
            "weight": occupancy,
        }
        existing = seen.get(key)
        if existing is None:
            seen[key] = entry
            continue
        # 同じ (残基, 種, 原子) の行が複数。**1 本の辺に畳み、占有率の大きい方を
        # 残す**（別の座標定義が同じ原子に落ちたとき）。
        drawn.dropped.append(
            {
                "reason": "同じ (残基, 種, 原子) の 2 行目（1 本の辺に畳んだ）",
                "what": f"{label} {interaction}",
                "occupancy": occupancy,
            }
        )
        if occupancy > float(existing["weight"]):
            seen[key] = entry

    if n_candidates:
        drawn.dropped.append(
            {
                "reason": "候補の行（同じ接触の別の座標定義。2D では同じ辺になる）",
                "what": f"{n_candidates} 行",
                "occupancy": None,
            }
        )
    # **並びを鍵から決める。** 入力の行順に依らせると、同じ成果物から作った図の
    # 辺の順序が経路（`run` と `report`）で変わり得る。
    drawn.edges = _without_colliding_centroids([seen[key] for key in sorted(seen)], drawn)
    return drawn


def build_network(drawn: Drawn, molecule: Any) -> Any:
    """`LigNetwork` を組む。**ポーズの立体配座に 2D を合わせる**（できれば）。

    合わせると 2D 図の左右が 3D の見え方と揃うので、2 つの出力を並べて読める。
    `GenerateDepictionMatching3DStructure` は分子によっては失敗するので、
    失敗したら素の 2D 座標に落として**どちらを使ったかを記録に残す**。
    """
    import pandas as pd
    from prolif.plotting.network import LigNetwork

    if not drawn.edges:
        # **名指しで落ちる。** 空の表を `set_index` に渡すと pandas の
        # `KeyError: "None of [...] are in the columns"` になり、ページを
        # 開いた人には何が起きたか分からない（実測で踏んだ）。
        raise ValueError(
            "出す辺が 1 本も無いので 2D 図を組めない。"
            f"落とした行: {len(drawn.dropped)} 件（理由は `Drawn.dropped`）。"
            "占有率の閾値を下げるか、候補でない行があるかを確かめること"
        )

    frame = (
        pd.DataFrame(drawn.edges)
        .set_index(["ligand", "protein", "interaction", "atoms"])
        .reindex(columns=["weight", "distance", "components"])
    )
    try:
        network = LigNetwork(frame, molecule, use_coordinates=True, flatten_coordinates=True)
    except Exception:  # pragma: no cover - 分子によっては整列が通らない
        network = LigNetwork(frame, molecule, use_coordinates=False)
        drawn.used_pose_coordinates = False
    else:
        drawn.used_pose_coordinates = True
    return network


def remove_stale(path: str | Path, payload: dict[str, Any], why: str) -> None:
    """前回の図が残っていたら消す。**古い条件の答えを `exports/` に残さない。**

    レビュー指摘 [P2] 2 巡。1 巡目は閾値で辺が 0 本になった場合、2 巡目は
    **CSV からそのポーズの行が消えた場合**（初回は `pose_0` に接触があり、
    再出力時は `pose_1` の行だけ、という状況で `lignetwork.pose_0.html` が
    そのまま開けた）。書かない判断をしたなら、古い答えも残してはいけない。
    """
    target = Path(path)
    if not target.exists():
        return
    target.unlink()
    payload["note"] = f"{payload.get('note', '')}。**前回の図は消した**（{why}）".lstrip("。")
    payload["removed_stale"] = str(target)


def write_lignetwork(
    path: str | Path,
    rows: list[dict[str, Any]],
    ligand_sdf: str | Path,
    *,
    min_occupancy: float = 0.1,
    frame_records: list[dict[str, Any]] | None = None,
) -> tuple[Path | None, dict[str, Any]]:
    """2D 相互作用図の HTML を書く。**出す辺が無ければ書かず、古い図を消す。**

    返すのは `(書いたパス or None, 記録)`。空の図を書かないのは、
    「相互作用が無い」と「閾値で全部落ちた」を見分けられなくするため —
    記録には落とした理由が残る。
    """
    molecule = read_ligand(ligand_sdf)
    drawn = records_for(rows, molecule, min_occupancy=min_occupancy, frame_records=frame_records)
    target = Path(path)
    if not drawn.edges:
        payload = drawn.payload()
        payload["note"] = "出す辺が 1 本も無いので HTML を書いていない"
        remove_stale(target, payload, "古い条件の答えを残さない")
        return None, payload

    network = build_network(drawn, molecule)
    # **`save` に書き込みハンドルを渡す**（file-like を受ける）。公開 API を
    # 使いながら、書き込みは `atomic_write` に通す。
    with atomic_write(target) as handle:
        network.save(handle)
    payload = drawn.payload()
    payload["path"] = str(target)
    payload["note"] = (
        "辺の太さは占有率。**表示時に unpkg から vis-network を読む**ので"
        "ネットワークが要る（3D のページとは依存先が別）。画像で要るときは"
        "図を右クリックして保存する"
    )
    if drawn.estimated_occupancy:
        payload["note"] += (
            "。**占有率は推定値**（フレーム記録が無いので原子ごとに分けられず、群の値を使った）"
        )
    return target, payload


__all__ = [
    "DONOR_INTERACTIONS",
    "PI_INTERACTIONS",
    "Drawn",
    "atom_indices_by_name",
    "build_network",
    "ligand_label",
    "occupancy_index",
    "protein_label",
    "read_ligand",
    "records_for",
    "remove_stale",
    "residue_label",
    "text_of",
    "write_lignetwork",
]
