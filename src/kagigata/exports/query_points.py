"""検索点の選び方。**どの行を kagiana の必須点にできるか**を決める。

`kagiana_query.py` から切り出してある（1 モジュール 600 行の上限。
`cooccurrence.py` と同じ扱い）。書き出しはあちら、選び方はこちら。

**空にしない**（オーナーの要求仕様 2026-12-01）。外すのは消費側の形式が要求する
条件だけで、測った不確かさ（`frame_verdict`、`localized`、区間が出ないこと）では
落とさない。落とした数と理由は `report` に書き戻し、呼び出し側が `points_note` に出す。
"""

from __future__ import annotations

from typing import Any

from ..io.schema import PHARMACOPHORE_TYPES
from .cooccurrence import (
    _frames_near,
    _is_true,
    _row_key,
    _tolerance_of,
)


def _rank_of(row: dict[str, Any]) -> int:
    """`rank` を整数にする。読めないものは末尾へ。

    `run` の経路では int、`report` の経路では CSV 由来の文字列で来る。
    **どちらでも同じ順序になる必要がある** — 文字列のまま並べると辞書順になり、
    1〜13 位の表で上位 4 点が 1・10・11・12 位になった（レビュー指摘 [P2]）。
    """
    value = row.get("rank")
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 10**9


def input_atoms_of(
    reference_pdb: str,
) -> dict[tuple[str, int, str], tuple[str, set[str]]] | None:
    """入力 PDB の `(鎖, 符号付き番号, 挿入コード)` → `(残基名, 原子名の集合)`。

    **残基名まで持つ。** レビュー指摘 [P1]: 原子名だけを見ていたので、旧版の
    成果物から `R:ASN121 → L:ARG521, NE;NH1` が出た（入力の L:521 は GLU で、
    その原子は L:ARG521A のもの）。残基名が合わなければ帰属は確定していない。

    読めなければ `None`（照合できない、の意味。空の表と区別する）。
    """
    if not reference_pdb:
        return None
    try:
        from ..frame.inputframe import atom_identities_of_pdb

        identities = atom_identities_of_pdb(reference_pdb)
    except (OSError, ValueError):
        return None
    found: dict[tuple[str, int, str], tuple[str, set[str]]] = {}
    for chain, resseq, icode, resname, name in identities:
        key = (chain, int(resseq), str(icode))
        entry = found.setdefault(key, (resname.strip().upper(), set()))
        entry[1].add(name.strip().upper())
    return found or None


def _is_hydrogen_name(name: str, resname: str) -> bool:
    """その原子名が水素か。PDB の綴り（`H`, `HA`, `1HB`, `HD21`）で判断する。

    **残基名と同じ綴りは水素にしない。** 単独の金属イオンは原子名が残基名と
    同じなので（`HG` = 水銀、`HO` = ホルミウム）、そこで取り違えない。
    """
    stripped = name.strip().upper().lstrip("0123456789")
    if not stripped.startswith("H"):
        return False
    return name.strip().upper() != resname.strip().upper()


def _side_exists_in_input(
    input_atoms: dict[tuple[str, int, str], tuple[str, set[str]]],
    chain: Any,
    resseq: Any,
    icode: Any,
    resname: Any,
    atom_names: Any,
    *,
    icode_known: bool = True,
) -> bool:
    """片側（受容体またはリガンド）の残基と構成原子が入力 PDB に実在するか。

    照合するのは**行が表示している残基 ID そのもの**で、`icode_known` が偽の
    ときはさらに「同じ鎖・番号の他の挿入コードでは通らない」ことを要求する。

    レビュー指摘 [P1]: 挿入コードを記録しない旧成果物（解析版 18・フレーム
    形式 v6）の `L:PHE524, H;N` を空欄として引くと、同名・同構成の `L:524` で
    照合が通った。点から入力 PDB の N までの距離は、表示した **524 で
    3.6612 Å**、**524A で 0.0024 Å**（実測）。

    **候補の絞り込みを「表示する ID の照合」の代わりにしてはいけない。**
    同指摘（続き）: 候補が一意に決まれば通す実装にしたので、入力が
    `L:GLU521` と `L:ARG521A` のとき、一意に照合できたのは 521A なのに
    対応表には旧行のまま **`ARG521`** と書いた（入力の 521 は GLU）。
    一意に決まった ID と表示する ID が**一致する**候補だけを認める。
    旧成果物の帰属を書き換えて「直した」ように見せることはしない — 束ね方も
    占有率もその誤った帰属の下で計算されているので、案内するのは再解析である。
    """
    try:
        number = int(str(resseq or "0"))
    except (TypeError, ValueError):
        return True  # 番号が無い（低分子側など）。この関数の対象ではない。
    chain_id = str(chain or "").strip() or "A"
    wanted_resname = str(resname or "").strip().upper()
    # **水素は入力 PDB に実在することを要求しない。**
    #
    # レビュー指摘 [P1]: `ligand_atom_names=H;N` の全原子名を要求していたので、
    # 重原子のみの入力 PDB では調製で付けた H が照合を落とし、同じ位置・同じ
    # 順位（全体 3 位・同種 1 位・GREEN）の有効な Donor が検索から消えた。
    # 点を定めるのは重原子で（`pharm/mapping.py`）、水素の所属は調製記録と
    # 結合先で決まる。入力の水素の記載有無で結果を変えてはいけない。
    names = [
        name.strip().upper()
        for name in str(atom_names or "").split(";")
        if name.strip() and not _is_hydrogen_name(name, wanted_resname)
    ]

    def matches(key: tuple[str, int, str]) -> bool:
        entry = input_atoms.get(key)
        if entry is None:
            return False  # その残基が入力に無い
        present_resname, present = entry
        if wanted_resname and wanted_resname != present_resname:
            return False  # 残基の種類が違う（`L:521` は GLU、点は ARG と言っている）
        return all(name in present for name in names)

    # **行が表示している残基でまず照合する。** ここを候補検索に置き換えると、
    # 別の挿入コードの残基で通ったことを、表示した残基の裏づけにしてしまう。
    shown = (chain_id, number, str(icode or "").strip())
    if not matches(shown):
        return False
    if icode_known:
        return True
    # 挿入コードが不明なら、他の挿入コードでも通る時点で「どちらか決まらない」。
    return not any(
        key != shown and key[0] == chain_id and key[1] == number and matches(key)
        for key in input_atoms
    )


def _atoms_exist_in_input(
    row: dict[str, Any],
    input_atoms: dict[tuple[str, int, str], tuple[str, set[str]]] | None,
    *,
    icode_trusted: bool = True,
) -> bool:
    """その行の**両側の構成原子が入力 PDB に実在する**か。

    レビュー指摘 [P1]: 旧成果物（帰属を直す前の版）から作った対応表の行が
    `R:LEU113, protein_atoms=CB;CE2` のままだった。入力の LEU113 に CB は
    あるが **CE2 は隣の TYR113A の原子**である。点を 1 つに減らしても、
    その由来は確定していない。照合できない行は必須点にも対応表にも出さない。

    `icode_trusted` が偽（帰属を直す前の解析版の成果物）なら、挿入コードの
    値を信用しない。列が無い記録も同じ扱いにする。

    照合そのものができない（入力 PDB が読めない）ときは True に倒す
    — 「入力が手元に無い」ことを「原子が存在しない」と同じに扱わない。
    """
    if not input_atoms:
        return True
    if not _side_exists_in_input(
        input_atoms,
        row.get("protein_chain"),
        row.get("protein_resseq"),
        row.get("protein_icode"),
        row.get("protein_resname"),
        row.get("protein_atoms"),
        icode_known=icode_trusted and "protein_icode" in row,
    ):
        return False
    # **PPI ではリガンド側も照合する**（リガンド側残基が出ている行だけ）。
    if str(row.get("ligand_resseq") or "").strip():
        return _side_exists_in_input(
            input_atoms,
            row.get("ligand_chain"),
            row.get("ligand_resseq"),
            row.get("ligand_icode"),
            row.get("ligand_resname"),
            row.get("ligand_atom_names"),
            icode_known=icode_trusted and "ligand_icode" in row,
        )
    return True


def _unusable_reason(
    row: dict[str, Any],
    *,
    input_atoms: dict[tuple[str, int, str], set[str]] | None,
    icode_trusted: bool,
) -> str | None:
    """この行を**検索点にできない**理由。できるなら `None`。

    ここで見るのは**消費側の形式が要求する条件だけ**で、緩められない。
    緩められる条件（同一フィーチャの重複・共起）は `select_points` 側で扱う。
    """
    if row.get("x") in ("", None):
        return "座標が無い"
    if str(row.get("pharmacophore_type", "")) not in PHARMACOPHORE_TYPES:
        return "族名が kagiana の語彙に無い"
    # **fdef の定義から出せなかった点は出さない。**
    #
    # レビュー指摘 [P1]: 出せないときは接触原子の重心に落ちるのに、族名は
    # 対応表のまま出ていた。実測 — フェノキシドには `BaseFeatures.fdef` の
    # `NegIonizable` が 0 件。kagiana は同じ fdef で候補分子のフィーチャを
    # 探すので、**その族が無い化学には原理的に当たらない点**を必須条件に
    # していた。接触は CSV に残す（実在する観測である）。ここで外すのは
    # 検索用の点だけ。
    if not _is_true(row.get("point_from_fdef")):
        return "fdef にその族の定義が無い"
    # **入力 PDB の残基に帰属できない点は出さない。**
    #
    # レビュー指摘 [P1]: 旧軌道で復元が「曖昧」として対応を外した原子に
    # 部分集合トポロジのラベルを付けたまま、第 3 必須点として
    # `LEU505.L:backbone`（入力に存在しない残基）を出していた。
    if "identity_unresolved" in str(row.get("flags") or ""):
        return "原子の帰属が決まらない"
    # **構成原子が入力 PDB に実在すること。** 旧成果物の誤統合を弾く。
    if not _atoms_exist_in_input(row, input_atoms, icode_trusted=icode_trusted):
        return "構成原子が入力 PDB に無い"
    return None


def select_points(
    rows: list[dict[str, Any]],
    top_k: int,
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]]
    | None = None,
    min_cooccurring_frames: int = 1,
    input_atoms: dict[tuple[str, int, str], set[str]] | None = None,
    icode_trusted: bool = True,
    report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """クエリに出す点を選ぶ。

    選び方は順位順で、**同じリガンドフィーチャから複数の点を出さない**。
    kagiana は全点一致を要求するので、**1 つの基を 2 箇所に置く条件**を出すと
    どの分子も満たせない（リガンドは 1 つの基を 2 箇所に置けない）。

    外すのは**消費側の形式が要求する条件**だけ（`_unusable_reason`）。
    `frame_verdict` と `localized` では落とさない:

    - `frame_verdict = RED` は座標のずれの大きさで、**点を出さない理由にならない**。
      実測で GIPR が境界を 0.044 Å 超えただけでクエリが空になった。ずれは
      `local_frame_rmsd` / `frame_verdict` 列と対応表で名指しする。
    - `localized = False` は点の雲が多峰という意味。**主峰を 1 点として出す**
      （サブサイト分割の `subsite_index` / `n_subsites` が代表点を持つ）。
      列はそのまま出すので、多峰であることは読み手に伝わる。

    **空にしない**（オーナーの要求仕様 2026-12-01）。形式の条件を通った行が
    あるのに、重複や共起の条件で全部落ちたときは、**最上位の 1 点を出す**
    （1 点なら共起の問いが立たない。同じ考え方が `write_queries_per_mode` の
    `top_k if verified else 1` に既にある）。

    `report` を渡すと、**何点が条件を満たし、どの理由で何点落ちたか**を書き戻す。
    呼び出し側はそれを `points_note` に出す（残した数だけでなく、落とした数も言う）。
    """
    # **順位は数値で並べる。** `report --query` は CSV から読み直すので
    # `rank` が文字列になり、辞書順だと 1, 10, 11, 12 が上位に来る
    # （実測: 1〜13 位の表を再出力すると上位 4 点が 1・10・11・12 位になった。
    # レビュー指摘 [P2]）。
    rejected: dict[str, int] = {}
    candidates: list[dict[str, Any]] = []
    for row in sorted(rows, key=_rank_of):
        reason = _unusable_reason(row, input_atoms=input_atoms, icode_trusted=icode_trusted)
        if reason is not None:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        candidates.append(row)

    chosen: list[dict[str, Any]] = []
    seen_features: set[Any] = set()
    # 既に選んだ点が**すべて同時に**成立していたフレームの集合。
    shared: set[tuple[str, int]] | None = None
    for row in candidates:
        # **同じリガンドフィーチャから 2 点出さない。**
        #
        # レビュー指摘: 同一モード内でも点は共起しなければならない。kagiana は
        # 全点一致を要求するので、**1 つの基を 2 箇所に置く条件**を出すと、
        # どの分子も満たせない。以前は (残基, フィーチャ) の組で見ていたので、
        # 同じフィーチャが別の残基と組んだ 2 点が両方入れた — 時間的に交互に
        # 起きている接触でも、クエリでは同時に要求される。
        #
        # フィーチャ ID が空のときは「同じ基」と断定できないので、
        # (残基, フィーチャ) の組で見る従来の判定に落ちる。**空を全部同じ基と
        # 見なして 1 点に潰すほうが危ない**（出せる点を黙って捨てる）。
        feature = str(row.get("ligand_feature_id") or "")
        key: Any = feature if feature else (row.get("protein_resseq"), feature)
        if key in seen_features:
            rejected["同じリガンド官能基の 2 点目"] = (
                rejected.get("同じリガンド官能基の 2 点目", 0) + 1
            )
            continue
        # **既に選んだ全ての点と同時に成立したフレームがあること。**
        if cooccurrence is not None:
            label = "他の点と同時に成立したフレームが無い"
            entries = cooccurrence.get(_row_key(row))
            if entries is None:
                # 記録に無い点は共起を確かめられないので出さない
                rejected["共起の記録が無い"] = rejected.get("共起の記録が無い", 0) + 1
                continue
            # **その座標の許容幅の中で**成立していたフレームだけを数える
            # （別のサブサイトのフレームを混ぜない。レビュー指摘 [P1]）。
            try:
                centre = (float(row["x"]), float(row["y"]), float(row["z"]))
            except (KeyError, TypeError, ValueError):
                rejected["座標を読めない"] = rejected.get("座標を読めない", 0) + 1
                continue
            tolerance = _tolerance_of(row)
            frames = _frames_near(entries, centre, tolerance)
            if not frames:
                # その座標では一度も成立していない
                rejected[label] = rejected.get(label, 0) + 1
                continue
            if shared is not None and len(shared & frames) < min_cooccurring_frames:
                rejected[label] = rejected.get(label, 0) + 1
                continue
            shared = frames if shared is None else (shared & frames)
        seen_features.add(key)
        chosen.append(row)
        if len(chosen) >= top_k:
            break

    # **空にしない。** 形式の条件を通った行があるのに、重複や共起で全部落ちた
    # ときは最上位の 1 点を出す（1 点なら共起の問いが立たない）。
    relaxed = ""
    if not chosen and candidates:
        chosen = [candidates[0]]
        relaxed = (
            "共起と同一官能基の条件では 1 点も残らなかったので、"
            "最上位の 1 点だけを出した（1 点なら共起の問いが立たない）"
        )

    if report is not None:
        report.update(
            {
                "n_rows": len(rows),
                # 形式の条件（`_unusable_reason`）を通った行の数。
                "n_usable": len(candidates),
                "n_written": len(chosen),
                "rejected": dict(rejected),
                "relaxed": relaxed,
            }
        )
    return chosen


__all__ = ["input_atoms_of", "select_points"]
