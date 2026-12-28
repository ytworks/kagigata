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
from .attribution import Place, attribute, centre_of, places_of
from .cooccurrence import Occupancy, _is_true
from .support import (
    cooccurrence_support,
    frames_supporting,
    is_hydrogen_name,
    same_definition,
    same_place,
)

#: 同じフィーチャに畳んだ行の棄却理由。**何を比べたか**を書く
#: （レビュー指摘 [P3]: 判定が `(族, 定義原子)` なのに「座標が同じ」と出していた）。
_FOLDED = "同じフィーチャ（定義原子が一致）の 2 行目（支持接触として数える）"


def _capped_reason(top_k: int) -> str:
    """上限で落とした点の理由。"""
    return f"上限 {top_k} 点に達した後の点"


def _rank_of(row: dict[str, Any]) -> int:
    """`rank` を整数にする。読めないものは末尾へ。

    `run` の経路では int、`report` の経路では CSV 由来の文字列で来る。
    **どちらでも同じ順序になる必要がある** — 文字列のまま並べると辞書順になり、
    1〜13 位の表で上位 4 点が 1・10・11・12 位になった（レビュー指摘 [P2]）。

    **`rank` が空なら `snapshot_rank` を読む。** 投入構造 1 つの成果物は順位を
    出さない（`score` が無い）が、`output.kagiana_top_k` は全順序を要求するので、
    読まないと上位 K が「CSV の先頭 K 行」に静かに変わる。
    """
    for name in ("rank", "snapshot_rank"):
        try:
            return int(row.get(name))  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            continue
    # **ここに落ちると上位 K が「CSV の先頭 K 行」になる。** 順位を出さない
    # 成果物では `snapshot_rank` が選択順を持つので、そちらを読む。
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
        number = int(str(resseq))
    except (TypeError, ValueError):
        return False
    chain_id = str(chain or "").strip()
    if not chain_id:
        return False  # 入力 PDB の空欄の正規化は CSV の欠測には使わない。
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
        if name.strip() and not is_hydrogen_name(name, wanted_resname)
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
    if any(row.get(name) not in (None, "") for name in ("ligand_resseq", "ligand_chain")):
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
    input_atoms: dict[tuple[str, int, str], tuple[str, set[str]]] | None,
    icode_trusted: bool,
) -> str | None:
    """この行を**検索点にできない**理由。できるなら `None`。

    ここで見るのは**消費側の形式が要求する条件だけ**で、緩められない。
    緩められる条件（同一フィーチャの重複・共起）は `select_points` 側で扱う。
    """
    if centre_of(row) is None:
        return "座標が無いか有限値でない"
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
    # **候補の行は必須点にしない。** 一覧には出すが、クエリは主の定義で作る。
    #
    # 一覧には、その部位が持つ特徴を行として出す（「その部位に無い」と「この run
    # で観測されなかった」を区別するため。`analysis/candidates.py`）。
    # クエリでは**代表の 1 つ**を選ぶ（レビューで許容された扱い）。理由は 2 つ:
    #
    # - 観測していない候補（占有率 0）を必須にするのは、測っていない制約の主張。
    # - 同じ基の別の座標定義を 2 点出すと、**1 つの基を 2 箇所に置く条件**になり
    #   どの分子も満たせない（実測: インドールの 2 環の接触で、クエリが期待の
    #   2 点から 4 点に増えた）。
    #
    # これで点が空になることはない（候補の行は主の行に**足した**ものなので）。
    flags = str(row.get("flags") or "")
    if "candidate_not_observed" in flags or str(row.get("snapshot_detected")).lower() == "false":
        return "一度も観測されていない候補"
    if "alternative_point_definition" in flags:
        return "同じ接触の別の座標定義（代表を 1 つ出す）"
    return None


def select_points(
    rows: list[dict[str, Any]],
    top_k: int,
    cooccurrence: Occupancy | None = None,
    min_cooccurring_frames: int = 1,
    input_atoms: dict[tuple[str, int, str], tuple[str, set[str]]] | None = None,
    icode_trusted: bool = True,
    report: dict[str, Any] | None = None,
    #: `r68` が空の行に使う宣言半径（`snapshot.coord_tolerance_a`）。
    #: **割り当ての段に渡す** — ここが共起の判定を決める。
    coord_tolerance_a: float | None = None,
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

    同一フィーチャをまとめてから順位順に選ぶ。共起は採用した点集合の診断として
    記録し、未検証の点もクエリに残す。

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

    # **同一性の単位は「どのフィーチャが担ったか」。** 行でも座標でもない。
    # 1 つのフィーチャは同時に 2 箇所に居られないので、**同じフィーチャが担った
    # 行は 1 点、別のフィーチャなら別の点**である。
    #
    # **鍵ごとに一括で決める。** レビュー指摘 [P1] 5 巡: 行を 1 本ずつ既存の点と
    # 比べて畳んでいたので、**部分的な証拠で確定し、あとから見直さなかった** —
    # 反転するヒドロキノンで A9（左・前半）と A11（右・後半）は共通フレームが
    # 無いので履歴ラベルで畳まれ、共通フレームを持つ A10（左・フレーム 8/10）を
    # 後から読んでもその統合は覆らず、左右が 1 点になった（正しくは 2 点・
    # 共起 2/12）。鍵の全行から**割り当てを 1 回作って**から判定する。
    by_key: dict[Any, list[dict[str, Any]]] = {}
    for row in candidates:
        by_key.setdefault(_point_identity(row), []).append(row)

    merged: list[Place] = []
    for rows_of_key in by_key.values():
        # **割り当ては鍵の全行から 1 回で作る。** これで判定が部分的な証拠に
        # 依らなくなる（同じ座標の 2 本目の接触が、別座標との共通フレームを
        # 持っていても見落とされていた）。
        kept_here: list[Place] = []
        places = places_of(rows_of_key, coord_tolerance_a=coord_tolerance_a)
        # 段 1: 暫定の割り当てで同一性を決める。
        attribute(places, cooccurrence)
        for place in places:
            for kept in kept_here:
                if same_place(kept, place, by_definition=same_definition(kept, place)):
                    # **畳んだ行も支持接触として残す**（共起はそれ全部で数える）。
                    kept.absorb(place)
                    break
            else:
                kept_here.append(place)
        # 段 2: **採用した座標に対して割り当てをやり直す。** 畳んだ行の記録も、
        # 1 件ずつ採用した中心と半径で判定される（レビュー指摘 [P1]: 平均位置で
        # 丸ごと採否していたので、共起が過大にも過小にも出た）。
        attribute(kept_here, cooccurrence)
        merged.extend(kept_here)

    # 順位順に戻す（鍵ごとに回したので並びが崩れている）。
    merged.sort(key=lambda place: _rank_of(place.rows[0]))

    # 上位 K 点。**走査は打ち切らない**（レビュー指摘 [P2]: `break` すると以降の
    # 行が支持接触として集まらず、同じ点を支持する行を 2 位から 5 位へ動かすだけで
    # クエリ CSV はバイト単位で同一なのに共起が 1/2 から 0/2 に変わった）。
    chosen_places: list[Place] = []
    for place in merged:
        if len(chosen_places) >= top_k:
            _CAPPED = _capped_reason(top_k)
            rejected[_CAPPED] = rejected.get(_CAPPED, 0) + len(place.rows)
            continue
        chosen_places.append(place)
        # **1 点につき出るのは代表 1 行。** 残りは支持接触で、内訳に出す
        # （レビュー指摘 [P3]: 同じ座標にまとめた行が内訳から抜けていた／
        # 2 段で同じ行を二重に数えていた。**各行 1 回だけ**数える）。
        if len(place.rows) > 1:
            rejected[_FOLDED] = rejected.get(_FOLDED, 0) + len(place.rows) - 1
    chosen = [place.rows[0] for place in chosen_places]

    # **共起は点の採否に使わない**（オーナー判断 2026-12-01、レビュー指摘）。
    #
    # 以前は「既に選んだ全ての点と同時に成立したフレームがあること」を要求して
    # いた。実測の帰結:
    #
    #     2 位だけ別フレーム             期待 1,2,3,4 → 出力 1,3,4,5
    #     上位 4 点が別々のフレーム       期待 1,2,3,4 → 出力 1
    #
    # **2 位を 5 位に置き換える**のは「順位順に上位 K 点を出す」という出力要件に
    # 反する。共起は**書き出した点集合に対する診断**として報告する（下の
    # `support`）。何フレームで同時に成立したかは消費側の判断材料であって、
    # こちらが点を捨てる根拠ではない。
    support = cooccurrence_support(chosen_places, cooccurrence, min_cooccurring_frames)

    if report is not None:
        report.update(
            {
                "n_rows": len(rows),
                # 形式の条件（`_unusable_reason`）を通った行の数。
                "n_usable": len(candidates),
                "n_written": len(chosen),
                "rejected": dict(rejected),
                # **選んだ行そのもの。** 呼び出し側が選び直さないために出す
                # （レビュー指摘 [P2]: 公開レポートが選点をやり直していた）。
                # `cooccurrence_support["frames_per_point"]` は**この順と同じ**
                # （同じループで積む）ので、添字で対応する。
                "chosen": list(chosen),
                "radii_a": [place.radius for place in chosen_places],
                "cooccurrence_support": support,
            }
        )
    return chosen


def _point_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    """**同じ点になり得る行をまとめる鍵。** 族と、リガンド側の残基。

    鍵が合った行は、そのあと**座標**でまとめられ（同じ座標＝1 点）、別の座標
    同士は**記録の実原子**で 1 点か 2 点かを決める（`select_points`）。
    つまり鍵の仕事は「比べる相手を絞る」ことだけで、同一性そのものは決めない。

    ## `point_atoms` は入れない（レビュー指摘 [P1] 3 巡目）

    これは**接触相手ごとの履歴**で、その接触が覆ったフレームによって変わる。
    実測（反転ヒドロキノン。A10 が左、A11 が右を全 12 フレーム支持し、A9 は
    偶数フレームの左側だけ接触。A9 が接触する 6 フレームでは A9 と A10 は毎回
    同じ O1）— 履歴が `O1` と `O1|O2` に分かれるので**同じ座標が別の鍵**になり、
    クエリは左を 2 回・右を 1 回で 3 点、共起も 12/12 が 6/12 になった。
    もう 1 つの対照（左の支持が A9 から A10 に交代し、A10 がフレーム 8・10 に
    だけ成立）では左を 2 回出して右を消し、2/12 を 0/12 と報告した。

    **族は入れる。** PPI の `ligand_feature_id` は残基単位なので、同じ残基の
    主鎖 N（Donor）と O（Acceptor）がどちらも `ALA2.L:backbone` になる。実測 —
    Ala-Ala-Ala の主鎖 5 点を同じフレームに置いても出力は **1, 3, 5 の 3 点**で、
    化学も位置も違う点が消えていた（レビュー指摘）。族で見れば別の点として残る。
    **同じ座標に族の違う点が重なるのは正しい**（環重心の `LumpedHydrophobe` と
    `Aromatic` など）ので、そこは畳まない。

    ## リガンド側の残基を入れる（レビュー指摘 [P1]）

    ペプチド／タンパク質のリガンドでは**別の残基**の点を混ぜてはいけない。
    実測（同梱 7JQD の鎖 B、結晶座標を固定した 2 フレーム）— Phe7 と Phe24 は
    どちらも環原子名が `CD1+CD2+CE1+CE2+CG+CZ` で、環中心は **9.13 Å
    離れている**のに同じ鍵になり、上限 4 に空きがあるのに Phe24（2 位）が消えた。

    `ligand_chain` を持たない旧成果物では、**従来の (基, 族)** に落ちる
    （リガンド側の残基が分からないので、基で絞るしかない）。
    """
    family = str(row.get("pharmacophore_type") or "")
    chain = str(row.get("ligand_chain") or "")
    if chain or row.get("ligand_resseq") is not None:
        return (
            family,
            chain,
            str(row.get("ligand_resseq") or ""),
            str(row.get("ligand_icode") or ""),
        )
    feature = str(row.get("ligand_feature_id") or "")
    group: Any = feature if feature else (feature, row.get("protein_resseq"))
    return (group, family)


__all__ = ["frames_supporting", "input_atoms_of", "select_points"]
