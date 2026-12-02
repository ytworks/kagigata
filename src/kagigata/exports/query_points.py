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
    if "candidate_not_observed" in flags:
        return "一度も観測されていない候補"
    if "alternative_point_definition" in flags:
        return "同じ接触の別の座標定義（代表を 1 つ出す）"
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
    seen_points: dict[Any, dict[str, Any]] = {}
    # **その点を支持する「適格な」行**（代表自身を含む）。選点と公開レポートで
    # 同じものを使うために、ここで 1 回だけ作る（レビュー指摘 [P2]）。
    folded: dict[int, list[dict[str, Any]]] = {}
    for row in candidates:
        # **同じ点を 2 回出さない。** 鍵は「リガンドの官能基」ではなく
        # **(官能基, 族, 構成原子, 座標)** にする。
        #
        # レビュー指摘: 鍵が `ligand_feature_id` だけだったので、PPI では
        # **同じ残基の主鎖 N（Donor）と O（Acceptor）が潰れた** — どちらも
        # `ALA2.L:backbone` になる。実測 — Ala-Ala-Ala の主鎖 5 点（1=Ala2 N、
        # 2=Ala2 O、3=Ala1 N、4=Ala1 O、5=Ala3 N）を同じフレームに置いても、
        # 出力は **1, 3, 5 の 3 点**だった。化学も位置も違う点が消えていた。
        #
        # 元の意図は「1 つの基を 2 箇所に置く条件を出さない」ことなので、
        # **位置と族と構成原子が違えば別の点**として扱う。
        # **理由は実際に照合した条件を書く。** レビュー指摘 [P3]: 判定は
        # (族, 定義原子) なのに「族・構成原子・座標が同じ」と出していたので、
        # 座標が 7.5 Å 離れた 2 行を畳んだときに説明が嘘になった。
        if (key := _point_identity(row)) in seen_points:
            reason = (
                "同じ (族, 座標を決めた定義原子) の 2 行目（代表の 1 点だけ出す）"
                if row.get("point_atoms")
                else "同じ (リガンドの基, 族) の 2 行目（`point_atoms` が無いので基で判定）"
            )
            rejected[reason] = rejected.get(reason, 0) + 1
            # **畳んだ行も「その点を支持する接触」として覚える。** 代表の記録だけ
            # 見ると代表の選び方で共起数が変わる（`_cooccurrence_support`）。
            folded.setdefault(id(seen_points[key]), []).append(row)
            continue
        seen_points[key] = row
        chosen.append(row)
        folded.setdefault(id(row), []).append(row)
        if len(chosen) >= top_k:
            break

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
    support = _cooccurrence_support(chosen, cooccurrence, min_cooccurring_frames, folded=folded)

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
                "cooccurrence_support": support,
            }
        )
    return chosen


def _point_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    """**その点を一意に決めるもの。** リガンド側の官能基と族の 2 つだけ。

    規則は 1 つ: **1 つの基から 1 つの族につき点は 1 つ**。

    - **座標は入れない。** 同じ基が別の場所に 2 点出るのは「1 つの基を 2 箇所に
      置く条件」で、どの分子も満たせない（リガンドは 1 つの基を同時に 2 箇所に
      置けない）。座標を鍵に入れるとそれが復活する（一度入れて退行テストで
      捕まえた）。
    - **観測原子名も入れない。** 入れていたので、**同じ基・同じ族・同じ座標の点が
      2 行**出た。実測（7JQD の 100 ns、`runs/7jqd-100ns`）—

          点 1  Tyr109 ↔ Phe7  LumpedHydrophobe (15.330, -1.128, -1.227)
                基 `PHE7.B:CD1+CD2+CE1+CE2+CG+CZ`  観測原子 CD1;CD2;CE1;CE2;CG;CZ
          点 2  Phe110 ↔ Phe7  LumpedHydrophobe **同じ座標**
                基 **同じ**                        観測原子 CD1;CE1;CG

      ProLIF が返す接触原子は受容体側の残基ごとに違う部分集合になる（Tyr109 には
      環 6 原子、Phe110 には片面 3 原子）。だが**点は同じ `LumpedHydrophobe` の
      環重心そのもので、同一の点**である。上限 4 点のうち 1 枠が無駄になり、
      実質 3 点の条件になっていた。同じ基の `Donor` が受容体の別残基と当たった
      `ARG8.B:NE+NH1+NH2`（順位 4 と 13）も同じ形である。

    **族は入れる。** PPI の `ligand_feature_id` は残基単位なので、同じ残基の
    主鎖 N（Donor）と O（Acceptor）がどちらも `ALA2.L:backbone` になる。実測 —
    Ala-Ala-Ala の主鎖 5 点を同じフレームに置いても出力は **1, 3, 5 の 3 点**で、
    化学も位置も違う点が消えていた（レビュー指摘）。族で見れば別の点として残る。
    **同じ座標に族の違う点が重なるのは正しい**（環重心の `LumpedHydrophobe` と
    `Aromatic` など）ので、そこは畳まない。

    ## 鍵は **(族, 定義原子)**。`ligand_feature_id` では足りない

    レビュー指摘 [P1]: 低分子の `ligand_feature_id` は**接触原子の対称クラス**で、
    座標を決めた RDKit フィーチャを識別できない。実 ProLIF を通した 12 フレームの
    2 例（`spikes/out/review_toluene.py` で再現）—

        トルエン      環の C2 と C4 が別残基と疎水接触 → ID は `c2` / `c4` に
                      分かれるが、どちらも**同じ 6 原子から同じ環重心**
                      (-0.675, -0.024, 0.057)。2 点出るのは誤り。
        ヒドロキノン  2 つの OH（**5.49 Å 離れて 12/12 フレーム同時に成立**）は
                      **どちらも `c0`**。1 点に畳むのは誤り。

    座標を決めた定義原子（`point_atoms` 列）で見れば、前者は同じラベルなので
    1 点、後者は別のラベルなので 2 点になる。**同じ原子が別の場所に 2 つ出る**
    （サブサイトで割れた同じ基）ときは同じ鍵になり 1 点に畳まれる — これが元の
    「1 つの基を 2 箇所に置く条件は作れない」である。

    ## 原子名だけでは足りない — **リガンド側の残基まで入れる**

    レビュー指摘 [P1]: ペプチド／タンパク質のリガンドでは、**別の残基の同名原子**
    が同じラベルになる。実測（同梱 7JQD の鎖 B、結晶座標を固定した 2 フレーム）—
    Phe7 と Phe24 はどちらも環原子名が `CD1+CD2+CE1+CE2+CG+CZ` で、環中心は
    **9.13 Å 離れている**のに同じ鍵になり、上限 4 に空きがあるのに Phe24（2 位）が
    消えた。リガンド側の鎖・残基番号・挿入コードを鍵に入れる。

    低分子ではリガンドが 1 残基なので、残基の部分は定数になり**原子名だけで
    決まる**（ヒドロキノンの O1 と O2 は別の点、トルエンの環は 1 点）。

    `point_atoms` が空のとき（fdef 由来でない点、列を持たない旧成果物）は
    判断できないので、**従来の (基, 族) に落ちる**（空を全部同じ点と見なして
    潰すほうが危ない）。
    """
    family = str(row.get("pharmacophore_type") or "")
    atoms = str(row.get("point_atoms") or "")
    if atoms:
        return (
            family,
            str(row.get("ligand_chain") or ""),
            str(row.get("ligand_resseq") or ""),
            str(row.get("ligand_icode") or ""),
            atoms,
        )
    feature = str(row.get("ligand_feature_id") or "")
    group: Any = feature if feature else (feature, row.get("protein_resseq"))
    return (group, family)


def frames_supporting(
    row: dict[str, Any],
    supporting: list[dict[str, Any]],
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]],
) -> tuple[set[tuple[str, int]], list[str]]:
    """その点が成立していた (run, フレーム) と、**記録が無かった支持行の名前**。

    `supporting` は**選点が適格と判断した行だけ**（代表自身を含む）。
    `select_points` が畳むときに作る（`folded`）。

    ## なぜ和集合にするか（実測）

    レビュー指摘 [P2]: 1 点にまとめた接触のうち代表の行の記録だけを見ていたので、
    **代表の選び方で共起数が変わった**。同じ Phe7 の環重心をフレーム 0 では
    Tyr109、フレーム 1 では Phe110 との接触で検出し、別の Donor もフレーム 1 で
    検出した入力で、Tyr109 代表なら `n_frames_all_points=0`、Phe110 代表なら 1。

    ## なぜ「適格な行」だけを見るか（実測）

    レビュー指摘 [P2]: 全行から再集計していたので、**選点が除外した行**で点が
    支持された。Phe110 の行を `identity_unresolved`（原子の帰属が決まらない）に
    すると、選点の診断は正しく除外して共起 0 回なのに、公開レポートは同じ 2 点を
    「確認済み・共起 1 回」と報告した。

    ## なぜ 1 件でも記録が欠けたら未検証か（実測）

    レビュー指摘 [P2]: 1 行でも記録が見つかれば「確認済み」にしていた。
    Tyr109 / Phe110 が各 1 フレームで同じ環中心を支持し、Phe110 のフレーム記録
    だけを抜くと、**`n_frames_all_points=0` と `cooccurrence_verified=true`** を
    同時に返した。支持行ごとに記録の有無を見て、欠けた接触を名指しする。

    数えるのは**その座標の許容範囲にある**フレームだけ（別の場所で成立した
    同じ基の接触を混ぜない）。
    """
    try:
        centre = (float(row["x"]), float(row["y"]), float(row["z"]))
    except (KeyError, TypeError, ValueError):
        return set(), [str(row.get("interaction_id") or "")]
    tolerance = _tolerance_of(row)
    found: set[tuple[str, int]] = set()
    missing: list[str] = []
    for other in supporting or [row]:
        entries = cooccurrence.get(_row_key(other))
        if entries is None:
            missing.append(str(other.get("interaction_id") or ""))
            continue
        found |= _frames_near(entries, centre, tolerance)
    return found, missing


def _cooccurrence_support(
    chosen: list[dict[str, Any]],
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]] | None,
    min_cooccurring_frames: int,
    folded: dict[int, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """書き出した点集合が**何フレームで同時に成立していたか**。

    **診断である。** 点を捨てる根拠ではない（レビュー指摘）。kagiana は全点一致を
    要求するので、同時に成立しない点を含むクエリはヒットが出にくい。それは
    消費側が知るべきことなので、数で渡す。

    記録が無い（`cooccurrence is None`）、または記録に無い点が含まれるときは
    `verified=False` にして、確かめていないことを言う。
    """
    if cooccurrence is None or not chosen:
        return {"verified": False, "reason": "共起の記録が無い", "n_frames_all_points": None}

    shared: set[tuple[str, int]] | None = None
    missing: list[str] = []
    per_point: list[set[tuple[str, int]]] = []
    for row in chosen:
        # **畳んだ適格な行の記録も数える**（`frames_supporting` に実測）。
        frames, absent = frames_supporting(row, (folded or {}).get(id(row)) or [row], cooccurrence)
        per_point.append(frames)
        missing.extend(absent)
        shared = frames if shared is None else (shared & frames)

    if missing:
        # **1 件でも欠けたら確定値にしない。** 共起数は出さない（`None`）。
        return {
            "verified": False,
            "reason": "記録に無い接触がある",
            "missing": missing,
            "n_frames_all_points": None,
            "frames_per_point": per_point,
        }
    count = len(shared or set())
    return {
        "verified": True,
        "n_frames_all_points": count,
        # **公開レポートはこれを使う。** 再集計すると選点の判断（適格な行だけ、
        # 記録の欠落）と食い違う（レビュー指摘 [P2]）。
        "frames_per_point": per_point,
        # 全点が同時に成立したフレームがこの数に届かないなら、kagiana では
        # ヒットが出にくい（点を捨てずに、そう言う）。
        "meets_minimum": count >= min_cooccurring_frames,
        "min_cooccurring_frames": min_cooccurring_frames,
    }


__all__ = ["frames_supporting", "input_atoms_of", "select_points"]
