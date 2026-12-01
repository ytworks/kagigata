"""kagiana 用のファーマコフォアクエリ。

対になるツール [kagiana](https://github.com/ytworks/kagiana)（鍵穴）の
`pharm3d --pharmacophore` が読む形式そのままで書く:

    feature_type,X,Y,Z
    Donor,-3.606,0.408,0.856
    Acceptor,4.101,0.237,-0.398

**`feature_type` は RDKit の feature family 名でなければならない。** kagiana は
fdef が定義する族名を要求し、綴り違いは「ヒット 0 件」ではなく入力エラーになる。
だから `pharm/mapping.py` の語彙をそのまま使っている。

**kagiana は全点一致を要求する。** 点を多く出すとヒットが出なくなるので、上位 K 点に
絞る（既定 4）。全部出すのは「何にも一致しないクエリ」を作ることに等しい。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Final

from ..files import atomic_write
from ..io.schema import PHARMACOPHORE_TYPES
from ..io.versions import ANALYSIS_VERSION
from .cooccurrence import (
    ATTRIBUTION_FIXED_IN,
    DEFAULT_COORD_TOLERANCE_A,
    _cooccurrence_report,
    _frames_near,
    _is_true,
    _records_have_modes,
    _records_have_residue_ids,
    _row_key,
    _tolerance_of,
    _version_is_recent,
    cooccurrence_from_records,
)

#: kagiana の feature-point CSV の列。
COLUMNS = ("feature_type", "X", "Y", "Z")

#: kagiana が読めない種。ハロゲンは fdef に族が無いので寄せ先を使う。
#: 寄せ方は `pharm/mapping.py` が持つ判断と揃える。
UNSUPPORTED: dict[str, str] = {}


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


def select_points(
    rows: list[dict[str, Any]],
    top_k: int,
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]]
    | None = None,
    min_cooccurring_frames: int = 1,
    input_atoms: dict[tuple[str, int, str], set[str]] | None = None,
    icode_trusted: bool = True,
) -> list[dict[str, Any]]:
    """クエリに出す点を選ぶ。

    選び方は順位順で、**同じリガンドフィーチャから複数の点を出さない**。
    kagiana は全点一致を要求するので、**1 つの基を 2 箇所に置く条件**を出すと
    どの分子も満たせない（リガンドは 1 つの基を 2 箇所に置けない）。

    座標が信用できない点（）と、単一点として報告できない点
    （）も外す。
    """
    chosen: list[dict[str, Any]] = []
    seen_features: set[Any] = set()
    # 既に選んだ点が**すべて同時に**成立していたフレームの集合。
    shared: set[tuple[str, int]] | None = None
    # **順位は数値で並べる。** `report --query` は CSV から読み直すので
    # `rank` が文字列になり、辞書順だと 1, 10, 11, 12 が上位に来る
    # （実測: 1〜13 位の表を再出力すると上位 4 点が 1・10・11・12 位になった。
    # レビュー指摘 [P2]）。
    for row in sorted(rows, key=_rank_of):
        if row.get("x") in ("", None):
            continue
        if str(row.get("pharmacophore_type", "")) not in PHARMACOPHORE_TYPES:
            continue
        # **fdef の定義から出せなかった点は出さない。**
        #
        # レビュー指摘 [P1]: 出せないときは接触原子の重心に落ちるのに、族名は
        # 対応表のまま出ていた。実測 — フェノキシドには `BaseFeatures.fdef` の
        # `NegIonizable` が 0 件。kagiana は同じ fdef で候補分子のフィーチャを
        # 探すので、**その族が無い化学には原理的に当たらない点**を必須条件に
        # していた。接触は CSV に残す（実在する観測である）。ここで外すのは
        # 検索用の点だけ。
        if not _is_true(row.get("point_from_fdef")):
            continue
        # **座標が信用できない点は出さない。**
        #
        # `frame_verdict == RED` は参照座標系への重ね合わせが 2 Å 以上ずれて
        # いるという判定で、そのとき出力列の座標は信用しないと決めてある
        # （`docs/protocol.md`）。信用しない座標を**必須条件**として出すのは
        # 筋が通らない。`localized=False` は雲が単一点として報告できない
        # （多峰）という意味なので、こちらも 1 点では表せない。
        # **入力 PDB の残基に帰属できない点は出さない。**
        #
        # レビュー指摘 [P1]: 旧軌道で復元が「曖昧」として対応を外した原子に
        # 部分集合トポロジのラベルを付けたまま、第 3 必須点として
        # `LEU505.L:backbone`（入力に存在しない残基）を出していた。
        if "identity_unresolved" in str(row.get("flags") or ""):
            continue
        # **構成原子が入力 PDB に実在すること。** 旧成果物の誤統合を弾く。
        if not _atoms_exist_in_input(row, input_atoms, icode_trusted=icode_trusted):
            continue
        if str(row.get("frame_verdict", "")).upper() == "RED":
            continue
        if str(row.get("localized", "")).strip().lower() in ("false", "0", "no"):
            continue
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
            continue
        # **既に選んだ全ての点と同時に成立したフレームがあること。**
        if cooccurrence is not None:
            entries = cooccurrence.get(_row_key(row))
            if entries is None:
                continue  # 記録に無い点は共起を確かめられないので出さない
            # **その座標の許容幅の中で**成立していたフレームだけを数える
            # （別のサブサイトのフレームを混ぜない。レビュー指摘 [P1]）。
            try:
                centre = (float(row["x"]), float(row["y"]), float(row["z"]))
            except (KeyError, TypeError, ValueError):
                continue
            tolerance = _tolerance_of(row)
            frames = _frames_near(entries, centre, tolerance)
            if not frames:
                continue  # その座標では一度も成立していない
            if shared is not None and len(shared & frames) < min_cooccurring_frames:
                continue
            shared = frames if shared is None else (shared & frames)
        seen_features.add(key)
        chosen.append(row)
        if len(chosen) >= top_k:
            break
    return chosen


#: 検索点から**元の接触**へ戻るための対応表の列。
#:
#: レビュー指摘: 検索 CSV は `feature_type,X,Y,Z` の 4 列なので、それ単独では
#: 元の接触を特定できない。4 列は kagiana の既存形式なので変えず、各行が
#: どの `interaction_id`・どの残基・どの構成原子に由来するかを**別の表**に出す。
#: `query_row` は検索 CSV のデータ行の番号（1 始まり）。
MAP_COLUMNS: Final[tuple[str, ...]] = (
    "query_row",
    "feature_type",
    "x",
    "y",
    "z",
    "interaction_id",
    "interaction_type",
    "interaction_subtype",
    "binding_mode_id",
    "subsite_index",
    "protein_chain",
    "protein_resseq",
    "protein_icode",
    "protein_resname",
    "protein_atoms",
    "ligand_feature_id",
    "ligand_atom_names",
    "ligand_chain",
    "ligand_resseq",
    # **リガンド側の挿入コードも出す。** PPI で `L:LEU505A` と `L:LEU505` を
    # 対応表から区別できるようにする（レビュー指摘 [P1]）。
    "ligand_icode",
    "ligand_resname",
)

#: 対応表の名前の先頭。**検索 CSV と同じ名前で始めない。**
#: `kagiana_query*.csv` を拾う消費側が対応表をクエリと取り違えないため。
MAP_PREFIX: Final[str] = "query_map"

#: クエリ CSV の名前の先頭（`kagiana_query.csv` / `kagiana_query.pose_0.csv`）。
QUERY_PREFIX: Final[str] = "kagiana_query"


def map_path_for(query_path: str | Path) -> Path:
    """検索 CSV に対応する対応表のパス。

    `kagiana_query.pose_0.csv` → `query_map.pose_0.csv`。ポーズごとの対応が
    名前で分かるようにしつつ、クエリの名前では始めない。
    """
    target = Path(query_path)
    name = target.name
    if name.startswith(QUERY_PREFIX):
        return target.with_name(MAP_PREFIX + name[len(QUERY_PREFIX) :])
    return target.with_name(f"{target.stem}_{MAP_PREFIX}.csv")


def write_query(
    path: str | Path,
    rows: list[dict[str, Any]],
    top_k: int = 4,
    cooccurrence: dict[tuple[str, ...], list[tuple[str, int, tuple[float, float, float]]]]
    | None = None,
    input_atoms: dict[tuple[str, int, str], set[str]] | None = None,
    icode_trusted: bool = True,
) -> tuple[Path, int]:
    """クエリ CSV と**対応表**を書く。返すのは (パス, 書いた点の数)。

    対応表（`<名前>_map.csv`）は検索点から元の接触へ戻るためのもの。
    4 列の検索 CSV は kagiana の既存形式なので変えない。
    """
    target = Path(path)
    chosen = select_points(
        rows, top_k, cooccurrence, input_atoms=input_atoms, icode_trusted=icode_trusted
    )
    with atomic_write(target, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in chosen:
            writer.writerow(
                [
                    row["pharmacophore_type"],
                    f"{float(row['x']):.3f}",
                    f"{float(row['y']):.3f}",
                    f"{float(row['z']):.3f}",
                ]
            )
    with atomic_write(map_path_for(target), newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MAP_COLUMNS)
        for number, row in enumerate(chosen, start=1):
            writer.writerow(
                [
                    number,
                    row.get("pharmacophore_type", ""),
                    f"{float(row['x']):.3f}",
                    f"{float(row['y']):.3f}",
                    f"{float(row['z']):.3f}",
                    *(row.get(column, "") for column in MAP_COLUMNS[5:]),
                ]
            )
    return target, len(chosen)


#: `ATTRIBUTION_FIXED_IN` と `cooccurrence_from_records` は `cooccurrence.py`
#: からの**再輸出**。`__all__` に入れないと ruff が未使用 import として削り、
#: ここから引いている呼び出し側（テストを含む）が ImportError になる。
__all__ = [
    "ATTRIBUTION_FIXED_IN",
    "COLUMNS",
    "DEFAULT_COORD_TOLERANCE_A",
    "MAP_COLUMNS",
    "MAP_PREFIX",
    "QUERY_PREFIX",
    "cooccurrence_from_records",
    "map_path_for",
    "select_points",
    "write_query",
]


def write_queries_per_mode(
    exports_dir: Any,
    rows_by_pose: dict[int, list[dict[str, Any]]],
    *,
    top_k: int,
    records: list[dict[str, Any]] | None = None,
    #: 成果物の解析版（出力 CSV のヘッダから）。空ならいまの版とみなす。
    #: **帰属を直した版より古い成果物からは検証済みの必須点を作らない。**
    analysis_version: str = "",
) -> list[dict[str, Any]]:
    """**結合モードごとに** kagiana のクエリを出す。

    レビュー指摘 [P1]: 全ポーズの行を 1 つの `write_query` に渡していた。
    順位はポーズごとに 1 から振り直されるので、上位 2 点に**別々のポーズの
    1 位**が入る。kagiana は全点一致を要求するので、**実際には共存しなかった点が
    同一分子への必須条件になる**。

    ポーズが 1 つなら従来どおり `kagiana_query.csv`。複数あるときは
    `kagiana_query.pose_<n>.csv` を出し、どれを使うかは利用者が決める
    （こちらが「正しいポーズ」を選んではいけない。それは MD が答える問いでは
    なく、利用者の仮説である）。
    """
    from pathlib import Path

    directory = Path(exports_dir)
    written: list[dict[str, Any]] = []
    poses = sorted(rows_by_pose)
    for pose_index in poses:
        rows = rows_by_pose[pose_index]
        if not rows:
            continue
        name = "kagiana_query.csv" if len(poses) == 1 else f"kagiana_query.pose_{pose_index}.csv"
        # **照合表はポーズごとに作る。** 共用すると `pose_1` で共起する 2 点が
        # あると `pose_0` にも 2 点が出る（レビュー指摘 [P1]）。
        #
        # 記録に `binding_mode_id` が無い（この列より前に作られた run）ときは
        # ポーズに絞れないので、**共起は未検証**として扱う（`None`）。
        # 黙って全ポーズの記録で照合すると流用になり、黙って空にすると
        # 点が全部消える。どちらでもなく「確かめていない」と言う。
        cooccurrence = None
        if (
            records is not None
            and _records_have_modes(records)
            # **残基を一意に決められない旧形式は未検証に倒す。**
            and _records_have_residue_ids(records)
            # **帰属を直した版より古い成果物も未検証に倒す**（列はあっても
            # 帰属そのものが誤っている。レビュー指摘 [P1]）。
            and _version_is_recent(analysis_version or str(ANALYSIS_VERSION))
        ):
            cooccurrence = cooccurrence_from_records(records, f"pose_{pose_index}")
        verified = cooccurrence is not None
        # **共起を確かめられないなら、複数の必須点を出さない。**
        #
        # レビュー指摘 [P1]: 旧形式（ポーズ列や挿入コード列が無い記録）でも
        # 2 必須点を出していた。クエリは全点一致を要求するので、同時に
        # 成立しているか確かめられない組を必須にしてはいけない。1 点なら
        # 共起の問いが立たないので出せる。
        # **入力 PDB の原子表。** 行の `reference_pdb` が入力を指している。
        # 読めないときは `None`（照合しない）。
        input_atoms = input_atoms_of(str(rows[0].get("reference_pdb") or ""))
        # **古い成果物で照合もできないなら、1 点も出さない。**
        #
        # レビュー指摘 [P1]: 記録済みの PDB パスを読めなくすると、旧成果物の
        # 誤った点（`LEU113, CB;CE2`）が再び出た。帰属を直す前の版は帰属そのものが
        # 誤っているので、照合できないなら候補を確定できない。
        recent = _version_is_recent(analysis_version or str(ANALYSIS_VERSION))
        unverifiable_old = not recent and input_atoms is None
        path, n_points = write_query(
            directory / name,
            [] if unverifiable_old else rows,
            top_k=top_k if verified else 1,
            cooccurrence=cooccurrence,
            input_atoms=input_atoms,
            # **帰属を直す前の版の挿入コードは信用しない**（レビュー指摘 [P1]）。
            icode_trusted=recent,
        )
        written.append(
            {
                "path": str(path),
                # **検索点から元の接触へ戻る対応表。** 4 列の検索 CSV だけでは
                # どの残基・どの原子の接触だったかを特定できない（レビュー指摘）。
                "map_path": str(map_path_for(path)),
                "binding_mode_id": f"pose_{pose_index}",
                "n_points": n_points,
                "top_k": top_k,
                # **共起を確かめたかを明示する。** 確かめていないクエリを
                # 確かめたものと同じに扱えない（レビュー指摘 [P1]）。
                "cooccurrence_verified": verified,
                # **0 点の理由を言う。** 入力 PDB に無い原子を指す行しか
                # 残らなければ、そのまま出すより「再解析が要る」と言う。
                "points_note": (
                    ""
                    if n_points
                    else (
                        (
                            "帰属を直す前の解析版の成果物で、入力 PDB も読めないので"
                            "点の由来を確定できない。入力 PDB を元の場所に戻すか、"
                            "`kagigata analyze --output <dir> --reanalyze` で"
                            "記録を作り直すこと"
                        )
                        if unverifiable_old
                        else (
                            # **旧成果物では挿入コードが記録されていない。**
                            # 同じ鎖・番号に同名の候補が複数あると、どちらに
                            # 帰属するか確定できない（レビュー指摘 [P1]:
                            # 旧版の `L:PHE524, H;N` は入力の 524 と 524A の
                            # どちらとも照合が通る）。
                            "帰属を直す前の解析版の成果物なので、挿入コードの違う"
                            "同名残基（例 524 と 524A）のどちらに帰属するかを"
                            "確定できない。"
                            "`kagigata analyze --output <dir> --reanalyze` で"
                            "記録を作り直すこと"
                        )
                        if not recent
                        else (
                            "入力 PDB の残基・原子に帰属できる点が無い。"
                            "`kagigata analyze --output <dir> --reanalyze` で"
                            "記録を作り直すこと"
                        )
                    )
                ),
                # 未検証のときは**何が足りないか**を言う（黙って 1 点にしない）。
                "cooccurrence_note": (
                    ""
                    if verified
                    else (
                        "フレーム記録が結合モードか残基の挿入コードを持たない、"
                        "または成果物が帰属を直す前の解析版なので、"
                        "点が同時に成立していたかを確かめられない。必須点は 1 点に"
                        "留める。複数点のクエリには "
                        "`kagigata analyze --output <dir> --reanalyze` で記録を"
                        "作り直すこと"
                    )
                ),
                # **どれだけ共起したかも出す。** レビュー指摘: 同時出現が
                # 1/1,000 でも 500/1,000 でも同じ「2 必須点・確認済み」に
                # 見えていた。希少な配座と繰り返し出た配座を区別できるように、
                # 組み合わせの run 別共起率と支持する独立 run 数を併記する。
                "cooccurrence": _cooccurrence_report(
                    cooccurrence,
                    select_points(
                        rows,
                        top_k,
                        cooccurrence,
                        input_atoms=input_atoms,
                        icode_trusted=recent,
                    ),
                    records,
                    f"pose_{pose_index}",
                )
                if verified
                else None,
            }
        )
    return written
