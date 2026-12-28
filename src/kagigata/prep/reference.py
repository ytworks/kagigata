"""参照構造が変わっていないことの確認。**系と軌道を使い回す前に必ず通す。**

レビュー指摘 [P1]: 入力 CSV の sha は照合していたが、**CSV を固定して参照 PDB の
中身だけを差し替えると通った**。すると系と軌道は古い構造から作られたままで、
出力の `coord_frame` は `input_pdb` と言い、座標は新しい PDB の座標系で説明される。

これはこの製品で最大のリスク（座標系の取り違え）が、明らかに壊れずに**数 Å ずれる
形で**起きる経路である（計画 §15）。原子対応は調製時に固定して二度と再導出しない
設計なので、入力が変わったら作り直すしかない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..errors import ErrorCode, RunDirConflict


class ReferenceChanged(RunDirConflict):
    """参照構造が変わっている。系も軌道も使い回せない。"""


def check_reference_unchanged(
    frame: Any,
    pdb_path: str | Path,
    *,
    row_id: str,
    what: str,
    rebuild_stage: str | None = None,
) -> None:
    """保存した系・軌道を使う前に、参照構造が同じであることを確かめる。

    `frame` は `InputFrame`（または `input_pdb_sha256` を持つもの）。
    sha を残す前に作られた run は入力同一性を証明できない。

    `rebuild_stage` は**その経路で実際に打てる `--force-rerun` のステージ名**。
    無ければ `None`（そのときは「別の出力先を使う」だけを案内する）。

    レビュー指摘 11・12 巡目 [P3]: 既定で `prep` というステージを案内していたが、
    **その名前はどのモードにも無い**（small-molecule は `prep_receptor` /
    `prep_ligand`、ppi は `prep_complex`、snapshot は `prep_snapshot`）。しかも
    MD の `--force-rerun` は `md` 以外を**黙って無視する**（`cli.py` の help が
    「いまは `md` のみ」と書いている）ので、言われたとおり打っても同じ拒否に
    戻るだけだった。snapshot では `refuse_md_stages` が終了コード 2 で止める。

    **実行できないコマンドを案内するのは、案内が無いより悪い。** 利用者は
    ヒントを信じて打ち、2 回失敗してから自分で手を探すことになる。
    """
    from ..files import sha256_of

    recorded = str(getattr(frame, "input_pdb_sha256", "") or "")
    try:
        actual = sha256_of(pdb_path)
    except OSError as error:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 参照構造 {pdb_path} を読み取れない",
            "記録された元の PDB を復元すること",
            locus={"row": row_id, "pdb": str(pdb_path)},
        ) from error
    if not recorded:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 参照 PDB のハッシュの記録が無い",
            "入力を確認して別の出力先で作り直すこと",
            locus={"row": row_id, "pdb": str(pdb_path)},
        )
    if actual == recorded:
        return
    raise ReferenceChanged(
        ErrorCode.MANIFEST_MISMATCH,
        f"{row_id}: 参照構造 {pdb_path} の中身が変わっている"
        f"（記録 {recorded[:12]}… / 現在 {actual[:12]}…）。"
        f"{what}は古い構造から作られているので、"
        "**新しい PDB の座標系で説明すると数 Å ずれる**",
        (
            "別の出力先を指定するか、PDB を元に戻すこと。"
            + (
                f"意図して作り直すなら `--force-rerun {rebuild_stage}` を使うこと"
                if rebuild_stage
                else "**保存した系は同じ出力先では作り直せない**"
                "（`--force-rerun` は MD のステージだけに効く）"
            )
        ),
        locus={"row": row_id, "pdb": str(pdb_path)},
    )


#: 系を使い回す前に一致していなければならない設定。
#:
#: `(保存された鍵, 設定での場所, 保存先のパス)` で、**系の組成を決める設定を
#: 網羅する**。保存先のパスは `system.json` の中の階層を点でつないだもの。
#:
#: レビュー指摘 [P1]: **pH 7.4 で調製した系が pH 5.0 指定で再利用された**。
#: 2 巡目でそれを直したが、**0.15 M で溶媒化した系に `md.salt_molar=0.50` を
#: 指定しても再利用された** — 照合していたのは `prep` の 2 つだけで、
#: 溶媒化の条件（塩濃度・パディング）を見ていなかった。どちらも
#: 「設定したつもりの条件で計算していない」という同じ壊れ方である。
#: `(保存された鍵, 設定での場所, 保存先のパス, どの種別で見るか)`。
#: 種別は `""`（両方）/ `"water"` / `"membrane"`。**水系と膜系で持っている鍵が
#: 違う**ので（水は `padding_a`、膜は `padding_nm`）、種別で分ける。
SYSTEM_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("ph", "prep.ph", "prep"),
    ("keep_waters", "prep.keep_waters", "prep"),
    # **整形の閾値は系の中身を決める。** `chain_break_a` を変えれば鎖を分ける
    # 場所が変わり、`cap_breaks_within_a` を変えれば切断端が中性キャップから
    # 荷電末端に変わる（原子数も電荷も違う系になる）。照合しないと
    # 「設定したつもりの条件で計算していない」という上と同じ壊れ方になる。
    ("chain_break_a", "prep.chain_break_a", "prep.conditioning.thresholds"),
    ("cap_breaks_within_a", "prep.cap_breaks_within_a", "prep.conditioning.thresholds"),
    # **水素質量再配分は系に入る。** レビュー指摘 [P1]: HMR を無効にしても
    # 4.0 amu の系が再利用された（同じ設定で新規調製すると 1.008 amu）。
    # 質量が違えば運動が違うので、同じ設定で計算したことにならない。
    ("hmr_solute_only", "md.hmr_solute_only", "provenance"),
    # **バロスタットの温度も系に焼き込まれる。** 310 K 指定で 300 K の系を
    # 使い回すと、バロスタットだけ 300 K のままで積分器が 310 K になる。
    ("temperature_k", "md.temperature_k", "provenance"),
    # **配位子のパラメータは系の力。** GAFF2 で作った系を `openff`（既定）指定で
    # 使い回すと、設定したつもりの力場で計算していない。配位子力場は
    # `provenance.forcefields` の一覧照合には現れないので、**検出口はここだけ**である。
    # **記録と実体は必ず一致する** — 指定した力場で作れなければ落ちるので
    # （`prep/system.py` の `_ligand_generator`）、黙ってもう一方に落ちた系は残らない。
    ("ligand_forcefield", "prep.ligand_forcefield", "provenance"),
    # **保存先は `provenance.solvation`。** レビュー指摘 [P1]: 1 段浅い
    # `provenance` を渡していたので鍵が見つからず、照合が**黙って読み飛ばされ**
    # ていた（0.15 M の系に 0.50 M を指定しても再利用された）。
    # `prep/system.py` が `BuiltSystem.provenance["solvation"]` に入れる。
    ("salt_molar", "md.salt_molar", "provenance.solvation"),
)

#: 水系だけで見る条件。
WATER_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("padding_a", "md.padding_a", "provenance.solvation"),
)

#: 膜系だけで見る条件。**脂質と膜用パディングは系の組成を決める。**
#: レビュー指摘 [P1]: 塩濃度を固定して**膜の指定だけ**を有効にすると、
#: `has_membrane=False` / `solvation.mode="water"` の系がそのまま再利用された。
MEMBRANE_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("lipid", "membrane.lipid", "provenance.solvation"),
    ("padding_nm", "membrane.padding_nm", "provenance.solvation"),
    # **配向は座標を回す。** 推定（auto / transfer / slab）と「入力が既に
    # 配向済み」（input）では溶質の向きが違う系になるので、使い回せない。
    ("orientation", "membrane.orientation", "provenance.solvation.orientation"),
)

#: **力場で照合する設定。** 個別の鍵では比べない（`provenance.forcefields` の
#: 一覧そのものを比べるので、タンパク質・水・脂質のどれが変わっても落ちる）。
COVERED_BY_FORCEFIELDS: tuple[str, ...] = ("membrane.lipid_forcefield",)

#: この値が保存されていたら照合しない設定（と、その値）。
#:
#: 配位子の無い系（PPI）は `ligand_forcefield` に「なし」を残す。設定側は常に力場名
#: （既定 `openff`）なので、素朴に比べると**PPI の系が一切再利用できなくなる**。
#: **記録側がこの値のときだけ**飛ばす（設定側が何であっても見ない）。
SKIP_WHEN_STORED: dict[str, str] = {"prep.ligand_forcefield": "なし"}

#: **系の組成にも物理にも入らない設定**と、その理由。
#:
#: 照合表が腐らないように、`prep/system.py` と `prep/membrane.py` が読む設定は
#: 「照合する」か「ここに理由付きで載っている」かのどちらかでなければならない
#: （単体テストが検査する）。2 度続けて「表に足し忘れた設定」で同じ壊れ方を
#: したので、足し忘れを機械が捕まえるようにしてある。
NOT_SYSTEM_SETTINGS: dict[str, str] = {
    "membrane.enabled": "種別として先に照合する（mode / has_membrane）",
    "membrane.equilibration_ns": "平衡化の長さ。系の組成ではなく、あとの段で使う",
    "membrane.exclude_lipid_interactions": "解析時に接触を除くだけ。系には入らない",
}

#: 後方互換のために残す（`prep` に入る鍵だけ）。
PREP_CONDITION_KEYS: tuple[str, ...] = ("ph", "keep_waters")


def _setting_value(config: Any, dotted: str) -> Any:
    block, _, name = dotted.partition(".")
    return getattr(getattr(config, block), name)


def _same_value(was: Any, now: Any) -> bool:
    """保存した値といまの設定が**同じ条件を指しているか**。

    型ごとに比べる。以前は `bool()` に落としていたので、
    **`bool("POPC") == bool("POPE")` が真**になって脂質の変更が漏れた。

    数値は許容差で、真偽値は真偽で、それ以外は文字列として比べる
    （JSON を往復すると `1.5` が `1.5` のまま、`True` が `true` になるなど
    表現が変わりうるので、素の `==` には頼らない）。
    """
    if isinstance(now, bool) or isinstance(was, bool):
        return bool(was) == bool(now)
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        try:
            return abs(float(was) - float(now)) < 1e-9
        except (TypeError, ValueError):
            return False
    return str(was) == str(now)


def _dig(meta: dict[str, Any], dotted: str) -> Any:
    """`system.json` の中を点つなぎのパスで辿る。無ければ `None`。"""
    node: Any = meta
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def check_prep_conditions_unchanged(
    stored: dict[str, Any] | None,
    config: Any,
    *,
    row_id: str,
    solvation: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    require_conditions: bool = True,
) -> None:
    """保存した系の設定が、いまの設定と同じであることを確かめる。

    `stored` は `prep/store.py` が残した `meta["prep"]`、`solvation` は
    `meta["provenance"]`（溶媒化の来歴）。

    **条件が残っていない古い系は、既定で拒否する。** レビュー指摘 [P1]:
    旧 `system.json` に `prep` が無い場合、pH を変えても受理されていた。
    「確認できなければ再調製してください」が完了条件なので、確認できない
    ことを理由に止める（`require_conditions=False` で素通しにできるが、
    本番経路では使わない）。
    """
    # **実際に保存した辞書の階層で照合する。** `meta` を渡すのが本筋で、
    # `stored` / `solvation` は後方互換のために残している。
    source_meta: dict[str, Any] = dict(meta or {})
    if stored is not None:
        source_meta.setdefault("prep", stored)
    if solvation is not None:
        source_meta.setdefault("provenance", {}).setdefault("solvation", solvation)

    if require_conditions and not _dig(source_meta, "prep"):
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系に調製条件の記録が無い"
            "（この仕組みより前に作られた系）。"
            "**いまの設定で作られたものか確認できない**ので使い回さない",
            "**別の出力先を指定すること**（`--output` に別のディレクトリを渡す）。"
            "保存した系は作り直せないので、同じ出力先では使い回せない",
            locus={"row": row_id},
        )
    # **種別（水系 / 膜系）を最初に照合する。**
    #
    # レビュー指摘 [P1]: 塩濃度を固定して膜の指定だけを有効にすると、
    # **`has_membrane=False` / `solvation.mode="water"` の系がそのまま
    # 再利用された**。種別が違えば箱の形もバロスタットも違うので、
    # ほかの条件を比べる前にここで落とす（持っている鍵も違う）。
    wanted_mode = "membrane" if bool(config.membrane.enabled) else "water"
    stored_mode = _dig(source_meta, "provenance.solvation.mode")
    stored_has_membrane = _dig(source_meta, "has_membrane")
    if require_conditions and stored_mode is None:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系の種別（水系 / 膜系）が記録されていない。"
            "**いまの設定で作られたものか確認できない**ので使い回さない",
            "**別の出力先を指定すること**（`--output` に別のディレクトリを渡す）。"
            "保存した系は作り直せないので、同じ出力先では使い回せない",
            locus={"row": row_id},
        )
    if stored_mode is not None and str(stored_mode) != wanted_mode:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系は {stored_mode} 系で作られている"
            f"（いまの設定は {wanted_mode} 系）。"
            "**箱の形もバロスタットも違う**ので使い回せない",
            "別の出力先を指定するか、`membrane.enabled` を戻すこと。"
            "作り直すなら**別の出力先**を使うこと（`--force-rerun` は MD の"
            "ステージだけに効くので、保存した系は作り直せない）",
            locus={"row": row_id, "stored_mode": stored_mode, "config_mode": wanted_mode},
        )
    if stored_has_membrane is not None and bool(stored_has_membrane) != (wanted_mode == "membrane"):
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系の has_membrane={stored_has_membrane} が"
            f"いまの設定（membrane.enabled={config.membrane.enabled}）と合わない",
            "**別の出力先を指定すること**（`--output` に別のディレクトリを渡す）。"
            "保存した系は作り直せないので、同じ出力先では使い回せない",
            locus={"row": row_id},
        )

    conditions = SYSTEM_CONDITIONS + (
        MEMBRANE_CONDITIONS if wanted_mode == "membrane" else WATER_CONDITIONS
    )

    # **力場の一覧をそのまま比べる。** 個別の鍵では足りない。レビュー指摘 [P1]:
    # 膜の脂質力場を Lipid21 から Lipid17 に変えても Lipid21 の系が再利用された。
    # 一覧で比べれば、タンパク質・水・脂質のどれが変わっても落ちる。
    stored_forcefields = _dig(source_meta, "provenance.forcefields")
    if require_conditions and stored_forcefields is None:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系から力場の一覧を復元できない"
            "（この項目を残す前に作られた系）。"
            "**いまの設定で作られたものか確認できない**ので使い回さない",
            "**別の出力先を指定すること**（`--output` に別のディレクトリを渡す）。"
            "保存した系は作り直せないので、同じ出力先では使い回せない",
            locus={"row": row_id},
        )
    if stored_forcefields is not None:
        from .system import effective_forcefields

        wanted_forcefields = effective_forcefields(config)
        if [str(item) for item in stored_forcefields] != wanted_forcefields:
            raise ReferenceChanged(
                ErrorCode.MANIFEST_MISMATCH,
                f"{row_id}: 保存した系は力場 {list(stored_forcefields)} で作られている"
                f"（いまの設定は {wanted_forcefields}）。"
                "**設定したつもりの力場で計算していない**ことになる",
                "別の出力先を指定するか、設定を戻すこと。"
                "作り直すなら**別の出力先**を使うこと（`--force-rerun` は MD の"
                "ステージだけに効くので、保存した系は作り直せない）",
                locus={"row": row_id, "stored": list(stored_forcefields)},
            )

    # **必要な条件が復元できなければ再調製する。** レビュー指摘 [P1]:
    # 「欠けたキーを読み飛ばす」ので、記録に無い条件は照合されなかった。
    missing: list[str] = []
    for key, dotted, where in conditions:
        source = _dig(source_meta, where)
        if not isinstance(source, dict) or key not in source:
            missing.append(dotted)
    if require_conditions and missing:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系から条件 {', '.join(missing)} を復元できない"
            "（この項目を残す前に作られた系）。"
            "**いまの設定で作られたものか確認できない**ので使い回さない",
            "**別の出力先を指定すること**（`--output` に別のディレクトリを渡す）。"
            "保存した系は作り直せないので、同じ出力先では使い回せない",
            locus={"row": row_id, "missing": missing},
        )

    for key, dotted, where in conditions:
        source = _dig(source_meta, where)
        if not isinstance(source, dict) or key not in source:
            continue
        was = source[key]
        if dotted in SKIP_WHEN_STORED and str(was) == SKIP_WHEN_STORED[dotted]:
            continue
        now = _setting_value(config, dotted)
        # **型ごとに正しく比べる。** `bool()` に落として比べていたので、
        # **`bool("POPC") == bool("POPE")` が真**になり、脂質を変えても
        # 同じ系が再利用された（レビュー指摘 [P1] の膜条件がこれで漏れた）。
        if _same_value(was, now):
            continue
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系は {dotted}={was} で作られている（いまの設定は {now}）。"
            "**設定したつもりの条件で計算していない**ことになる"
            "（プロトン化は仮定であり、His の誤りは Donor と Acceptor を反転させる。"
            "塩濃度は静電遮蔽を変えるので塩橋の寿命に効く）",
            "別の出力先を指定するか、設定を戻すこと。"
            "作り直すなら**別の出力先**を使うこと（`--force-rerun` は MD の"
            "ステージだけに効くので、保存した系は作り直せない）",
            locus={"row": row_id, "setting": dotted, "stored": was, "config": now},
        )


#: スナップショットの再利用で照合する条件。**整形の入力だけである。**
#:
#: `SYSTEM_CONDITIONS` の部分集合にしてある（単体テストで固定）。あちらには
#: 溶媒化の種別・力場の一覧・HMR・バロスタットの温度が入っているが、
#: スナップショットは**そのどれも作らない** — `build_system` を呼ばないので、
#: 照合しようとすれば記録に無い鍵を要求することになる。
#:
#: 逆に、ここに挙げた 4 つは**実際にトポロジを変える**。`ph` が変われば水素の数と
#: プロトン化が変わり、`chain_break_a` が変われば鎖を分ける場所が変わり、
#: `cap_breaks_within_a` が変われば切断端が中性キャップから荷電末端に変わる
#: （原子数も電荷も違う構造になる）。
SNAPSHOT_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("ph", "prep.ph", "prep"),
    ("keep_waters", "prep.keep_waters", "prep"),
    ("chain_break_a", "prep.chain_break_a", "prep.conditioning.thresholds"),
    ("cap_breaks_within_a", "prep.cap_breaks_within_a", "prep.conditioning.thresholds"),
)


def check_snapshot_conditions_unchanged(
    meta: dict[str, Any] | None, config: Any, *, row_id: str
) -> None:
    """保存したスナップショットの整形条件が、いまの設定と同じであることを確かめる。

    **`check_prep_conditions_unchanged` はここでは使えない。** あちらは
    `provenance.solvation.mode` と `has_membrane` と `provenance.forcefields` を
    要求するが、スナップショットは溶媒化も力場もしないのでどれも記録に無い。
    無理に通すには嘘の値（`solvation.mode="water"` など）を書くことになり、
    **再利用の門に嘘を書き込む**ことになる。だから狭い門を別に持つ。

    条件が残っていない古い成果物は拒否する（`check_prep_conditions_unchanged` と
    同じ「確認できないので使い回さない」規則）。
    """
    source_meta: dict[str, Any] = dict(meta or {})
    if not _dig(source_meta, "prep"):
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した構造に整形条件の記録が無い。"
            "**いまの設定で作られたものか確認できない**ので使い回さない",
            "別の出力先を指定するか、`--no-resume` で作り直すこと",
            locus={"row": row_id},
        )

    for key, dotted, where in SNAPSHOT_CONDITIONS:
        source = _dig(source_meta, where)
        was = (source or {}).get(key) if isinstance(source, dict) else None
        now = _setting_value(config, dotted)
        if was is None:
            raise ReferenceChanged(
                ErrorCode.MANIFEST_MISMATCH,
                f"{row_id}: 保存構造に {dotted} の記録が無い",
                "run --mode snapshot --force-rerun prep_snapshot で構造を作り直すこと",
                locus={"row": row_id, "setting": dotted},
            )
        if _same_value(was, now):
            continue
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した構造は {dotted}={was!r} で整形されているが、"
            f"いまの設定は {now!r} である",
            f"`{dotted}` を {was!r} に戻すか、別の出力先を指定するか、`--no-resume` で作り直すこと",
            locus={"row": row_id},
            details={"setting": dotted, "stored": was, "requested": now},
        )


__all__ = [
    "COVERED_BY_FORCEFIELDS",
    "MEMBRANE_CONDITIONS",
    "NOT_SYSTEM_SETTINGS",
    "PREP_CONDITION_KEYS",
    "SKIP_WHEN_STORED",
    "SNAPSHOT_CONDITIONS",
    "SYSTEM_CONDITIONS",
    "WATER_CONDITIONS",
    "ReferenceChanged",
    "check_prep_conditions_unchanged",
    "check_reference_unchanged",
    "check_snapshot_conditions_unchanged",
]


def docking_identity(docking: dict[str, Any]) -> dict[str, Any]:
    """保存済みのポーズを比較する。実行資源と入力検査の上限は比較から外す。"""
    execution = {"workers", "cpu_budget", "threads_per_worker", "max_box_volume_a3"}
    if not isinstance(docking, dict):
        raise ValueError("ドッキング条件の形式が違う")
    return {key: value for key, value in docking.items() if key not in execution}


def smallmol_conditions(row: Any, config: Any) -> dict[str, Any]:
    """ポーズと受容体の同一性を決める条件。全行共通の既定より行別の指定を優先する。"""
    from ..files import sha256_of

    docking = docking_identity(config.docking.model_dump(mode="json"))
    docking["top_n"] = row.n_poses or config.docking.top_n
    return {
        "version": 1,
        "row_id": row.row_id,
        "pdb_sha256": sha256_of(row.pdb_path),
        "smiles": row.smiles,
        "box_center": list(row.box.center),
        "box_size": list(row.box.size),
        "chains": list(row.receptor_chains),
        "cofactors": list(row.cofactor_resnames),
        "docking": docking,
        "seed": config.seed,
    }


def check_smallmol_reusable(row: Any, config: Any, pose_root: str | Path) -> list[Any] | None:
    """ドッキングを始める前に保存済みの全ポーズと調製条件を一括照合する。"""
    from ..files import read_json, sha256_of
    from ..frame.inputframe import FRAME_JSON, InputFrame
    from ..inputs.rows import normalized_cofactors
    from ..specs import PoseSpec
    from .cofactors import check_cofactors_reusable
    from .ligand_topology import ANCHOR_NPY, LIGAND_SDF
    from .store import META_JSON, POSITIONS_NPY, SYSTEM_DIRNAME, SYSTEM_XML, TOPOLOGY_PDB

    root = Path(pose_root)
    record = root / "docking.json"
    existing = {path.name for path in root.glob("pose_*") if path.is_dir()}
    if not existing and not record.exists():
        return None
    try:
        cached = read_json(record)
        poses = [PoseSpec.from_payload(item) for item in cached["poses"]]
        # 版 1 の初期の記録には実行資源も含まれる。記録は読み取り専用。
        conditions = dict(cached["conditions"])
        conditions["docking"] = docking_identity(conditions["docking"])
        cofactors = conditions["cofactors"]
        if not isinstance(cofactors, list) or not all(isinstance(s, str) for s in cofactors):
            raise ValueError("補因子の記録の形式が違う")
        conditions["cofactors"] = list(normalized_cofactors(cofactors))
        if not poses or conditions != smallmol_conditions(row, config):
            raise ValueError("ドッキング条件または参照構造が違う")
        if {f"pose_{pose.pose_index}" for pose in poses} != existing or len(poses) != len(existing):
            raise ValueError("保存したポーズの一覧と実体が一致しない")
        for pose in poses:
            directory = root / f"pose_{pose.pose_index}" / SYSTEM_DIRNAME
            if pose.row_id != row.row_id or pose.system_dir.resolve() != directory.resolve():
                raise ValueError("ポーズの行または保存先が違う")
            for filename in (
                META_JSON,
                FRAME_JSON,
                SYSTEM_XML,
                TOPOLOGY_PDB,
                POSITIONS_NPY,
                ANCHOR_NPY,
                LIGAND_SDF,
            ):
                if (
                    sha256_of(directory / filename)
                    != cached["files"][directory.parent.name][filename]
                ):
                    raise ValueError(f"{directory / filename} の中身が変わった")
            check_reference_unchanged(
                InputFrame.load(directory), row.pdb_path, row_id=row.row_id, what="保存したポーズ"
            )
            check_prep_conditions_unchanged(
                None, config, row_id=row.row_id, meta=read_json(directory / META_JSON)
            )
            check_cofactors_reusable(row, directory)
            spec = directory.parent / "pose.json"
            if spec.exists() and read_json(spec) != pose.to_payload():
                raise ValueError(f"{spec} がドッキング記録と一致しない")
        return poses
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row.row_id}: 保存したポーズを再利用できない（{error}）",
            "元の条件と保存ファイルを復元するか、別の出力先で実行すること",
            locus={"row": row.row_id},
        ) from error
