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

from ..errors import ErrorCode, KagigataError


class ReferenceChanged(KagigataError):
    """参照構造が変わっている。系も軌道も使い回せない。"""


def check_reference_unchanged(frame: Any, pdb_path: str | Path, *, row_id: str, what: str) -> None:
    """保存した系・軌道を使う前に、参照構造が同じであることを確かめる。

    `frame` は `InputFrame`（または `input_pdb_sha256` を持つもの）。
    sha を残す前に作られた run は素通しする（古い run を壊さない）。
    """
    from ..files import sha256_of

    recorded = str(getattr(frame, "input_pdb_sha256", "") or "")
    if not recorded:
        return
    try:
        actual = sha256_of(pdb_path)
    except OSError:
        return  # 読めないなら、ここでは判断しない（別の経路が名指しして落ちる）。
    if actual == recorded:
        return
    raise ReferenceChanged(
        ErrorCode.MANIFEST_MISMATCH,
        f"{row_id}: 参照構造 {pdb_path} の中身が変わっている"
        f"（記録 {recorded[:12]}… / 現在 {actual[:12]}…）。"
        f"{what}は古い構造から作られているので、"
        "**新しい PDB の座標系で説明すると数 Å ずれる**",
        "別の出力先を指定するか、PDB を元に戻すこと。"
        "意図して作り直すなら `--force-rerun prep` を使うこと",
        locus={"row": row_id, "pdb": str(pdb_path)},
    )


#: 系を使い回す前に一致していなければならない設定。
#:
#: `(保存された鍵, 設定での場所, どこに保存されているか)` で、**系の組成を
#: 決める設定を網羅する**。
#:
#: レビュー指摘 [P1]: **pH 7.4 で調製した系が pH 5.0 指定で再利用された**。
#: 2 巡目でそれを直したが、**0.15 M で溶媒化した系に `md.salt_molar=0.50` を
#: 指定しても再利用された** — 照合していたのは `prep` の 2 つだけで、
#: 溶媒化の条件（塩濃度・パディング）を見ていなかった。どちらも
#: 「設定したつもりの条件で計算していない」という同じ壊れ方である。
SYSTEM_CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("ph", "prep.ph", "prep"),
    ("keep_waters", "prep.keep_waters", "prep"),
    # 溶媒化の条件。`prep/system.py` が `provenance`（= `solvation`）に残す。
    ("salt_molar", "md.salt_molar", "solvation"),
    ("padding_a", "md.padding_a", "solvation"),
)

#: 後方互換のために残す（`prep` に入る鍵だけ）。
PREP_CONDITION_KEYS: tuple[str, ...] = ("ph", "keep_waters")


def _setting_value(config: Any, dotted: str) -> Any:
    block, _, name = dotted.partition(".")
    return getattr(getattr(config, block), name)


def check_prep_conditions_unchanged(
    stored: dict[str, Any] | None,
    config: Any,
    *,
    row_id: str,
    solvation: dict[str, Any] | None = None,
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
    available = {"prep": stored or {}, "solvation": solvation or {}}
    if require_conditions and not (stored or solvation):
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系に調製条件の記録が無い"
            "（この仕組みより前に作られた系）。"
            "**いまの設定で作られたものか確認できない**ので使い回さない",
            "別の出力先を指定するか、`--force-rerun prep` で作り直すこと",
            locus={"row": row_id},
        )
    for key, dotted, where in SYSTEM_CONDITIONS:
        source = available.get(where) or {}
        if key not in source:
            continue
        was = source[key]
        now = _setting_value(config, dotted)
        if isinstance(now, float):
            try:
                if abs(float(was) - float(now)) < 1e-9:
                    continue
            except (TypeError, ValueError):
                pass
        elif bool(was) == bool(now):
            continue
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系は {dotted}={was} で作られている（いまの設定は {now}）。"
            "**設定したつもりの条件で計算していない**ことになる"
            "（プロトン化は仮定であり、His の誤りは Donor と Acceptor を反転させる。"
            "塩濃度は静電遮蔽を変えるので塩橋の寿命に効く）",
            "別の出力先を指定するか、設定を戻すこと。"
            "意図して作り直すなら `--force-rerun prep` を使うこと",
            locus={"row": row_id, "setting": dotted, "stored": was, "config": now},
        )


__all__ = [
    "PREP_CONDITION_KEYS",
    "SYSTEM_CONDITIONS",
    "ReferenceChanged",
    "check_prep_conditions_unchanged",
    "check_reference_unchanged",
]
