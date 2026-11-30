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


#: 系を使い回す前に一致していなければならない調製条件。
#:
#: レビュー指摘 [P1]: **pH 7.4 で調製した系が pH 5.0 指定で再利用された**。
#: プロトン化は「結果ではなく仮定」であり、His の誤りは Donor と Acceptor を
#: 反転させる（`config/blocks.py` の `prep.ph` の説明）。設定を変えたのに
#: 古い系を使い回すと、**設定したつもりの条件で計算していない**。
PREP_CONDITION_KEYS: tuple[str, ...] = ("ph", "keep_waters")


def check_prep_conditions_unchanged(
    stored: dict[str, Any] | None, config: Any, *, row_id: str
) -> None:
    """保存した系の調製条件が、いまの設定と同じであることを確かめる。

    `stored` は `prep/store.py` が残した `meta["prep"]`。条件を残す前に
    作られた系は素通しする（古い run を壊さない）。
    """
    if not stored:
        return
    current = {"ph": float(config.prep.ph), "keep_waters": bool(config.prep.keep_waters)}
    for key in PREP_CONDITION_KEYS:
        if key not in stored:
            continue
        was, now = stored[key], current[key]
        if isinstance(now, float):
            if abs(float(was) - now) < 1e-9:
                continue
        elif bool(was) == now:
            continue
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row_id}: 保存した系は prep.{key}={was} で作られている（いまの設定は {now}）。"
            "**設定したつもりの条件で計算していない**ことになる"
            "（プロトン化は仮定であり、His の誤りは Donor と Acceptor を反転させる）",
            "別の出力先を指定するか、設定を戻すこと。"
            "意図して作り直すなら `--force-rerun prep` を使うこと",
            locus={"row": row_id, "setting": f"prep.{key}", "stored": was, "config": now},
        )


__all__ = [
    "PREP_CONDITION_KEYS",
    "ReferenceChanged",
    "check_prep_conditions_unchanged",
    "check_reference_unchanged",
]
