"""設定ファイルの読み込み。

pydantic の検証エラーを**構造化エラーに翻訳する**のがここの仕事。生の
`ValidationError` はトレースバック込みで多行になり、AI エージェントが解析できない。
どの鍵が悪いかを `locus` に入れて1行の JSON にする。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ..errors import ErrorCode, UsageError
from .schema import Config


def load_config(path: str | Path | None, overrides: dict[str, Any] | None = None) -> Config:
    """YAML から設定を読む。`path` が None なら既定値。

    `overrides` は CLI のフラグから来る上書きで、`{"resources": {"gpu_ids": "6,7"}}`
    の形。ファイルより強い。
    """
    data: dict[str, Any] = {}
    if path is not None:
        data = _read_yaml(Path(path))
    if overrides:
        data = _merge(data, overrides)
    try:
        return Config(**data)
    except ValidationError as error:
        raise _translate(error, path) from None


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise UsageError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"設定ファイルが無い: {path}",
            "パスを確かめること。設定を省くと既定値で動く",
        )
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise UsageError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"YAML として読めない: {error}",
            "インデントと記号を確かめること",
            locus={"file": str(path)},
        ) from None
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise UsageError(
            ErrorCode.INVALID_CONFIG_FILE,
            f"設定ファイルの中身が辞書でない（{type(loaded).__name__} が来た）",
            "`md:` のようなブロックを並べた YAML を書くこと",
            locus={"file": str(path)},
        )
    return loaded


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """1段だけ深くマージする。設定が2階層しか無いのでこれで足りる。"""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged


def _translate(error: ValidationError, path: str | Path | None) -> UsageError:
    """pydantic のエラーを、どの鍵が悪いか分かる1件に翻訳する。

    複数あるときは全部 `details` に入れる。入力 CSV の検証と同じ方針
    （まとめて返す）で、1件ずつ直させない。
    """
    problems: list[dict[str, Any]] = []
    for item in error.errors():
        location = ".".join(str(part) for part in item["loc"])
        problems.append({"key": location, "message": item["msg"], "type": item["type"]})

    first = problems[0] if problems else {"key": "?", "message": str(error)}
    locus: dict[str, Any] = {"key": first["key"]}
    if path is not None:
        locus["file"] = str(path)

    hint = "`kagigata schema config` が設定の形と既定値の根拠を出す"
    if any(p["type"] == "extra_forbidden" for p in problems):
        hint = (
            "知らない鍵がある。綴りを確かめること。黙って無視すると、設定したつもりの"
            "値が効かないまま計算が走るので拒否している。"
            "`kagigata schema config` が使える鍵を一覧する"
        )

    return UsageError(
        ErrorCode.INVALID_CONFIG_FILE,
        f"設定が不正: {first['key']}: {first['message']}"
        + (f"（他に {len(problems) - 1} 件）" if len(problems) > 1 else ""),
        hint,
        locus=locus,
        details={"problems": problems},
    )


__all__ = ["load_config"]
