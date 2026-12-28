"""設定ファイルの読み込み。

pydantic の検証エラーを**構造化エラーに翻訳する**のがここの仕事。生の
`ValidationError` はトレースバック込みで多行になり、AI エージェントが解析できない。
どの鍵が悪いかを `locus` に入れて1行の JSON にする。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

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


#: 廃止した設定キーと、その挙動がどうなったか。**記録された設定を読むときだけ**
#: 読み飛ばす（下の `load_recorded_config`）。
#:
#: **利用者が書いた設定では引き続き拒否する。** 設定したつもりの値が効かないまま
#: 計算が走るのを避けるため（`_translate` のヒントがその方針を書いている）。
#: 記録された `resolved_config.yaml` は機械が書いたもので、利用者の意図ではない。
RETIRED_KEYS: Final[dict[str, str]] = {
    "md.keep_cutoff_a": (
        "軌道の保存範囲を距離で切るのをやめた（タンパク質とリガンドを全部保存する）"
    ),
    "md.keep_all_solute": (
        "溶質を全部保存するかの選択をやめた（タンパク質とリガンドは常に全部、"
        "脂質は membrane.exclude_lipid_interactions に従う）"
    ),
}


def load_recorded_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """**run が記録した設定**を読む（`resolved_config.yaml`）。

    廃止した設定キー（`RETIRED_KEYS`）を読み飛ばし、**読み飛ばしたことを言う**。

    レビュー指摘: `analyze --reanalyze` は「解析版が変わったときに保存済み軌道へ
    新方式を適用する」コマンドなのに、`main` の既定から出した
    `resolved_config.yaml` を渡すだけで `md.keep_cutoff_a` と
    `md.keep_all_solute` を未知の鍵として **exit 2** を返していた。
    つまり**旧データに新方式を適用できなかった**。

    利用者が書いた設定には使わない（`load_config` は従来どおり拒否する）。
    """
    return recorded_config_from(_read_yaml(Path(path)), source=str(path), overrides=overrides)


def recorded_config_from(
    data: dict[str, Any],
    *,
    source: str,
    overrides: dict[str, Any] | None = None,
) -> Config:
    """**記録された設定の辞書**から `Config` を作る。廃止キーを読み飛ばす。

    ファイルからではなく辞書から作る口が要るのは、**行ごとの来歴
    （`exports/provenance.json` の `config`）から復元する**ためである。
    `resolved_config.yaml` は run に 1 つしか無く、`run --rows` で 1 行だけ
    作り直すと他の行に別の行の設定を当てることになる（レビュー指摘 3 巡目 [P1]）。
    """
    # 旧版は既定 true を記録するだけだった。記録の読み取りを削除の許可にしない。
    data = {k: dict(v) if isinstance(v, dict) else v for k, v in data.items()}
    if isinstance(data.get("retention"), dict):
        data["retention"]["decimate_after_analysis"] = False
    dropped: dict[str, str] = {}
    for dotted, note in RETIRED_KEYS.items():
        section, _, key = dotted.partition(".")
        block = data.get(section)
        if isinstance(block, dict) and key in block:
            block.pop(key)
            dropped[dotted] = note
    if dropped:
        from .. import jsonio

        jsonio.progress(
            "retired_config_keys_ignored",
            path=source,
            keys=sorted(dropped),
            notes=dropped,
            note=(
                "この run を記録した版にあって今は無い設定キーを読み飛ばした。"
                "旧い軌道に新しい解析を当てるために読み飛ばしている（挙動は"
                "いまの既定に従う）"
            ),
        )
    if overrides:
        data = _merge(data, overrides)
    try:
        return Config(**data)
    except ValidationError as error:
        raise _translate(error, source) from None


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
