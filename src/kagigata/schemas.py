"""`kagigata schema` が出す契約。

AI エージェントが散文を読まずに入出力の形を知れるようにするためのもの。設計上
大事なのは**実装とずれないこと**なので:

- `cli` は click のコマンド木を歩いて生成する。手書きの表ではないのでずれ得ない。
- `errors` は `errors.py` の enum と `ErrorCode` から生成する。
- 出力 CSV の列は、将来 `exports/csv_out.COLUMNS` を唯一の定義にして、
  単体テストが `schema output-csv` と一致することを検査する（計画 §10）。

ここに並ぶ名前が増えるときは `available()` も自動で追従する（`_BUILDERS` が正）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import click

from . import PROGRAM_NAME, SCHEMA_VERSION
from .errors import ErrorCode, ExitCode


def _exit_codes() -> dict[str, Any]:
    """終了コードの表。AI エージェントが分岐に使うので、値と意味を機械可読に出す。"""
    return {
        code.name.lower(): {
            "value": int(code),
            "name": code.name,
            "description": (code.__doc__ or "").strip(),
        }
        for code in ExitCode
    }


def _error_codes() -> list[str]:
    """`code` フィールドに入り得る識別子の一覧。"""
    return sorted(
        value
        for name, value in vars(ErrorCode).items()
        if not name.startswith("_") and isinstance(value, str)
    )


def _errors_schema() -> dict[str, Any]:
    """エラー出力の形と、コードの語彙。"""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "kagigata error (標準エラー出力に1行の JSON)",
        "type": "object",
        "required": ["code", "message", "hint"],
        "additionalProperties": False,
        "properties": {
            "code": {
                "type": "string",
                "enum": _error_codes(),
                "description": "安定した識別子。分岐にはこれを使う。",
            },
            "message": {"type": "string", "description": "何が起きたか。"},
            "hint": {
                "type": "string",
                "minLength": 1,
                "description": "次に取るべき操作を1文で。必ず入っている。",
            },
            "locus": {
                "type": "object",
                "description": "入力のどこが問題か。入力ファイルに紐づくエラーだけが持つ。",
                "properties": {
                    "file": {"type": "string"},
                    "row": {"type": "integer", "description": "1 始まりの行番号（ヘッダを含む）。"},
                    "column": {"type": "string"},
                },
            },
            "details": {"type": "object", "description": "付随する情報。形はコードごと。"},
        },
        "exit_codes": _exit_codes(),
    }


def _cli_schema(root: click.Group | None) -> dict[str, Any]:
    """コマンド木を click から生成する。

    手で書いた表は必ず実装とずれるので、歩いて作る。`root` が None のときは
    遅延 import で本体を取る（`cli` が `schemas` を import するため循環を避ける）。
    """
    if root is None:
        from .cli import cli as root_group

        root = root_group
    # click は関数名からコマンド名を決めるので `cli` になってしまう。利用者が打つ
    # 名前はパッケージ名なので、根だけはそちらで上書きする。
    return {
        "schema_version": SCHEMA_VERSION,
        "exit_codes": _exit_codes(),
        "command": _describe_command(root, name=PROGRAM_NAME),
    }


def _describe_command(command: click.Command, *, name: str) -> dict[str, Any]:
    described: dict[str, Any] = {
        "name": name,
        "help": (command.help or "").strip(),
        "params": [_describe_param(param) for param in command.params],
    }
    if isinstance(command, click.Group):
        described["subcommands"] = [
            _describe_command(sub, name=sub_name)
            for sub_name, sub in sorted(command.commands.items())
        ]
    return described


def _describe_param(param: click.Parameter) -> dict[str, Any]:
    kind = "argument" if isinstance(param, click.Argument) else "option"
    described: dict[str, Any] = {
        "name": param.name,
        "kind": kind,
        "required": bool(param.required),
        "type": _describe_type(param.type),
    }
    if isinstance(param, click.Option):
        described["opts"] = list(param.opts)
        described["is_flag"] = bool(param.is_flag)
        described["help"] = (param.help or "").strip()
    default = _json_safe(param.default)
    if default is not _UNSET:
        described["default"] = default
    if param.multiple:
        described["multiple"] = True
    return described


#: 「値が無い」を None と区別するための印。click の既定値は None もあり得るので要る。
_UNSET: Final = object()


def _json_safe(value: object) -> Any:
    """JSON にできる値だけ通す。できないものは `_UNSET` を返して項目ごと落とす。

    click 8.2 は「既定値が設定されていない」を内部の `Sentinel` で表すので、
    素朴に載せると JSON 化で落ちる。呼び出し可能な既定（遅延評価）も載せられない。
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        items = [_json_safe(item) for item in value]
        return _UNSET if any(item is _UNSET for item in items) else items
    return _UNSET


def _describe_type(param_type: click.ParamType) -> dict[str, Any]:
    if isinstance(param_type, click.Choice):
        return {"name": "choice", "choices": list(param_type.choices)}
    return {"name": param_type.name}


def _doctor_schema() -> dict[str, Any]:
    """`doctor` の結果の形。"""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "kagigata doctor report",
        "type": "object",
        "required": ["ok", "schema_version", "program", "version", "checks", "n_failed"],
        "properties": {
            "ok": {
                "const": True,
                "description": "この口は常に true。失敗は n_failed と終了コードで表す。",
            },
            "schema_version": {"type": "string"},
            "program": {"type": "string"},
            "version": {"type": "string"},
            "python": {"type": "string"},
            "require_cuda": {"type": "boolean"},
            "n_failed": {"type": "integer", "minimum": 0},
            "failed": {"type": "array", "items": {"type": "string"}},
            "checks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["name", "ok", "summary"],
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": (
                                "modules / gpus / openmm_cuda / openmm_cpu / disk / executables"
                            ),
                        },
                        "ok": {"type": "boolean"},
                        "summary": {"type": "string"},
                        "detail": {"type": "object"},
                    },
                },
            },
        },
    }


def _output_csv_schema(_root: click.Group | None) -> dict[str, Any]:
    """出力 CSV の列。`io.schema` が唯一の定義で、ここはそれを受け流すだけ。

    単体テストが `schema output-csv` の列リストと `io.schema.COLUMN_NAMES` の一致を
    検査するので、**自己記述が嘘をつけない**。
    """
    from .io.schema import output_csv_schema

    return output_csv_schema()


def _config_schema(_root: click.Group | None) -> dict[str, Any]:
    """設定の JSON Schema。pydantic が生成するので実装とずれ得ない。

    各フィールドの `description` に既定値の根拠が入っているので、これを読めば
    設定の意味がソースを読まずに分かる。
    """
    from .config.schema import PRESENCE_CUTOFFS, STRICT_CUTOFFS, Config

    schema = Config.model_json_schema()
    # ProLIF のカットオフはモデルの外（モジュール定数）にあるので、ここで添える。
    # 2セットある理由と、差が何を意味するかを運ぶ。
    schema["prolif_cutoffs"] = {
        "presence": {k: _jsonable(v) for k, v in PRESENCE_CUTOFFS.items()},
        "strict": {k: _jsonable(v) for k, v in STRICT_CUTOFFS.items()},
        "note": (
            "presence がティア分けを駆動し、strict が geom_quality を駆動する。"
            "両者の占有率の差が結果のカットオフ感度そのものであり、occupancy と "
            "occupancy_strict の両方を出力列に持つ理由"
        ),
    }
    return schema


def _jsonable(value: Any) -> Any:
    """タプル（角度の範囲）を JSON の配列にする。"""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


#: 入力列の意味。列名だけでは何を書くか決められないものに説明を付ける。
#: ここに無い列は名前で自明なもの（ID, PDB, NOTES）。
_INPUT_COLUMN_NOTES: Final[dict[str, str]] = {
    "SMILES": "配位子の SMILES。列名は ankyra と同一（大文字固定）",
    "X": "ドッキングボックス中心の x（Å、入力 PDB の座標系）",
    "Y": "同 y",
    "Z": "同 z",
    "DX": "ボックスの辺長 x（Å）。**既定値で補完しない** — 黙って補完すると利用者が気付かない",
    "DY": "同 y",
    "DZ": "同 z",
    "CHAIN": "受容体として使う鎖。省略すると全鎖",
    "REF_LIGAND": "結晶リガンドの残基名。ポケット定義と RMSD の基準に使える",
    "COFACTOR": "保持する補因子・金属の残基名（カンマ区切り）",
    "N_POSES": "この行だけ MD に回すポーズ数を変える",
    "MD_NS": "この行だけ MD の長さを変える（ns）",
    "REPLICAS": "この行だけレプリカ数を変える",
    "LIGAND_CHAINS": "**リガンドとして見る**鎖（例 B、複数なら B,C）",
    "RECEPTOR_CHAINS": "受容体側の鎖。省略すると LIGAND_CHAINS 以外の全ポリマー鎖",
    "LIGAND_RESID_RANGE": "リガンド側をペプチド断片に限る場合の残基範囲（例 19-26）",
    "LIGAND_SDF": (
        "既に配置された配位子の SDF。**入力 PDB と同じ座標系**で、分子は 1 つ、"
        "3D 配座を持つこと。結合次数と形式電荷はこのファイルが決める"
        "（PDB はどちらも持たない）。snapshot モードでのみ使い、"
        "LIGAND_CHAINS とは**どちらか一方だけ**を書く"
    ),
}


def _input_schema(mode: str) -> dict[str, Any]:
    """入力 CSV の列。`io.schema` と同じ方針で、定義から生成する。

    **「ちょうど 1 つ」と「拒否する列」も定義から出す。** 表を手で書き写すと、
    コードが拒否する列を自己記述が任意列として案内する状態になり得る。
    """
    from .inputs.rows import COLUMNS_BY_MODE, EXACTLY_ONE_BY_MODE, REFUSED_BY_MODE

    required, optional = COLUMNS_BY_MODE[mode]
    exactly_one = EXACTLY_ONE_BY_MODE.get(mode, ())
    refused = REFUSED_BY_MODE.get(mode, {})
    # **「ちょうど 1 つ」の列を任意列として二重に案内しない。**
    optional_only = tuple(name for name in optional if name not in set(exactly_one))

    def describe(names: tuple[str, ...], is_required: bool) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "required": is_required,
                "description": _INPUT_COLUMN_NOTES.get(name, ""),
            }
            for name in names
        ]

    payload: dict[str, Any] = {
        "title": f"kagigata input CSV ({mode})",
        "mode": mode,
        "note": (
            "セルは文字列として読む（識別子 00123 が 123 にならないように）。"
            "列名は ankyra の綴りに合わせてあり、ボックスファイルとライブラリ CSV を"
            "2つのプロダクト間で無変換に行き来させられる"
        ),
        "required_columns": list(required),
        "optional_columns": list(optional_only),
        "columns": describe(required, True)
        + describe(exactly_one, True)
        + describe(optional_only, False),
    }
    if exactly_one:
        payload["exactly_one_of"] = list(exactly_one)
        payload["exactly_one_note"] = (
            "この組のうち**ちょうど 1 つ**を書く。どちらを書いたかが行の形を決める。"
            "両方ある・どちらも無いは拒否する（黙ってどちらかを選ばない）"
        )
    if refused:
        payload["refused_columns"] = [
            {"name": name, "reason": reason, "hint": hint}
            for name, (reason, hint) in sorted(refused.items())
        ]
    return payload


#: 名前 → スキーマを作る関数。`available()` はこれの鍵を返す。
#: `root` を取るのは CLI 木だけなので、シグネチャを揃えて受け流す。
_BUILDERS: dict[str, Callable[[click.Group | None], dict[str, Any]]] = {
    "cli": _cli_schema,
    "config": _config_schema,
    "errors": lambda _root: _errors_schema(),
    "doctor": lambda _root: _doctor_schema(),
    "input-smallmol": lambda _root: _input_schema("small-molecule"),
    "input-ppi": lambda _root: _input_schema("ppi"),
    "input-snapshot": lambda _root: _input_schema("snapshot"),
    "output-csv": _output_csv_schema,
}


def available() -> list[str]:
    """出せるスキーマの名前。"""
    return sorted(_BUILDERS)


def get(name: str, *, root: click.Group | None = None) -> dict[str, Any]:
    """名前からスキーマを作る。無い名前は `KeyError`。"""
    builder = _BUILDERS[name]
    return builder(root)


__all__ = ["available", "get"]
