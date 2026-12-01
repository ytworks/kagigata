"""終了コードとエラー出力の契約。

終了コードは AI エージェントが分岐に使うので、**値そのものがインタフェース**である。
ここで数値を固定するのは「定数をテストに書き写す」ためではなく、値を変えたら
テストが落ちて、互換性を壊す変更だと気付けるようにするため。
"""

from __future__ import annotations

import io
import json

import pytest

from kagigata.errors import (
    EmptyResult,
    EnvironmentNotReady,
    ErrorCode,
    ExitCode,
    InputError,
    Interrupted,
    KagigataError,
    PartialFailure,
    ResourceRefused,
    RunDirConflict,
    UsageError,
    emit_error,
    exit_code_for,
)


def test_exit_code_values_are_frozen() -> None:
    """値を変えると、両ツールを叩く AI エージェントの分岐が壊れる。

    0-4 は ankyra と同じ番号。5 以降が kagigata の追加分で、番号を振り直さずに
    足したのは、同じ番号が兄弟ツールで別の意味を持つのを避けるため。
    """
    assert ExitCode.OK == 0
    assert ExitCode.FAILURE == 1
    assert ExitCode.USAGE == 2
    assert ExitCode.PARTIAL == 3
    assert ExitCode.ENVIRONMENT == 4
    assert ExitCode.RESOURCE == 5
    assert ExitCode.CONFLICT == 6
    assert ExitCode.EMPTY == 7
    assert ExitCode.INTERRUPTED == 130


@pytest.mark.parametrize(
    ("error_class", "expected"),
    [
        (UsageError, ExitCode.USAGE),
        (InputError, ExitCode.USAGE),
        (EnvironmentNotReady, ExitCode.ENVIRONMENT),
        (ResourceRefused, ExitCode.RESOURCE),
        (RunDirConflict, ExitCode.CONFLICT),
        (PartialFailure, ExitCode.PARTIAL),
        (EmptyResult, ExitCode.EMPTY),
        (Interrupted, ExitCode.INTERRUPTED),
    ],
)
def test_each_error_maps_to_its_exit_code(
    error_class: type[KagigataError], expected: ExitCode
) -> None:
    error = error_class(ErrorCode.UNEXPECTED, "何か", "こうすること")
    assert exit_code_for(error) == expected


def test_unknown_exception_is_failure() -> None:
    assert exit_code_for(ValueError("知らない失敗")) == ExitCode.FAILURE


def test_keyboard_interrupt_is_interrupted() -> None:
    """Ctrl-C が 130 になることは再開の約束と結びついている。"""
    assert exit_code_for(KeyboardInterrupt()) == ExitCode.INTERRUPTED


def test_hint_is_required() -> None:
    """対処法を書けないエラーは AI エージェントにとって使えない、という規約。"""
    with pytest.raises(ValueError, match="hint は必須"):
        UsageError(ErrorCode.UNEXPECTED, "何か", "")
    with pytest.raises(ValueError, match="hint は必須"):
        UsageError(ErrorCode.UNEXPECTED, "何か", "   ")


def test_emit_error_writes_exactly_one_line_of_json() -> None:
    stream = io.StringIO()
    emit_error(
        InputError(
            ErrorCode.INVALID_BOX,
            "box DX は正の長さでなければならない（-4.0 が渡された）",
            "DX に正の値を Å で書くこと",
            locus={"file": "targets.csv", "row": 7, "column": "DX"},
        ),
        stream=stream,
    )
    written = stream.getvalue()
    assert written.endswith("\n")
    assert written.count("\n") == 1, "1行1件であること"

    payload = json.loads(written)
    assert payload["code"] == "invalid_box"
    assert payload["hint"]
    assert payload["locus"] == {"file": "targets.csv", "row": 7, "column": "DX"}
    # 日本語をエスケープせずに出す（人間が stderr をそのまま読めるように）
    assert "正の長さ" in written


def test_error_codes_are_unique() -> None:
    """同じ文字列を2つの定数に付けると、分岐先が曖昧になる。"""
    values = [
        value
        for name, value in vars(ErrorCode).items()
        if not name.startswith("_") and isinstance(value, str)
    ]
    assert len(values) == len(set(values))


def test_error_codes_are_snake_case() -> None:
    """語彙の形を揃える。AI エージェントが文字列を組み立てる余地を減らす。"""
    for name, value in vars(ErrorCode).items():
        if name.startswith("_") or not isinstance(value, str):
            continue
        assert value == value.lower(), f"{name} が小文字でない"
        assert " " not in value, f"{name} に空白が入っている"
