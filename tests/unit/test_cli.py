"""CLI の契約。

AI エージェントが頼りにするのは次の4つで、ここで全部固定する。

1. 標準出力は1回の起動につき JSON オブジェクト厳密に1個。
2. ログとエラーは標準エラー出力に出て、標準出力を汚さない。
3. 終了コードが意味で分岐できる。
4. `schema` が契約そのものを出し、実装とずれない。
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from kagigata import PROGRAM_NAME, SCHEMA_VERSION, __version__
from kagigata.cli import main
from kagigata.errors import ExitCode


def run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    """`kagigata` を走らせて (終了コード, stdout, stderr) を返す。"""
    code = main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def single_json(out: str) -> dict[str, Any]:
    """標準出力が JSON オブジェクト厳密に1個であることを確かめて中身を返す。"""
    stripped = out.strip()
    assert stripped, "標準出力が空"
    assert stripped.count("\n") == 0, f"標準出力が1行でない:\n{out}"
    loaded = json.loads(stripped)
    assert isinstance(loaded, dict)
    return loaded


# --------------------------------------------------------------------------
# version
# --------------------------------------------------------------------------
def test_version_emits_one_json_object(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "version")
    assert code == ExitCode.OK
    payload = single_json(out)
    assert payload["ok"] is True
    assert payload["program"] == PROGRAM_NAME
    assert payload["version"] == __version__
    assert payload["schema_version"] == SCHEMA_VERSION
    assert err == "", "正常時に標準エラー出力へ書かない"


def test_text_format_is_opt_in(capsys: pytest.CaptureFixture[str]) -> None:
    """既定が JSON であることが本プロダクトの方針。text は明示したときだけ。"""
    code, out, _ = run(capsys, "--format", "text", "version")
    assert code == ExitCode.OK
    with pytest.raises(json.JSONDecodeError):
        json.loads(out.strip())
    assert PROGRAM_NAME in out


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------
def test_schema_list(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "schema", "--list")
    assert code == ExitCode.OK
    payload = single_json(out)
    assert "cli" in payload["schemas"]
    assert "errors" in payload["schemas"]


def test_schema_without_name_lists(capsys: pytest.CaptureFixture[str]) -> None:
    """名前を省いたら一覧になる。使い方を外さないための親切。"""
    code, out, _ = run(capsys, "schema")
    assert code == ExitCode.OK
    assert "schemas" in single_json(out)


def test_schema_cli_describes_the_real_command_tree(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """手書きの表ではなく click の木から作るので、実装とずれ得ない。"""
    code, out, _ = run(capsys, "schema", "cli")
    assert code == ExitCode.OK
    command = single_json(out)["schema"]["command"]
    assert command["name"] == PROGRAM_NAME
    names = {sub["name"] for sub in command["subcommands"]}
    assert {"doctor", "schema", "version"} <= names


def test_schema_cli_carries_the_exit_code_table(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "schema", "cli")
    assert code == ExitCode.OK
    table = single_json(out)["schema"]["exit_codes"]
    assert table["partial"]["value"] == int(ExitCode.PARTIAL)
    assert table["interrupted"]["value"] == 130
    # 意味を機械可読に出していること。番号だけでは分岐の意図が分からない。
    assert table["empty"]["description"]


def test_unknown_schema_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "schema", "nope")
    assert code == ExitCode.USAGE
    assert out == "", "エラー時に標準出力を汚さない"
    error = json.loads(err.strip())
    assert error["code"] == "unknown_schema"
    assert error["hint"]
    assert "cli" in error["details"]["available"]


# --------------------------------------------------------------------------
# 使用法エラーと終了コード
# --------------------------------------------------------------------------
def test_unknown_command_is_usage(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "no-such-command")
    assert code == ExitCode.USAGE
    assert out == ""
    error = json.loads(err.strip())
    assert error["code"] == "invalid_argument"
    assert error["hint"]


def test_bad_option_value_is_usage(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "--format", "yaml", "version")
    assert code == ExitCode.USAGE
    assert out == ""
    assert json.loads(err.strip())["code"] == "invalid_argument"


def test_help_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, _ = run(capsys, "--help")
    assert code == ExitCode.OK


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------
def test_doctor_emits_its_report_even_when_checks_fail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """失敗しても報告は標準出力に出す。何が駄目かを読めないと次の手が打てない。

    CI の環境では科学スタックが無いので失敗する側を通る。GPU のあるマシンでは
    `--require-cuda` を付けた検査が別にある（tests/gpu）。
    """
    code, out, _ = run(capsys, "doctor", "--min-free-gb", "0")
    payload = single_json(out)
    assert payload["ok"] is True, "この口の ok は常に true。失敗は n_failed と終了コードで表す"
    assert "checks" in payload
    names = {check["name"] for check in payload["checks"]}
    assert {"modules", "gpus", "disk"} <= names
    assert code in {ExitCode.OK, ExitCode.ENVIRONMENT}
    if payload["n_failed"]:
        assert code == ExitCode.ENVIRONMENT


def test_doctor_report_matches_its_schema_shape(capsys: pytest.CaptureFixture[str]) -> None:
    """`schema doctor` が required に挙げた鍵が、実際の報告に揃っていること。"""
    _, schema_out, _ = run(capsys, "schema", "doctor")
    required = single_json(schema_out)["schema"]["required"]

    from kagigata import jsonio

    jsonio.reset_for_tests()
    _, doctor_out, _ = run(capsys, "doctor", "--min-free-gb", "0")
    report = single_json(doctor_out)
    missing = [key for key in required if key not in report]
    assert not missing, f"schema doctor が約束した鍵が報告に無い: {missing}"
