"""CLI の契約。

AI エージェントが頼りにするのは次の4つで、ここで全部固定する。

1. 標準出力は1回の起動につき JSON オブジェクト厳密に1個。
2. ログとエラーは標準エラー出力に出て、標準出力を汚さない。
3. 終了コードが意味で分岐できる。
4. `schema` が契約そのものを出し、実装とずれない。
"""

from __future__ import annotations

import json
from pathlib import Path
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


# --------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------
DATA = Path(__file__).parent.parent / "data"


def _write_input(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _good_input(tmp_path: Path) -> Path:
    receptor = DATA / "receptor.pdb"
    return _write_input(
        tmp_path / "in.csv",
        f"ID,PDB,SMILES,X,Y,Z,DX,DY,DZ\nL1,{receptor},CCO,1.0,8.0,0.0,20,24,20\n",
    )


def test_validate_passes_a_good_input(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out, _ = run(
        capsys, "validate", "--mode", "small-molecule", "--input", str(_good_input(tmp_path))
    )
    assert code == ExitCode.OK
    payload = single_json(out)
    assert payload["valid"] is True
    assert payload["ids"] == ["L1"]


def test_validate_reports_every_problem_and_exits_two(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """**入力エラーは exit 2。** 計算は一切していないことを意味する。"""
    receptor = DATA / "receptor.pdb"
    path = _write_input(
        tmp_path / "in.csv",
        "ID,PDB,SMILES,X,Y,Z,DX,DY,DZ\n"
        f",{receptor},CCO,9.3,9.8,7.0,20,20,20\n"
        f"bad/id,{receptor},CCO,9.3,9.8,7.0,20,20,20\n"
        f"L3,{receptor},C(((,9.3,9.8,7.0,20,20,20\n",
    )
    code, out, _ = run(capsys, "validate", "--mode", "small-molecule", "--input", str(path))
    assert code == ExitCode.USAGE
    payload = single_json(out)
    assert payload["valid"] is False
    assert payload["n_errors"] == 3, "3 行すべてが1回の呼び出しで報告される"
    # 報告は標準出力に出る。エラーで終わっても何が駄目かを読めないと次の手が打てない。
    assert {issue["locus"]["row"] for issue in payload["issues"]} == {2, 3, 4}


def test_validate_requires_mode(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """ヘッダからの自動判定はしない。惜しい間違いに不可解なエラーを出すため。"""
    code, out, err = run(capsys, "validate", "--input", str(_good_input(tmp_path)))
    assert code == ExitCode.USAGE
    assert out == ""
    assert json.loads(err.strip())["code"] == "invalid_argument"


def test_validate_rejects_an_unknown_config_key(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """綴りを間違えた鍵を黙って無視すると、設定したつもりの値が効かない。"""
    config = tmp_path / "c.yaml"
    config.write_text("md:\n  nss: 50\n", encoding="utf-8")
    code, out, err = run(
        capsys,
        "validate",
        "--mode",
        "small-molecule",
        "--input",
        str(_good_input(tmp_path)),
        "--config",
        str(config),
    )
    assert code == ExitCode.USAGE
    assert out == ""
    error = json.loads(err.strip())
    assert error["code"] == "invalid_config_file"
    assert error["locus"]["key"].endswith("nss")
    assert "schema config" in error["hint"]


def test_validate_accepts_a_config_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("md:\n  ns: 50\n  replicas: 5\n", encoding="utf-8")
    code, _, _ = run(
        capsys,
        "validate",
        "--mode",
        "small-molecule",
        "--input",
        str(_good_input(tmp_path)),
        "--config",
        str(config),
    )
    assert code == ExitCode.OK


def test_validate_reports_broken_yaml(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("md:\n  ns: [unclosed\n", encoding="utf-8")
    code, out, err = run(
        capsys,
        "validate",
        "--mode",
        "small-molecule",
        "--input",
        str(_good_input(tmp_path)),
        "--config",
        str(config),
    )
    assert code == ExitCode.USAGE
    assert out == ""
    assert json.loads(err.strip())["code"] == "invalid_config_file"


# --------------------------------------------------------------------------
# 入力スキーマ
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("input-smallmol", "SMILES"),
        ("input-ppi", "LIGAND_CHAINS"),
    ],
)
def test_input_schemas_list_their_required_columns(
    capsys: pytest.CaptureFixture[str], name: str, expected: str
) -> None:
    code, out, _ = run(capsys, "schema", name)
    assert code == ExitCode.OK
    schema = single_json(out)["schema"]
    assert expected in schema["required_columns"]
    # 列名だけでは何を書くか決められないものに説明が付いていること
    described = {c["name"]: c["description"] for c in schema["columns"]}
    assert described[expected]


def test_input_schema_matches_the_parser(capsys: pytest.CaptureFixture[str]) -> None:
    """自己記述とパーサが同じ定義から出ていること。"""
    from kagigata.inputs.rows import COLUMNS_BY_MODE

    code, out, _ = run(capsys, "schema", "input-smallmol")
    assert code == ExitCode.OK
    schema = single_json(out)["schema"]
    required, optional = COLUMNS_BY_MODE["small-molecule"]
    assert schema["required_columns"] == list(required)
    assert schema["optional_columns"] == list(optional)


def test_the_snapshot_schema_declares_the_exclusive_pair(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """**「ちょうど 1 つ」を自己記述が言うこと。**

    スナップショットは `LIGAND_SDF`（低分子の形）と `LIGAND_CHAINS`（PPI の形）の
    どちらか一方を要求する。これを任意列として案内すると、どちらも書かない CSV が
    通ると読めてしまう。
    """
    from kagigata.inputs.rows import SNAPSHOT_EXACTLY_ONE

    code, out, _ = run(capsys, "schema", "input-snapshot")
    assert code == ExitCode.OK
    schema = single_json(out)["schema"]

    assert schema["exactly_one_of"] == list(SNAPSHOT_EXACTLY_ONE)
    # **任意列として二重に案内しない。**
    assert not set(SNAPSHOT_EXACTLY_ONE) & set(schema["optional_columns"])
    # 説明が付いていること（列名だけでは何を書くか決まらない）。
    described = {c["name"]: c["description"] for c in schema["columns"]}
    for name in SNAPSHOT_EXACTLY_ONE:
        assert described[name], name


def test_the_snapshot_schema_names_the_columns_it_refuses(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """**拒否する列を自己記述が名指しすること。**

    `MD_NS` を書いた人は MD が走ると思っている。黙って無視するのが最悪で、
    自己記述が「任意列」として案内するのはその一歩手前である。
    """
    code, out, _ = run(capsys, "schema", "input-snapshot")
    assert code == ExitCode.OK
    schema = single_json(out)["schema"]

    refused = {entry["name"]: entry for entry in schema["refused_columns"]}
    assert {"MD_NS", "REPLICAS", "N_POSES", "CHAIN", "SMILES"} <= set(refused)
    for entry in refused.values():
        assert entry["reason"] and entry["hint"], entry
    # 拒否する列が必須・任意のどちらにも現れないこと。
    listed = set(schema["required_columns"]) | set(schema["optional_columns"])
    assert not listed & set(refused)


# --------------------------------------------------------------------------
# run
#
# GPU を要する経路は tests/gpu に置く。ここでは **GPU に触る前に落ちる経路**だけを
# 見るので、GPU の無いマシンでも判定が変わらない（ハウスルールのテスト方針4）。
# --------------------------------------------------------------------------
def test_run_requires_an_explicit_gpu_pool(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """**既定値を置かないという判断。** もっともらしい既定は別ジョブに衝突する。

    GPU を1枚も列挙せずに拒否するので、NVML には触らない。
    """
    code, out, err = run(
        capsys,
        "run",
        "--mode",
        "small-molecule",
        "--input",
        str(_good_input(tmp_path)),
        "--output",
        str(tmp_path / "out"),
        "--dry-run",
    )
    assert code == ExitCode.USAGE
    assert out == ""
    error = json.loads(err.strip())
    assert error["code"] == "missing_argument"
    assert "doctor" in error["hint"], "空きの調べ方を示すこと"


def test_run_refuses_a_bad_input_before_touching_the_gpu(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """入力が駄目なら、GPU を掴む前に落ちる。"""
    receptor = DATA / "receptor.pdb"
    bad = _write_input(
        tmp_path / "in.csv",
        f"ID,PDB,SMILES,X,Y,Z,DX,DY,DZ\nbad/id,{receptor},CCO,1,8,0,20,24,20\n",
    )
    code, out, _ = run(
        capsys,
        "run",
        "--mode",
        "small-molecule",
        "--input",
        str(bad),
        "--output",
        str(tmp_path / "out"),
        "--gpu-ids",
        "6,7",
        "--dry-run",
    )
    assert code == ExitCode.USAGE
    assert single_json(out)["valid"] is False
    assert not (tmp_path / "out").exists(), "入力が駄目なら run ディレクトリも作らない"


def test_run_requires_mode_and_output(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, _ = run(capsys, "run", "--input", str(_good_input(tmp_path)))
    assert code == ExitCode.USAGE


def test_run_rejects_an_impossible_gpu_setting(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """jobs_per_gpu > 1 には MPS が要る。設定の読み込みで落ちるので GPU に触らない。"""
    code, out, err = run(
        capsys,
        "run",
        "--mode",
        "small-molecule",
        "--input",
        str(_good_input(tmp_path)),
        "--output",
        str(tmp_path / "out"),
        "--gpu-ids",
        "6,7",
        "--jobs-per-gpu",
        "2",
        "--no-mps",
        "--dry-run",
    )
    assert code == ExitCode.USAGE
    assert out == ""
    assert json.loads(err.strip())["code"] == "invalid_config_file"
