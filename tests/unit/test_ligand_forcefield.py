"""配位子の力場の選択と電荷（`prep/system.py` と `stages/prep_smallmol.py`）。

**`_ligand_generator` には単体テストが 1 件も無かった。** `SMIRNOFF` / `GAFFTemplate` /
`openmmforcefields` の語がテストのどこにも出てこなかった。既定を GAFF2 に変えたとき
（2026-12-07）にここで押さえた。既定は cuFEP にそろえて OpenFF 2.2.1 に戻した
（2026-12-10）ので、**既定の経路（openff）と選べる経路（gaff2）の両方**を見る。

**電荷は値で検査する。** 「合計が 0」「どれかが非ゼロ」では足りない — レビュー指摘
[P2]: 水素付きエタノールの Gasteiger 電荷は合計 7.98e-17・最大 0.3967 なので**両方を
満たす**し、生成器は入力に非ゼロ電荷があれば AM1-BCC を省く
（`_molecule_has_user_charges`）。つまりドッキング電荷が混入しても気付けない。
AM1-BCC と Gasteiger は原子ごとに最大 0.2031 違うので、**原子別の実測値**と照合する。
"""

from __future__ import annotations

import shutil
from typing import Any

import numpy as np
import pytest

from kagigata.config.schema import Config
from kagigata.errors import ErrorCode

pytest.importorskip("openmm")
pytest.importorskip("openff.toolkit")
pytest.importorskip("openmmforcefields")

from kagigata.prep.ligand import molecule_from_smiles
from kagigata.prep.ligandff import (
    GAFF2_FORCEFIELD,
    OPENFF_FORCEFIELD,
    _ligand_generator,
    ligand_tempdir,
    register_ligand,
)
from kagigata.prep.system import SystemBuildError, build_system
from kagigata.stages.prep_smallmol import _openff_molecule

#: AM1-BCC の電荷付与に要る外部コマンド。**公式イメージとロックには入っている**
#: （`ambertools`）。無い環境で黙って無検査にならないよう、skip の理由に書く。
AMBERTOOLS = ("antechamber", "sqm", "parmchk2")

#: エタノール（`molecule_from_smiles("CCO")` の原子順 C, C, O, H×6）の AM1-BCC 電荷。
#: ロック環境（ambertools 24.8 / openff-toolkit 0.19.0 / gaff-2.2.20）の実測値。
#: **同じ分子の Gasteiger 電荷は `[-0.0418, 0.0402, -0.3967, ...]`** で、原子ごとに
#: 最大 0.2031 違う。ここが値で検査する意味である。
ETHANOL_AM1BCC = np.array(
    [-0.1361, 0.1264, -0.5998, 0.0424, 0.0424, 0.0424, 0.0432, 0.0432, 0.3960]
)

#: 電荷の許容差。AM1-BCC と Gasteiger の差（0.2031）の 2 桁下に取る。
CHARGE_TOLERANCE = 1.0e-3

_AMBERTOOLS_MISSING = any(shutil.which(name) is None for name in AMBERTOOLS)
_NEEDS_AMBERTOOLS = pytest.mark.skipif(
    _AMBERTOOLS_MISSING,
    reason=f"{' / '.join(AMBERTOOLS)} が無い（公式イメージとロックには入っている）",
)


def _ethanol(charge_cache: dict[str, Any] | None = None) -> Any:
    """本番と同じ道で配位子を作る。

    `molecule_from_smiles` は固定シードで埋め込むので配座は決定的（テスト方針 4）。
    原子 9 個なので AM1-BCC も速い（実測 1 秒台）。
    """
    return _openff_molecule(molecule_from_smiles("CCO"), charge_cache=charge_cache)


def test_the_configured_forcefield_is_the_one_that_is_used() -> None:
    """**設定した力場がそのまま使われ、版が固定されていること。**

    来歴（`provenance.ligand_forcefield`）には設定値をそのまま入れるので、生成器が
    設定と食い違うと嘘の来歴が系の再利用照合をすり抜ける。

    **版は生成器に訊く。** 設定の文字列（`gaff2` / `openff`）は版を指定しないので、
    固定しなければ `GAFFTemplateGenerator` は `INSTALLED_FORCEFIELDS` の末尾を使う。
    あの一覧は手書きのリテラルなので、`openmmforcefields` の更新で動き得る。

    **既定は cuFEP と同じ**（`forcefield.ligand: openff-2.2.1` を同じ
    `SMIRNOFFTemplateGenerator` で使う）。版の文字列まで一致させる。
    """
    default = _ligand_generator(Config(), _ethanol())
    assert type(default).__name__ == "SMIRNOFFTemplateGenerator"
    assert default.forcefield == OPENFF_FORCEFIELD == "openff-2.2.1"

    gaff = _ligand_generator(Config(prep={"ligand_forcefield": "gaff2"}), _ethanol())
    assert type(gaff).__name__ == "GAFFTemplateGenerator"
    assert gaff.forcefield == GAFF2_FORCEFIELD


def test_a_forcefield_that_cannot_be_initialised_is_named_not_reported(monkeypatch: Any) -> None:
    """**力場の初期化失敗は `system_build_failed` で返ること**（レビュー指摘 [P2]）。

    生成器の初期化は溶媒化の包み（`_solvate_or_name_the_failure`）の**外**で起きる。
    包まないと素の例外が `runner/pipeline.py` の `except Exception` に落ち、
    `code="unexpected"` ＋「`--debug` を付けて再実行して報告すること」になる —
    **利用者は `prep.ligand_forcefield` を直せば済むのに、報告を促される。**

    併せて**黙ってもう一方に落ちないこと**も押さえる。落ちても来歴は設定値のままな
    ので、差し替えると嘘の来歴が系の再利用照合をすり抜ける（`prep/reference.py` は
    この値だけを設定と比べ、配位子力場は力場一覧の照合には現れない）。
    """
    import openmmforcefields.generators as generators

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("gaff.dat が読めない")

    monkeypatch.setattr(generators, "GAFFTemplateGenerator", refuse)
    config = Config(prep={"ligand_forcefield": "gaff2"})

    with pytest.raises(SystemBuildError) as caught:
        register_ligand(config, _ethanol())

    assert caught.value.code == ErrorCode.SYSTEM_BUILD_FAILED
    # **原因が本文に残ること。** これが無いと利用者は何を直せばよいか分からない。
    assert "gaff.dat が読めない" in caught.value.message
    assert "gaff2" in caught.value.message
    # hint は残基ではなく設定を名指しする（溶媒化の hint を使い回さない理由）。
    assert "ligand_forcefield" in (caught.value.hint or "")


def test_the_pipeline_entrance_classifies_a_forcefield_failure(monkeypatch: Any) -> None:
    """**`build_system` の入口から `system_build_failed` が返ること**（[P2]）。

    `_register_ligand` を直接見るだけでは、`build_system` が包みを通さずに生成器を
    作る経路が残っていても気付けない。失敗は溶媒化より前に起きるので、このテストは
    系を組まずに戻る（速い）。
    """
    import openmmforcefields.generators as generators

    from kagigata.engines.backend import get_backend

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("offxml が読めない")

    # **既定の経路（openff）で落とす。** 入口の包みを見たいのは利用者が最も通る道。
    monkeypatch.setattr(generators, "SMIRNOFFTemplateGenerator", refuse)
    molecule = _ethanol()
    config = Config(md={"backend": "openmm"})

    with pytest.raises(SystemBuildError) as caught:
        build_system(
            molecule.to_topology().to_openmm(),
            molecule.conformers[0].to_openmm(),
            config,
            get_backend("openmm"),
            ligand_molecule=molecule,
        )

    assert caught.value.code == ErrorCode.SYSTEM_BUILD_FAILED
    assert "offxml が読めない" in caught.value.message


def test_a_failed_charge_assignment_is_named_not_reported(monkeypatch: Any) -> None:
    """**AM1-BCC の失敗も `system_build_failed` で返ること**（レビュー指摘 [P2]）。

    電荷をポーズ間で使い回すために、計算を `addSolvent` 中のコールバックから**外に
    出した**。以前は `_solvate_or_name_the_failure` が変換していた `sqm` の失敗が、
    素の例外のまま `runner/pipeline.py` の `except Exception` に落ち、
    `code="unexpected"` ＋「`--debug` で報告」になっていた。**位置を動かした側で
    包み直す責任がある。**

    検査は `_openff_molecule` の入口で行う。本番の経路（`_build_pose`）が電荷を
    手に入れるのはここだけなので、ここが包まれていれば行エラーは分類される。
    AmberTools は要らない（失敗を注入するので電荷計算まで行かない）。
    """
    from openff.toolkit import Molecule

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sqm failed")

    monkeypatch.setattr(Molecule, "assign_partial_charges", fail)

    with pytest.raises(SystemBuildError) as caught:
        _openff_molecule(molecule_from_smiles("CCO"), charge_cache={})

    assert caught.value.code == ErrorCode.SYSTEM_BUILD_FAILED
    # 原因が残ること。これが無いと利用者は何を直せばよいか分からない。
    assert "sqm failed" in caught.value.message
    assert "AM1-BCC" in caught.value.message
    # hint は電荷を計算している実体（AmberTools）を名指しする。
    assert "sqm" in (caught.value.hint or "")


@_NEEDS_AMBERTOOLS
def test_the_charges_are_am1bcc_not_whatever_came_with_the_pose() -> None:
    """**電荷が AM1-BCC の値そのものであること**（レビュー指摘 [P2]）。

    合計と非ゼロだけでは Gasteiger 電荷でも通る（合計 7.98e-17・最大 0.3967）。
    しかも生成器は入力に非ゼロ電荷があれば AM1-BCC を省くので、ドッキング由来の
    電荷が混入しても静かに通る。**原子別の実測値**と照合して初めて分離できる。
    """
    from openff.units import unit

    molecule = _ethanol(charge_cache={})
    charges = molecule.partial_charges.m_as(unit.elementary_charge)

    assert np.allclose(charges, ETHANOL_AM1BCC, atol=CHARGE_TOLERANCE)


@_NEEDS_AMBERTOOLS
def test_the_charges_are_computed_once_and_shared_between_poses(monkeypatch: Any) -> None:
    """**同じ配位子の AM1-BCC をポーズごとに計算し直さないこと**（[P2]）。

    `prepare_poses` は採用ポーズごとに新しい分子と生成器を作る。生成器のキャッシュは
    生成器ごとなのでまたがらず、使い回さないと**ポーズの数だけ**走る
    （実測でイマチニブ 1 回 104 秒 — 4 ポーズで 7 分が消える）。

    鍵は写像付き SMILES なので、**原子の並びまで一致して初めて**移す。
    """
    from openff.toolkit import Molecule
    from openff.units import unit

    calls: list[str] = []
    original = Molecule.assign_partial_charges

    def counted(self: Any, partial_charge_method: str, **kwargs: Any) -> Any:
        calls.append(partial_charge_method)
        return original(self, partial_charge_method, **kwargs)

    monkeypatch.setattr(Molecule, "assign_partial_charges", counted)

    cache: dict[str, Any] = {}
    first = _ethanol(charge_cache=cache)
    second = _ethanol(charge_cache=cache)

    assert calls == ["am1bcc"], f"AM1-BCC が {len(calls)} 回走った"
    assert np.allclose(
        first.partial_charges.m_as(unit.elementary_charge),
        second.partial_charges.m_as(unit.elementary_charge),
        atol=0.0,
    )


@_NEEDS_AMBERTOOLS
@pytest.mark.parametrize(
    "prep",
    [
        pytest.param({}, id="default-openff"),
        pytest.param({"ligand_forcefield": "gaff2"}, id="gaff2"),
    ],
)
def test_the_ligand_really_is_parameterised(
    prep: dict[str, Any], monkeypatch: Any, tmp_path: Any
) -> None:
    """**既定（openff）と gaff2 の両方の経路が系の組み立てまで通ること。**

    生成器を作るだけでは何も確かめられない（コンストラクタは offxml や `gaff.dat` を
    読むだけ）。パラメータ化は `addSolvent` / `createSystem` 中のコールバックで走る。
    """
    import openmm as mm
    from openmm import app, unit

    # **リポジトリに何も書かせない。** antechamber と parmchk2 は掃除しない
    # ディレクトリを残す（`ligand_tempdir` がまとめて捨てる）。
    monkeypatch.chdir(tmp_path)

    molecule = _ethanol(charge_cache={})
    with ligand_tempdir():
        forcefield = app.ForceField()
        forcefield.registerTemplateGenerator(register_ligand(Config(prep=prep), molecule))
        system = forcefield.createSystem(molecule.to_topology().to_openmm())

    names = {type(force).__name__ for force in system.getForces()}
    assert {
        "HarmonicBondForce",
        "HarmonicAngleForce",
        "PeriodicTorsionForce",
        "NonbondedForce",
    } <= names

    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    charges = np.array(
        [
            nonbonded.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge)
            for index in range(system.getNumParticles())
        ]
    )
    assert len(charges) == molecule.n_atoms
    # **系に入った電荷も AM1-BCC の値であること**（事前に付けた電荷が採用される）。
    assert np.allclose(charges, ETHANOL_AM1BCC, atol=CHARGE_TOLERANCE)


@_NEEDS_AMBERTOOLS
def test_the_parameterisation_leaves_no_temporary_files(monkeypatch: Any, tmp_path: Any) -> None:
    """**一時ファイルを残さないこと**（レビュー指摘 [P3]）。

    ロック版の `GAFFTemplateGenerator.generate_residue_template` は外側で
    `tempfile.mkdtemp()` したディレクトリに `molecule.sdf` / `molecule.gaff.mol2` /
    `molecule.frcmod` を書いたまま返る（内側の `TemporaryDirectory` が掃除するのは
    別のディレクトリ）。**調製 1 回につき 1 つ溜まる。**
    """
    import tempfile

    from openmm import app

    monkeypatch.chdir(tmp_path)
    holding = tmp_path / "tmp"
    holding.mkdir()
    monkeypatch.setenv("TMPDIR", str(holding))
    monkeypatch.setattr(tempfile, "tempdir", str(holding))

    molecule = _ethanol(charge_cache={})
    # **gaff2 を明示する。** 残骸は GAFF の生成器が書くもので、既定（openff）のまま
    # では何も書かれず、この検査が素通りになる。
    with ligand_tempdir():
        forcefield = app.ForceField()
        forcefield.registerTemplateGenerator(
            register_ligand(Config(prep={"ligand_forcefield": "gaff2"}), molecule)
        )
        forcefield.createSystem(molecule.to_topology().to_openmm())

    # **「空であること」では検査しない。** 無関係なものが `TMPDIR` に現れる（実測で
    # torch が `torchinductor_uid_*` を作る）。残ってはいけないものを名指しする。
    leaked = sorted(
        str(path.relative_to(holding))
        for name in ("molecule.sdf", "molecule.gaff.mol2", "molecule.frcmod")
        for path in holding.rglob(name)
    )
    assert leaked == [], f"パラメータ化が一時ファイルを残した: {leaked}"
