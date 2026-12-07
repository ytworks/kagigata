"""配位子の力場の選択（`prep/system.py` の `_ligand_generator`）。

**この関数には単体テストが 1 件も無かった。** `SMIRNOFF` / `GAFFTemplate` /
`openmmforcefields` の語がテストのどこにも出てこなかった。既定を GAFF2 に変えるのは
「テストされていない分岐を本番の既定経路に昇格させる」ことなので、最低限
**設定した力場がそのまま使われるか**と、**GAFF2 で本当にパラメータが作れるか**を見る。

後者が別に要るのは、コンストラクタが dat / offxml を読むまでしかせず、分子の
パラメータ化と AM1-BCC 電荷付与は `addSolvent` 中のコールバックで遅延実行される
からである。これは「OpenFF を try/except で囲むフォールバック」が効かなかった理由
でもある（例外が try の外で起きていた）。
"""

from __future__ import annotations

import shutil
from typing import Any

import pytest

from kagigata.config.schema import Config

pytest.importorskip("openmm")
pytest.importorskip("openff.toolkit")
pytest.importorskip("openmmforcefields")

from kagigata.prep.ligand import molecule_from_smiles
from kagigata.prep.system import (
    GAFF2_FORCEFIELD,
    OPENFF_FORCEFIELD,
    _ligand_generator,
)
from kagigata.stages.prep_smallmol import _openff_molecule

#: AM1-BCC の電荷付与に要る外部コマンド。**公式イメージとロックには入っている**
#: （`ambertools` 経由）。無い環境で黙って無検査にならないよう、skip の理由に書く。
AMBERTOOLS = ("antechamber", "sqm", "parmchk2")


def _ethanol() -> Any:
    """本番と同じ道で配位子を作る。

    `molecule_from_smiles` は固定シードで埋め込むので、配座は決定的である
    （テスト方針 4）。原子 9 個なので AM1-BCC も速い。
    """
    return _openff_molecule(molecule_from_smiles("CCO"))


def test_the_configured_forcefield_is_the_one_that_is_used() -> None:
    """**設定した力場がそのまま使われ、版が固定されていること。**

    来歴（`provenance.ligand_forcefield`）には設定値をそのまま入れるので、生成器が
    設定と食い違うと嘘の来歴が系の再利用照合をすり抜ける。

    **版は生成器に訊く。** 設定の文字列（`gaff2` / `openff`）は版を指定しないので、
    固定しなければ `GAFFTemplateGenerator` は `INSTALLED_FORCEFIELDS` の末尾を使う。
    あの一覧は手書きのリテラルなので、`openmmforcefields` の更新で動き得る。
    """
    gaff = _ligand_generator(Config(), _ethanol())
    assert type(gaff).__name__ == "GAFFTemplateGenerator"
    assert gaff.forcefield == GAFF2_FORCEFIELD

    openff = _ligand_generator(Config(prep={"ligand_forcefield": "openff"}), _ethanol())
    assert type(openff).__name__ == "SMIRNOFFTemplateGenerator"
    assert openff.forcefield == OPENFF_FORCEFIELD


def test_requesting_openff_does_not_silently_become_gaff2(monkeypatch: Any) -> None:
    """**明示した力場が作れないとき、黙ってもう一方に落ちないこと。**

    落ちても `provenance.ligand_forcefield` には設定値が残るので、差し替えると
    **嘘の来歴が系の再利用照合をすり抜ける**（`prep/reference.py` はこの値だけを
    設定と比べる）。GAFF2 で作られた系が `openff` として保存されると、`openff`
    指定の行では黙って再利用され、`gaff2` 指定の行では実体が合っているのに拒否
    される。照合の唯一の検出口に嘘を流し込む経路そのものを塞ぐ。
    """
    import openmmforcefields.generators as generators

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("offxml が読めない")

    monkeypatch.setattr(generators, "SMIRNOFFTemplateGenerator", refuse)

    with pytest.raises(RuntimeError, match="offxml が読めない"):
        _ligand_generator(Config(prep={"ligand_forcefield": "openff"}), _ethanol())


@pytest.mark.skipif(
    any(shutil.which(name) is None for name in AMBERTOOLS),
    reason=f"{' / '.join(AMBERTOOLS)} が無い（公式イメージとロックには入っている）",
)
def test_gaff2_really_parameterises_a_small_ligand(monkeypatch: Any, tmp_path: Any) -> None:
    """**GAFF2 経路が系の組み立てまで通ること。**

    生成器を作るだけでは何も確かめられない（コンストラクタは dat を読むだけ）。
    観測するのは「落ちないこと」ではなく、**部分電荷の合計が形式電荷に一致し、
    少なくとも 1 原子が非ゼロ**であること（＝AM1-BCC が実際に走った。Gasteiger の
    漏れや全ゼロではない）と、結合・角・二面角・非結合の 4 つの力が揃うこと。
    """
    import openmm as mm
    from openmm import app, unit

    # **リポジトリに何も書かせない。** antechamber と sqm は CWD に中間ファイルを
    # 残し得る。生成器の `cache=` も渡さない。
    monkeypatch.chdir(tmp_path)

    molecule = _ethanol()
    generator = _ligand_generator(Config(prep={"ligand_forcefield": "gaff2"}), molecule)

    forcefield = app.ForceField()
    forcefield.registerTemplateGenerator(generator.generator)
    system = forcefield.createSystem(molecule.to_topology().to_openmm())

    names = {type(force).__name__ for force in system.getForces()}
    assert {
        "HarmonicBondForce",
        "HarmonicAngleForce",
        "PeriodicTorsionForce",
        "NonbondedForce",
    } <= names

    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    charges = [
        nonbonded.getParticleParameters(index)[0].value_in_unit(unit.elementary_charge)
        for index in range(system.getNumParticles())
    ]
    assert len(charges) == molecule.n_atoms
    # エタノールは中性。AM1-BCC は合計を形式電荷に正規化する。
    assert abs(sum(charges)) < 1e-5
    # **全ゼロではないこと。** 電荷が付かないまま系が組まれると、静電相互作用の
    # 無い MD が静かに走る。
    assert any(abs(charge) > 1e-3 for charge in charges)
