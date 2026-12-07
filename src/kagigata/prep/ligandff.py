"""配位子の力場の解決。**版の固定と、失敗の名指しがここの仕事。**

`prep/system.py` から切り出した（1 モジュール 600 行の上限。`scripts/check_module_size.py`）。
系の組み立て全体は `system.py` が持ち、ここは「どの力場の、どの版を、どう使うか」だけを
見る。層は `prep` のままなので `scripts/check_layering.py` の規約は変わらない。

**設定値（`prep.ligand_forcefield`）は来歴に入り、系の再利用照合に使われる**
（`prep/reference.py`）。だから「頼まれた力場で作れなければ落ちる」が守られていないと、
嘘の来歴が照合をすり抜ける。この不変条件を壊さないこと。
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Final

from ..config.schema import Config
from ..errors import ErrorCode

#: GAFF2 の版を**ここで固定する。** 設定の文字列 `"gaff2"` は版を指定していない。
#: `GAFFTemplateGenerator` の既定は `INSTALLED_FORCEFIELDS` の末尾で、あの一覧は
#: **手書きのリテラル**（ソートでも計算でもない）。`openmmforcefields` が新しい GAFF を
#: 末尾に足した日に、**設定も記録も変えずに物理が動く**。`provenance` に残るのは
#: `"gaff2"` という版を持たない文字列だけなので、系の再利用照合
#: （`prep/reference.py`）では**原理的に捕まらない** — 比べる文字列が両方 `"gaff2"` に
#: なるためである。
#:
#: **`gaff-2.11` のほうが新しい、と読んでこれを「直さない」こと。** 一覧の並びは
#: 十進の大小と一致しない。各データファイルが自分で名乗る日付は 2.1 = April 2016、
#: **2.11 = May 2016**、**2.2.20 = March 2021** で、約 5 年離れている。決定的なのは
#: **AmberTools 24 自身の `gaff2.dat` が `gaff-2.2.20.dat` とバイト一致する**こと
#: （md5 `51ef91e0f806bbd735bb38f0278e3024`。`gaff-2.11.dat` は別物）。設定値の名前が
#: `gaff2` なのだから、この固定は「AmberTools 24 が gaff2 と呼ぶもの」への固定である。
GAFF2_FORCEFIELD: Final = "gaff-2.2.20"  # March 2021

#: OpenFF の版。`SMIRNOFFTemplateGenerator` の既定は一覧の末尾ではなく自前の定数なので
#: 危険は低いが、**記録の読者に「2 つの既定の決まり方が違う」ことを説明させない**。
OPENFF_FORCEFIELD: Final = "openff-2.2.1"


@contextmanager
def ligand_tempdir() -> Any:
    """配位子のパラメータ化が残す一時ファイルをまとめて捨てる（レビュー指摘 [P3]）。

    **ロック版の `GAFFTemplateGenerator.generate_residue_template` は掃除しない。**
    外側で `tempfile.mkdtemp()` したディレクトリに `molecule.sdf` /
    `molecule.gaff.mol2` / `molecule.frcmod` を書いたまま返る（内側の
    `TemporaryDirectory` が掃除するのは別のディレクトリ）。実測で確認した。
    **調製 1 回につき 1 つ溜まる**ので、ポーズを複数そろえるバッチでは放置できない。

    直し方は `TMPDIR` をこの下に向けること。`mkdtemp` も antechamber / parmchk2 の
    子プロセスもこれを見るので、残骸はすべてこの中に入り、抜けるときに丸ごと消える。
    上流が直ったら外して良い。
    """
    import tempfile

    with tempfile.TemporaryDirectory(prefix="kagigata-ligandff-") as root:
        was_env = os.environ.get("TMPDIR")
        was_module = tempfile.tempdir
        os.environ["TMPDIR"] = root
        tempfile.tempdir = root
        try:
            yield root
        finally:
            tempfile.tempdir = was_module
            if was_env is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = was_env


def assign_am1bcc_charges(molecule: Any) -> Any:
    """AM1-BCC の電荷を付け、付かなかったことを名指しする。付いた電荷を返す。

    **包むのはここでなければならない**（レビュー指摘 [P2]）。電荷をポーズ間で
    使い回すために、計算を `addSolvent` 中のコールバックから**外に出した**。その結果、
    以前は `_solvate_or_name_the_failure` が `SYSTEM_BUILD_FAILED` に変換していた
    `sqm` の失敗が、素の例外のまま `runner/pipeline.py` の `except Exception` に落ち、
    `code="unexpected"` ＋「`--debug` を付けて再実行して報告すること」になっていた。
    **電荷計算の位置を動かした副作用であり、動かした側で包み直す責任がある。**

    呼び方は `openmmforcefields` にそろえる（`use_conformers` を渡さない）。そうすると
    生成器は `_molecule_has_user_charges` でこの電荷を採用し、AM1-BCC を省くので、
    結果は生成器が自分で計算した場合とビット一致する（実測で最大差 0.000e+00）。
    """
    from .system import SystemBuildError

    try:
        molecule.assign_partial_charges(
            partial_charge_method="am1bcc", normalize_partial_charges=True
        )
    except Exception as error:
        raise SystemBuildError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"AM1-BCC の電荷付与に失敗した: {type(error).__name__}: {error}",
            # **確認先は `antechamber` と `sqm` だけにする**（レビュー指摘 [P3]）。
            # `parmchk2` は GAFF2 が後段で不足パラメータ（frcmod）を補うコマンドで、
            # 電荷付与には関わらない。しかもこの経路は `openff` 指定でも通るので、
            # `parmchk2` を名指しすると GAFF2 を使っていない利用者まで無関係な
            # コマンドを調べることになる。
            "電荷は AmberTools が計算する（`antechamber -c bcc` が `sqm` を呼ぶ。"
            "`kagigata doctor` はこの 2 つを検査していない）。"
            "配位子の価数・プロトン化・形式電荷が `sqm` で扱えるかも確かめること",
        ) from error
    return molecule.partial_charges


def register_ligand(config: Config, molecule: Any) -> Any:
    """配位子のテンプレート生成器の `generator` を、失敗を名指しして返す。

    **`SYSTEM_BUILD_FAILED` に包むのはここでなければならない**（レビュー指摘 [P2]）。
    生成器の初期化は `system.py` の `_solvate_or_name_the_failure` の**外**で起きるので、
    包まないと offxml や `gaff.dat` の読み込み失敗が素の例外のまま
    `runner/pipeline.py` の `except Exception` に落ち、`code="unexpected"` ＋
    「`--debug` を付けて再実行して報告すること」になる。
    **利用者は設定を直せば済むのに、報告を促される。**

    溶媒化の包みを使い回さない理由は hint である。あちらは「当たらなかった残基を
    入力から除くか、COFACTOR 列で明示すること」と言うが、力場の初期化失敗で直すのは
    残基ではなく `prep.ligand_forcefield` である。
    """
    # **遅延 import。** `SystemBuildError` は `system.py` が持ち、`system.py` は
    # このモジュールを import するので、頭で取ると循環する。
    from .system import SystemBuildError

    try:
        return _ligand_generator(config, molecule).generator
    except Exception as error:
        raise SystemBuildError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"配位子の力場を初期化できない（{config.prep.ligand_forcefield}）: "
            f"{type(error).__name__}: {error}",
            "`prep.ligand_forcefield` をもう一方（openff / gaff2）にして試すこと"
            "（黙ってもう一方に落ちることはしない）。"
            f"版は gaff2 が {GAFF2_FORCEFIELD}、openff が {OPENFF_FORCEFIELD} に"
            "固定されているので、イメージがその版を持っているかも確かめること",
        ) from error


def _ligand_generator(config: Config, molecule: Any) -> Any:
    """配位子のテンプレート生成器。**指定した力場だけを使う。**

    版は `GAFF2_FORCEFIELD` / `OPENFF_FORCEFIELD` で固定する。**電荷はどちらの
    力場でも AM1-BCC**（AmberTools の `sqm`）で、変わるのは結合項と Lennard-Jones の
    出所だけである。

    **駄目ならもう一方に落ちる、ということはしない。** 以前は OpenFF を try/except で
    囲んでいたが、2 つの理由で外した:

    1. **効いていなかった。** コンストラクタは offxml を読むまでしかせず、分子の
       パラメータ化と電荷付与は `addSolvent` 中のコールバックで走るので、「この分子を
       OpenFF でパラメータ化できない」という失敗は**try の外**で起きていた。
    2. **効いたとしても記録が嘘になる。** 落ちても `provenance.ligand_forcefield` は
       設定値のままで、`prep/reference.py` はその値だけを設定と比べる。配位子力場は
       `effective_forcefields` の一覧照合には現れないので**検出口はその値比較 1 か所
       だけ**であり、そこに嘘が入ると、GAFF2 で作られた系が `openff` 指定で黙って
       再利用され、`gaff2` 指定では実体が合っているのに拒否される。

    作れない配位子は `system.py` の `_solvate_or_name_the_failure` が
    `SYSTEM_BUILD_FAILED` で名指しして落とす。差し替えは設定で行う — 設定に残り、
    記録に乗り、照合の対象になる。
    """
    from openmmforcefields.generators import (
        GAFFTemplateGenerator,
        SMIRNOFFTemplateGenerator,
    )

    if config.prep.ligand_forcefield == "gaff2":
        return GAFFTemplateGenerator(molecules=[molecule], forcefield=GAFF2_FORCEFIELD)
    return SMIRNOFFTemplateGenerator(molecules=[molecule], forcefield=OPENFF_FORCEFIELD)


__all__ = [
    "GAFF2_FORCEFIELD",
    "OPENFF_FORCEFIELD",
    "assign_am1bcc_charges",
    "ligand_tempdir",
    "register_ligand",
]
