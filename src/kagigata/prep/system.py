"""OpenMM の系を組み立てる。

**膜オプションがここに入る。** 膜が入ると変わるのは 5 点（計画 §6.6）:

1. バロスタットが `MonteCarloMembraneBarostat` になる（膜面内と法線方向を別に扱う）
2. 箱が直方体になる（立方体のパディングは使えない）
3. 系が大きくなり、スループットが落ちる
4. 平衡化が長く要る（脂質の再配列は遅い）
5. ポケットが膜界面にあり得るので、剛直コアに脂質を入れてはいけない

**プロトン化は結果ではなく仮定。** 採用した状態を記録し、滴定可能な結合サイト残基を
フラグする。His の誤りやリガンドのタウトマーの誤りは Donor と Acceptor を反転させ、
他のあらゆる誤差源を支配する。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from ..config.schema import Config
from ..engines.backend import REQUIRED_EWALD_TOLERANCE, Backend, StockOpenMM
from ..errors import ErrorCode, KagigataError
from ..inputs.rows import normalized_cofactors
from .ligandff import register_ligand


class SystemBuildError(KagigataError):
    """系を組み立てられない。"""


@dataclass
class BuiltSystem:
    """組み立てた系と、その記録。"""

    system: Any
    topology: Any
    positions: Any
    n_atoms: int = 0
    #: 膜を作ったか。バロスタットの選択に効く。
    has_membrane: bool = False
    #: 調製の記録。provenance に入れる。
    provenance: dict[str, Any] = field(default_factory=dict)


def _survey_unobserved_residues(pdb_path: str | Path) -> list[dict[str, Any]]:
    """入力が「宣言しているが観測されていない」と言う残基。

    **整形前の入力に対して数える。** 整形後のテキストでは鎖を切断で分けている
    ので、同じ鎖 ID の断片が 2 本以上になり、PDBFixer の SEQRES 突き合わせが
    先頭の断片だけを見て**観測済みの残基まで「未観測」に数える**（実測: 30 残基の
    鎖を 9+17 に分けると、残り 21 残基が欠損として出た）。

    読めなければ空で返す。これは記録であって、調製の成否ではない。
    """
    from pdbfixer import PDBFixer

    try:
        survey = PDBFixer(filename=str(pdb_path))
        survey.findMissingResidues()
    except Exception:
        return []
    return _describe_missing_residues(survey)


def _describe_missing_residues(fixer: Any) -> list[dict[str, Any]]:
    """`findMissingResidues` が見つけた未観測の残基を読める形にする。

    **建てないが、見つけたことは記録する。** 入力に SEQRES が無ければ空になる
    （PDBFixer は配列の宣言と観測を比べるため）。
    """
    chains = list(fixer.topology.chains())
    records: list[dict[str, Any]] = []
    for (chain_index, residue_index), names in sorted(fixer.missingResidues.items()):
        chain = chains[chain_index]
        residues = list(chain.residues())
        if residue_index > 0 and residue_index <= len(residues):
            previous = residues[residue_index - 1]
            after = f"{chain.id}:{previous.name}{previous.id}"
        else:
            after = f"{chain.id}: 鎖の先頭"
        records.append(
            {
                "chain": chain.id,
                "after": after,
                "n_residues": len(names),
                "residues": list(names),
            }
        )
    return records


#: 建てた重原子と既存の重原子が「重なっている」とみなす距離。vdW 接触は
#: 3.0〜3.5 Å、水素結合の O–O は 2.7 Å なので、それらを拾わない値にする。
BUILT_CLASH_A: Final = 2.0


def _planned_atoms(fixer: Any) -> list[tuple[str, str, str]]:
    """`findMissingAtoms` が「建てる」と言った原子の (鎖, 残基番号, 原子名)。

    **`addMissingAtoms` はトポロジを作り直す**ので、Residue のオブジェクトでは
    追えない。文字列の鍵で覚えてから建てる。
    """
    planned: list[tuple[str, str, str]] = []
    for residue, atoms in fixer.missingAtoms.items():
        for atom in atoms:
            planned.append((str(residue.chain.id), str(residue.id), str(atom.name)))
    return planned


def _built_atom_clashes(
    topology: Any, positions: Any, planned: Sequence[tuple[str, str, str]]
) -> list[dict[str, Any]]:
    """**建てた重原子が既存の重原子に重なっていないか。**

    PDBFixer は未観測の側鎖をテンプレートの内部座標から置くだけで、周りとの
    衝突を見ない。実測（2.9 Å の cryo-EM の GPCR）で 3 対が 1.031〜1.081 Å に
    重なった。入力にその距離は無く、**調製で生まれる**。

    重なりは最小化で解ける（stock で PE 1.58e6 → -3.24e6 kJ/mol）。だから
    拒否はしない。**記録するのは、その側鎖の出発点が間違っていることと、
    最小化がそこを大きく動かすこと（実測 8.1 Å）を結果の読み手に伝えるため。**
    無言にしておくと、動いた側鎖を「構造が緩んだ」と読み違える。
    """
    from openmm import unit

    if not planned:
        return []
    wanted = set(planned)
    atoms = list(topology.atoms())
    coordinates = np.asarray(positions.value_in_unit(unit.angstrom), dtype=float)
    heavy = [
        index
        for index, atom in enumerate(atoms)
        if (atom.element is not None and atom.element.symbol != "H")
    ]
    bonded: dict[int, set[int]] = {}
    for left, right in topology.bonds():
        bonded.setdefault(left.index, set()).add(right.index)
        bonded.setdefault(right.index, set()).add(left.index)

    def label(index: int) -> str:
        atom = atoms[index]
        chain = atom.residue.chain.id or "_"
        return f"{chain}:{atom.residue.name}{atom.residue.id}.{atom.name}"

    # 両方が建てた原子である対を 2 回数えないように、順序なしの対で持つ。
    seen: dict[frozenset[int], dict[str, Any]] = {}
    heavy_coordinates = coordinates[heavy]
    for index in heavy:
        atom = atoms[index]
        key = (str(atom.residue.chain.id), str(atom.residue.id), str(atom.name))
        if key not in wanted:
            continue
        exclude = set(bonded.get(index, set()))
        for partner in list(exclude):
            exclude |= bonded.get(partner, set())
        exclude.add(index)
        distances = np.linalg.norm(heavy_coordinates - coordinates[index], axis=1)
        for position, distance in enumerate(distances):
            other = heavy[position]
            if other in exclude or distance >= BUILT_CLASH_A:
                continue
            seen[frozenset((index, other))] = {
                "built": label(index),
                "other": label(other),
                "distance_a": round(float(distance), 3),
            }
    return sorted(seen.values(), key=lambda record: record["distance_a"])


def _disulfide_labels(topology: Any) -> list[str]:
    """張られたジスルフィドの一覧。

    **「S-S が無い」と「S-S を確かめていない」を区別できるようにする。**
    OpenMM は SG–SG 距離から自動で張るので、ここは結果の記録である。
    """
    labels: list[str] = []
    for first, second in topology.bonds():
        if first.name == "SG" and second.name == "SG":
            pair = (
                f"{first.residue.chain.id}:{first.residue.name}{first.residue.id}",
                f"{second.residue.chain.id}:{second.residue.name}{second.residue.id}",
            )
            labels.append(" - ".join(sorted(pair)))
    return sorted(labels)


def _solvate_or_name_the_failure(call: Any, *args: Any, **kwargs: Any) -> Any:
    """力場が絡む呼び出しを `SYSTEM_BUILD_FAILED` に包む。

    **包まないと「どの残基が当たらなかったか」が利用者に届かない。** OpenMM の
    素の `ValueError` は `runner/pipeline.py` の `except Exception` に落ち、
    `code="unexpected"` ＋「`--debug` を付けて再実行して報告すること」になる。
    当たらなかった残基名は例外の本文にしか無いので、それを運ぶ。

    `addSolvent` / `addMembrane` も包むのは、中和イオンの数を決めるために
    **溶質のテンプレートを引く**ので、`createSystem` より先にここで落ちるため。
    """
    try:
        return call(*args, **kwargs)
    except Exception as error:
        raise SystemBuildError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"力場を割り当てられない: {type(error).__name__}: {error}",
            "COFACTOR 列は補因子を保持する。補因子用の力場テンプレートは生成しないため、"
            "使う力場で扱える残基か確かめること。"
            "**配位子のパラメータを作れないなら `prep.ligand_forcefield` を"
            "もう一方に変えて試すこと**（黙ってもう一方に落ちることはしない）。"
            "キャップ残基（ACE / NME / NH2）と鎖の切断の扱いは "
            "provenance の prep.conditioning に出る",
        ) from error


def prepare_protein(
    pdb_path: str | Path,
    config: Config,
    *,
    site_chains: Sequence[str] = (),
    site_points: Sequence[Sequence[float]] = (),
    cofactor_resnames: Sequence[str] = (),
    chains: Sequence[str] = (),
    seed: int | None = None,
    force_cpu: bool = False,
    align_planar_nh: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """PDBFixer で水素を付け、欠けた原子を補う。

    **pH は仮定である。** 値と、滴定可能な結合サイト残基を記録する。

    **入力は `prep/conditioning.py` で整えてから渡す。** 鎖の切断を分割し、
    キャップ残基を残し、力場に無い残基を落とす。整形しないと (a) 未観測の
    欠損に 11.66 Å のペプチド結合が張られたまま無言で通り、(b) C 末端アミドが
    消えて力場テンプレートに当たらない（どちらも実測。あちらの docstring に経緯）。

    **未観測の残基は建てない**（オーナー判断 2026-12-01）。`findMissingResidues`
    の結果は provenance に記録してから捨てる。座標を発明するより、測れていない
    ことを言う。

    `site_chains` / `site_points` は切断端を中性キャップにするかの判定に使う
    基準で、**同じ入力に対してはどの入口からでも同じものを渡すこと**。

    ## `seed` — **水素の位置は乱数で決まる**（実測、レビュー指摘 [P1]）

    OpenMM の `Modeller.addHydrogens` は水素を**乱数の位置に置いてから**局所
    最小化で直す（`openmm/app/modeller.py` の `delta = Vec3(random.random(), …)`）。
    乱数は Python 標準の `random` のグローバル状態から来るので、種を固定しないと
    **同じ入力から違う構造が出る**。実測: 付属のインスリン例を 3 回流すと
    検出が 32 / 32 / 31 行になり、4 点クエリの 1 点が Donor と Hydrophobe の
    あいだで変わった。

    `seed` を渡すと、呼び出しの前後で `random` の状態を保存・復元した上でその種を
    使う（**呼び手のグローバル状態を汚さない**）。使った種は
    `prep_info["hydrogen_seed"]` に出る。

    **種だけでは足りない**（実測）。種は乱数の初期配置を支配し、違う種では水素が
    2.1 Å 動く（ロータマーが変わる。これがレビューの見た検出の揺れ）。しかし
    そのあとの局所最小化が CPU プラットフォームの**スレッド数ぶん非決定的**で、
    同じ種でも 10 pm 級の差が残った。だから `seed` を渡したときは**スレッド数も
    1 に固定する**（保存・復元する）。実測で差が 0.0 nm になる。50 歩の最小化
    なので遅くならない。

    ## `force_cpu` — **プラットフォームを明示する**（レビュー指摘 [P2]）

    同じ最小化のために `Context` を作るが、`platform=None` だと OpenMM は
    **いちばん速いプラットフォームを自動選択する**（CUDA があれば CUDA）。
    GPU を使わないと宣言した run が GPU を使い得るので、そういう経路では
    `force_cpu=True` を渡して CPU に固定する。MD の経路は従来どおり自動選択に
    任せる（あちらは GPU を使うと宣言している）。
    """
    import io

    from pdbfixer import PDBFixer

    from .conditioning import condition_pdb
    from .hydrogens import align_planar_nh as realign_nh
    from .hydrogens import deterministic_placement, hydrogen_identities, openmm_seed

    cofactor_resnames = normalized_cofactors(cofactor_resnames)
    conditioned = condition_pdb(
        pdb_path,
        config,
        site_chains=site_chains,
        site_points=site_points,
        cofactor_resnames=cofactor_resnames,
        chains=chains,
    )
    not_built = _survey_unobserved_residues(pdb_path)
    platform = None
    if force_cpu:
        from openmm import Platform

        platform = Platform.getPlatformByName("CPU")

    try:
        fixer = PDBFixer(pdbfile=io.StringIO(conditioned.text), platform=platform)
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.nonstandardResidues = [
            pair
            for pair in fixer.nonstandardResidues
            if pair[0].name.strip().upper() not in cofactor_resnames
        ]
        replaced = sorted(
            f"{residue.chain.id}:{residue.name}{residue.id} -> {new_name}"
            for residue, new_name in fixer.nonstandardResidues
        )
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        # **何を建てるかを先に覚える。** `addMissingAtoms` はトポロジを作り直す。
        planned = _planned_atoms(fixer)
        # **重原子の補完も固定する**（レビュー指摘 5 巡目 [P2]）。
        #
        # `addMissingAtoms` は近接した補完原子を緩和するときに確率的な積分を
        # 使うので、固定しないと**同じ入力・同じ種でも重原子が動く**。実測
        # （GLP-1R–チルゼパチド、同じ行 ID・既定シードで新規の出力先に 2 回）—
        # 解析用 PDB の重原子 139 個が 0.1 Å 以上ずれ、R:GLN112 の NE2 は
        # **6.262 Å** ずれた。価のエラーで止まる残基も実行ごとに違った。
        #
        # **`with` を 2 つに分けるのが要点。** 1 つにまとめると
        # `addMissingHydrogens` が乱数列の続きを使うので、**既存の水素の位置が
        # 動く**。別の `with` にすれば各呼び出しが同じ種から始まり、水素の側は
        # 従来どおりになる（実測で付属 2 例の CSV が byte 一致）。
        # **`seed` を渡す。** `addMissingAtoms` は近接した補完原子を Langevin
        # 積分器で緩和するので、積分器の乱数種を設定しないと結果が動く。
        # `_deterministic_hydrogens` だけでは足りなかった（実測で 139 原子・
        # 最大 6.09 Å ずれたまま）— あちらが固定するのは Python の `random` と
        # CPU のスレッド数で、OpenMM の積分器の種は別である。
        with deterministic_placement(seed):
            fixer.addMissingAtoms(seed=None if seed is None else openmm_seed(seed))
        # **入力にあった水素を先に覚える。** `addMissingHydrogens` はトポロジを
        # 作り直すので番号では追えない。入力の水素は測った値なので、下の
        # 向き直しから外す（レビュー指摘 7 巡目 [P2]）。
        given_hydrogens = hydrogen_identities(fixer.topology)
        with deterministic_placement(seed):
            fixer.addMissingHydrogens(config.prep.ph)
        # **平面の N–H の向きを化学で決める**（`align_planar_nh`。下の関数に経緯）。
        realigned = (
            realign_nh(fixer.topology, fixer.positions, given_hydrogens) if align_planar_nh else []
        )
    except Exception as error:
        raise SystemBuildError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"{Path(pdb_path).name} を調製できない: {type(error).__name__}: {error}",
            "入力 PDB の残基が力場で扱えるか確かめること（非標準残基・補因子・"
            "金属は COFACTOR 列で明示しない限り落とす）。鎖の切断とキャップの"
            "扱いは provenance の prep.conditioning に出る",
        ) from error

    titratable = sorted(
        {
            f"{residue.name}{residue.id}.{residue.chain.id}"
            for residue in fixer.topology.residues()
            if residue.name in {"HIS", "ASP", "GLU", "CYS", "LYS", "TYR"}
        }
    )
    clashes = _built_atom_clashes(fixer.topology, fixer.positions, planned)
    provenance = {
        "ph": config.prep.ph,
        # **水素の位置を決めた種。** `None` なら固定していない（同じ入力から
        # 違う構造が出得る。`prepare_protein` の docstring に実測）。
        "hydrogen_seed": seed,
        "hydrogen_platform": "CPU" if force_cpu else "auto",
        "keep_waters": config.prep.keep_waters,
        "cofactor_resnames": list(cofactor_resnames),
        "n_titratable_residues": len(titratable),
        "titratable_residues": titratable[:50],
        "conditioning": conditioned.as_record(),
        "residues_not_built": not_built,
        "nonstandard_replaced": replaced,
        "disulfides": _disulfide_labels(fixer.topology),
        # **向きを直した平面の N–H。** 直したことを残す — 位置は測ったものではなく
        # 化学から決めたものである（調製が置いたものも同じだが、こちらは
        # 「環平面の外角二等分線」という明示の規則で置いている）。
        "planar_nh_realigned": realigned,
        "n_atoms_built": len(planned),
        "n_built_atom_clashes": len(clashes),
        "built_atom_clashes": clashes[:50],
        "note": (
            "プロトン化は結果ではなく仮定。His の誤りやタウトマーの誤りは "
            "Donor と Acceptor を反転させ、他のあらゆる誤差源を支配する"
        ),
    }
    return fixer.topology, fixer.positions, provenance


def effective_forcefields(config: Config) -> list[str]:
    """この設定で**実際に読み込む力場**の一覧。

    系を組むときと、**保存した系を使い回すときの照合**で同じものを使う。
    1 か所にしておかないと、脂質力場を変えても古い系が再利用される
    （レビュー指摘 [P1]: Lipid21 の系が Lipid17 指定で再利用された）。

    **膜のときは束ねた力場を使わない。** `amber14-all.xml` は
    `amber14/lipid17.xml` を内包するので、`amber19/lipid21.xml` を足すと
    残基テンプレートが重複して
    `ValueError: Residue template DLPC with the same override level 0 already exists`
    になる（実測）。タンパク質力場（ff14SB）を明示して脂質だけを選ぶ。
    タンパク質側は水系と同じ ff14SB のままで、変わるのは脂質の出所だけ。
    """
    if config.membrane.enabled:
        return [
            "amber14/protein.ff14SB.xml",
            "amber14/tip3p.xml",
            config.membrane.lipid_forcefield,
        ]
    return ["amber14-all.xml", "amber14/tip3p.xml"]


def build_system(
    topology: Any,
    positions: Any,
    config: Config,
    backend: Backend,
    *,
    ligand_molecule: Any | None = None,
) -> BuiltSystem:
    """溶媒化して力場を割り当て、系を作る。

    `ligand_molecule` は OpenFF の `Molecule`（**GAFF2 経路でも同じ**。
    `GAFFTemplateGenerator` も RDKit の `Mol` を受け取らないので、`openff.toolkit` は
    どちらの力場でも必須依存である）。渡すと `prep.ligand_forcefield` が選んだ生成器で
    配位子のパラメータを作る。
    """
    from openmm import app, unit

    forcefields = effective_forcefields(config)
    forcefield = app.ForceField(*forcefields)

    ligand_note = "なし"
    if ligand_molecule is not None:
        forcefield.registerTemplateGenerator(register_ligand(config, ligand_molecule))
        # **設定値をそのまま残して良い。** 指定した力場で作れなければ落ちるので
        # （`prep/ligandff.py`）、記録と実体が食い違わない。保存した系を使い回すときの
        # 照合はこの値で行う（`prep/reference.py`）。解決済みの版（`gaff-2.2.20`）に
        # 「直す」と設定値との文字列比較が常に外れ、保存済みの系が全部拒否される。
        ligand_note = config.prep.ligand_forcefield

    solvation: dict[str, Any] = {}

    if config.membrane.enabled:
        # **配向を先にする。** `addMembrane` は膜法線が z であることを前提にする。
        # PDB の座標系は任意なので、推定するか既に配向済みの構造を受け取る。
        from .membrane import oriented_positions

        positions, orientation = oriented_positions(topology, positions, config)
        solvation["orientation"] = orientation

    modeller = app.Modeller(topology, positions)

    if config.membrane.enabled:
        # **膜は箱を直方体にする。** 立方体のパディングは使えない。
        _solvate_or_name_the_failure(
            modeller.addMembrane,
            forcefield,
            lipidType=config.membrane.lipid,
            minimumPadding=config.membrane.padding_nm * unit.nanometer,
            ionicStrength=config.md.salt_molar * unit.molar,
        )
        solvation |= {
            "mode": "membrane",
            "lipid": config.membrane.lipid,
            "padding_nm": config.membrane.padding_nm,
            # **膜系でも塩濃度を残す。** レビュー指摘 [P1]: 水系だけに
            # 書いていたので、膜系を使い回すときに照合できなかった。
            "salt_molar": config.md.salt_molar,
            "equilibration_ns": config.membrane.equilibration_ns,
            "exclude_lipid_interactions": config.membrane.exclude_lipid_interactions,
            "forcefields": list(forcefields),
            "note": (
                "膜の平衡化は水系より長く要る（脂質の再配列が遅い）。等方バロスタットは使えない"
            ),
        }
    else:
        _solvate_or_name_the_failure(
            modeller.addSolvent,
            forcefield,
            padding=config.md.padding_a / 10.0 * unit.nanometer,
            ionicStrength=config.md.salt_molar * unit.molar,
            model="tip3p",
        )
        solvation = {
            "mode": "water",
            "padding_a": config.md.padding_a,
            "salt_molar": config.md.salt_molar,
        }

    system = _solvate_or_name_the_failure(
        forcefield.createSystem,
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=_hydrogen_mass(config),
    )

    # **cuPotential は ewaldErrorTolerance を厳密に要求する。** 常に設定しておく
    # （stock でも害は無い）。
    import openmm as mm

    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setEwaldErrorTolerance(REQUIRED_EWALD_TOLERANCE)

    # **バロスタットは stock のものを入れる。バックエンド固有の変換はここでしない。**
    # 系はディスクを経由して MD の子プロセスに渡る（`prep/store.py`）が、
    # cuPotential の力は `XmlSerializer` に proxy が無く**直列化できない**
    # （実測: `There is no serialization proxy registered for type
    # 'NvMonteCarloBarostat'`）。したがって保存するものは stock でなければならない。
    # 変換は MD を始める直前に `backend.prepare_system` がかける（`stages/md.py`）。
    # 副産物として、同じ系を両バックエンドで流せる。
    stock = StockOpenMM()
    barostat = (
        stock.make_membrane_barostat(1.0 * unit.bar, config.md.temperature_k * unit.kelvin, 25, 1)
        if config.membrane.enabled
        else stock.make_isotropic_barostat(
            1.0 * unit.bar, config.md.temperature_k * unit.kelvin, 25, 1
        )
    )
    system.addForce(barostat)
    # バックエンドが受け取れる系かは**ここで**確かめる（組み立て直後に落ちるほうが、
    # GPU を掴んでから落ちるより親切）。系そのものは変換しない。
    if hasattr(backend, "check_system"):
        backend.check_system(system)

    if config.membrane.enabled:
        from .membrane import membrane_quality

        thickness = (solvation.get("orientation") or {}).get("thickness_nm")
        solvation["quality"] = membrane_quality(modeller.topology, modeller.positions, thickness)

    return BuiltSystem(
        system=system,
        topology=modeller.topology,
        positions=modeller.positions,
        n_atoms=system.getNumParticles(),
        has_membrane=config.membrane.enabled,
        provenance={
            "forcefields": forcefields,
            "ligand_forcefield": ligand_note,
            "solvation": solvation,
            "barostat": type(barostat).__name__,
            "backend": backend.name,
            "hmr_solute_only": config.md.hmr_solute_only,
            # **バロスタットの温度は系に焼き込まれる。** 310 K 指定で 300 K の
            # 系を使い回すと、バロスタットだけ 300 K のままで積分器が 310 K に
            # なり、**狙ったアンサンブルで計算していない**。照合できるように残す。
            "temperature_k": config.md.temperature_k,
            "ewald_error_tolerance": REQUIRED_EWALD_TOLERANCE,
            "n_atoms": system.getNumParticles(),
        },
    )


def _hydrogen_mass(config: Config) -> Any:
    """HMR の水素質量。

    **水には適用しない。** `rigidWater=True` にしてあるので OpenMM は水の水素を
    再分配しないが、値そのものは溶質向けに決める。水に効かせると再配向が約 1.5 倍
    遅くなり、水媒介の解析が壊れる。
    """
    from openmm import unit

    if not config.md.hmr_solute_only:
        return None
    # 4 fs を安定に回すのに要る質量。1.5 → 4 amu が通例。
    return 4.0 * unit.amu


def check_membrane_core(core_residues: tuple[tuple[str, int], ...], lipid: str) -> None:
    """剛直コアに脂質が入っていないことを確かめる。

    **脂質は動く。** 入れると座標系が揺れて、ポケットの座標がずれる。
    主鎖のみの既定で足りるが、膜タンパク質では確かめる価値がある。
    """
    offenders = [name for name, _ in core_residues if name.upper() == lipid.upper()]
    if offenders:
        raise SystemBuildError(
            ErrorCode.REFERENCE_FRAME_UNRELIABLE,
            f"剛直コアに脂質（{lipid}）が {len(offenders)} 残基入っている",
            "frame.backbone_only を true にするか、剛直コアの選択を見直すこと。"
            "脂質は動くので、重ね合わせの土台にすると座標系が揺れる",
        )


__all__ = [
    "BuiltSystem",
    "SystemBuildError",
    "build_system",
    "check_membrane_core",
    "prepare_protein",
]
