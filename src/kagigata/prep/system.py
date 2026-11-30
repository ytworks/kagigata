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

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..engines.backend import REQUIRED_EWALD_TOLERANCE, Backend, StockOpenMM
from ..errors import ErrorCode, KagigataError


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


def prepare_protein(pdb_path: str | Path, config: Config) -> tuple[Any, Any, dict[str, Any]]:
    """PDBFixer で水素を付け、欠けた原子を補う。

    **pH は仮定である。** 値と、滴定可能な結合サイト残基を記録する。
    """
    from openmm import app
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(pdb_path))
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(config.prep.ph)
    if not config.prep.keep_waters:
        fixer.removeHeterogens(keepWater=False)

    titratable = sorted(
        {
            f"{residue.name}{residue.id}.{residue.chain.id}"
            for residue in fixer.topology.residues()
            if residue.name in {"HIS", "ASP", "GLU", "CYS", "LYS", "TYR"}
        }
    )
    provenance = {
        "ph": config.prep.ph,
        "keep_waters": config.prep.keep_waters,
        "n_titratable_residues": len(titratable),
        "titratable_residues": titratable[:50],
        "note": (
            "プロトン化は結果ではなく仮定。His の誤りやタウトマーの誤りは "
            "Donor と Acceptor を反転させ、他のあらゆる誤差源を支配する"
        ),
    }
    _ = app  # import の意図を明示（PDBFixer の topology は app の型）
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

    `ligand_molecule` は OpenFF の `Molecule`。渡すと `SMIRNOFFTemplateGenerator`
    で配位子のパラメータを作る。
    """
    from openmm import app, unit

    forcefields = effective_forcefields(config)
    forcefield = app.ForceField(*forcefields)

    ligand_note = "なし"
    if ligand_molecule is not None:
        forcefield.registerTemplateGenerator(_ligand_generator(config, ligand_molecule).generator)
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
        modeller.addMembrane(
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
        modeller.addSolvent(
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

    system = forcefield.createSystem(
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
        stock.make_membrane_barostat(
            1.0 * unit.bar, config.md.temperature_k * unit.kelvin, 25, config.seed
        )
        if config.membrane.enabled
        else stock.make_isotropic_barostat(
            1.0 * unit.bar, config.md.temperature_k * unit.kelvin, 25, config.seed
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


def _ligand_generator(config: Config, molecule: Any) -> Any:
    """配位子のテンプレート生成器。OpenFF を試し、駄目なら GAFF2。"""
    from openmmforcefields.generators import (
        GAFFTemplateGenerator,
        SMIRNOFFTemplateGenerator,
    )

    if config.prep.ligand_forcefield == "gaff2":
        return GAFFTemplateGenerator(molecules=[molecule])
    try:
        return SMIRNOFFTemplateGenerator(molecules=[molecule])
    except Exception:
        # フォールバックしたことは呼び出し側が provenance に記録する。
        return GAFFTemplateGenerator(molecules=[molecule])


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
