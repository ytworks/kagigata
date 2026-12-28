"""SMILES から 3D 配座を作り、Vina が受け取れる形（PDBQT）にする。

**プロトン化状態は与えられた SMILES が決める**（計画 §6）。ここで推定し直さない。
推定はプロダクトが直せない誤差源を 1 つ増やすだけで、しかも結果に見えてしまう。
形式電荷を記録して、仮定であることを `provenance.json` に残す。

**配座は 1 つでよい。** Vina は内部で配座を探索するので、入れる 3D は「妥当な
出発点」であれば足りる。複数入れても探索の初期値が増えるだけで、ポーズの多様性は
`exhaustiveness` と `n_poses` が決める。

出力は 2 つ:

- **PDBQT 文字列** — Vina に `set_ligand_from_string` で渡す（一時ファイルを作らない）
- **RDKit の分子** — ファーマコフォアのフィーチャ同定（`pharm/features.py`）と
  対称性の畳み込み（`pharm/symmetry.py`）に要る。PDBQT からは化学が復元しきれない
"""

from __future__ import annotations

from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode, KagigataError

#: 3D 埋め込みの試行回数。失敗したら種を変えて繰り返す。
EMBED_ATTEMPTS = 10


class LigandPrepError(KagigataError):
    """SMILES から配位子を作れない。"""


def molecule_from_smiles(smiles: str, seed: int = 0) -> Any:
    """SMILES から水素付きの 3D 分子を作る。

    **種を固定する。** 埋め込みは乱択なので、固定しないと同じ入力で違うポーズが
    出て再現しなくなる（計画 §10: 種無しの RNG をどこにも置かない）。
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise LigandPrepError(
            ErrorCode.INVALID_SMILES,
            f"SMILES を解釈できない: {smiles!r}",
            "RDKit が読める SMILES を書くこと",
        )
    molecule = Chem.AddHs(molecule)

    from ..seeds import MAX_SEED

    parameters = AllChem.ETKDGv3()
    first_seed = ((int(seed) or 1) - 1) % MAX_SEED + 1
    parameters.randomSeed = first_seed
    if AllChem.EmbedMolecule(molecule, parameters) != 0:
        # 失敗したら種を変えて繰り返す。環が多い分子で起きる。
        for attempt in range(2, EMBED_ATTEMPTS + 1):
            parameters.randomSeed = (first_seed + attempt - 2) % MAX_SEED + 1
            if AllChem.EmbedMolecule(molecule, parameters) == 0:
                break
        else:
            raise LigandPrepError(
                ErrorCode.LIGAND_PREPARATION_FAILED,
                f"3D 配座を作れない（{EMBED_ATTEMPTS} 回試した）: {smiles!r}",
                "立体が過剰に拘束されていないか確かめること。大きな環や橋かけ構造で起きる",
            )
    # 力場で緩める。Vina が探索するので厳密な最小化は要らない。
    with_mmff = AllChem.MMFFHasAllMoleculeParams(molecule)
    if with_mmff:
        AllChem.MMFFOptimizeMolecule(molecule, maxIters=500)
    else:
        AllChem.UFFOptimizeMolecule(molecule, maxIters=500)
    return molecule


def prepare_ligand_pdbqt(
    smiles: str, config: Config, *, seed: int = 0
) -> tuple[str, Any, dict[str, Any]]:
    """SMILES を `(pdbqt, RDKit 分子, 記録)` にする。"""
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem

    molecule = molecule_from_smiles(smiles, seed=seed)
    try:
        setups = MoleculePreparation().prepare(molecule)
    except Exception as error:
        raise LigandPrepError(
            ErrorCode.LIGAND_PREPARATION_FAILED,
            f"Meeko が配位子を準備できない: {type(error).__name__}: {error}",
            "SMILES の原子価や立体に無理が無いか確かめること",
        ) from error
    if not setups:
        raise LigandPrepError(
            ErrorCode.LIGAND_PREPARATION_FAILED,
            f"Meeko が何も返さなかった: {smiles!r}",
            "SMILES を確かめること",
        )

    pdbqt, is_ok, problem = PDBQTWriterLegacy.write_string(setups[0])
    if not is_ok or not pdbqt.strip():
        raise LigandPrepError(
            ErrorCode.LIGAND_PREPARATION_FAILED,
            f"配位子の PDBQT を書けない: {problem or '理由は報告されていない'}",
            "電荷の割り当てに失敗している可能性がある。SMILES の形式電荷を確かめること",
        )

    net_charge = Chem.GetFormalCharge(molecule)
    return (
        pdbqt,
        molecule,
        {
            "smiles": smiles,
            # **形式電荷は仮定である。** SMILES が決めたものをそのまま使う。
            "net_charge": int(net_charge),
            "n_atoms": molecule.GetNumAtoms(),
            "n_heavy_atoms": molecule.GetNumHeavyAtoms(),
            "n_rotatable_bonds": _rotatable(molecule),
            "embed_seed": int(seed) or 1,
            "ligand_forcefield": config.prep.ligand_forcefield,
            "note": ("プロトン化状態は与えられた SMILES が決める。ここで推定し直さない"),
        },
    )


def _rotatable(molecule: Any) -> int:
    """回転可能結合の数。ポーズの探索難度の目安として記録する。"""
    from rdkit.Chem import Descriptors

    return int(Descriptors.NumRotatableBonds(molecule))


__all__ = [
    "EMBED_ATTEMPTS",
    "LigandPrepError",
    "molecule_from_smiles",
    "prepare_ligand_pdbqt",
]
