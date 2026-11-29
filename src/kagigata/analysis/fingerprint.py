"""ProLIF による相互作用の検出。

cuFEP の `analysis/interactions.py` と同じ要所を踏む（`count=True`、
`vicinity_cutoff=6.0`、RDKit 芳香性の補正）。本プロダクト固有なのは、
**フレームを参照座標系に戻してから点を拾う**ところ。

実測で確認した ProLIF 2.2.3 の約束（`tests/unit/test_prolif_conventions.py`）:

- `fp.run(traj, lig_ag, prot_ag)` は MDAnalysis AtomGroup を取る。**PPI も同じ API**で、
  鎖選択を 2 つ渡すだけ。
- `fp.ifp[frame].interactions()` が `InteractionData(ligand, protein, interaction,
  metadata)` を返す。
- `metadata["parent_indices"]["ligand"]` が元の分子の原子番号。
- `HBDonor` はリガンドがドナーで、(重原子, 水素) の 2 原子が返る。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config.schema import PRESENCE_CUTOFFS, STRICT_CUTOFFS, Config
from ..pharm.mapping import BY_INTERACTION


@dataclass(frozen=True)
class Observation:
    """1 フレームに観測された 1 つの相互作用。"""

    frame: int
    interaction: str
    #: タンパク質側の残基。
    protein_chain: str
    protein_resseq: int
    protein_resname: str
    protein_atoms: tuple[int, ...]
    #: リガンド側の参加原子（**元の分子の原子番号**）。
    ligand_atoms: tuple[int, ...]
    #: PPI のときのリガンド側残基。低分子では空。
    ligand_chain: str = ""
    ligand_resseq: int = 0
    ligand_resname: str = ""
    distance: float = float("nan")
    angle: float = float("nan")
    #: strict のカットオフでも成立したか。
    strict: bool = False


@dataclass
class FingerprintResult:
    """1 本の軌道の検出結果。"""

    observations: list[Observation] = field(default_factory=list)
    n_frames: int = 0
    #: 使ったカットオフ。出力ヘッダと provenance に入れる。
    parameters: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)

    def by_frame(self) -> dict[int, list[Observation]]:
        grouped: dict[int, list[Observation]] = {}
        for observation in self.observations:
            grouped.setdefault(observation.frame, []).append(observation)
        return grouped


def with_rdkit_aromaticity(molecule: Any) -> Any:
    """RDKit の芳香性の見方を揃える。

    cuFEP が同じ補正を入れている。MDAnalysis 経由で作った分子は芳香性の割り当てが
    揺れることがあり、**揺れると 1 つの相互作用が 2 つの型ラベルに割れる**。
    """
    from rdkit import Chem

    copy = Chem.Mol(molecule)
    Chem.SetAromaticity(copy, Chem.AromaticityModel.AROMATICITY_RDKIT)
    return copy


def interaction_names(config: Config) -> list[str]:
    """使う相互作用の名前。`VdWContact` は入らない（対応表が持つ判断）。"""
    names = [name for name in BY_INTERACTION if name in PRESENCE_CUTOFFS]
    if config.analysis.water_bridge:
        names.append("WaterBridge")
    return names


def _metadata_value(metadata: dict[str, Any], *keys: str) -> float:
    for key in keys:
        value = metadata.get(key)
        if value is not None:
            return float(value)
    # 角度を持たない相互作用では存在しない。NaN は「測っていない」の意味。
    return float("nan")


def _angle_of(metadata: dict[str, Any]) -> float:
    """角度の指標。相互作用ごとに鍵の名前が違う。"""
    return _metadata_value(metadata, "DHA_angle", "angle", "AXD_angle", "XAR_angle")


def run_fingerprint(
    ligand_atoms: Any,
    protein_atoms: Any,
    trajectory: Any,
    config: Config,
    *,
    ligand_is_protein: bool = False,
) -> FingerprintResult:
    """軌道に ProLIF を 2 回かける（presence と strict）。

    2 回かけるのは、**両者の占有率の差が結果のカットオフ感度そのもの**だから。
    これを出すかどうかが「再現可能な解析」と「誰も記録していない閾値に結論が静かに
    依存した解析」の分かれ目になる。
    """
    import prolif

    names = interaction_names(config)
    presence = {name: PRESENCE_CUTOFFS[name] for name in names if name in PRESENCE_CUTOFFS}
    strict = {name: STRICT_CUTOFFS[name] for name in names if name in STRICT_CUTOFFS}

    strict_keys = _run_once(prolif, ligand_atoms, protein_atoms, trajectory, names, strict, config)
    observations: list[Observation] = []
    for frame, data in _iter_observations(
        prolif, ligand_atoms, protein_atoms, trajectory, names, presence, config
    ):
        key = (
            frame,
            data.interaction,
            data.protein_chain,
            data.protein_resseq,
            data.ligand_atoms,
        )
        observations.append(Observation(**{**data.__dict__, "strict": key in strict_keys}))

    import MDAnalysis

    return FingerprintResult(
        observations=observations,
        n_frames=len(trajectory),
        parameters={
            "presence": {k: _jsonable(v) for k, v in presence.items()},
            "strict": {k: _jsonable(v) for k, v in strict.items()},
            "vicinity_cutoff_a": config.analysis.vicinity_cutoff_a,
            "count": config.analysis.count_all_combinations,
            "ligand_is_protein": ligand_is_protein,
        },
        versions={
            "prolif": str(prolif.__version__),
            "MDAnalysis": str(MDAnalysis.__version__),
        },
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _fingerprint(prolif: Any, names: list[str], cutoffs: dict[str, Any], config: Config) -> Any:
    return prolif.Fingerprint(
        names,
        parameters=cutoffs,
        count=config.analysis.count_all_combinations,
        vicinity_cutoff=config.analysis.vicinity_cutoff_a,
    )


def _iter_observations(
    prolif: Any,
    ligand_atoms: Any,
    protein_atoms: Any,
    trajectory: Any,
    names: list[str],
    cutoffs: dict[str, Any],
    config: Config,
) -> Any:
    fingerprint = _fingerprint(prolif, names, cutoffs, config)
    fingerprint.run(
        trajectory, ligand_atoms, protein_atoms, progress=False, n_jobs=config.analysis.n_jobs or 1
    )
    for frame, ifp in fingerprint.ifp.items():
        for data in ifp.interactions():
            yield frame, _observation_from(frame, data)


def _run_once(
    prolif: Any,
    ligand_atoms: Any,
    protein_atoms: Any,
    trajectory: Any,
    names: list[str],
    cutoffs: dict[str, Any],
    config: Config,
) -> set[tuple[Any, ...]]:
    """strict の成立集合を作る。鍵は (フレーム, 種, 残基, リガンド原子)。"""
    found: set[tuple[Any, ...]] = set()
    for frame, observation in _iter_observations(
        prolif, ligand_atoms, protein_atoms, trajectory, names, cutoffs, config
    ):
        found.add(
            (
                frame,
                observation.interaction,
                observation.protein_chain,
                observation.protein_resseq,
                observation.ligand_atoms,
            )
        )
    return found


def _observation_from(frame: int, data: Any) -> Observation:
    """ProLIF の `InteractionData` を `Observation` にする。

    **`parent_indices` を使う。** `indices` は残基ペアの部分分子の中での番号で、
    単一残基のリガンドでは一致してしまうが、PPI（複数残基）ではずれる。
    """
    metadata = data.metadata
    protein = data.protein
    ligand = data.ligand
    return Observation(
        frame=int(frame),
        interaction=str(data.interaction),
        protein_chain=str(getattr(protein, "chain", "") or ""),
        protein_resseq=int(getattr(protein, "number", 0) or 0),
        protein_resname=str(getattr(protein, "name", "") or ""),
        protein_atoms=tuple(int(i) for i in metadata["parent_indices"]["protein"]),
        ligand_atoms=tuple(int(i) for i in metadata["parent_indices"]["ligand"]),
        ligand_chain=str(getattr(ligand, "chain", "") or ""),
        ligand_resseq=int(getattr(ligand, "number", 0) or 0),
        ligand_resname=str(getattr(ligand, "name", "") or ""),
        distance=float(metadata.get("distance", float("nan"))),
        angle=_angle_of(metadata),
    )


def occupancy_series(
    result: FingerprintResult,
    key: tuple[str, int, str, tuple[int, ...]],
) -> np.ndarray:
    """あるキーの成立／不成立をフレーム順の 0/1 列にする。

    キーは (相互作用, 残基番号, 鎖, リガンド原子)。`stats/` に渡す形。
    """
    interaction, resseq, chain, ligand_atoms = key
    present = np.zeros(result.n_frames, dtype=bool)
    for observation in result.observations:
        if (
            observation.interaction == interaction
            and observation.protein_resseq == resseq
            and observation.protein_chain == chain
            and observation.ligand_atoms == ligand_atoms
        ):
            present[observation.frame] = True
    return present


__all__ = [
    "FingerprintResult",
    "Observation",
    "interaction_names",
    "occupancy_series",
    "run_fingerprint",
    "with_rdkit_aromaticity",
]
