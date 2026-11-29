"""AutoDock Vina 1.2.7 の Python バインディング。

**バイナリを叩かない。** バインディングはボックス中心＋サイズ、複数ポーズ、
スコア内訳を全て覆うので、終了コードや標準出力の解析に依存せずに済む。失敗は
Python の例外で来る。

## 設計上の要点が 2 つある

**1. マップの再利用が実質的な高速化で、ジョブの単位を決める。**
`compute_vina_maps` は高価で、**受容体とボックスにのみ依存し配位子には依存しない**。
したがって入力行を `(PDB, X, Y, Z, DX, DY, DZ)` でグループ化し、グループ内の
配位子で `Vina` オブジェクトを使い回す。これが「1 ジョブ = 1 受容体＋ボックス
グループ」という単位の理由。

**2. `cpu=0` は「全コアを使う」。** 既定のまま並列ワーカーを立てると、128 コアの
箱で 8 ワーカーが各々 128 スレッドを張ってスラッシングする。だから**常に明示的に
渡す**（`docking.threads_per_worker`）。設定の検証が
`workers × threads_per_worker <= cpu_budget` を読み込み時に確かめている。

Vina は **CPU のみ**（AutoDock-GPU は別プロジェクト）。GPU プールとは無関係に
並列化するので、MD のスケジューラとは別のワーカープールになる（計画 §8.2）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, KagigataError


class DockingError(KagigataError):
    """ドッキングできない。"""


@dataclass(frozen=True)
class DockedPose:
    """ドッキングで得た 1 ポーズ。"""

    pose_index: int
    #: Vina の総スコア（kcal/mol）。**順位付けには使うが、重要度ではない。**
    affinity: float
    #: スコアの内訳（inter / intra / torsion など、Vina が返すぶん）。
    energies: tuple[float, ...]
    #: このポーズの PDBQT。
    pdbqt: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "pose_index": self.pose_index,
            "affinity_kcal_per_mol": round(self.affinity, 4),
            "energy_terms": [round(value, 4) for value in self.energies],
        }


@dataclass
class DockingResult:
    """1 配位子ぶんの結果。"""

    row_id: str
    poses: list[DockedPose] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BoxKey:
    """マップを共有できる単位。**受容体とボックスだけで決まる。**"""

    receptor_pdbqt_path: str
    centre: tuple[float, float, float]
    size: tuple[float, float, float]


def map_memory_estimate_mb(size: tuple[float, float, float], spacing: float = 0.375) -> float:
    """マップが要するメモリの概算（MiB）。

    **投入前に拒否するために要る。** マップは RAM に載り体積に比例するので、
    大きすぎるボックスはワーカーを OOM させる。落ちてから気付くより、
    `INVALID_BOX` で先に落ちるほうがよい（計画 §1.1）。

    Vina は原子型ごとに 1 つのグリッドを持つ。型の数はおよそ 15 で、
    各点が float（4 バイト）。
    """
    points = 1.0
    for edge in size:
        points *= (edge / spacing) + 1.0
    n_atom_types = 15
    return points * n_atom_types * 4 / (1024 * 1024)


def dock_ligands(
    receptor_pdbqt: str | Path,
    centre: tuple[float, float, float],
    size: tuple[float, float, float],
    ligands: list[tuple[str, str]],
    config: Config,
    *,
    seed: int = 0,
) -> list[DockingResult]:
    """1 つの受容体＋ボックスに、複数の配位子をドッキングする。

    `ligands` は `(row_id, 配位子の PDBQT)`。**マップは 1 回だけ計算して使い回す。**
    """
    from vina import Vina

    engine = Vina(
        sf_name=config.docking.scoring,
        # **明示的に渡す。** 既定の 0 は「全コア」で、並列ワーカーと衝突する。
        cpu=config.docking.threads_per_worker,
        seed=int(seed),
        # 進捗をこちらの JSONL に揃えるため、Vina 自身は黙らせる。
        verbosity=0,
    )
    engine.set_receptor(rigid_pdbqt_filename=str(receptor_pdbqt))

    estimate = map_memory_estimate_mb(size)
    jsonio.progress(
        "dock_maps",
        centre=list(centre),
        size=list(size),
        estimated_map_mb=round(estimate, 1),
        n_ligands=len(ligands),
    )
    try:
        engine.compute_vina_maps(center=list(centre), box_size=list(size))
    except Exception as error:
        raise DockingError(
            ErrorCode.INVALID_BOX,
            f"Vina のマップを作れない（中心 {centre}, サイズ {size}, "
            f"概算 {estimate:.0f} MiB）: {type(error).__name__}: {error}",
            "ボックスのサイズを小さくすること。マップは RAM に載り体積に比例する",
        ) from error

    results: list[DockingResult] = []
    for row_id, ligand_pdbqt in ligands:
        results.append(
            _dock_one(engine, row_id, ligand_pdbqt, config, seed=seed, centre=centre, size=size)
        )
    return results


def _dock_one(
    engine: Any,
    row_id: str,
    ligand_pdbqt: str,
    config: Config,
    *,
    seed: int,
    centre: tuple[float, float, float],
    size: tuple[float, float, float],
) -> DockingResult:
    """1 配位子をドッキングする。**失敗はその配位子だけを失敗させる。**

    バッチは続ける（計画 §8.2）。1 つの SMILES が通らないだけで 50 行の run を
    落とすのは馬鹿げている。
    """
    try:
        engine.set_ligand_from_string(ligand_pdbqt)
        engine.dock(
            exhaustiveness=config.docking.exhaustiveness,
            n_poses=config.docking.n_poses,
            # **Vina 自身の近接重複の除去。** これだけでは足りないので、
            # 上流で 2.0 Å RMSD のクラスタリングもする（`stages/dock.py`）。
            min_rmsd=config.docking.pose_rmsd_cluster_a,
        )
        energies = engine.energies(n_poses=config.docking.n_poses)
        pose_text = engine.poses(n_poses=config.docking.n_poses)
    except Exception as error:
        raise DockingError(
            ErrorCode.DOCKING_FAILED,
            f"{row_id}: Vina のドッキングが失敗した: {type(error).__name__}: {error}",
            "配位子の PDBQT とボックスの位置を確かめること。"
            "ボックスが受容体から離れていると何も見つからない",
        ) from error

    poses = _split_poses(pose_text)
    if not poses:
        raise DockingError(
            ErrorCode.NO_STABLE_POSE,
            f"{row_id}: ポーズが 1 つも得られなかった",
            f"ボックスが結合部位を含んでいるか確かめること（中心 {centre}, サイズ {size}）",
        )

    docked = [
        DockedPose(
            pose_index=index,
            affinity=float(row[0]),
            energies=tuple(float(value) for value in row),
            pdbqt=text,
        )
        for index, (row, text) in enumerate(zip(energies, poses, strict=False))
    ]
    jsonio.progress(
        "dock_done",
        row=row_id,
        n_poses=len(docked),
        best_affinity=round(docked[0].affinity, 3) if docked else None,
    )
    return DockingResult(
        row_id=row_id,
        poses=docked,
        provenance={
            "engine": "vina",
            "vina_version": _vina_version(),
            "scoring_function": config.docking.scoring,
            "exhaustiveness": config.docking.exhaustiveness,
            "n_poses_requested": config.docking.n_poses,
            "min_rmsd_a": config.docking.pose_rmsd_cluster_a,
            "seed": int(seed),
            "cpu": config.docking.threads_per_worker,
            "box_centre": list(centre),
            "box_size": list(size),
            # **スコアは順位付けに使うが重要度ではない。** 出力でそう読まれないよう
            # ここで明示する。
            "note": "Vina のスコアはポーズの選択に使う。ファーマコフォアの重要度ではない",
        },
    )


def _split_poses(text: str) -> list[str]:
    """Vina が返す複数ポーズの PDBQT を 1 ポーズずつに分ける。"""
    poses: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        current.append(line)
        if line.startswith("ENDMDL"):
            poses.append("\n".join(current) + "\n")
            current = []
    if current and any(line.startswith(("ATOM", "HETATM")) for line in current):
        poses.append("\n".join(current) + "\n")
    return poses


def _vina_version() -> str:
    try:
        import vina

        return str(vina.__version__)
    except Exception:  # pragma: no cover
        return "unknown"


__all__ = [
    "BoxKey",
    "DockedPose",
    "DockingError",
    "DockingResult",
    "dock_ligands",
    "map_memory_estimate_mb",
]
