"""ドッキングで得たポーズから上位 N 個を選ぶ。

**上位 N の選択は見た目より微妙である**（計画 §5）。Vina のスコア上位 N は近接重複が
多く、そのまま MD に流すと**予算の大半が同じポーズの再計算に消える**。しかもそれは
`reproducibility` を無意味にする — 同じポーズ 3 つが一致しても、それは「再現した」
ではなく「同じ計算を 3 回した」である。

だから **2.0 Å RMSD でクラスタリングして各クラスタの最良ポーズを採る**。

**`engines/` に置くのは層の都合である。** これはドッキングエンジンの出力の
後処理であって、独立したステージではない。`stages/*` は互いを import しない
規約（CLAUDE.md）があるので、頭部（`stages/prep_smallmol.py`）から下向きに
使えるここに置く。

**RMSD は対称性を補正する。** 素朴な原子番号どおりの RMSD は、反転したフェニルや
回転したメチルを「1.5 Å 動いた」と読む。実際には同じ配置なので、別のポーズとして
MD に流すと予算を無駄にする。RDKit の `GetBestRMS` が置換の対称性を畳んでくれる。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from .vina_engine import DockedPose


@dataclass(frozen=True)
class SelectedPose:
    """MD に回すポーズ 1 つ。"""

    pose_index: int
    pose: DockedPose
    #: このポーズが代表するクラスタの大きさ。
    cluster_size: int
    #: クラスタ内の他のポーズの番号（provenance に残す）。
    cluster_members: tuple[int, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            **self.pose.to_payload(),
            "selected_index": self.pose_index,
            "cluster_size": self.cluster_size,
            "cluster_members": list(self.cluster_members),
        }


def pose_to_rdkit(pdbqt: str) -> Any | None:
    """ポーズの PDBQT を**座標入りの RDKit 分子**にする。失敗したら None。

    Meeko の往復（`PDBQTMolecule` → `RDKitMolCreate`）を使う。これが要るのは、
    **PDBQT は重原子＋極性水素しか持たない**ため。実測でベンザミジンは
    RDKit で 17 原子（重原子 9）、PDBQT で 12 原子だった。往復させると
    17 原子・同じ SMILES・ポーズの配座付きで戻る。

    一度これを飛ばして「PDBQT の原子＝重原子」と仮定した実装にしたら、
    系の組み立てが「ポーズの原子数 12 が配位子の重原子数 9 と合わない」で落ちた。
    さらに悪いことに、対称補正 RMSD も**一度も効いていなかった**
    （原子数が合わず静かに素朴な RMSD に落ちていた）。

    `PDBQTMolecule` に文字列からの入口が無いので一時ファイルを経由する。
    """
    import tempfile

    from meeko import PDBQTMolecule, RDKitMolCreate

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pose.pdbqt"
        path.write_text(pdbqt, encoding="utf-8")
        try:
            pdbqt_molecule = PDBQTMolecule.from_file(str(path), skip_typing=True)
            molecules = RDKitMolCreate.from_pdbqt_mol(pdbqt_molecule)
        except Exception:
            return None
    if not molecules or molecules[0] is None:
        return None
    return molecules[0]


def pose_coordinates(pdbqt: str) -> np.ndarray:
    """PDBQT の 1 ポーズの座標。**重原子＋極性水素**（PDBQT が持つぶん）。

    ポケットの位置を示すアンカー（`frame/rigidcore.py`）にはこれで足りる。
    系の組み立てには足りない（水素が欠ける）ので、そちらは `pose_to_rdkit`。
    固定幅で読む（桁が正）。
    """
    points: list[list[float]] = []
    for line in pdbqt.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        points.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.array(points, dtype=float).reshape(-1, 3)


def symmetry_corrected_rmsd(left: Any, right: Any) -> tuple[float, bool]:
    """2 ポーズ間の RMSD と、**対称性を畳めたか**。

    引数は `pose_to_rdkit` が返した分子（または `None`）。畳めたかを返すのは
    **「畳めた」と嘘をつかない**ため。一度、畳めていないのに
    `symmetry_corrected: true` と記録していた（原子数が合わず静かに素朴な
    RMSD に落ちていた）。

    畳めないと、反転したフェニルや回転したメチルが別のポーズに見えて、
    MD の予算を同じ配置に二重に使う。
    """
    if left is None or right is None:
        return float("inf"), False
    try:
        from rdkit.Chem import RemoveHs, rdMolAlign

        return float(rdMolAlign.CalcRMS(RemoveHs(left), RemoveHs(right))), True
    except Exception:
        return float("inf"), False


#: `CalcRMS` を使う理由（`GetBestRMS` ではない）。
#:
#: 前者は原子の対応だけを対称性で選び、後者は**重ね合わせまでする**。
#: ポーズのクラスタリングで重ね合わせると位置の違いが消え、ポケットの端と端に
#: ある 2 つのポーズが「同じ」になる。実測で確かめた: 5 Å 平行移動した対で
#: `CalcRMS` は 5.000、`GetBestRMS` は 0.000 を返す。
_RMSD_NOTE = "CalcRMS（重ね合わせない）。GetBestRMS だと位置の違いが消える"


def select_poses(
    poses: list[DockedPose], config: Config, *, top_n: int | None = None
) -> list[SelectedPose]:
    """スコア順に走査し、既に採ったポーズから離れているものだけを採る。

    **貪欲法で足りる。** スコア順に見て、採用済みのどれからも閾値以上離れていれば
    新しいクラスタの代表にする。k-means のような反復は要らない — ここで欲しいのは
    「互いに違う仮説を `top_n` 個」であって、最適なクラスタ分割ではない。

    `top_n` は**行単位の上書き**（CSV の `N_POSES` 列）のために取る。
    レビュー指摘 [P2]: `runner/plan.py` の見積りは `row.n_poses or top_n` を
    読むのに、ここは全体設定しか見ていなかった。`N_POSES=1` と
    `docking.top_n=4` の組では**計画が 1 ポーズ、実行が 4 ポーズ**になり、
    ディスクと実時間の見積りが 4 倍外れ、`--dry-run` が嘘をつく。
    """
    threshold = config.docking.pose_rmsd_cluster_a
    top_n = config.docking.top_n if top_n is None else top_n

    ordered = sorted(poses, key=lambda pose: pose.affinity)
    # ポーズごとに 1 回だけ RDKit 分子にする（往復は安くない）。
    molecules = {pose.pose_index: pose_to_rdkit(pose.pdbqt) for pose in ordered}
    chosen: list[DockedPose] = []
    members: list[list[int]] = []
    symmetry_used = all(molecules.get(pose.pose_index) is not None for pose in ordered)

    for pose in ordered:
        for index, taken in enumerate(chosen):
            distance, corrected = symmetry_corrected_rmsd(
                molecules.get(pose.pose_index), molecules.get(taken.pose_index)
            )
            if not corrected:
                symmetry_used = False
                # **対称性を畳めないなら素朴な RMSD に落ちる。** 落ちたことは
                # `symmetry_corrected` で報告する（黙って畳めたふりをしない）。
                left, right = pose_coordinates(pose.pdbqt), pose_coordinates(taken.pdbqt)
                distance = (
                    float(np.sqrt(np.mean(np.sum((left - right) ** 2, axis=1))))
                    if len(left) == len(right) and len(left)
                    else float("inf")
                )
            if distance < threshold:
                members[index].append(pose.pose_index)
                break
        else:
            if len(chosen) >= top_n:
                continue
            chosen.append(pose)
            members.append([])

    selected = [
        SelectedPose(
            pose_index=index,
            pose=pose,
            cluster_size=1 + len(member_list),
            cluster_members=tuple(member_list),
        )
        for index, (pose, member_list) in enumerate(zip(chosen, members, strict=True))
    ]
    jsonio.progress(
        "select_poses",
        n_docked=len(poses),
        n_selected=len(selected),
        threshold_a=threshold,
        top_n=top_n,
        # **実際に畳めたかを報告する。** 畳めていないのに true を出していた。
        symmetry_corrected=symmetry_used,
        rmsd_method=_RMSD_NOTE,
        cluster_sizes=[item.cluster_size for item in selected],
        note=(
            "スコア上位 N をそのまま流すと MD の予算の大半が同じポーズの"
            "再計算に消える。クラスタの代表だけを採る"
        ),
    )
    return selected


__all__ = [
    "SelectedPose",
    "pose_coordinates",
    "pose_to_rdkit",
    "select_poses",
    "symmetry_corrected_rmsd",
]
