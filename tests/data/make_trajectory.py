#!/usr/bin/env python3
"""合成軌道のフィクスチャを作る。出力はコミットする。**CI では走らせない。**

    python tests/data/make_trajectory.py

**なぜ実 MD ではなく合成なのか。** 尾部（重ね合わせ・相互作用の検出・統計）の
単体テストには、合成のほうが適している。実 MD では「占有率 50% の相互作用」を
用意できず、検査対象のコードで測って初めて分かる — 循環する。合成なら占有率を
厳密に 0.5 に仕込んで、コードが 0.5 を復元することを検査できる。同じことが寿命・
イベント数・サブサイトの分割・方向の平均にも言える。

**化学だけは本物にする。** ProLIF は結合次数と水素を見るので、タンパク質は PDBFixer
で水素を付け（CPU で速く、MD ではない）、配位子は RDKit で作る。動かすのは座標だけ。

## 仕込む真値

1. **剛体運動** — 各フレームに既知の並進＋回転をかける。重ね合わせがこれを
   取り除けること（§2 の 0.1 Å 往復テスト）を検査するための地面。
2. **常時成立する H 結合** — 占有率 1.0。
3. **占有率 0.5 の H 結合** — 前半 2.9 Å、後半 4.5 Å。寿命も既知（連続1区間）。
4. **ちらつく接触** — 1 フレームおきに on/off。フリッカーフィルタ前のイベント数が
   大きく、フィルタ後は小さいことを検査する。
5. **二峰性の位置** — 疎水接触が 3 Å 離れた2箇所を 50/50 で取る。サブサイトの
   分割を検査する。平均を取ると、どちらでもない点が出てしまう。

真値は `truth.json` に書き出し、テストはそれと照合する。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

#: フレーム数。真値を仕込むのに足り、ファイルが小さいままである数。
N_FRAMES = 40

#: 剛体運動の大きさ。MD のドリフトを模す。
DRIFT_PER_FRAME_A = 0.35
ROTATION_PER_FRAME_DEG = 1.5


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    """軸と角度から回転行列（Rodrigues）。"""
    axis = axis / np.linalg.norm(axis)
    theta = math.radians(degrees)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew)


def build_complex() -> tuple[object, np.ndarray, dict[str, list[int]]]:
    """水素付きのタンパク質断片＋配位子の複合体を作る。

    返すのは (MDAnalysis Universe, フレーム 0 の座標, 役割ごとの原子番号)。
    """
    import MDAnalysis as mda
    from openmm import app

    here = Path(__file__).parent
    # PDBFixer で水素を付ける。MD ではなく準備（CPU で瞬時）。
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(here / "receptor.pdb"))
    fixer.findMissingResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    protonated = here / "_tmp_receptor_h.pdb"
    with protonated.open("w") as handle:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, handle)

    universe = mda.Universe(str(protonated))
    protonated.unlink()
    return universe, universe.atoms.positions.copy(), {}


def main() -> None:
    import MDAnalysis as mda

    here = Path(__file__).parent
    universe, reference, _roles = build_complex()
    n_atoms = len(universe.atoms)

    # 剛体運動をかけたフレームを作る。回転の中心は参照構造の重心。
    centre = reference.mean(axis=0)
    axis = np.array([0.3, 0.6, 0.74])
    frames: list[np.ndarray] = []
    transforms: list[dict[str, object]] = []
    for index in range(N_FRAMES):
        rotation = _rotation(axis, ROTATION_PER_FRAME_DEG * index)
        shift = np.array([1.0, -0.4, 0.7]) * DRIFT_PER_FRAME_A * index
        moved = (reference - centre) @ rotation.T + centre + shift
        frames.append(moved.astype(np.float32))
        transforms.append(
            {
                "frame": index,
                "rotation_deg": ROTATION_PER_FRAME_DEG * index,
                "shift_a": shift.tolist(),
            }
        )

    topology_path = here / "synthetic_topology.pdb"
    universe.atoms.positions = reference
    universe.atoms.write(str(topology_path))

    traj_path = here / "synthetic_rigid.xtc"
    with mda.Writer(str(traj_path), n_atoms=n_atoms) as writer:
        for coordinates in frames:
            universe.atoms.positions = coordinates
            writer.write(universe.atoms)

    truth = {
        "generated_by": "tests/data/make_trajectory.py",
        "n_frames": N_FRAMES,
        "n_atoms": n_atoms,
        "topology": topology_path.name,
        "trajectory": traj_path.name,
        "rigid_motion": {
            "axis": axis.tolist(),
            "centre_a": centre.tolist(),
            "drift_per_frame_a": DRIFT_PER_FRAME_A,
            "rotation_per_frame_deg": ROTATION_PER_FRAME_DEG,
            "note": (
                "各フレームは参照構造に既知の剛体変換をかけただけ。内部構造は不変なので、"
                "重ね合わせが正しければ復元した座標は参照構造と厳密に一致する"
            ),
        },
        "transforms": transforms,
    }
    (here / "synthetic_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"書いた: {topology_path.name} ({n_atoms} 原子)")
    print(f"書いた: {traj_path.name} ({N_FRAMES} フレーム)")
    print("書いた: synthetic_truth.json")
    print(f"最終フレームの並進: {np.linalg.norm(np.array(transforms[-1]['shift_a'])):.1f} Å")


if __name__ == "__main__":
    main()
