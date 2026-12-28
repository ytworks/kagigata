#!/usr/bin/env python3
"""合成軌道のフィクスチャを作る。既存のファイルを再生成するときだけ main を実行する。

    python tests/data/make_trajectory.py

**なぜ実 MD ではなく合成なのか。** 尾部（重ね合わせ・相互作用の検出・統計）の
単体テストには合成のほうが適している。実 MD では「占有率 50% の相互作用」を用意
できず、検査対象のコードで測って初めて分かる — 循環する。合成なら占有率を厳密に
0.5 に仕込んで、コードが 0.5 を復元することを検査できる。

**化学だけは本物にする。** 入力は実在の構造（`make_fixtures.py` が作る）だが、
結晶構造には水素が無い。**ProLIF は明示水素を要求する**ので、ここで PDBFixer に
水素を付けさせてから軌道を作る。

フィクスチャの役割分担:

- `receptor.pdb` など（**水素なし**）… 利用者が渡す形。入力検証のテストが使う。
- `synthetic_*_topology.pdb`（**水素あり**）… 調製後の形。解析のテストが使う。

この分け方は本番の流れと同じ（入力は結晶構造、MD は調製後の系）。

## 作るもの

1. `synthetic_rigid.*` — 剛体運動だけ。**0.1 Å 往復テスト**の地面。
2. `synthetic_complex.*` — ペプチド2本（受容体と「リガンド」）。剛体運動に加えて、
   **占有率を仕込んだ**相互作用を持つ。

## 仕込む真値（synthetic_complex）

- 剛体運動: 既知の並進＋回転。重ね合わせが取り除けることを検査する。
- **占有率 1.0 の接触**: リガンドを常に受容体の近くに置く。
- **占有率 0.5 の接触**: 前半だけ近づけ、後半は離す。
- **ちらつく接触**: 1 フレームおきに近づける。フリッカーフィルタを検査する。

既存の `synthetic_complex.xtc` と `synthetic_truth.json` は前半だけの例を使う。
単体テストは同じ水素付きトポロジから 3 種の軌道を一時ディレクトリに作る。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import numpy as np

#: フレーム数。真値を仕込むのに足り、ファイルが小さいままである数。
N_FRAMES = 40

#: 剛体運動の大きさ。MD のドリフトを模す。
DRIFT_PER_FRAME_A = 0.35
ROTATION_PER_FRAME_DEG = 1.5

#: 近づけるときと離すときのリガンドの位置（受容体からの距離、Å）。
CLOSE_A = 4.0
FAR_A = 12.0


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    theta = math.radians(degrees)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew)


def _write_trajectory(path: Path, universe: object, frames: list[np.ndarray]) -> None:
    import MDAnalysis as mda

    with mda.Writer(str(path), n_atoms=len(universe.atoms)) as writer:  # type: ignore[attr-defined]
        for index, coordinates in enumerate(frames):
            universe.trajectory.ts.time = 10.0 * index  # type: ignore[attr-defined]
            universe.atoms.positions = coordinates  # type: ignore[attr-defined]
            writer.write(universe.atoms)  # type: ignore[attr-defined]


def protonate(source: Path, destination: Path) -> Path:
    """PDBFixer で水素を付ける。**ProLIF が明示水素を要求するため。**

    MD ではなく調製（CPU で速い）。結晶構造に水素が無いのは当然なので、
    ここを省くと解析の経路がそもそも動かない。
    """
    from openmm import app
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=str(source))
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    with destination.open("w") as handle:
        app.PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)

    # **CONECT は書かない。** 書くと RDKit のテンプレートと衝突して水素に 3 本の
    # 結合が付く（`Explicit valence for atom H, 3`）。結合次数は解析側が RDKit に
    # `proximityBonding=True` で読ませて入れる（`analysis/molecules.py`）。
    return destination


def make_rigid(here: Path) -> dict[str, object]:
    """剛体運動だけの軌道。往復テストの地面。"""
    import MDAnalysis as mda

    protonate(here / "receptor.pdb", here / "synthetic_topology.pdb")
    universe = mda.Universe(str(here / "synthetic_topology.pdb"))
    reference = universe.atoms.positions.copy()
    centre = reference.mean(axis=0)
    axis = np.array([0.3, 0.6, 0.74])

    frames: list[np.ndarray] = []
    for index in range(N_FRAMES):
        rotation = _rotation(axis, ROTATION_PER_FRAME_DEG * index)
        shift = np.array([1.0, -0.4, 0.7]) * DRIFT_PER_FRAME_A * index
        frames.append(((reference - centre) @ rotation.T + centre + shift).astype(np.float32))

    universe.atoms.positions = reference
    _write_trajectory(here / "synthetic_rigid.xtc", universe, frames)

    final_shift = np.array([1.0, -0.4, 0.7]) * DRIFT_PER_FRAME_A * (N_FRAMES - 1)
    print(f"書いた: synthetic_rigid.xtc（{N_FRAMES} フレーム, {len(universe.atoms)} 原子）")
    return {
        "n_frames": N_FRAMES,
        "n_atoms": len(universe.atoms),
        "rotation_per_frame_deg": ROTATION_PER_FRAME_DEG,
        "drift_per_frame_a": DRIFT_PER_FRAME_A,
        "final_shift_norm_a": round(float(np.linalg.norm(final_shift)), 3),
        "note": (
            "各フレームは参照構造に既知の剛体変換をかけただけ。内部構造は不変なので、"
            "重ね合わせが正しければ復元した座標は参照構造と一致する"
        ),
    }


def make_complex(here: Path) -> dict[str, object]:
    """2 本鎖の軌道。鎖 B を動かして占有率を仕込む。"""
    topology = protonate(here / "complex_touching.pdb", here / "synthetic_complex_topology.pdb")
    return make_complex_trajectory(topology, here / "synthetic_complex.xtc", pattern="half")


def make_complex_trajectory(
    topology: Path, trajectory: Path, *, pattern: Literal["always", "half", "alternating"]
) -> dict[str, object]:
    """剛体運動に指定した接触の時系列を重ねる。水素付きのトポロジをそのまま使う。"""
    import MDAnalysis as mda

    universe = mda.Universe(str(topology))
    reference = universe.atoms.positions.copy()
    try:
        ligand = universe.select_atoms("chainID B")
        receptor = universe.select_atoms("chainID A")
    except Exception:
        segments = sorted(set(universe.atoms.segids))
        ligand = universe.select_atoms(f"segid {segments[-1]}")
        receptor = universe.select_atoms(f"segid {segments[0]}")

    ligand_indices = np.asarray(ligand.indices, dtype=int)
    receptor_centre = receptor.positions.mean(axis=0)
    ligand_centre = ligand.positions.mean(axis=0)
    away = ligand_centre - receptor_centre
    away = away / np.linalg.norm(away)

    centre = reference.mean(axis=0)
    axis = np.array([0.2, 0.5, 0.84])

    frames: list[np.ndarray] = []
    expected_close = {
        "always": [True] * N_FRAMES,
        "half": [index < N_FRAMES // 2 for index in range(N_FRAMES)],
        "alternating": [index % 2 == 0 for index in range(N_FRAMES)],
    }[pattern]
    for index, close in enumerate(expected_close):
        coordinates = reference.copy()
        if not close:
            coordinates[ligand_indices] += away * (FAR_A - CLOSE_A)

        # 剛体運動を全体にかける。重ね合わせがこれを取り除けなければ、
        # 占有率の判定も座標も壊れる。
        rotation = _rotation(axis, ROTATION_PER_FRAME_DEG * index)
        shift = np.array([0.8, -0.3, 0.5]) * DRIFT_PER_FRAME_A * index
        frames.append(((coordinates - centre) @ rotation.T + centre + shift).astype(np.float32))

    universe.atoms.positions = reference
    _write_trajectory(trajectory, universe, frames)

    print(
        f"書いた: {trajectory.name}（{N_FRAMES} フレーム, "
        f"{len(universe.atoms)} 原子, リガンド鎖 {len(ligand)} 原子）"
    )
    return {
        "n_frames": N_FRAMES,
        "n_atoms": len(universe.atoms),
        "ligand_selection": "chainID B",
        "protein_selection": "chainID A",
        "n_close_frames": int(sum(expected_close)),
        "expected_occupancy": round(sum(expected_close) / N_FRAMES, 4),
        "close_frames": [index for index, close in enumerate(expected_close) if close],
        "note": {
            "always": "鎖 B を常に近くに置いた。全フレームで接触が続く。",
            "half": (
                "鎖 B を前半だけ受容体の近くに置いた。接触する相互作用の占有率は "
                "0.5 になるはずで、区間は 1 つ（前半の連続）。剛体運動も重ねてあるので、"
                "重ね合わせが効いていなければ占有率も座標も壊れる"
            ),
            "alternating": "鎖 B を偶数フレームだけ近くに置いた。最後の 1 フレームは離れる。",
        }[pattern],
    }


def main() -> None:
    here = Path(__file__).parent
    truth = {
        "generated_by": "tests/data/make_trajectory.py",
        "rigid": make_rigid(here),
        "complex": make_complex(here),
    }
    (here / "synthetic_truth.json").write_text(
        json.dumps(truth, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("書いた: synthetic_truth.json")


if __name__ == "__main__":
    main()
