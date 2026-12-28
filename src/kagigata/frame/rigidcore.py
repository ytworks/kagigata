"""何の上に重ねるか。

**選択を間違えると、重ね合わせそのものが意味を失う。** 計画で決めた3つの判断を
ここで実装する。

1. **結合サイト近傍に限る。** 全タンパク質主鎖でフィットすると、遠方ドメインの運動が
   ポケット座標に混入し、ポケットが 1–1.5 Å 無警告で滑る。
2. **主鎖重原子のみ。** 側鎖は本来動く。動くものにフィットすると、その動きを
   座標系の回転として吸収してしまい、測りたい動きが消える。**リガンドを入れたら
   測定そのものが壊れる**（リガンドの動きがゼロになる）。
3. **全 run をプールして一度決める。** run ごとに決めると `sigma_between_run` が
   比較不能になる（違う物差しで測った値を比べることになる）。

選択は参照構造から**一度だけ**決めて固定する。フレームごとに選び直すと選択自体が
揺れて、座標系が静かに動く。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from ..errors import ErrorCode, ExitCode, KagigataError

#: 主鎖とみなす原子名。
BACKBONE_NAMES: Final[frozenset[str]] = frozenset({"N", "CA", "C", "O"})

#: 重ね合わせに要る最小の原子数。これを下回ると回転が決まらない。
MIN_CORE_ATOMS: Final = 12


class RigidCoreError(KagigataError):
    """剛直コアを決められない。

    終了コードは 2（利用者が直せる）。カットオフを広げるか、ポケットの定義を見直せば
    解決するので、「想定外の失敗」として扱わない。
    """

    exit_code = ExitCode.USAGE


@dataclass(frozen=True)
class RigidCore:
    """重ね合わせの土台。参照構造から一度だけ作り、以後固定して使う。"""

    #: 参照構造（= 入力 PDB 由来のトポロジ）での原子番号。
    indices: np.ndarray
    #: それらの参照座標。復元の目標になる。
    reference: np.ndarray
    #: 含まれる残基の鍵（`"<鎖>:<番号><挿入コード>"`）。出力列
    #: `protein_in_rigid_core` の元。**挿入コードまで入れる** — 入れないと
    #: `113` と `113A` が同じ残基に見える（レビュー指摘 [P1]）。
    residues: tuple[str, ...]
    #: どう選んだかの記録。provenance に入れる。
    selection: dict[str, Any]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.reference):
            raise ValueError("indices と reference の数が合わない")
        if len(self.indices) < MIN_CORE_ATOMS:
            raise RigidCoreError(
                ErrorCode.REFERENCE_FRAME_UNRELIABLE,
                f"剛直コアの原子が {len(self.indices)} 個しかない（{MIN_CORE_ATOMS} 個以上必要）",
                "frame.rigid_core_cutoff_a を広げるか、ポケットの定義を見直すこと。"
                "原子が少ないと回転が一意に決まらない",
            )

    def __len__(self) -> int:
        return len(self.indices)


def rigid_core_from_reference(
    positions: np.ndarray,
    *,
    atom_names: list[str],
    chain_ids: list[str],
    residue_numbers: list[int],
    residue_keys: list[str] | None = None,
    residue_names: list[str] | None = None,
    receptor_chains: tuple[str, ...] = (),
    allowed_indices: set[int] | None = None,
    elements: list[str],
    pocket_centre: np.ndarray | None = None,
    ligand_indices: np.ndarray | None = None,
    anchor_positions: np.ndarray | None = None,
    cutoff_a: float = 8.0,
    backbone_only: bool = True,
) -> RigidCore:
    """参照構造から剛直コアを決める。

    ポケットの位置は 3 通りで与えられる。優先順は次のとおり:

    1. `anchor_positions` — リガンドの座標を**別に**渡す。低分子モードで要る。
       低分子は SMILES 由来なので入力 PDB に無く、`positions` 側では NaN になる。
       ドッキングのポーズは入力 PDB の座標系にあるので、それをここに渡す。
    2. `ligand_indices` の座標 — PPI モードはリガンドが入力 PDB の鎖なのでこれで足りる。
       NaN（水素など）は落とす。
    3. `pocket_centre` — ボックス中心など。

    どれも無ければ全原子を候補にする（小さな系のテスト用）。

    引数を MDAnalysis の Universe ではなく素の配列で取っているのは、**この関数を
    MDAnalysis 無しで単体テストできるようにする**ため。中核のロジックが外部ライブラリの
    振る舞いに依存しないほうが、壊れたときに切り分けられる。
    """
    positions = np.asarray(positions, dtype=float)
    n_atoms = len(positions)
    # **座標が無い原子は候補から外す。** `positions` が入力 PDB 由来のとき、
    # 水素や PDBFixer が補った原子は NaN で来る（`frame/inputframe.py`）。
    # それらは参照座標を持たないので重ね合わせの土台にできない。NaN を混ぜると
    # Kabsch が静かに NaN の回転を返し、全座標が壊れる。
    has_position = np.isfinite(positions).all(axis=1)
    for name, values in (
        ("atom_names", atom_names),
        ("chain_ids", chain_ids),
        ("residue_numbers", residue_numbers),
        ("elements", elements),
    ):
        if len(values) != n_atoms:
            raise ValueError(f"{name} の長さ {len(values)} が原子数 {n_atoms} と合わない")

    candidate = has_position.copy()
    if allowed_indices is not None:
        candidate &= np.array([i in allowed_indices for i in range(n_atoms)], dtype=bool)
    if residue_names is not None:
        from ..inputs.structure import AMINO_ACID_NAMES

        candidate &= np.array([name.strip().upper() in AMINO_ACID_NAMES for name in residue_names])
    if receptor_chains:
        candidate &= np.array([(chain.strip() or "A") in receptor_chains for chain in chain_ids])

    # 水素を外す。位置の決まりが悪く、重ね合わせの土台にならない。
    candidate &= np.array([element.strip().upper() != "H" for element in elements])

    if backbone_only:
        candidate &= np.array([name.strip().upper() in BACKBONE_NAMES for name in atom_names])

    # リガンドは**絶対にコアに入れない**。入れるとリガンドの動きが座標系に吸収され、
    # 測定そのものが壊れる。
    if ligand_indices is not None and len(ligand_indices) > 0:
        candidate[np.asarray(ligand_indices, dtype=int)] = False

    # ポケット近傍に限る。
    anchor: np.ndarray | None = None
    anchored_on = "all_atoms"
    if anchor_positions is not None and len(anchor_positions) > 0:
        anchor = np.asarray(anchor_positions, dtype=float).reshape(-1, 3)
        anchored_on = "anchor_positions"
    elif ligand_indices is not None and len(ligand_indices) > 0:
        candidate_anchor = positions[np.asarray(ligand_indices, dtype=int)]
        # **NaN を落とす。** 1 つでも混ざると距離が全部 NaN になり、候補が空になる。
        candidate_anchor = candidate_anchor[np.isfinite(candidate_anchor).all(axis=1)]
        if len(candidate_anchor) > 0:
            anchor = candidate_anchor
            anchored_on = "ligand"
    elif pocket_centre is not None:
        anchor = np.asarray(pocket_centre, dtype=float).reshape(1, 3)
        anchored_on = "pocket_centre"
    if anchor is None and pocket_centre is not None:
        anchor = np.asarray(pocket_centre, dtype=float).reshape(1, 3)
        anchored_on = "pocket_centre"

    if anchor is not None:
        # NaN の座標は距離が NaN になり、比較が常に偽になる（= 候補から落ちる）。
        # それが欲しい挙動なので、ここでは何もしない。
        distances = np.linalg.norm(positions[:, None, :] - anchor[None, :, :], axis=-1)
        with np.errstate(invalid="ignore"):
            candidate &= distances.min(axis=1) <= cutoff_a

    indices = np.flatnonzero(candidate)
    residues = tuple(
        dict.fromkeys(
            (
                residue_keys[int(i)]
                if residue_keys is not None
                else f"{chain_ids[int(i)]}:{int(residue_numbers[int(i)])}"
            )
            for i in indices
        )
    )

    return RigidCore(
        indices=indices,
        reference=positions[indices].copy(),
        residues=residues,
        selection={
            "cutoff_a": cutoff_a,
            "backbone_only": backbone_only,
            "n_atoms": len(indices),
            "n_residues": len(residues),
            "anchored_on": anchored_on,
            "n_atoms_with_reference_coordinates": int(has_position.sum()),
        },
    )


def shared_indices(runs: list[Any]) -> set[int] | None:
    """全 run に共通する入力原子を最初の run のローカル番号で返す。"""
    frames = [run.input_frame for run in runs]
    if len(frames) < 2 or all(frame is None for frame in frames):
        return None
    first = frames[0]
    if any(frame is None for frame in frames) or any(
        frame.input_pdb_sha256 != first.input_pdb_sha256
        or len(set(frame.atom_map.values())) != len(frame.atom_map)
        for frame in frames
    ):
        raise RigidCoreError(
            ErrorCode.REFERENCE_FRAME_UNRELIABLE,
            "全 run に共通の参照構造・原子対応がない",
            "同じ参照構造と一対一の原子対応を持つ run だけをまとめること",
        )
    common = set(first.atom_map.values())
    for frame in frames[1:]:
        common.intersection_update(frame.atom_map.values())
    return {int(i) for i, source in first.atom_map.items() if source in common}


def core_for_run(core: RigidCore, first_run: Any, run: Any) -> RigidCore:
    """共有の剛直コアを、その run のローカル原子番号に読み替える。

    先頭 run と同じ原子集合なら何もしない（普通のレプリカ）。保存範囲が違う
    場合は、入力 PDB の原子 ID を介して引き直す。引き直せる原子が足りなければ
    **理由を名指しして落ちる** — 正常な単独結果を「座標不良」として扱わない。
    """
    if run is first_run:
        return core
    first_frame = getattr(first_run, "input_frame", None)
    frame = getattr(run, "input_frame", None)
    if first_frame is None or frame is None:
        return core
    # **原子数が同じでも、同じローカル番号が同じ入力原子を指すとは限らない。**
    # レビュー指摘 [P1]: 原子数が一致すると照合を省いていたので、保存対象の
    # 2 残基が入れ替わった 114 原子ずつの 2 本で、単独では 0.0047 Å・検索 2 点
    # なのに併合で RMSD 4.4329 / 3.5756 Å・検索 0 点になった。高速経路は
    # 「基準原子の入力 PDB ID とローカル番号の対応が一致する」ときだけ。
    same_mapping = all(
        first_frame.atom_map.get(int(local)) == frame.atom_map.get(int(local))
        for local in core.indices
    )
    if same_mapping:
        return core  # 同じ原子集合（普通のレプリカ）

    # 入力 PDB の原子番号 → この run のローカル番号。
    local_of_input = {int(value): int(key) for key, value in frame.atom_map.items()}
    wanted: list[int] = []
    reference: list[Any] = []
    for position, local in enumerate(core.indices):
        input_index = first_frame.atom_map.get(int(local))
        if input_index is None:
            continue
        found = local_of_input.get(int(input_index))
        if found is None:
            continue
        wanted.append(found)
        reference.append(core.reference[position])
    if len(wanted) != len(core.indices):
        raise RigidCoreError(
            ErrorCode.REFERENCE_FRAME_UNRELIABLE,
            f"{run.run_id}: 先頭レプリカと共通の基準原子が {len(wanted)} 個しかない"
            f"（{len(core.indices)} 個すべてが必要）。軌道に残した原子がレプリカ間で違う",
            "レプリカの保存範囲を揃えるか、`--force-rerun md` で作り直すこと",
            locus={"run": run.run_id},
        )
    return RigidCore(
        indices=np.array(wanted, dtype=int),
        reference=np.array(reference, dtype=float),
        residues=core.residues,
        selection={**core.selection, "remapped_for": run.run_id, "n_atoms": len(wanted)},
    )


__all__ = [
    "BACKBONE_NAMES",
    "MIN_CORE_ATOMS",
    "RigidCore",
    "RigidCoreError",
    "core_for_run",
    "rigid_core_from_reference",
]
