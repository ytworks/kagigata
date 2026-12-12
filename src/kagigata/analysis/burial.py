"""リガンドが覆った受容体残基の面積（ΔSASA）。**投入構造 1 つの専用指標。**

`analysis/snapshot_score` の `Q_burial` の素の値であり、**検出の幾何を言い換えて
いない唯一の項**である（残りの項は presence と strict のカットオフの窓の中で
その接触がどこに座っているかを見ているので、どれも同じ幾何の別の読み方になる）。

MD 経路では計算しない（スナップショット専用）。既存の `ligand_res_rel_burial` 列
とは別の量である — あちらは**リガンド鎖**の残基が界面で何割埋まったかで、
参照状態が単離したリガンド鎖である。こちらは**相手のタンパク質残基**がどれだけ
覆われたかで、2 つの入力の形（低分子・PPI）で同じ意味を持つ。

置き場が `analysis` なのは、`frame` と `prep` より上で `exports` と `stages` より
下だからである（`frame.subset` と `analysis.residue_metrics` を使い、
`stages/snapshot` と `analysis/snapshot_score` から使われる）。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def ligand_atoms_in_range(
    topology: Any, ligand_indices: np.ndarray, resid_range: tuple[int, int] | None
) -> np.ndarray:
    """`ligand_indices` のうち残基番号が範囲内のもの。範囲が無ければそのまま。

    両端を含む（`analysis/grouping` の判定と同じ）。
    """
    if resid_range is None:
        return ligand_indices
    low, high = int(resid_range[0]), int(resid_range[1])
    wanted = {int(index) for index in ligand_indices}
    return np.array(
        [
            atom.index
            for atom in topology.atoms()
            if atom.index in wanted and low <= int(atom.residue.id) <= high
        ],
        dtype=int,
    )


def receptor_burial_a2(
    topology: Any, positions: Any, ligand_indices: np.ndarray
) -> dict[str, float]:
    """リガンドが覆った受容体残基の面積（Å²）。鍵は `residue_key`。

    **絶対面積で返す。** 相対値（その残基の露出のうち何割を覆ったか）は実測で
    順位を反転させた — クランビン ＋ ベンザミジンで、元の露出が 6.4 Å² しかない
    PHE13 が相対 1.0000 になり、**7 倍の 43.6 Å²** を覆われた ARG17 が 0.4265 に
    なった。相対値が測っているのは**その残基の事前の埋没度**であって接触の
    広がりではない。

    受容体のみと複合体の Shrake–Rupley の差を取る。読めなければ空を返す
    （スコアの項が 1 つ欠けるだけで、残りで再正規化される）。
    """
    try:
        import mdtraj
    except Exception:  # pragma: no cover - mdtraj はロックに入っている
        return {}

    from ..analysis.residue_metrics import residue_key
    from ..frame.subset import _nanometres

    ligand = {int(index) for index in ligand_indices}
    try:
        md_top = mdtraj.Topology.from_openmm(topology)
        frame = mdtraj.Trajectory(_nanometres(positions)[None, :, :], md_top)
        receptor = [atom.index for atom in md_top.atoms if atom.index not in ligand]
        if not receptor or len(receptor) == md_top.n_atoms:
            return {}
        complex_sasa = mdtraj.shrake_rupley(frame, mode="residue")[0]
        alone_sasa = mdtraj.shrake_rupley(frame.atom_slice(receptor), mode="residue")[0]
    except Exception:  # pragma: no cover - 読めない構造は頭部が先に落ちる
        return {}

    residues = list(md_top.residues)
    # **残基の同一性は OpenMM 側から取る。** `mdtraj.Topology.from_openmm` は
    # 挿入コードを運ばない — 実測で mdtraj の残基には `insertionCode` 属性が
    # **存在しない**（`getattr(..., "")` が常に空を返していた）。そのため
    # `A:10` と `A:10A` が同じ鍵になり、**あとに来た方が前の方を上書きして
    # 一方が消えていた**（実測 25.54 / 10.32 Å² の 2 残基が鍵 1 つ）。
    # 挿入コードは実在する（抗体の CDR、キモトリプシン番号付け）。
    #
    # 残基は同じ順序で 1 対 1 に並ぶ（実測 51/51）。数が合わなければ位置での
    # 対応が成り立たないので、**間違った鍵を作るのではなく何も返さない**
    # （埋没度の項が 1 つ欠けるだけで、残りの項で再正規化される）。
    openmm_residues = list(topology.residues())
    if len(openmm_residues) != len(residues):  # pragma: no cover - 変換は順序を保つ
        return {}
    # **`ligand` は原子の番号である。** 残基のリストを原子番号で引くと範囲外になる
    # （実測で `IndexError`）。原子から残基へ辿る。
    ligand_residues = {md_top.atom(index).residue.index for index in ligand}
    # **受容体残基は出現順で対応する**（`atom_slice` が並びを保つ）。
    order = [
        position
        for position, residue in enumerate(residues)
        if residue.index not in ligand_residues
    ]
    out: dict[str, float] = {}
    for alone_index, complex_index in enumerate(order):
        if alone_index >= len(alone_sasa) or complex_index >= len(complex_sasa):
            continue
        covered = float(alone_sasa[alone_index]) - float(complex_sasa[complex_index])
        # **測った 0 を落とさない。** 落とすと `burial_of` が「測っていない」を
        # 返し、`score_of` が残りの項で再正規化するので**スコアが上がる**
        # （実測で 0.65 が 1.0 になった）。覆われていない接触は
        # 「埋没度 0 の接触」であって「埋没度が不明な接触」ではない。
        #
        # 負の値は Shrake–Rupley の数値誤差なので 0 に寄せる（単離した方が
        # 複合体より露出が小さいことは物理的に起きない）。
        covered = max(0.0, covered)
        residue = openmm_residues[complex_index]
        key = residue_key(
            str(residue.chain.id or "A").strip() or "A",
            int(residue.id),
            str(residue.insertionCode or "").strip(),
        )
        # mdtraj は nm^2 を返す。出力の単位は Å^2。
        out[key] = round(covered * 100.0, 4)
    return out


__all__ = ["ligand_atoms_in_range", "receptor_burial_a2"]
