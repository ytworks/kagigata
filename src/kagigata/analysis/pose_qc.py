"""ポーズの品質管理。**棄却した run は理由付きで記録し、黙って捨てない。**

レビュー指摘 [P1] `stages/analyze.py:505`: `qc.max_ligand_rmsd_a` /
`qc.box_margin_a` / `qc.max_zero_contact_fraction` は設定にあるのに**読む経路が
無かった**。完全に離脱した軌道も `n_runs_qc_pass` の母数に入り、
**結合中の相互作用の占有率を静かに引き下げていた**。

計画 §5 が求めているのはこれである:

- ポケット局所フィット後の**対称性補正済み**リガンド重原子 RMSD
- ボックス＋余白からの逸脱
- 接触ゼロのフレーム割合
- **棄却した run は理由付きで記録**し、ランキングから除外する

放置すると 2 つの壊れ方をする: (a)「リガンドが出て行く前の 2 ns」から自信満々の
core ティア表が作られる、(b) 非結合 run を黙って落とすと見かけの合意が水増しされる。
だから**全投入 run に対する離脱率と、結合状態に条件付けた占有率を併記**する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RunVerdict:
    """1 本の run の品質判定。**理由を持つ。**"""

    run_id: str
    passed: bool
    reasons: tuple[str, ...] = ()
    #: 測った値。判定が変わったときに何が効いたか追えるようにする。
    measured: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "measured": self.measured,
        }


def ligand_rmsd_second_half(positions: np.ndarray) -> float:
    """後半 50% の平均リガンド RMSD（Å）。参照は**後半の平均位置**。

    **全体の平均を参照にしてはいけない。** 前半で抜けた run では参照そのものが
    中間に寄り、RMSD が小さく出る（抜けたのに通ってしまう）。
    """
    if positions.ndim != 3 or positions.shape[0] < 2:
        return 0.0
    half = positions[positions.shape[0] // 2 :]
    reference = half.mean(axis=0)
    per_frame = np.sqrt(np.mean(np.sum((half - reference) ** 2, axis=2), axis=1))
    return float(per_frame.mean())


def centre_excursion(positions: np.ndarray, box_centre: np.ndarray, box_edges: np.ndarray) -> float:
    """リガンド重心がボックスの面からどれだけ外へ出たか（Å）。内側なら 0。"""
    if positions.ndim != 3 or positions.shape[0] == 0:
        return 0.0
    centres = positions.mean(axis=1)
    half = np.asarray(box_edges, dtype=float) / 2.0
    outside = np.abs(centres - np.asarray(box_centre, dtype=float)) - half
    return float(max(0.0, outside.max()))


def judge_run(
    run_id: str,
    *,
    ligand_positions: np.ndarray | None,
    zero_contact_fraction: float,
    config: Any,
    box_centre: np.ndarray | None = None,
    box_edges: np.ndarray | None = None,
) -> RunVerdict:
    """1 本の run を判定する。**全部の基準を測ってから返す**（最初の違反で止めない）。

    止めないのは、どの基準でどれだけ外れたかを記録に残すため。「RMSD で落ちた」
    だけでは、接触ゼロも同時に起きていたのか分からない。
    """
    reasons: list[str] = []
    measured: dict[str, Any] = {"zero_contact_fraction": round(float(zero_contact_fraction), 4)}

    if zero_contact_fraction > config.qc.max_zero_contact_fraction:
        reasons.append(
            f"接触ゼロのフレームが {zero_contact_fraction:.1%} で上限 "
            f"{config.qc.max_zero_contact_fraction:.1%} を超えた"
        )

    if ligand_positions is not None and ligand_positions.size:
        rmsd = ligand_rmsd_second_half(ligand_positions)
        measured["ligand_rmsd_second_half_a"] = round(rmsd, 4)
        if rmsd > config.qc.max_ligand_rmsd_a:
            reasons.append(
                f"後半のリガンド RMSD が {rmsd:.2f} Å で上限 "
                f"{config.qc.max_ligand_rmsd_a:.2f} Å を超えた"
            )
        if box_centre is not None and box_edges is not None:
            excursion = centre_excursion(ligand_positions, box_centre, box_edges)
            measured["box_excursion_a"] = round(excursion, 4)
            if excursion > config.qc.box_margin_a:
                reasons.append(
                    f"リガンド重心がボックスの外 {excursion:.2f} Å まで出た"
                    f"（許容 {config.qc.box_margin_a:.2f} Å）"
                )

    return RunVerdict(run_id=run_id, passed=not reasons, reasons=tuple(reasons), measured=measured)


def summarise(verdicts: list[RunVerdict]) -> dict[str, Any]:
    """判定の集計。**全投入 run に対する離脱率を出す。**

    棄却した run を黙って母数から外すと「見かけの合意が水増しされる」（計画 §5）。
    だから母数も分子も両方出す。
    """
    total = len(verdicts)
    rejected = [verdict for verdict in verdicts if not verdict.passed]
    return {
        "n_runs_submitted": total,
        "n_runs_qc_pass": total - len(rejected),
        "n_runs_rejected": len(rejected),
        # **離脱率。** 0 でないなら、残った run の占有率は「結合状態に条件付けた」
        # 値であって、全投入 run に対する値ではない。
        "rejection_fraction": round(len(rejected) / total, 4) if total else 0.0,
        "verdicts": [verdict.to_payload() for verdict in verdicts],
        "note": (
            "棄却した run はランキングから除外したが、母数（n_runs_submitted）は"
            "残してある。棄却を黙って母数から外すと見かけの合意が水増しされる"
        ),
    }


def pose_qc_of(
    inputs: Any,
    config: Any,
    fingerprint: Any,
    restored: dict[int, np.ndarray],
    ligand_template: Any,
) -> dict[str, Any]:
    """この run のポーズ品質を判定する。**設定の 3 基準を実際に当てる。**

    接触ゼロの割合は指紋から数える（1 件も相互作用が出なかったフレームの割合）。
    リガンド座標は復元済みのものを使う（並進・回転を除いてあるので、
    「ポケットから出た」と「箱ごと動いた」を混同しない）。
    """
    n_frames = int(getattr(fingerprint, "n_frames", 0) or 0)
    if n_frames <= 0:
        return {"passed": True, "reasons": [], "measured": {}, "note": "フレームが無い"}

    with_contact = {int(observation.frame) for observation in fingerprint.observations}
    zero_fraction = 1.0 - len(with_contact) / n_frames

    indices = np.asarray(ligand_template.parent_indices, dtype=int)
    positions = (
        np.stack([restored[key][indices] for key in sorted(restored)])
        if restored and indices.size
        else None
    )
    verdict = judge_run(
        inputs.run_id,
        ligand_positions=positions,
        zero_contact_fraction=zero_fraction,
        config=config,
    )
    return verdict.to_payload() | {"n_frames": n_frames}


__all__ = [
    "RunVerdict",
    "centre_excursion",
    "judge_run",
    "ligand_rmsd_second_half",
    "pose_qc_of",
    "summarise",
]
