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


def ligand_rmsd_second_half(
    positions: np.ndarray,
    *,
    heavy: np.ndarray | None = None,
    classes: np.ndarray | None = None,
) -> float:
    """後半 50% の平均リガンド RMSD（Å）。参照は**後半の平均位置**。

    **全体の平均を参照にしてはいけない。** 前半で抜けた run では参照そのものが
    中間に寄り、RMSD が小さく出る（抜けたのに通ってしまう）。

    **重原子・対称性の扱いは `ligand_rmsd_from_start` と同じにする。**
    レビュー指摘 [P1]: こちらだけ対称性を補正していなかったので、**等価原子の
    交換だけで投入配座基準 0 Å・後半 6 Å として棄却された**（偽の棄却）。
    2 つの判定が同じ量の別の側面を見ているのだから、原子の扱いは揃っていな
    ければならない。
    """
    if positions.ndim != 3 or positions.shape[0] < 2:
        return 0.0
    chosen = positions
    if heavy is not None and heavy.size == positions.shape[1] and heavy.any():
        chosen = positions[:, heavy, :]
        classes = None if classes is None else classes[heavy]
    half = chosen[chosen.shape[0] // 2 :]
    if classes is not None and len(set(classes.tolist())) != classes.size:
        # **平均を取る前に等価原子を代表配座へ対応付ける。**
        #
        # レビュー指摘 [P1]: 交換を補正する前にフレーム平均を取っていたので、
        # **後半の中で等価な 2 原子が入れ替わると両方が中点に置かれ**、
        # どのフレームも中点から離れて見えた（実測: 交換だけで 3 Å、
        # レビューの例では 6 Å として棄却された）。
        #
        # 代表配座は後半の先頭フレーム。各フレームをそこへクラス内で割り当て
        # 直してから平均と揺らぎを計算する。
        aligned = np.stack([_align_to(frame, half[0], classes) for frame in half])
        reference = aligned.mean(axis=0)
        return float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=2), axis=1)).mean())
    reference = half.mean(axis=0)
    naive = np.sqrt(np.mean(np.sum((half - reference) ** 2, axis=2), axis=1))
    return float(naive.mean())


def ligand_rmsd_from_start(
    positions: np.ndarray,
    *,
    heavy: np.ndarray | None = None,
    classes: np.ndarray | None = None,
    submitted: np.ndarray | None = None,
) -> float:
    """**投入したポーズからの**リガンド RMSD（Å）。後半 50% の平均。

    レビュー指摘 [P1]: 基準が後半の自分の平均だけだったので、**別の場所へ
    12 Å 動いて、そこで安定した run が RMSD 0 Å で合格した**。「落ち着いて
    いるか」は測れても「投入したポーズに居るか」は測れていなかった。
    計画 §5 が言う「ポケット局所フィット後の対称性補正済みリガンド重原子
    RMSD」はこちらである（参照は入力ポーズ）。

    参照は `submitted`（**投入したポーズ**、入力 PDB の座標系）。渡されない
    ときはフレーム 0 に落ちるが、それは**平衡化を終えたあと**の位置なので、
    平衡化中に動いた分が見えない — レビュー指摘 [P1]: 投入位置から平衡化中に
    12 Å 移った run がドリフト 0 Å で合格した。

    **重原子だけを見る**（水素は位置の揺らぎが大きく、情報を薄める）。

    `classes` に対称等価クラスを渡すと**クラス内の置換で最小化する**
    （計画 §5: 反転するフェニルが 1.5 Å のドリフトに見えて偽の QC 失敗を
    起こすため、素朴な RMSD は使わない）。置換は RMSD を下げる方向しか
    動かさないので、素朴な値が閾値を下回っているフレームでは計算しない
    （1 万フレームの軌道で割り当て問題を毎フレーム解くのは高い）。
    """
    if positions.ndim != 3 or positions.shape[0] < 2:
        return 0.0
    chosen = positions
    if heavy is not None and heavy.size == positions.shape[1] and heavy.any():
        chosen = positions[:, heavy, :]
        classes = None if classes is None else classes[heavy]
    reference = chosen[0]
    if submitted is not None:
        candidate = np.asarray(submitted, dtype=float)
        if heavy is not None and candidate.shape[0] == heavy.size:
            candidate = candidate[heavy]
        if candidate.shape == reference.shape and np.isfinite(candidate).all():
            reference = candidate
    half = chosen[chosen.shape[0] // 2 :]
    naive = np.sqrt(np.mean(np.sum((half - reference) ** 2, axis=2), axis=1))
    if classes is None or len(set(classes.tolist())) == classes.size:
        return float(naive.mean())
    corrected = np.array(
        [
            _symmetry_corrected_rmsd(frame, reference, classes, naive_value)
            for frame, naive_value in zip(half, naive, strict=True)
        ]
    )
    return float(corrected.mean())


#: クラス内の置換で最小化するフレームの下限（Å）。これ未満は素朴な値で足りる
#: （置換は RMSD を下げる方向しか動かさないので、判定が変わらない）。
SYMMETRY_CORRECTION_FLOOR_A = 1.0


def _align_to(frame: np.ndarray, reference: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """等価クラスの中で原子を**代表配座へ割り当て直した**座標。

    クラスをまたぐ入れ替えはしない（化学が違う原子を入れ替えるのは意味が
    無い）。クラス内の最適割り当ては線形割り当て問題で、クラスは小さい。

    これを**平均より前に**かけるのが要点。あとで補正しても、平均そのものが
    中点に寄ってしまっている（レビュー指摘 [P1]）。
    """
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # pragma: no cover - scipy は MDAnalysis が連れてくる
        return frame
    aligned = frame.copy()
    for number in np.unique(classes):
        members = np.flatnonzero(classes == number)
        if members.size < 2:
            continue
        cost = np.sum((frame[members][:, None, :] - reference[members][None, :, :]) ** 2, axis=2)
        rows, columns = linear_sum_assignment(cost)
        # `rows[i]` 番目のフレーム原子が `columns[i]` 番目の参照原子に対応する。
        for row, column in zip(rows, columns, strict=True):
            aligned[members[column]] = frame[members[row]]
    return aligned


def _symmetry_corrected_rmsd(
    frame: np.ndarray, reference: np.ndarray, classes: np.ndarray, naive: float
) -> float:
    """対称等価クラスの中で原子を割り当て直した RMSD。

    クラスをまたぐ置換はしない（化学が違う原子を入れ替えるのは意味が無い）。
    クラス内の最適割り当ては線形割り当て問題で、クラスは小さいので安い。
    """
    if naive < SYMMETRY_CORRECTION_FLOOR_A:
        return float(naive)
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # pragma: no cover - scipy は MDAnalysis が連れてくる
        return float(naive)
    total = 0.0
    for number in np.unique(classes):
        members = np.flatnonzero(classes == number)
        if members.size == 1:
            total += float(np.sum((frame[members[0]] - reference[members[0]]) ** 2))
            continue
        cost = np.sum((frame[members][:, None, :] - reference[members][None, :, :]) ** 2, axis=2)
        rows, columns = linear_sum_assignment(cost)
        total += float(cost[rows, columns].sum())
    return float(np.sqrt(total / classes.size))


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
    heavy: np.ndarray | None = None,
    symmetry_classes: np.ndarray | None = None,
    submitted_positions: np.ndarray | None = None,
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
        # (1) **投入したポーズからのずれ。** これが計画 §5 の基準である。
        #
        # レビュー指摘 [P1]: 以前は (2) だけだったので、**別の場所へ 12 Å
        # 動いて、そこで安定した run が RMSD 0 Å で合格した**。
        drift = ligand_rmsd_from_start(
            ligand_positions,
            heavy=heavy,
            classes=symmetry_classes,
            submitted=submitted_positions,
        )
        measured["ligand_rmsd_from_start_a"] = round(drift, 4)
        # **基準が投入ポーズか最初の保存フレームか**を記録に残す。後者だと
        # **平衡化中の移動が見えない**（レビュー指摘 [P1]: 投入位置から
        # 平衡化中に 12 Å 移った run がドリフト 0 Å で合格した）。
        measured["rmsd_reference"] = (
            "submitted_pose" if submitted_positions is not None else "first_saved_frame"
        )
        if drift > config.qc.max_ligand_rmsd_a:
            reasons.append(
                f"投入ポーズからのリガンド RMSD が {drift:.2f} Å で上限 "
                f"{config.qc.max_ligand_rmsd_a:.2f} Å を超えた"
            )
        # (2) **後半で落ち着いているか。** 別の量なので両方出す（投入ポーズの
        # 近くで暴れている run と、別の場所で静止している run は違う）。
        rmsd = ligand_rmsd_second_half(ligand_positions, heavy=heavy, classes=symmetry_classes)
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
    reference_positions: np.ndarray | None = None,
) -> dict[str, Any]:
    """この run のポーズ品質を判定する。**設定の 3 基準を実際に当てる。**

    接触ゼロの割合は指紋から数える（1 件も相互作用が出なかったフレームの割合）。
    リガンド座標は復元済みのものを使う（並進・回転を除いてあるので、
    「ポケットから出た」と「箱ごと動いた」を混同しない）。

    `reference_positions` は**投入したポーズ**（入力 PDB の座標系）。
    レビュー指摘 [P1]: 渡さないと基準が最初の保存フレームになり、**平衡化中に
    12 Å 移った run がドリフト 0 Å で合格する**（保存が始まる前に動いている
    ので、保存フレームの間では動いていない）。PPI ではリガンド鎖が入力 PDB に
    あるのでそこから、低分子では保存した配座（`ligand.sdf`）から来る。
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
    # **ボックスを判定器に渡す。** レビュー指摘 [P1]: 本番経路が渡していな
    # かったので、`qc.box_margin_a` の検査が死んでいた（設定にあるのに効かない）。
    box_centre = getattr(inputs, "box_centre", None)
    box_edges = getattr(inputs, "box_edges", None)
    heavy, symmetry_classes = _ligand_atom_properties(ligand_template)
    if heavy is not None and heavy.size != indices.size:
        # テンプレートと部分集合の原子数が合わないなら使わない。
        heavy, symmetry_classes = None, None
    # **投入ポーズの座標を基準にする。** 有限でない（低分子で入力 PDB に
    # リガンドが無い）ときは None に落ち、`judge_run` が最初の保存フレームを
    # 使う — そのときは「平衡化中の移動は見えない」と記録に残す。
    submitted = None
    if reference_positions is not None and indices.size:
        try:
            candidate = np.asarray(reference_positions, dtype=float)[indices]
        except (IndexError, ValueError):
            candidate = None
        # **有限性は「対応する重原子」で判定する。**
        #
        # レビュー指摘 [P1]: 全原子で `isfinite().all()` を見ていたので、
        # **PPI で調製時に追加された水素 1 個の参照座標が NaN だと、対応済みの
        # 重原子まで捨てていた**。基準が最初の保存フレームに落ち、重原子が
        # 12 Å 移動した run が RMSD 0 Å で合格した。水素は RMSD に使わない
        # （`heavy` で外す）ので、水素の NaN は基準を捨てる理由にならない。
        if candidate is not None:
            mask = heavy if (heavy is not None and heavy.size == candidate.shape[0]) else None
            checked = candidate if mask is None else candidate[mask]
            if checked.size and np.isfinite(checked).all():
                # 水素の NaN は使わないので 0 に潰す（`heavy` で外れる）。
                submitted = np.nan_to_num(candidate, nan=0.0)
    if submitted is None:
        submitted = _submitted_from_conformer(inputs, indices.size)

    verdict = judge_run(
        inputs.run_id,
        ligand_positions=positions,
        submitted_positions=submitted,
        zero_contact_fraction=zero_fraction,
        config=config,
        box_centre=None if box_centre is None else np.asarray(box_centre, dtype=float),
        box_edges=None if box_edges is None else np.asarray(box_edges, dtype=float),
        heavy=heavy,
        symmetry_classes=symmetry_classes,
    )
    return verdict.to_payload() | {"n_frames": n_frames}


def _submitted_from_conformer(inputs: Any, n_atoms: int) -> np.ndarray | None:
    """保存した配座（低分子の `ligand.sdf`）から投入ポーズの座標を作る。

    低分子は入力 PDB に存在しないので、参照座標が NaN になる。そのときの
    ただ一つの出所がこれ（`stages/prep_smallmol.py` が入力 PDB の座標系で
    残している）。原子の順序は系の組み立てと一致する。
    """
    conformer = getattr(inputs, "input_conformer", None)
    if conformer is None:
        return None
    values = np.asarray(conformer, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        return None
    # 原子数が合わないなら使わない（対応が取れていない座標を基準にしない）。
    return values if values.shape[0] == n_atoms else None


def _ligand_atom_properties(ligand_template: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """リガンドの (重原子マスク, 対称等価クラス)。引けなければ None。

    どちらも RMSD の測り方を計画どおりにするために要る（重原子だけ・
    対称性補正済み）。引けないときは素朴な RMSD に落ちるが、**落ちたことが
    判定を緩める方向にしか効かない**ので安全側である（置換は RMSD を
    下げる方向にしか動かない）。
    """
    molecule = getattr(ligand_template, "molecule", None)
    if molecule is None:
        return None, None
    try:
        heavy = np.array([atom.GetAtomicNum() > 1 for atom in molecule.GetAtoms()], dtype=bool)
    except Exception:  # pragma: no cover
        return None, None
    try:
        from ..pharm.symmetry import equivalence_classes

        classes = np.array(equivalence_classes(molecule), dtype=int)
    except Exception:  # pragma: no cover - 畳めないことは致命ではない
        classes = None
    if classes is not None and classes.size != heavy.size:
        classes = None
    return heavy, classes


__all__ = [
    "RunVerdict",
    "centre_excursion",
    "judge_run",
    "ligand_rmsd_from_start",
    "ligand_rmsd_second_half",
    "pose_qc_of",
    "summarise",
]
