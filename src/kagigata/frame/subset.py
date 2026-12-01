"""軌道に**何を書くか**と、**どう書くか**。

`stages/md.py` から切り出してある（`stages/*` は互いを import しないので `frame/` に置く）（1 モジュール約 600 行の上限）。ここに
集めたのは「部分集合の選択」「セグメントの番号付けと会計」「書き出し時の
PBC 修正」「原子対応表」で、どれも**軌道の中身の同一性**に関わる。

押さえること:

**軌道は部分集合で書く。** リガンド＋ポケット 10 Å 以内の残基全体だけ。全系を
書くと 1 run 1.2 GB になり、低分子 1 行で 18 GB、4 行でディスクが埋まる。

**PBC 修正は書き出し時に一度だけ。** 分子を連結し、リガンドを受容体の隣に
イメージしてから書く。ProLIF は箱を知らないので、ここで直さないと解析ごとに
やり直すことになる。

**原子の同定を PDB に頼らない。** 部分集合トポロジを PDB で書くと挿入コードが
落ち、負の残基番号が 9999 になる。だから「XTC 内番号 → 全系の原子番号」を
`subset_atoms.json` に残す（`SUBSET_ATOMS_JSON`）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from .pbc import (
    bond_graph,
    box_matrix,
    fix_frame,
    minimum_image_distances,
    molecule_indices,
)

#: 軌道に保存しない残基（水とイオン）。
NON_SOLUTE_RESIDUES = frozenset({"HOH", "WAT", "TIP3", "NA", "CL", "K"})


def solute_indices(topology: Any) -> np.ndarray:
    """溶質（水とイオンでないもの）の原子番号。`keep_all_solute` と照合に使う。"""
    import numpy as np_

    keep: list[int] = []
    for residue in topology.residues():
        if residue.name in NON_SOLUTE_RESIDUES:
            continue
        keep.extend(atom.index for atom in residue.atoms())
    return np_.array(sorted(set(keep)), dtype=int)


def subset_selection(
    topology: Any,
    ligand_indices: np.ndarray,
    keep_cutoff_a: float,
    positions: Any,
    keep_all_solute: bool = False,
) -> np.ndarray:
    """軌道に残す原子。リガンド＋近傍の残基**全体**、水は除く。

    残基全体にするのは、半端な残基だと ProLIF が結合次数を取れなくなるため。

    **`keep_all_solute=True` なら溶質を全部残す。** レビュー指摘 [P1]:
    保存範囲は**調製時の距離**で一度決まるので、あとからポケットに入る残基が
    解析に存在しなくなる。実測 — 調製時にリガンドから 12 Å 離れた Asp の OD1 を
    次のフレームで 3 Å に置くと、既定 10 Å の保存では**両フレームから欠落**した
    （15 Å 保存なら両方読めた）。ループが後から閉じる系では、出力から
    「接触なし」と「相手を保存しなかった」を区別できない。
    """
    import numpy as np_
    from openmm import unit

    if keep_all_solute:
        return solute_indices(topology)

    coordinates = np_.array(positions.value_in_unit(unit.angstrom))
    ligand = coordinates[ligand_indices]

    residues = list(topology.residues())
    keep: list[int] = []
    for residue in residues:
        indices = [atom.index for atom in residue.atoms()]
        if residue.name in NON_SOLUTE_RESIDUES:
            continue
        points = coordinates[indices]
        distance = float(np_.min(np_.linalg.norm(points[:, None, :] - ligand[None, :, :], axis=-1)))
        if distance <= keep_cutoff_a:
            keep.extend(indices)
    return np_.array(sorted(set(keep)), dtype=int)


def next_segment(job_dir: Path) -> tuple[Path, int]:
    """次に書く軌道セグメント。**追記しない。**

    中断で切り詰められた XTC に追記すると、静かに誤った軌道になる。MDAnalysis は
    軌道のリストを受けるので、セグメントは解析時に論理的に連結できる。
    """
    existing = sorted(job_dir.glob("traj.*.xtc"))
    number = len(existing)
    return job_dir / f"traj.{number:03d}.xtc", number


def frames_in(segment: Path) -> int:
    """セグメントのフレーム数。読めないものは 0 とする（捨てる対象になる）。"""
    import mdtraj

    try:
        with mdtraj.open(str(segment)) as handle:
            return len(handle)
    except (OSError, ValueError, IndexError):
        # 切り詰められた XTC はここに来る。中身が信用できないので捨てる。
        return 0


def discard_unaccounted_segments(
    job_dir: Path, resume_from_ns: float, save_interval_ps: float
) -> list[Path]:
    """`completed_ns` に数えられていないセグメントを消す。消したものを返す。

    **これが無いと、`kill -9` された run がフレームを二重に数えさせる。**
    実測で踏んだ: スーパーバイザを殺したジョブは `completed_ns=0` のまま
    128 フレーム入りの `traj.000.xtc` を残した。チェックポイントが無いので
    再開は 0 からやり直し、`traj.001.xtc` を書く。解析は `traj.*.xtc` を全部
    読むので、同じ時間帯のフレームが 2 回入る。**目に見えない壊れ方。**

    `completed_ns` はチェックポイントを置いた後でしか進まないので、
    「会計に入っているフレーム数」は常にセグメントの境界に一致する。したがって
    各セグメントは丸ごと会計に入っているか、丸ごと入っていないかのどちらか。
    """
    per_frame_ns = save_interval_ps / 1000.0
    accounted = round(resume_from_ns / per_frame_ns) if per_frame_ns > 0 else 0
    removed: list[Path] = []
    seen = 0
    for segment in sorted(job_dir.glob("traj.*.xtc")):
        if seen >= accounted:
            segment.unlink(missing_ok=True)
            removed.append(segment)
            continue
        seen += frames_in(segment)
    if removed:
        jsonio.progress(
            "md_discard_segments",
            removed=[path.name for path in removed],
            accounted_frames=accounted,
            note="completed_ns に数えられていないセグメント（中断されたまま"
            "チェックポイントを書けなかった試行の残り）を消した",
        )
    return removed


class _PbcCorrectedXTCReporter:
    """部分集合を XTC に書く。**書く直前に PBC の後始末をする。**

    `mdtraj.reporters.XTCReporter` をそのまま使わないのは、座標に手を入れる口が
    無いため。OpenMM のレポータ契約（`describeNextReport` / `report`）は小さいので、
    自分で実装して間に `frame/pbc.fix_frame` を挟む。

    **なぜ必要か**（実測）: OpenMM は分子ごとに箱へ畳むので、共有結合で繋がって
    いない 2 本の鎖は別のイメージに置かれ得る。グリコフォリン A の膜貫通二量体で
    A-B の最接近が 2.18 Å（トポロジ）から 61.05 Å（軌道）になり、ProLIF が
    相互作用を 1 つも見つけなかった。インスリンはジスルフィドで 1 分子なので
    たまたま通っていた。
    """

    def __init__(
        self,
        path: str,
        interval: int,
        *,
        subset: np.ndarray,
        topology: Any,
        ligand_indices: np.ndarray,
        outside_solute: np.ndarray | None = None,
        near_cutoff_a: float = 6.0,
    ) -> None:
        import mdtraj

        self._interval = int(interval)
        self._subset = np.asarray(subset, dtype=int)
        self._ligand = np.asarray(ligand_indices, dtype=int)
        # **保存しない溶質のうち、リガンドに近づいたものを毎フレーム数える。**
        # レビュー指摘 [P1]: 保存範囲は調製時の距離で決まるので、あとから
        # ポケットに入る残基は解析に存在しない。数えておけば、出力から
        # 「接触なし」と「相手を保存しなかった」を区別できる。
        self._outside = (
            np.asarray(outside_solute, dtype=int)
            if outside_solute is not None
            else np.empty(0, int)
        )
        self._near_cutoff_a = float(near_cutoff_a)
        #: 保存外の溶質がリガンドの近傍に入ったフレーム数と、その最大個数。
        self.unsaved_near_frames = 0
        self.unsaved_near_max = 0
        #: 連結し直す必要がある原子（書き出す部分集合＋近傍を数える対象）。
        #: **ここに入らない分子は触らない。** 書き出さないので座標は使われない。
        needed = (
            {int(index) for index in self._subset}
            | {int(index) for index in self._ligand}
            | {int(index) for index in self._outside}
        )
        # 受容体 = 部分集合のうちリガンドでないもの。重心の基準にする。
        self._receptor = np.array(
            [index for index in self._subset if index not in set(self._ligand.tolist())],
            dtype=int,
        )
        # **書き出す分子だけを連結し直す。** 全分子を毎フレーム辿ると、膜系では
        # 水 7 万分子・脂質数百分子の幅優先探索が積分より高くつく（実測: 保存を
        # 伴う本番が 25 ns/day、保存の無い平衡化が 105 ns/day で、**4 分の 3 が
        # 書き出し側のコスト**。GPU は 0% で遊んでいた）。書き出すのは部分集合
        # だけなので、そこに入らない分子の座標は誰も読まない。
        everything = molecule_indices(topology)
        self._molecules = [
            members for members in everything if any(int(index) in needed for index in members)
        ]
        #: 触らなかった分子の数（診断。**無視したことを数えておく**）。
        self.untouched_molecules = len(everything) - len(self._molecules)
        # **結合グラフも持つ。** 連結を原子の並び順でやると、PDB の行を
        # 入れ替えただけで共有結合が箱をまたいだまま書き出される。
        self._adjacency = bond_graph(topology)
        self._writer = mdtraj.formats.XTCTrajectoryFile(path, "w")
        self._closed = False

    def describeNextReport(self, simulation: Any) -> tuple[Any, ...]:
        """次の報告までのステップ数と、何が要るか。

        **`enforcePeriodicBox=False` を頼む。** 畳まれた座標を受け取ると、
        分子が箱の面で切れているかどうかが分からなくなる。自分で畳み直す。
        """
        steps = self._interval - simulation.currentStep % self._interval
        return (steps, True, False, False, False, False)

    def report(self, simulation: Any, state: Any) -> None:
        from openmm import unit

        positions = np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=float
        )
        box = box_matrix(state.getPeriodicBoxVectors())
        fixed = fix_frame(
            positions, box, self._molecules, self._ligand, self._receptor, self._adjacency
        )
        if len(self._outside) and len(self._ligand):
            # nm → Å で比べる（座標は nm）。**最小像距離**で測る。
            #
            # レビュー指摘 [P1]: 素の距離で数えていたので、同じ物理配置でも
            # 保存範囲外の鎖が別の周期像にあると警告が消えた（実測: 通常像では
            # 1 フレーム・9 原子、同じ鎖を箱 1 個分動かすと 0 フレーム・0 原子）。
            # ここで数えるのは `fix_frame` が戻す対象の外にある原子なので、
            # 周期境界を考慮しないと「近づいていない」ことになる。
            cutoff_nm = self._near_cutoff_a / 10.0
            near = int(
                np.count_nonzero(
                    minimum_image_distances(fixed[self._outside], fixed[self._ligand], box)
                    <= cutoff_nm
                )
            )
            if near:
                self.unsaved_near_frames += 1
                self.unsaved_near_max = max(self.unsaved_near_max, near)
        # **時刻は渡された state から取る。** `context.getState()` をもう一度
        # 呼ぶと、フレームごとに余分な GPU 同期が入る。
        self._writer.write(
            fixed[self._subset].astype(np.float32),
            time=state.getTime().value_in_unit(unit.picosecond),
            box=box.astype(np.float32),
        )

    def close(self) -> None:
        if not self._closed:
            self._writer.close()
            self._closed = True


#: 部分集合の原子対応表。**PDB では復元できない情報があるので別に残す。**
#:
#: レビュー指摘 [P1]: 復元は部分集合 PDB を読み直し、
#: `(鎖, 残基番号, 挿入コード, 原子名)` の鍵で入力 PDB に当て直していた。
#: ところが mdtraj の PDB 書き出しで**挿入コードが落ち、負の残基番号が
#: 9999 になる**（実測）。すると
#:
#: - `14` と `14A` の鍵が衝突し、復元が**同番号の別残基の座標**を拾う
#:   （実測: 既知のベンゼン環中心が **0.7063 Å** ずれ、局所フィット 1.0425 Å と
#:   ポーズ QC を通過したまま必須クエリに残った）、
#: - 解析側では 2 つの残基が 1 行に混ざり、**Leu に存在しない CE2** が
#:   Leu の接触として報告される、
#: - 入力の `-1` が出力で `9999` になる。
#:
#: だから「XTC 内番号 → 全系の原子番号」を書き出しの時点で残す。全系から
#: 入力 PDB への対応は調製時の `frame.json` が持っているので、2 つを継ぐと
#: 部分集合の原子を**入力 PDB の原子へ直接**対応付けられる。
SUBSET_ATOMS_JSON = "subset_atoms.json"


def _write_subset_atoms(path: Path, subset: np.ndarray, topology: Any = None) -> None:
    """部分集合の原子番号 → 全系の原子番号と**調製時の残基 ID** を書く。

    残基 ID を残すのは、**入力 PDB に無い原子の所属**を決めるため。
    レビュー指摘 [P2]: 調製で補った重原子は入力に対応が無いので、部分集合
    トポロジの「最初に対応した原子」から所属を決めていた。挿入コードが
    落ちた PDB では同名・同番号の 2 残基が統合されるので、**隣の残基**が
    選ばれる。実測 — 入力に無いのは CYS106A の SG だけなのに、
    `rebuilt_region` が R:CYS106 に付き、106A からは消えた。

    調製時のトポロジ（`prep/system.py` が作る全系）の残基は挿入コードを
    持っているので、そこから `(鎖, 符号付き番号, 挿入コード, 残基名, 原子名)` を
    写しておけば、補完原子の所属が一意に決まる。
    """
    from ..files import atomic_write_json

    payload: dict[str, Any] = {
        "format": 2,
        "n_atoms": len(subset),
        # 添字が部分集合（XTC）内の番号、値が全系トポロジの番号。
        "system_indices": [int(index) for index in subset],
    }
    if topology is not None:
        atoms = list(topology.atoms())
        identities = []
        for index in subset:
            atom = atoms[int(index)]
            residue = atom.residue
            identities.append(
                [
                    str(getattr(residue.chain, "id", "") or "A").strip() or "A",
                    int(residue.id),
                    str(getattr(residue, "insertionCode", "") or "").strip(),
                    str(residue.name).strip(),
                    str(atom.name).strip(),
                ]
            )
        # 調製時の所属。**入力 PDB に無い原子でもこれで残基が決まる。**
        payload["prep_residues"] = identities
    atomic_write_json(path, payload)


def prep_identities(job_dir: Path) -> dict[int, tuple[str, int, str, str, str]]:
    """部分集合の原子番号 → **調製時の残基 ID**（`SUBSET_ATOMS_JSON` から）。

    入力 PDB に無い原子（調製で補った重原子・水素）の所属を決めるのに使う。
    記録が無い古い run では空を返す（所属は決められない）。
    """
    from ..files import read_json

    path = job_dir / SUBSET_ATOMS_JSON
    if not path.exists():
        return {}
    try:
        payload = read_json(path)
        rows = payload.get("prep_residues") or []
    except (OSError, ValueError, TypeError):
        return {}
    found: dict[int, tuple[str, int, str, str, str]] = {}
    for index, row in enumerate(rows):
        try:
            chain, resseq, icode, resname, name = row
            found[index] = (str(chain), int(resseq), str(icode), str(resname), str(name))
        except (TypeError, ValueError):
            continue
    return found


def _write_subset_topology(path: Path, simulation: Any, subset: np.ndarray) -> None:
    """部分集合のトポロジを PDB で書く。解析がこれを読む。

    **原子の同定にこの PDB を使ってはいけない。** 挿入コードが落ち、負の
    残基番号が 9999 になる（`SUBSET_ATOMS_JSON` の説明）。同定は
    `subset_atoms.json` と調製時の `frame.json` を継いで行う。
    """
    import mdtraj
    from openmm import unit

    state = simulation.context.getState(getPositions=True)
    full = mdtraj.Topology.from_openmm(simulation.topology)
    sliced = full.subset(subset.tolist())
    coordinates = np.array(state.getPositions().value_in_unit(unit.nanometer))[subset]
    frame = mdtraj.Trajectory(coordinates[None, :, :], sliced)
    frame.save_pdb(str(path))


__all__ = [
    "NON_SOLUTE_RESIDUES",
    "SUBSET_ATOMS_JSON",
    "discard_unaccounted_segments",
    "frames_in",
    "next_segment",
    "prep_identities",
    "solute_indices",
    "subset_selection",
]
