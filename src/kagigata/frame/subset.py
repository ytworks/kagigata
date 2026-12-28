"""軌道に**何を書くか**と、**どう書くか**。

`stages/md.py` から切り出してある（`stages/*` は互いを import しないので `frame/` に置く）（1 モジュール約 600 行の上限）。ここに
集めたのは「部分集合の選択」「セグメントの番号付けと会計」「書き出し時の
PBC 修正」「原子対応表」で、どれも**軌道の中身の同一性**に関わる。

押さえること:

**軌道は部分集合で書く。** タンパク質とリガンドの全原子だけ（水と脂質は書かない）。全系を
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
from ..inputs.structure import LIPID_RESNAMES, WATER_RESIDUES
from .pbc import (
    bond_graph,
    box_matrix,
    fix_frame,
    molecule_indices,
)

#: 軌道に保存しない残基（水とイオン）。
NON_SOLUTE_RESIDUES = WATER_RESIDUES | frozenset({"SOL", "NA", "CL", "K", "MG", "ZN", "CA"})


def excluded_from_trajectory(residue_name: str, *, keep_lipids: bool = False) -> bool:
    """軌道に出さない残基か。**水・イオン、そして既定では脂質。**

    脂質を外すのは、既定では膜が解析の対象ではないため
    （`membrane.exclude_lipid_interactions` が既定 true で出力からも除く）。
    膜系では脂質が原子数の大半を占めるので、保存すると軌道が何倍にもなる。

    **`keep_lipids=True` のときは脂質も出す。** レビュー指摘:
    `exclude_lipid_interactions=false` は設定の説明でも「脂質接触を出力する」
    指定なのに、軌道に脂質が無いので**その設定が働けなかった**。
    保存する／しないの判断は、解析が脂質を見るかどうかに従う。
    """
    name = residue_name.strip().upper()
    if name in NON_SOLUTE_RESIDUES:
        return True
    return name in LIPID_RESNAMES and not keep_lipids


def solute_indices(topology: Any) -> np.ndarray:
    """溶質（水とイオンでないもの）の原子番号。照合に使う。"""
    import numpy as np_

    keep: list[int] = []
    for residue in topology.residues():
        if residue.name.strip().upper() in NON_SOLUTE_RESIDUES:
            continue
        keep.extend(atom.index for atom in residue.atoms())
    return np_.array(sorted(set(keep)), dtype=int)


def subset_selection(
    topology: Any,
    ligand_indices: np.ndarray,
    *,
    keep_lipids: bool = False,
    retained_metals: frozenset[int] = frozenset(),
) -> np.ndarray:
    """軌道に残す原子。**タンパク質とリガンドは全部、水と脂質は出さない。**

    `keep_lipids=True`（`membrane.exclude_lipid_interactions=false`）なら
    **脂質も残す** — 解析が脂質接触を出す設定なので、座標が無ければ出せない。

    **距離で切らない。** 以前はリガンドから `keep_cutoff_a` 以内の残基だけを
    残していたが、保存範囲は**調製時の距離**で一度決まるので、あとからポケットに
    入る残基が解析に存在しなくなる。実測 — 調製時にリガンドから 12 Å 離れた Asp の
    OD1 を次のフレームで 3 Å に置くと、既定 10 Å の保存では**両フレームから欠落**
    した。出力から「接触なし」と「相手を保存しなかった」を区別できない。

    溶質の全部ではなく**タンパク質とリガンド**にするのは、膜系では脂質が原子数の
    大半を占め、しかも**既定では**解析の対象ではないため
    （`exclude_lipid_interactions` が既定で出力からも除いている）。
    水は常に出さない（解析の対象にならない）。

    残基は**全体**を残す。半端な残基だと ProLIF が結合次数を取れない。
    """
    import numpy as np_

    keep: list[int] = []
    for residue in topology.residues():
        if excluded_from_trajectory(residue.name, keep_lipids=keep_lipids):
            continue
        keep.extend(atom.index for atom in residue.atoms())
    # リガンドは残基名に関わらず必ず入れる（低分子の `LIG`、金属など）。
    keep.extend(int(index) for index in np_.asarray(ligand_indices, dtype=int))
    # 溶媒化で同名のイオンが増えても、入力由来の原子だけを例外とする。
    keep.extend(retained_metals)
    return np_.array(sorted(set(keep)), dtype=int)


def next_segment(job_dir: Path) -> tuple[Path, int]:
    """次に書く軌道セグメント。**追記しない。**

    中断で切り詰められた XTC に追記すると、静かに誤った軌道になる。MDAnalysis は
    軌道のリストを受けるので、セグメントは解析時に論理的に連結できる。
    """
    existing = sorted(job_dir.glob("traj.*.xtc"))
    number = 1 + max((int(path.stem.split(".")[-1]) for path in existing), default=-1)
    return job_dir / f"traj.{number:03d}.xtc", number


def frames_in(segment: Path) -> int:
    """セグメントのフレーム数。読めないものは 0 とする（捨てる対象になる）。"""
    import mdtraj

    try:
        with mdtraj.open(str(segment)) as handle:
            return len(handle)
    except (OSError, ValueError, IndexError, RuntimeError):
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
        count = 0 if seen >= accounted else frames_in(segment)
        if not count:
            segment.unlink(missing_ok=True)
            removed.append(segment)
            continue
        seen += count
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
    ) -> None:
        import mdtraj

        self._interval = int(interval)
        self._subset = np.asarray(subset, dtype=int)
        self._ligand = np.asarray(ligand_indices, dtype=int)
        self._lipids = _lipid_indices(topology)
        #: 連結し直す必要がある原子（書き出す部分集合）。
        #: **ここに入らない分子は触らない。** 書き出さないので座標は使われない。
        needed = {int(index) for index in self._subset} | {int(index) for index in self._ligand}
        # 受容体 = 部分集合のうちリガンドでないもの。重心の基準にする。
        # **集合は内包の外で作る。** 中に書くと要素ごとに作り直す（実測 0.06 秒 →
        # 0.0008 秒。1 回なので害は小さいが、意図した書き方ではない）。
        ligand_set = {int(index) for index in self._ligand}
        self._receptor = np.array(
            [index for index in self._subset if int(index) not in ligand_set], dtype=int
        )
        # **書き出す分子だけを連結し直す。** 全分子を毎フレーム辿ると、膜系では
        # 水数万分子・脂質数百分子の幅優先探索が積分より高くつく（実測で本番の
        # 壁時計の 4 分の 3 が書き出し側に消え、その間 GPU は 0% だった）。
        # 書き出すのはタンパク質とリガンドだけなので、水と脂質の座標は誰も読まない。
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
        self.frames_written = 0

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
            positions,
            box,
            self._molecules,
            self._ligand,
            self._receptor,
            self._adjacency,
            lipid_indices=self._lipids,
        )
        # **「保存しなかった相手が近づいた」を数える必要はもう無い。**
        # タンパク質とリガンドは全部保存するので、接触し得る溶質はすべて軌道に
        # 入っている（除くのは水と脂質で、どちらも解析の対象ではない）。
        # 以前は距離で保存範囲を切っていたため、この区別が要った。
        #
        # **時刻は渡された state から取る。** `context.getState()` をもう一度
        # 呼ぶと、フレームごとに余分な GPU 同期が入る。
        self._writer.write(
            fixed[self._subset].astype(np.float32),
            time=state.getTime().value_in_unit(unit.picosecond),
            box=box.astype(np.float32),
        )
        self.frames_written += 1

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
        "format": 3,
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

        # **調製時の結合も残す。** 解析は PDB を
        # `MolFromPDBFile(proximityBonding=True)` で読むので、**距離から
        # 結合を推定する**。調製が補った原子の位置が悪いと、在りもしない結合が
        # 生える（レビュー指摘 4 巡目 [P1]。実測: MDM2–p53 で PDBFixer が足した
        # A:VAL109 の OXT が CA から 1.827 Å に置かれ、CA–OXT が結合と推定されて
        # **CA の価が 5**（N・HA・C・CB・OXT）になり、RDKit の価の検査で
        # 解析が止まった。CONECT は書けない — 残基テンプレートと衝突する）。
        #
        # 調製のトポロジは残基テンプレート由来の正しい結合を持っているので、
        # それを部分集合の番号で残し、解析側で**余った結合を落とす**。
        # **結合を持たないトポロジもある**（合成フィクスチャ）。そのときは
        # 記録を書かない — 空の記録を書くと「結合が 1 本も無い」という別の
        # 事実になり、解析が全ての結合を落とす。
        listed = getattr(topology, "bonds", None)
        if callable(listed):
            position_of = {int(index): place for place, index in enumerate(subset)}
            bonds: set[tuple[int, int]] = set()
            for first, second in listed():
                left = position_of.get(int(first.index))
                right = position_of.get(int(second.index))
                if left is None or right is None:
                    continue
                bonds.add((left, right) if left < right else (right, left))
            payload["prep_bonds"] = sorted(bonds)
    atomic_write_json(path, payload)


def prep_bonds(job_dir: Path) -> frozenset[tuple[int, int]] | None:
    """調製時の結合（部分集合の番号の対）。記録が無ければ `None`。

    **`None` と空集合を分ける。** 記録が無い（古い run）なら解析は従来どおり
    距離からの推定をそのまま使うしかない。空集合は「結合が 1 本も無い」という
    別の事実である。
    """
    from ..files import read_json

    path = job_dir / SUBSET_ATOMS_JSON
    if not path.exists():
        return None
    try:
        rows = read_json(path).get("prep_bonds")
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(rows, list):
        return None
    found: set[tuple[int, int]] = set()
    for row in rows:
        try:
            left, right = int(row[0]), int(row[1])
        except (TypeError, ValueError, IndexError):
            continue
        found.add((left, right) if left < right else (right, left))
    return frozenset(found)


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


def write_frame_pdb(
    path: Path, topology: Any, positions: Any, subset: np.ndarray | None = None
) -> None:
    """**解析が読むトポロジ PDB を書く。唯一の writer。**

    `positions` は nm（OpenMM の `Quantity` でも素の配列でもよい）。`subset` を
    省略すると全原子を書く。

    **mdtraj で書くこと。** 解析側は `Chem.MolFromPDBFile(proximityBonding=True)`
    で読み（`analysis/molecules.py`）、CONECT レコードが残基テンプレートと衝突する。
    MD 経路の `subset_topology.pdb` は本番でこの writer が書いたものを読めている
    （鎖 `X` / 残基 `LIG` を含めて）ので、**通っている byte の形はこちらである**。
    MD を流さないスナップショットも同じ writer を通す — 2 つの writer を持つと、
    片方だけで通る形が生まれる。

    **原子の同定にこの PDB を使ってはいけない。** 挿入コードが落ち、負の
    残基番号が 9999 になる（`SUBSET_ATOMS_JSON` の説明）。同定は
    `subset_atoms.json` と調製時の `frame.json` を継いで行う。
    """
    import mdtraj

    coordinates = _nanometres(positions)
    full = mdtraj.Topology.from_openmm(topology)
    if subset is None:
        sliced, picked = full, coordinates
    else:
        sliced, picked = full.subset(subset.tolist()), coordinates[subset]
    mdtraj.Trajectory(picked[None, :, :], sliced).save_pdb(str(path))


def _nanometres(positions: Any) -> np.ndarray:
    """座標を nm の素の配列にする。`Quantity` でも配列でも受ける。"""
    from openmm import unit

    if hasattr(positions, "value_in_unit"):
        return np.array(positions.value_in_unit(unit.nanometer), dtype=float)
    return np.asarray(positions, dtype=float)


def _lipid_indices(topology: Any) -> set[int]:
    return {
        atom.index
        for atom in topology.atoms()
        if atom.residue.name.strip().upper() in LIPID_RESNAMES
    }


def _write_subset_topology(
    path: Path, simulation: Any, subset: np.ndarray, ligand_indices: np.ndarray
) -> None:
    """初期トポロジにも各 XTC フレームと同じ周期境界補正を行う。"""
    state = simulation.context.getState(getPositions=True, enforcePeriodicBox=False)
    topology = simulation.topology
    needed = set(map(int, subset))
    molecules = [m for m in molecule_indices(topology) if not needed.isdisjoint(m)]
    positions = fix_frame(
        _nanometres(state.getPositions()),
        box_matrix(state.getPeriodicBoxVectors()),
        molecules,
        ligand_indices,
        np.setdiff1d(subset, ligand_indices),
        bond_graph(topology),
        lipid_indices=_lipid_indices(topology),
    )
    write_frame_pdb(path, topology, positions, subset)


__all__ = [
    "NON_SOLUTE_RESIDUES",
    "SUBSET_ATOMS_JSON",
    "discard_unaccounted_segments",
    "frames_in",
    "next_segment",
    "prep_bonds",
    "prep_identities",
    "solute_indices",
    "subset_selection",
    "write_frame_pdb",
]
