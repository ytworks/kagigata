"""スナップショット経路の頭部。**MD を流さず、投入した構造 1 つを解析に渡す。**

    prep_snapshot → single_frame

ほかの 2 つの頭部と**同じ型を返す**（`PoseSpec`）ので、ここから下の尾部は
どれが走ったか知らない（`specs.py`）。

## ほかの頭部と違うところ

1. **系を組まない。** `prepare_protein` で水素を付けるだけで、`build_system` は
   呼ばない — 溶媒化も力場も箱も最小化も無い。だから GPU も要らず、秒で終わる。
   `system.xml.gz` は書かない（力場が無いので系が存在しない）。
2. **軌道が無い。** 解析が読むトポロジ PDB をそのまま 1 フレームの軌道として渡す
   （`runner/snapshot_run.py`）。
3. **2 形を受ける。** `LIGAND_SDF`（配位子は入力 PDB の外）と `LIGAND_CHAINS`
   （配位子は中の鎖）。違うのは**部位の基準・配位子を足すか・アンカー**の 3 か所
   だけで、残りは共通である。

## 重原子は 1 原子も動かさない（オーナー判断）

最小化しないので、出力座標は**入力 PDB が語っている位置そのもの**である。
重ね合わせは恒等変換になり、`frame/` の復元が自明に成立する。結晶構造の衝突や
歪んだ幾何はそのまま結果に出る — それが「この構造が語っていること」である。

## 実測（`spikes/snapshot_topology_check.py`）

クランビン ＋ フェノールで端から端まで確かめた: 入力 327 重原子 → 水素付きで
642 原子、`build_input_frame` が 327 原子すべてに対応、配位子を足して 655 原子、
mdtraj が鎖 `X` を 13 行で書き、**`load_templates` が鎖 `X` を 13 原子で読み戻す**
（SDF の原子数と一致）。この往復が全体の前提なので、頭部の最後でも毎回確かめる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..analysis.burial import ligand_atoms_in_range, receptor_burial_a2
from ..config.schema import Config
from ..errors import ErrorCode, KagigataError
from ..files import atomic_write_json, read_json
from ..frame.inputframe import build_input_frame
from ..frame.subset import SUBSET_ATOMS_JSON, write_frame_pdb
from ..inputs.ligand_file import PosedLigand, read_posed_ligand
from ..inputs.rows import SnapshotRow
from ..io.versions import ANALYSIS_VERSION, PREP_CONDITIONING_VERSION
from ..prep.chains import chain_atom_indices, receptor_chains_of, resolve_complex_chains
from ..prep.ligand_topology import ANCHOR_NPY, add_ligand, save_ligand_sdf
from ..prep.snapshot_reuse import (
    FRAME_PDB,
    POSE_INDEX,
    REPLICA_INDEX,
    check_snapshot_reusable,
    snapshot_selection,
)
from ..prep.store import META_JSON, POSITIONS_NPY, SYSTEM_DIRNAME, TOPOLOGY_PDB
from ..prep.system import prepare_protein
from ..seeds import seed_for
from ..specs import LIGAND_CHAIN_ID, LIGAND_RESNAME, LigandSpec, PoseSpec

# **番号とトポロジの名前は `prep/snapshot_reuse` が持つ。**
# 再開の門があれを使い、`stages/*` は互いを import できないので、下の層に置いて
# ある。ここから再公開するのは、既存の import 元（`runner/snapshot_run` など）を
# 壊さないためである。
#
# `POSE_INDEX` は 0（投入した構造そのものしかない）、`REPLICA_INDEX` は 0
# （`MDJob.job_id` と同じ形の run ID を作るために使う）、`FRAME_PDB` は
# 「解析が読むトポロジ」の唯一の名前（これを glob するものが全部動く）。

#: この行が MD ジョブではないことを残す。**`job.json` という名前にしない** —
#: `status` が `rep_*/job.json` を glob するので、MD ジョブとして数えられてしまう。
SNAPSHOT_JSON = "snapshot.json"


class SnapshotPrepError(KagigataError):
    """スナップショットの構造を準備できない。"""


def pose_dir_of(row_dir: Path) -> Path:
    """この行のポーズのディレクトリ。**MD 経路と同じ配置を使う。**

    逸脱しないのは、`report --viewer` が `md/pose_*/system/ligand.sdf` と
    `md/pose_*/pose.json` を glob し、`runner/restore.py` が
    `frame_dir/anchor_positions.npy` と `system_dir/ligand.sdf` を読むためである。
    同じ場所に置けば**あれらが無変更で動く**。
    """
    return row_dir / "md" / f"pose_{POSE_INDEX}"


def run_id_of(row_id: str) -> str:
    """run の ID。`MDJob.job_id` と同じ形にする。

    `frames_coverage.json` の鍵も `frames.parquet` の `run_id` もこれになるので、
    ほかの run と同じ見た目になり、再出力の経路が分岐しない。
    """
    return f"{row_id}/pose_{POSE_INDEX}/rep_{REPLICA_INDEX}"


def prepare_snapshot(
    row: SnapshotRow, config: Config, pose_dir: str | Path, *, reuse: bool = True
) -> PoseSpec:
    """投入した構造 1 つを解析に渡せる形にして `PoseSpec` を返す。"""
    pose_root = Path(pose_dir)
    system_dir = pose_root / SYSTEM_DIRNAME
    rep_dir = pose_root / f"rep_{REPLICA_INDEX}"
    system_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    posed = _posed_ligand(row)

    if reuse:
        stored = _reusable(row, posed, config, system_dir, rep_dir)
        if stored is not None:
            return stored

    # **これから書くので、古い完了記録をここで無効にする**（レビュー指摘 10 巡目 [P2]）。
    #
    # 作り直しの途中で中断すると、**新しい参照（`frame.json`）と古い完了記録
    # （`system.json` の版）が混ざった出力**が残る。次の再開は版を見て
    # `prep_snapshot_reuse` を選び、終了コード 0 で**更新後の入力ハッシュを来歴に
    # 載せながら旧座標の結果**を出した（実測: 3INS の B:Leu6 が 158.34°・厳格 1・
    # 順位 3 で検索点に入る。同じ入力の新規実行は 139.65°・厳格 0・順位 7）。
    #
    # 9 巡目に「版は最後に書く」ことにしたが、**作り直しでは古い版がそのまま
    # 残る**ので足りなかった。書き始める前に落としておけば、どこで中断しても
    # 「未完了」として読める。
    _invalidate_conditioning(system_dir)

    # **調製の種を固定する**（レビュー指摘 [P1]）。OpenMM の水素付加は乱数で
    # 初期配置を決めるので、固定しないと**同じ入力から違う構造が出る**
    # （実測で検出が 32 / 32 / 31 行になり、4 点クエリの 1 点が Donor と
    # Hydrophobe のあいだで変わった）。1 つの `--seed` から決定的に導出し、
    # 使った値は `prep_info["hydrogen_seed"]` と来歴に残る。
    #
    # **プラットフォームも CPU に固定する**（レビュー指摘 [P2]）。水素付加は
    # 最小化のために `Context` を作り、未指定だと OpenMM がいちばん速いもの
    # （CUDA があれば CUDA）を選ぶ。`gpu_uuids=[]` と報告する run が GPU を
    # 使ってはいけない。
    prep_seed = seed_for(config.seed, row.row_id, POSE_INDEX, REPLICA_INDEX, stage="prep_snapshot")
    topology, positions, prep_info = prepare_protein(
        row.pdb_path,
        config,
        site_chains=row.ligand_chains,
        site_points=() if posed is None else (_centroid(posed),),
        cofactor_resnames=row.cofactor_resnames,
        seed=prep_seed,
        force_cpu=True,
        # **平面の N–H の向きを化学で決める**（レビュー指摘 5 巡目 [P1]）。
        # この経路は最小化しないので、補った水素は PDBFixer が置いたままになり、
        # 既知の水素結合が検出下限を割ることがある（実測: MDM2–p53 の
        # Trp23 NH → Leu54 O が 101.11°。環平面の外角二等分線に置くと 149.98°）。
        # MD には当てない — あちらは最小化と平衡化で落ち着く。
        align_planar_nh=True,
    )

    # **配位子を足す前に原子対応を取る**（`prep_ppi` と同じ順）。受容体の重原子は
    # ほぼ 100% 対応するので、ここで落ちたら本当に鎖の指定か入力が違う。
    frame = build_input_frame(topology, row.pdb_path, cofactor_resnames=row.cofactor_resnames)

    if posed is None:
        ligand_chains, receptor_chains = resolve_complex_chains(
            topology, row.ligand_chains, row.receptor_chains
        )
        ligand_indices = chain_atom_indices(topology, ligand_chains)
        anchor: np.ndarray | None = None
    else:
        ligand_chains = (LIGAND_CHAIN_ID,)
        receptor_chains = receptor_chains_of(
            row.receptor_chains, topology, ligand_chain_id=LIGAND_CHAIN_ID
        )
        topology, positions = add_ligand(topology, positions, posed.molecule)
        ligand_indices = _ligand_residue_indices(topology, row.row_id)
        anchor = posed.heavy_coordinates
        save_ligand_sdf(posed.molecule, system_dir)
        np.save(system_dir / ANCHOR_NPY, np.asarray(anchor, dtype=float))

    # **合成後のトポロジで対応を取り直す。** `n_topology_atoms` を合わせないと
    # 参照座標の長さが合わない。低分子では配位子原子が未対応（参照で NaN）になり、
    # **だからアンカーが要る**（PPI ではリガンド鎖も対応するのでこの穴が無い）。
    frame = build_input_frame(
        topology,
        row.pdb_path,
        sha256=frame.input_pdb_sha256,
        cofactor_resnames=row.cofactor_resnames,
        original_atom_count=frame.n_topology_atoms,
    )
    frame.save(system_dir)

    # **埋没度は `LIGAND_RESID_RANGE` を当てた配位子で測る。**
    #
    # `ligand_indices` は鎖の全原子である（MD の部分集合選択・PBC・剛体核が
    # その意味で使うので、MD 経路と同じ規約を崩さない）。一方、解析が配位子と
    # 見なすのは範囲内の残基だけなので（`analysis/grouping`）、鎖の全原子で
    # 面積を測ると**利用者が外した残基が覆った分まで配位子の功績になる**
    # （実測で A:13 が 110.87 Å²、範囲を当てると 38.93 Å²）。
    #
    # 範囲外の鎖の原子は受容体側に残る。単離状態にも複合体状態にも在るので、
    # 差には現れず、遮蔽だけが正しく効く。
    burial = receptor_burial_a2(
        topology,
        positions,
        ligand_atoms_in_range(topology, ligand_indices, row.ligand_resid_range),
    )
    meta = _write_structure(
        system_dir,
        topology,
        positions,
        prep_info=prep_info,
        ligand_indices=ligand_indices,
        posed=posed,
        row=row,
        receptor_chains=receptor_chains,
        ligand_chains=ligand_chains,
        burial=burial,
    )
    _write_frame(rep_dir, topology, positions, row_id=row.row_id)
    _verify_readable(rep_dir / FRAME_PDB, posed, receptor_chains, ligand_chains, row.row_id)
    # **全部書いて読めたあとに整形の版を確定する**（レビュー指摘 9 巡目 [P2]）。
    #
    # 版を `system.json` と一緒に書いていたので、**解析用 PDB を書く前に中断すると
    # 版だけが新しくなった**。そこから再開すると再利用の門を通って
    # `prep_snapshot_reuse` になり、終了コード 0 で `pose.json` にも新しい版が
    # 載り、`analyze --reanalyze` まで旧座標の結果を成功として出した（実測:
    # 3INS の B:Leu6 が 160.41°・順位 3、5-HT1B のフレーム 230 が 106 行で
    # Val201 の H 結合が検索点から欠落）。
    #
    # **版は「この構造は完成している」という主張**なので、完成してから書く。
    # 途中で中断した出力は版を持たないので、次の再開が作り直す。
    meta = _finalise_conditioning(system_dir, meta)

    jsonio.progress(
        "prep_snapshot_done",
        row=row.row_id,
        shape="chains" if posed is None else "posed_ligand",
        n_atoms=topology.getNumAtoms(),
        n_ligand_atoms=len(ligand_indices),
    )
    return _pose_for(
        row,
        receptor_chains,
        ligand_chains,
        system_dir,
        frame,
        posed,
        meta,
        anchor,
        prep_seed=prep_seed,
    )


def _posed_ligand(row: SnapshotRow) -> PosedLigand | None:
    """低分子の形なら SDF を読む。PPI の形なら `None`。

    **検証と同じ関数を使う**（`inputs/ligand_file.py`）。別々に読むと、検証が
    通した入力で頭部が落ちる。
    """
    if row.ligand_sdf is None:
        return None
    try:
        return read_posed_ligand(row.ligand_sdf)
    except KagigataError as error:
        raise SnapshotPrepError(
            error.code,
            f"{row.row_id}: {error.message}",
            error.hint,
            locus={"row": row.row_id},
        ) from error


def _centroid(posed: PosedLigand) -> tuple[float, float, float]:
    """配位子の重原子の重心。切断端をキャップにするかの基準に使う。"""
    centre = posed.heavy_coordinates.mean(axis=0)
    return (float(centre[0]), float(centre[1]), float(centre[2]))


def _ligand_residue_indices(topology: Any, row_id: str) -> np.ndarray:
    """足した配位子の原子番号。残基名で引く。"""
    indices = np.array(
        [
            atom.index
            for atom in topology.atoms()
            if str(atom.residue.name).strip().upper() == LIGAND_RESNAME
        ],
        dtype=int,
    )
    if len(indices) == 0:
        raise SnapshotPrepError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"{row_id}: 合成したトポロジに配位子（残基 {LIGAND_RESNAME}）が無い",
            "配位子のトポロジ結合に失敗している。--debug で再実行して報告すること",
            locus={"row": row_id},
        )
    return indices


def _write_structure(
    system_dir: Path,
    topology: Any,
    positions: Any,
    *,
    prep_info: dict[str, Any],
    ligand_indices: np.ndarray,
    posed: PosedLigand | None,
    row: SnapshotRow,
    receptor_chains: tuple[str, ...],
    ligand_chains: tuple[str, ...],
    burial: dict[str, float],
) -> dict[str, Any]:
    """構造と記録を置く。**`prep/store.save_built` は使えない。**

    あちらは OpenMM の `System` を `system.xml.gz` に書き、`load_built` は
    それが無いディレクトリを拒否する。スナップショットには系が無い。
    ただし `analyse_and_export` は `system.json` を**生のファイル名で**読んで
    `preparation` の来歴を作るので、同じ `{"prep": …}` の形で書けばそこは働く。
    """
    from ..frame.subset import _nanometres

    coordinates = _nanometres(positions)
    write_frame_pdb(system_dir / TOPOLOGY_PDB, topology, coordinates)
    np.save(system_dir / POSITIONS_NPY, coordinates)

    meta: dict[str, Any] = {
        "n_atoms": int(topology.getNumAtoms()),
        "has_membrane": False,
        "ligand_indices": [int(index) for index in ligand_indices],
        "prep": prep_info,
        "snapshot": {
            "shape": "chains" if posed is None else "posed_ligand",
            "selection": snapshot_selection(row),
            # **鎖を残す。** 再利用のときに `pose.json`（パイプラインが後で書く）に
            # 頼らず、この記録だけから `PoseSpec` を組み直せるようにする。
            "receptor_chains": list(receptor_chains),
            "ligand_chains": list(ligand_chains),
            # **リガンドが覆った受容体残基の面積（Å²）。** 幾何スコアの項に使う。
            # ここで計算するのは、トポロジと座標とリガンドの原子番号が揃っている
            # 唯一の場所だからである（解析は部分集合しか持たない）。
            "receptor_burial_a2": burial,
            # **測った版を残す。** 埋没度は解析の入力なので、過程が変わったら
            # 保存した値はもう現在の定義のものではない（レビュー指摘 2 巡目 [P1]:
            # PR の途中版で作った構造を最新版で再開すると、**解析版 44 の CSV に
            # 版 42 の面積が残っていた** — A:13 が 108.60 Å²・スコア 0.576792 で、
            # 範囲を当てた正しい値は 37.4539 Å²・0.554514）。
            #
            # 版が違えば使い回さない（家の規則「確認できないので使い回さない」）。
            # 構造の作り直しは数秒なので、速さより測定の筋を採る。
            "burial_analysis_version": ANALYSIS_VERSION,
            # **整形の仕方が変わったことを残す。** 平面の N–H の向きを化学で
            # 決めるようにしたので、それより前に作った構造は**古い水素の向き**を
            # 持っている（レビュー指摘 5 巡目 [P1]: MDM2 の既知のドナーが
            # 101.11° で検出下限を割っていた）。使い回すと、新しい版の成果物に
            # 古い向きの構造から出た結果が載る。埋没度の版と同じ扱いにする。
            "planar_nh_aligned": True,
            # **調製の種を構造の隣に残す。** 再利用のときにこれを引き継ぐので、
            # 2 回目の `PoseSpec` も 1 回目と同じ種を名乗る。
            "hydrogen_seed": prep_info.get("hydrogen_seed"),
            "n_frames": 1,
            "solvated": False,
            "minimised": False,
            "forcefield": None,
            "ligand": None if posed is None else posed.record,
            "ligand_sdf": None if row.ligand_sdf is None else str(row.ligand_sdf),
            "note": (
                "水素付加だけ。重原子は 1 原子も動かしていない。溶媒も力場も箱も無く、"
                "MD も最小化も走っていない"
            ),
        },
    }
    atomic_write_json(system_dir / META_JSON, meta)
    return meta


def _invalidate_conditioning(system_dir: Path) -> None:
    """古い完了記録を無効にする。**書き始める前に呼ぶ。**

    版は「この構造は完成している」という主張なので、作り直しに入る時点で嘘になる。
    落とさないと、途中で中断した出力が**新しい参照と古い版**を同時に持ち、次の
    再開がそれを完成品として使い回す（レビュー指摘 10 巡目 [P2]）。

    記録そのものは消さない（鎖・配位子・埋没度は診断に使える）。**版だけを落とす** —
    再利用の門が見るのはそれである。
    """
    path = system_dir / META_JSON
    if not path.is_file():
        return
    try:
        meta = read_json(path)
    except (OSError, ValueError):
        return
    snapshot = meta.get("snapshot")
    if not isinstance(snapshot, dict) or "conditioning_version" not in snapshot:
        return
    snapshot.pop("conditioning_version")
    atomic_write_json(path, meta)


def _finalise_conditioning(system_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """整形の版を記録に書き足す。**解析用 PDB を書いて読めたあとに呼ぶ。**

    版は「この構造は完成している」という主張である。`system.json` と一緒に
    書いていたときは、**解析用 PDB を書く前に中断すると版だけが新しくなり**、
    次の再開が旧座標の構造を「現行」として使い回した（レビュー指摘 9 巡目 [P2]）。

    書き足す順序が、そのまま「どこまで終わったか」になる。
    """
    updated = dict(meta)
    snapshot = dict(updated.get("snapshot") or {})
    snapshot["conditioning_version"] = PREP_CONDITIONING_VERSION
    updated["snapshot"] = snapshot
    atomic_write_json(system_dir / META_JSON, updated)
    return updated


def _write_frame(rep_dir: Path, topology: Any, positions: Any, *, row_id: str) -> None:
    """解析が読むトポロジ PDB と原子の対応表を置く。

    **同じディレクトリに置くこと。** `analyze.run_job_dir` が
    `Path(inputs.topology).parent` を返し、`fill_identities_from_prep` と
    `_frame_for_subset` がそこの `subset_atoms.json` を読む。
    """
    from ..frame.subset import _nanometres, _write_subset_atoms

    coordinates = _nanometres(positions)
    subset = np.arange(topology.getNumAtoms(), dtype=int)
    write_frame_pdb(rep_dir / FRAME_PDB, topology, coordinates, subset)
    _write_subset_atoms(rep_dir / SUBSET_ATOMS_JSON, subset, topology)
    atomic_write_json(
        rep_dir / SNAPSHOT_JSON,
        {
            "kind": "snapshot",
            "row_id": row_id,
            "n_atoms": int(topology.getNumAtoms()),
            "n_frames": 1,
            "note": "MD ジョブではない。job.json を置かないのは status が glob するため",
        },
    )


def _verify_readable(
    frame_pdb: Path,
    posed: PosedLigand | None,
    receptor_chains: tuple[str, ...],
    ligand_chains: tuple[str, ...],
    row_id: str,
) -> None:
    """**解析がこの PDB を読み戻せることを、頭部で確かめる。**

    防御的な余分ではない。`analyze._with_known_chemistry` は原子数の不一致で
    **`analysis/` の奥から素の `ValueError`** を投げるので、ここで名前を付けて
    落とさないと、頭部の誤りが解析の失敗として現れる。
    """
    from ..analysis.molecules import load_templates

    try:
        templates = load_templates(frame_pdb)
    except Exception as error:  # pragma: no cover - 読めない形は実測で出ていない
        raise SnapshotPrepError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"{row_id}: 書いたトポロジ {frame_pdb.name} を解析が読めない（{error}）",
            "--debug で再実行して報告すること",
            locus={"row": row_id},
        ) from error

    by_chain = dict(getattr(templates, "by_chain", {}) or {})
    missing = [chain for chain in (*receptor_chains, *ligand_chains) if chain not in by_chain]
    if missing:
        raise SnapshotPrepError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"{row_id}: 書いたトポロジに鎖 {', '.join(missing)} のテンプレートが無い"
            f"（ある鎖: {', '.join(sorted(by_chain)) or 'なし'}）",
            "鎖の指定を確かめること。解析は鎖で分子を切り出すので、無い鎖からは"
            "相互作用が 1 件も出ない",
            locus={"row": row_id},
        )

    if posed is None:
        return
    template = by_chain[LIGAND_CHAIN_ID]
    # **`or ()` を書かないこと。** `parent_indices` は numpy 配列なので、
    # 真偽を取ると「要素が 2 つ以上ある配列の真理値は曖昧」で落ちる（実測）。
    indices = getattr(template, "parent_indices", None)
    n_template = 0 if indices is None else len(indices)
    n_molecule = int(posed.molecule.GetNumAtoms())
    if n_template != n_molecule:
        raise SnapshotPrepError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"{row_id}: 書いたトポロジの配位子が {n_template} 原子だが、"
            f"SDF は {n_molecule} 原子である",
            "同じ分子から SDF とトポロジを書いているか確かめること（原子の順序が下流の契約である）",
            locus={"row": row_id},
            details={"topology": n_template, "sdf": n_molecule},
        )


def _reusable(
    row: SnapshotRow,
    posed: PosedLigand | None,
    config: Config,
    system_dir: Path,
    rep_dir: Path,
) -> PoseSpec | None:
    """保存済みの構造が使えるならその `PoseSpec`。無い・足りないなら `None`。

    判定は `check_snapshot_reusable` に持たせてある（CLI が設定を書く前にも
    同じ門を通すため）。ここは**通ったあとに `PoseSpec` を組む**だけ。

    記録から組み直すのは `pose.json` に依存しないため — あれは `head_poses` が
    返した**あとで**パイプラインが書くので、頭部がそれを前提にすると
    「書かれる前の状態」で動かなくなる。
    """
    from ..frame.inputframe import InputFrame

    meta = check_snapshot_reusable(row, posed, config, system_dir, rep_dir)
    if meta is None:
        return None
    stored = dict(meta.get("snapshot") or {})
    frame = InputFrame.load(system_dir)
    shape = "chains" if posed is None else "posed_ligand"

    jsonio.progress("prep_snapshot_reuse", row=row.row_id, shape=shape)
    return _pose_for(
        row,
        tuple(stored.get("receptor_chains") or ()),
        tuple(stored.get("ligand_chains") or ()),
        system_dir,
        frame,
        posed,
        meta,
        None if posed is None else posed.heavy_coordinates,
        prep_seed=stored.get("hydrogen_seed"),
    )


def _pose_for(
    row: SnapshotRow,
    receptor_chains: tuple[str, ...],
    ligand_chains: tuple[str, ...],
    system_dir: Path,
    frame: Any,
    posed: PosedLigand | None,
    meta: dict[str, Any],
    anchor: np.ndarray | None,
    prep_seed: int | None = None,
) -> PoseSpec:
    """`PoseSpec`。**`LigandSpec.kind` は既存の 2 値のまま**（新しい種別を作らない）。

    `is_protein` が `False` であることが `runner/restore.py` と `pose_qc` の分岐を
    駆動しているので、`small_molecule` / `chain` の意味を変えずに乗る。
    """
    return PoseSpec(
        row_id=row.row_id,
        pose_index=POSE_INDEX,
        receptor_chains=receptor_chains,
        ligand=LigandSpec(
            kind="chain" if posed is None else "small_molecule",
            chains=ligand_chains,
            resid_range=row.ligand_resid_range,
            net_charge=None if posed is None else int(posed.record["net_charge"]),
            smiles="" if posed is None else str(posed.record["canonical_smiles"]),
        ),
        system_dir=system_dir,
        frame_dir=system_dir,
        provenance={
            "source": "input_snapshot",
            "input_pdb": str(row.pdb_path),
            "input_pdb_sha256": frame.input_pdb_sha256,
            "ligand_sdf": None if row.ligand_sdf is None else str(row.ligand_sdf),
            "ligand": None if posed is None else posed.record,
            "receptor_chains": list(receptor_chains),
            "ligand_chains": list(ligand_chains),
            "ligand_resid_range": row.ligand_resid_range,
            "atom_mapping": frame.provenance,
            "anchor_from": None if anchor is None else "input_sdf",
            # **調製の種。** これと入力 PDB の sha256 が同じなら、別のプロセスでも
            # 同じ構造が出る（実測で差 0.0 nm）。
            "hydrogen_seed": prep_seed,
            "n_anchor_atoms": 0 if anchor is None else len(anchor),
            "system": meta,
            "note": (
                "snapshot はポーズが入力そのもので、探索もスコアも MD も無い。"
                "水素付加だけで、重原子は 1 原子も動かしていない"
            ),
        },
    )


__all__ = [
    "FRAME_PDB",
    "POSE_INDEX",
    "REPLICA_INDEX",
    "SNAPSHOT_JSON",
    "SnapshotPrepError",
    "pose_dir_of",
    "prepare_snapshot",
    "receptor_burial_a2",
    "run_id_of",
]
