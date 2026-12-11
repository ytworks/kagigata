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
from ..config.schema import Config
from ..errors import ErrorCode, KagigataError
from ..files import atomic_write_json, read_json
from ..frame.inputframe import build_input_frame
from ..frame.subset import SUBSET_ATOMS_JSON, write_frame_pdb
from ..inputs.ligand_file import PosedLigand, read_posed_ligand
from ..inputs.rows import SnapshotRow
from ..prep.chains import chain_atom_indices, receptor_chains_of, resolve_complex_chains
from ..prep.ligand_topology import ANCHOR_NPY, add_ligand, save_ligand_sdf
from ..prep.store import META_JSON, POSITIONS_NPY, SYSTEM_DIRNAME, TOPOLOGY_PDB
from ..prep.system import prepare_protein
from ..seeds import seed_for
from ..specs import LIGAND_CHAIN_ID, LIGAND_RESNAME, LigandSpec, PoseSpec

#: スナップショットはポーズが 1 種類しかない（投入した構造そのもの）。
POSE_INDEX = 0

#: レプリカも 1 つしかない。`MDJob.job_id` と同じ形の run ID を作るために使う。
REPLICA_INDEX = 0

#: 解析が読むトポロジの名前。**部分集合ではないが同じ名前にする。**
#: 「解析が読むトポロジ」の名前を 1 つに保つと、これを glob するものが全部動く。
FRAME_PDB = "subset_topology.pdb"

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
    )

    # **配位子を足す前に原子対応を取る**（`prep_ppi` と同じ順）。受容体の重原子は
    # ほぼ 100% 対応するので、ここで落ちたら本当に鎖の指定か入力が違う。
    frame = build_input_frame(topology, row.pdb_path)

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
    frame = build_input_frame(topology, row.pdb_path, sha256=frame.input_pdb_sha256)
    frame.save(system_dir)

    burial = receptor_burial_a2(topology, positions, ligand_indices)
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
        if covered <= 0.0:
            continue
        residue = residues[complex_index]
        key = residue_key(
            str(getattr(residue.chain, "chain_id", "") or "A").strip() or "A",
            int(residue.resSeq),
            str(getattr(residue, "insertionCode", "") or "").strip(),
        )
        # mdtraj は nm^2 を返す。出力の単位は Å^2。
        out[key] = round(covered * 100.0, 4)
    return out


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
            # **鎖を残す。** 再利用のときに `pose.json`（パイプラインが後で書く）に
            # 頼らず、この記録だけから `PoseSpec` を組み直せるようにする。
            "receptor_chains": list(receptor_chains),
            "ligand_chains": list(ligand_chains),
            # **リガンドが覆った受容体残基の面積（Å²）。** 幾何スコアの項に使う。
            # ここで計算するのは、トポロジと座標とリガンドの原子番号が揃っている
            # 唯一の場所だからである（解析は部分集合しか持たない）。
            "receptor_burial_a2": burial,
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
    **条件が違うなら拒否する**（黙って作り直さない）。

    **重い処理の前に判定する。** 照合するのは入力 PDB の内容、整形条件、形、そして
    低分子の形では **SDF の sha256 と canonical SMILES**（あのファイルが化学と
    ポーズの両方を決めるので、差し替わったら別の計算である）。

    記録から組み直すのは `pose.json` に依存しないため — あれは `head_poses` が
    返した**あとで**パイプラインが書くので、頭部がそれを前提にすると
    「書かれる前の状態」で動かなくなる。
    """
    from ..frame.inputframe import FRAME_JSON, InputFrame
    from ..prep.reference import (
        ReferenceChanged,
        check_reference_unchanged,
        check_snapshot_conditions_unchanged,
    )

    needed = (system_dir / META_JSON, system_dir / FRAME_JSON, rep_dir / FRAME_PDB)
    if not all(path.exists() for path in needed):
        return None
    try:
        meta = read_json(system_dir / META_JSON)
    except (OSError, ValueError):
        return None
    stored = dict(meta.get("snapshot") or {})
    if not stored.get("ligand_chains") and not stored.get("receptor_chains"):
        # この仕組みより前の記録（鎖を残していない）。確認できないので使い回さない。
        return None

    frame = InputFrame.load(system_dir)
    check_reference_unchanged(frame, row.pdb_path, row_id=row.row_id, what="保存した構造")
    check_snapshot_conditions_unchanged(meta, config, row_id=row.row_id)

    shape = "chains" if posed is None else "posed_ligand"
    if stored.get("shape") != shape:
        raise ReferenceChanged(
            ErrorCode.MANIFEST_MISMATCH,
            f"{row.row_id}: 保存した構造は {stored.get('shape')!r} の形で作られているが、"
            f"いまの入力は {shape!r} の形である",
            "同じ形の列を渡すか、別の出力先を指定するか、`--no-resume` で作り直すこと",
            locus={"row": row.row_id},
        )

    if posed is not None:
        stored_ligand = dict(stored.get("ligand") or {})
        for key, label in (("sha256", "SDF の内容"), ("canonical_smiles", "配位子の化学")):
            was, now = stored_ligand.get(key), posed.record.get(key)
            if was is not None and was != now:
                raise ReferenceChanged(
                    ErrorCode.MANIFEST_MISMATCH,
                    f"{row.row_id}: 保存した構造と {label} が違う（保存 {was!r} / いま {now!r}）",
                    "同じ SDF を渡すか、別の出力先を指定するか、`--no-resume` で作り直すこと",
                    locus={"row": row.row_id},
                    details={"field": key, "stored": was, "requested": now},
                )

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
