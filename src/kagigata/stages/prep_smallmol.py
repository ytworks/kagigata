"""低分子経路の頭部。SMILES とボックスから `PoseSpec` を `top_n` 個出す。

    prep_receptor → prep_ligand → dock → select_poses → build_systems

PPI の頭部（`prep_ppi.py`）と**同じ型を返す**ので、ここから下の尾部は
どちらが走ったか知らない（`specs.py`）。

## PPI と違うところが 3 つある

1. **ポーズを探索する。** `top_n` 個を 2.0 Å RMSD のクラスタ代表から採る
   （`engines/poses.py`）。
2. **配位子が入力 PDB に無い。** SMILES から作るので、剛直コアのアンカーには
   **ドッキングのポーズの座標**を渡す（`frame/rigidcore.py` の
   `anchor_positions`）。ドッキングは溶媒化前の座標で起きるので、ポーズは
   入力 PDB の座標系にある。
3. **配位子の力場を割り当てる。** `prep.ligand_forcefield` が選ぶ（OpenFF か GAFF2。
   版はコードで固定）。**電荷はどちらも AM1-BCC**（AmberTools の `sqm`）。
   **指定した力場で作れなければ落ちる** — 黙ってもう一方に落ちない。落ちた系を
   正しい名前で記録できないと、系の再利用照合が嘘の値で通る。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, KagigataError
from ..inputs.rows import SmallMoleculeRow
from ..prep.store import SYSTEM_DIRNAME
from ..specs import LigandSpec, PoseSpec

#: 配位子の鎖 ID。**受容体と衝突しない値にする。** 解析は鎖で切り出すので、
#: 受容体のどれかと同じだと配位子が受容体に混ざる。
LIGAND_CHAIN_ID = "X"

#: 配位子の残基名。
LIGAND_RESNAME = "LIG"


class SmallMoleculePrepError(KagigataError):
    """低分子の頭部で止まった。"""


def _site_points(row: SmallMoleculeRow) -> tuple[tuple[float, float, float], ...]:
    """鎖の切断端を中性キャップにするかの判定に使う部位の基準。

    低分子では配位子が入力 PDB に無いので、ドッキングボックスの中心を使う。

    **`prepare_protein` を呼ぶ入口が 2 つある**（`prepare_poses` と
    `build_pose_system`）。片方だけに渡すとトポロジが黙って違うものになるので、
    基準は 1 か所で決めて両方から引く。
    """
    return (row.box.center,)


def prepare_poses(row: SmallMoleculeRow, config: Config, pose_root: str | Path) -> list[PoseSpec]:
    """1 行から `PoseSpec` を `top_n` 個まで作る。

    `pose_root` の下に `pose_<n>/system/` を作って系と原子対応を置く。
    既に置かれていれば作り直さない（溶媒配置が変わってはいけない）。
    """
    from ..engines.poses import select_poses
    from ..engines.vina_engine import dock_ligands
    from ..prep.ligand import prepare_ligand_pdbqt
    from ..prep.receptor import prepare_receptor_pdbqt
    from ..prep.system import prepare_protein
    from ..seeds import seed_for

    pose_root = Path(pose_root)
    seed = seed_for(config.seed, row.row_id, 0, 0, stage="dock")

    topology, positions, prep_info = prepare_protein(
        row.pdb_path,
        config,
        site_points=_site_points(row),
        cofactor_resnames=row.cofactor_resnames,
    )
    receptor_pdbqt, receptor_info = prepare_receptor_pdbqt(topology, positions, config)

    # 受容体の PDBQT はファイルで渡す（Vina の `set_receptor` がパスを取る）。
    pose_root.mkdir(parents=True, exist_ok=True)
    receptor_path = pose_root / "receptor.pdbqt"
    receptor_path.write_text(receptor_pdbqt, encoding="utf-8")

    ligand_pdbqt, ligand_molecule, ligand_info = prepare_ligand_pdbqt(row.smiles, config, seed=seed)

    centre = row.box.center
    size = row.box.size
    results = dock_ligands(
        receptor_path, centre, size, [(row.row_id, ligand_pdbqt)], config, seed=seed
    )
    docked = results[0]
    # **行単位の `N_POSES` を効かせる。** `runner/plan.py` の見積りは
    # `row.n_poses or top_n` を読むので、ここで全体設定だけを見ると
    # 計画と実行が食い違う（レビュー指摘 [P2]）。
    selected = select_poses(docked.poses, config, top_n=row.n_poses or config.docking.top_n)
    if not selected:
        raise SmallMoleculePrepError(
            ErrorCode.NO_STABLE_POSE,
            f"{row.row_id}: 採用できるポーズが無い",
            "ボックスが結合部位を含んでいるか確かめること",
        )

    specs: list[PoseSpec] = []
    # **電荷はポーズ間で使い回す**（レビュー指摘 [P2]）。空の辞書を全ポーズに渡す。
    charge_cache: dict[str, Any] = {}
    for pose in selected:
        specs.append(
            _build_pose(
                row,
                config,
                pose_root / f"pose_{pose.pose_index}" / SYSTEM_DIRNAME,
                pose=pose,
                ligand_molecule=ligand_molecule,
                ligand_info=ligand_info,
                receptor_info=receptor_info,
                prep_info=prep_info,
                docking_provenance=docked.provenance,
                charge_cache=charge_cache,
            )
        )
    return specs


def _build_pose(
    row: SmallMoleculeRow,
    config: Config,
    system_dir: Path,
    *,
    pose: Any,
    ligand_molecule: Any,
    ligand_info: dict[str, Any],
    receptor_info: dict[str, Any],
    prep_info: dict[str, Any],
    docking_provenance: dict[str, Any],
    charge_cache: dict[str, Any] | None = None,
) -> PoseSpec:
    """1 ポーズぶんの系を組んで置き、`PoseSpec` を返す。

    `charge_cache` はポーズ間で AM1-BCC の結果を共有する辞書（`prepare_poses` が
    1 つ作って全ポーズに渡す）。
    """
    from ..engines.backend import get_backend
    from ..engines.poses import pose_coordinates, pose_to_rdkit
    from ..files import read_json
    from ..frame.inputframe import FRAME_JSON, InputFrame, build_input_frame
    from ..prep.ligandff import ligand_tempdir
    from ..prep.reference import (
        check_prep_conditions_unchanged,
        check_reference_unchanged,
    )
    from ..prep.store import META_JSON, save_built
    from ..prep.system import build_system, prepare_protein

    # アンカーはポケットの位置を示すだけなので PDBQT の座標で足りる。
    anchor = pose_coordinates(pose.pose.pdbqt)
    # **鎖は調製後の構造から決める。** 再開の経路でも同じ答えが要るので、
    # 系を読み直すより軽い `prepare_protein` のトポロジで決める。
    receptor_topology, receptor_positions, prep_again = prepare_protein(
        row.pdb_path,
        config,
        site_points=_site_points(row),
        cofactor_resnames=row.cofactor_resnames,
    )
    receptor_chains = _receptor_chains(row, receptor_topology)

    if (system_dir / META_JSON).exists() and (system_dir / FRAME_JSON).exists():
        frame = InputFrame.load(system_dir)
        # **参照構造が変わっていたら使い回さない**（レビュー指摘 [P1]）。
        check_reference_unchanged(
            frame, row.pdb_path, row_id=row.row_id, what="保存した系と原子対応"
        )
        # **調製条件も照合する**（PPI と同じ理由。レビュー指摘 [P1]）。
        stored_meta = read_json(system_dir / META_JSON) if (system_dir / META_JSON).exists() else {}
        # 保存した辞書をそのまま渡す（階層を崩さない。PPI と同じ理由）。
        check_prep_conditions_unchanged(None, config, row_id=row.row_id, meta=stored_meta)
        jsonio.progress(
            "prep_smallmol_reuse", row=row.row_id, pose=pose.pose_index, system_dir=str(system_dir)
        )
        return _spec(
            row,
            pose,
            receptor_chains,
            system_dir,
            frame,
            anchor,
            ligand_info,
            receptor_info,
            prep_info,
            docking_provenance,
        )

    # **系の組み立てには水素まで戻した分子が要る。** PDBQT は重原子＋極性水素しか
    # 持たないので、そのまま使うと力場の割り当てが通らない（実測で
    # 「ポーズの原子数 12 が配位子の重原子数 9 と合わない」で落ちた）。
    posed = pose_to_rdkit(pose.pose.pdbqt)
    if posed is None:
        raise SmallMoleculePrepError(
            ErrorCode.LIGAND_PREPARATION_FAILED,
            f"{row.row_id}: ポーズを RDKit の分子に戻せない（pose {pose.pose_index}）",
            "Meeko の往復が失敗している。--debug で再実行して報告すること",
        )

    topology, positions = receptor_topology, receptor_positions
    # **配位子を受容体のトポロジに足す。** 鎖 ID と残基名を固定するので、
    # 解析が鎖で切り出せる（`analysis/molecules.py` は鎖でテンプレートを作る）。
    combined_topology, combined_positions = _add_ligand(topology, positions, posed)
    frame = build_input_frame(topology, row.pdb_path)

    offmol = _openff_molecule(posed, charge_cache=charge_cache)
    # **一時ファイルを溜めない**（レビュー指摘 [P3]）。GAFF のテンプレート生成は
    # `addSolvent` 中のコールバックで走り、掃除しないディレクトリを残す。
    with ligand_tempdir():
        built = build_system(
            combined_topology,
            combined_positions,
            config,
            get_backend(config.md.backend),
            ligand_molecule=offmol,
        )
    ligand_indices = np.array(
        [
            atom.index
            for atom in built.topology.atoms()
            if str(atom.residue.name).strip().upper() == LIGAND_RESNAME
        ],
        dtype=int,
    )
    if len(ligand_indices) == 0:
        raise SmallMoleculePrepError(
            ErrorCode.SYSTEM_BUILD_FAILED,
            f"{row.row_id}: 組み立てた系に配位子（残基 {LIGAND_RESNAME}）が無い",
            "配位子のトポロジ結合に失敗している。--debug で再実行して報告すること",
        )

    save_built(built, system_dir, ligand_indices=ligand_indices, prep=prep_again)
    # **配位子の化学を SDF で残す。** 解析は部分集合トポロジ（PDB）から分子を
    # 復元するが、**PDB は形式電荷も結合次数も持たない**。`LIG` は残基
    # テンプレートに無いので距離だけの単結合で組まれ、実測でベンザミジンが
    # `NC(N)C1CCCCC1`（電荷なし・芳香性なし・二重結合なし）になった。
    # その状態では `Cationic` / `Aromatic` / `PosIonizable` が原理的に検出されない。
    # 原子の順序は `_add_ligand` が `posed.GetAtoms()` の順に置くので一致する。
    _save_ligand_sdf(posed, system_dir)
    # **ドッキングポーズの座標を入力 PDB の座標系で残す。**
    #
    # 低分子は入力 PDB に存在しないので、残さないと解析でリガンドの参照座標が
    # **全部 NaN** になる。すると `rigid_core_from_reference` の距離条件が外れ、
    # 保存した 10 Å 部分集合の受容体主鎖が全部フィット対象になり、
    # `frame.rigid_core_cutoff_a` を変えても選択が変わらない（レビュー指摘 [P1]）。
    np.save(system_dir / ANCHOR_NPY, np.asarray(anchor, dtype=float))
    frame = build_input_frame(built.topology, row.pdb_path, sha256=frame.input_pdb_sha256)
    frame.save(system_dir)

    jsonio.progress(
        "prep_smallmol_done",
        row=row.row_id,
        pose=pose.pose_index,
        affinity=round(pose.pose.affinity, 3),
        n_atoms=built.n_atoms,
        n_ligand_atoms=len(ligand_indices),
    )
    return _spec(
        row,
        pose,
        receptor_chains,
        system_dir,
        frame,
        anchor,
        ligand_info,
        receptor_info,
        prep_info,
        docking_provenance,
    )


#: ドッキングポーズの座標（入力 PDB の座標系）。剛直コアの選択に要る。
ANCHOR_NPY = "anchor_positions.npy"

#: 配位子の化学を残すファイル名。解析がこれを読む。
LIGAND_SDF = "ligand.sdf"


def _save_ligand_sdf(posed: Any, system_dir: Path) -> Path:
    """ポーズの分子を SDF で置く。**水素と電荷と結合次数を保つ。**"""
    from rdkit import Chem

    path = system_dir / LIGAND_SDF
    temporary = path.with_suffix(".sdf.tmp")
    writer = Chem.SDWriter(str(temporary))
    try:
        writer.write(posed)
    finally:
        writer.close()
    temporary.replace(path)
    return path


def _receptor_chains(row: SmallMoleculeRow, topology: Any) -> tuple[str, ...]:
    """受容体側の鎖。`CHAIN` が空なら**配位子以外の全鎖**。

    空のまま下流に渡してはいけない。解析は鎖で分子を切り出すので、空だと
    受容体側のテンプレートが作れない（実測で、解析のずっと先で
    `'NoneType' object has no attribute 'GetNumAtoms'` になった）。
    """
    present = tuple(dict.fromkeys(str(chain.id or "A").strip() for chain in topology.chains()))
    if row.receptor_chains:
        wanted = tuple(chain.strip() for chain in row.receptor_chains)
        missing = [chain for chain in wanted if chain not in present]
        if missing:
            raise SmallMoleculePrepError(
                ErrorCode.INVALID_CHAINS,
                f"CHAIN の鎖 {', '.join(missing)} が調製後の構造に無い"
                f"（ある鎖: {', '.join(present)}）",
                "入力 PDB の鎖 ID を確かめること",
            )
        return wanted
    receptor = tuple(chain for chain in present if chain != LIGAND_CHAIN_ID)
    if not receptor:
        raise SmallMoleculePrepError(
            ErrorCode.INVALID_CHAINS,
            f"受容体側の鎖が無い（ある鎖: {', '.join(present)}）",
            "入力 PDB にタンパク質の鎖があるか確かめること",
        )
    return receptor


def _spec(
    row: SmallMoleculeRow,
    pose: Any,
    receptor_chains: tuple[str, ...],
    system_dir: Path,
    frame: Any,
    anchor: np.ndarray,
    ligand_info: dict[str, Any],
    receptor_info: dict[str, Any],
    prep_info: dict[str, Any],
    docking_provenance: dict[str, Any],
) -> PoseSpec:
    return PoseSpec(
        row_id=row.row_id,
        pose_index=pose.pose_index,
        receptor_chains=receptor_chains,
        ligand=LigandSpec(
            kind="small_molecule",
            chains=(LIGAND_CHAIN_ID,),
            net_charge=ligand_info.get("net_charge"),
            smiles=row.smiles,
        ),
        system_dir=system_dir,
        frame_dir=system_dir,
        provenance={
            "source": "docking",
            "input_pdb": str(row.pdb_path),
            "input_pdb_sha256": frame.input_pdb_sha256,
            "pose": pose.to_payload(),
            "docking": docking_provenance,
            "ligand": ligand_info,
            "receptor": receptor_info,
            "prep": prep_info,
            "atom_mapping": frame.provenance,
            # **アンカーはポーズの座標である。** 配位子は入力 PDB に無いので、
            # 剛直コアの選択にはこれを渡す（`frame/rigidcore.py`）。
            "anchor_from": "docked_pose",
            "n_anchor_atoms": len(anchor),
            # **ドッキングボックスを残す。** ポーズ品質管理の `qc.box_margin_a`
            # はこれが無いと検査できない（設定にあるのに効かない状態だった。
            # レビュー指摘 [P1]）。`pose.json` に入るので再解析でも効く。
            "box_center": list(row.box.center),
            "box_size": list(row.box.size),
        },
    )


def _add_ligand(topology: Any, positions: Any, posed: Any) -> tuple[Any, Any]:
    """受容体のトポロジに配位子を 1 残基として足す。

    `posed` は **水素まで戻したポーズの分子**（`engines/poses.pose_to_rdkit`）。
    PDBQT の座標をそのまま使うと水素が欠け、力場の割り当てが通らない
    （実測で「ポーズの原子数 12 が配位子の重原子数 9 と合わない」で落ちた）。

    **鎖 ID と残基名を固定する**（`LIGAND_CHAIN_ID` / `LIGAND_RESNAME`）。解析は
    鎖で分子を切り出すので、ここが受容体の鎖と衝突すると配位子が受容体に混ざる。
    """
    from openmm import Vec3, app, unit

    conformer = posed.GetConformer()
    modeller = app.Modeller(topology, positions)
    ligand_topology = app.Topology()
    chain = ligand_topology.addChain(LIGAND_CHAIN_ID)
    residue = ligand_topology.addResidue(LIGAND_RESNAME, chain)
    for index, atom in enumerate(posed.GetAtoms()):
        element = app.Element.getByAtomicNumber(atom.GetAtomicNum())
        ligand_topology.addAtom(f"{atom.GetSymbol()}{index + 1}", element, residue)
    ligand_atoms = list(ligand_topology.atoms())
    for bond in posed.GetBonds():
        ligand_topology.addBond(
            ligand_atoms[bond.GetBeginAtomIdx()], ligand_atoms[bond.GetEndAtomIdx()]
        )

    # RDKit は Å、OpenMM は nm。
    ligand_positions = [
        Vec3(
            conformer.GetAtomPosition(index).x / 10.0,
            conformer.GetAtomPosition(index).y / 10.0,
            conformer.GetAtomPosition(index).z / 10.0,
        )
        for index in range(posed.GetNumAtoms())
    ]
    modeller.add(ligand_topology, ligand_positions * unit.nanometer)
    return modeller.topology, modeller.positions


def _openff_molecule(posed: Any, charge_cache: dict[str, Any] | None = None) -> Any:
    """OpenFF の `Molecule`。力場の割り当てに要る（**GAFF2 経路でも同じ**。
    `GAFFTemplateGenerator` も RDKit の `Mol` を受け取らないので、`openff.toolkit`
    はどちらの力場でも必須依存である）。

    **水素付きのまま渡す。** 外すとそもそも割り当てが通らない。

    **ポーズの配座は電荷に使われない。** 電荷の割り当ては配座に依る（AM1-BCC 系）が、
    `openmmforcefields` は `use_conformers` を渡さずに `assign_partial_charges` を
    呼ぶので、投入ポーズの配座は使われない。しかも `antechamber -c bcc` が書く
    `sqm.in` は「Run semi-empirical minimization」で `maxcyc` を指定しないため、
    **AM1 で構造最適化してから電荷を付ける**（`grms_tol=0.0005`）。

    **電荷はポーズ間で使い回す**（レビュー指摘 [P2]）。`prepare_poses` は採用ポーズ
    ごとに新しい分子と生成器を作るので、使い回さないと同じ配位子の AM1-BCC が
    **ポーズの数だけ**走る（生成器のキャッシュは生成器ごとで、またがらない）。
    実測でイマチニブ 1 回 104 秒なので、4 ポーズで 7 分が消える。

    **先に付けた電荷はどちらの力場でも採用される。** 生成器は
    `_molecule_has_user_charges` で見て、GAFF2 経路はその電荷をそのまま使い、
    OpenFF 経路は `create_openmm_system(charge_from_molecules=[molecule])` に渡す
    （実測、openmmforcefields 0.15.1）。どちらも AM1-BCC を省く。

    **鍵は写像付き SMILES にする。** 化学だけでなく**原子の並び**まで一致して初めて
    電荷を移せる。Meeko の往復で並びが変わり得るので、並びが違えば鍵も違い、
    そのときは計算し直す（速くならないだけで、間違えはしない）。付け方は
    `openmmforcefields` と同じ呼び方（`use_conformers` を渡さない）にそろえてあるので、
    生成器が自分で計算した場合と同じ電荷になる。副産物として、`use_conformers` を
    渡さないときに内部で作られる配座がポーズごとに違っても、**1 つの run の中で
    電荷が 1 組に決まる**。
    """
    from openff.toolkit import Molecule

    molecule = Molecule.from_rdkit(posed, allow_undefined_stereo=True)
    if charge_cache is None:
        return molecule

    from ..prep.ligandff import assign_am1bcc_charges

    key = molecule.to_smiles(mapped=True)
    cached = charge_cache.get(key)
    if cached is None:
        # **失敗は `assign_am1bcc_charges` が `SYSTEM_BUILD_FAILED` に変換する。**
        # ここで素の例外を上げると `code="unexpected"` になる（レビュー指摘 [P2]）。
        charge_cache[key] = assign_am1bcc_charges(molecule)
    else:
        molecule.partial_charges = cached
    return molecule


__all__ = [
    "LIGAND_CHAIN_ID",
    "LIGAND_RESNAME",
    "LIGAND_SDF",
    "SmallMoleculePrepError",
    "prepare_poses",
]
