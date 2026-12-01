"""PPI 経路の頭部。複合体を整えて**厳密に 1 つの** `PoseSpec` を出す。

    prep_complex → split_chains → single_pose

低分子経路の頭部（ドッキング）と違い、ポーズは入力そのものなので探索が無い。
やることは 3 つ:

1. **鎖を決める。** `LIGAND_CHAINS` は入力が指定する。`RECEPTOR_CHAINS` の既定は
   「それ以外の全タンパク質鎖」。**自動判定はしない** — どちらをリガンドと見るかは
   科学的な判断で、構造から推測して外すと「なぜか結果が変わる」という最悪の形で
   間違える。
2. **系を組んで置く。** ポーズ単位で 1 回だけ（`prep/store.py`）。レプリカ間で
   共有する。組み直すと溶媒配置が変わり、`sigma_between_run` に混ざる。
3. **入力 PDB との原子対応を固定する**（`frame/inputframe.py`）。出力座標が
   入力 PDB の座標系であることの根拠。ここで 1 回だけ決める。

**界面があることは入力検証で既に確かめている**（`inputs/checks_ppi.py`）ので、
ここでは繰り返さない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import jsonio
from ..config.schema import Config
from ..errors import ErrorCode, KagigataError
from ..inputs.rows import PpiRow
from ..specs import LigandSpec, PoseSpec

#: PPI はポーズが 1 種類しかない。
POSE_INDEX = 0


class PpiPrepError(KagigataError):
    """PPI の複合体を準備できない。"""


def chain_atom_indices(topology: Any, chains: tuple[str, ...]) -> np.ndarray:
    """指定した鎖の原子番号（調製後トポロジでの番号）。"""
    wanted = {chain.strip() for chain in chains}
    return np.array(
        [
            atom.index
            for atom in topology.atoms()
            if str(atom.residue.chain.id or "A").strip() in wanted
        ],
        dtype=int,
    )


def resolve_chains(topology: Any, row: PpiRow) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(リガンド鎖, 受容体鎖) を決める。

    `receptor_chains` が空なら「リガンド以外の全鎖」。**水と脂質は入らない**
    （調製で水は落としており、脂質は膜オプションのときだけ現れる）。
    """
    present = tuple(dict.fromkeys(str(chain.id or "A").strip() for chain in topology.chains()))
    ligand = tuple(chain.strip() for chain in row.ligand_chains)

    missing = [chain for chain in ligand if chain not in present]
    if missing:
        raise PpiPrepError(
            ErrorCode.INVALID_CHAINS,
            f"LIGAND_CHAINS の鎖 {', '.join(missing)} が調製後の構造に無い"
            f"（ある鎖: {', '.join(present)}）",
            "入力 PDB の鎖 ID を確かめること。調製で水や補因子が落ちている場合、"
            "その鎖はここに現れない",
        )

    receptor = (
        tuple(chain.strip() for chain in row.receptor_chains)
        if row.receptor_chains
        else tuple(chain for chain in present if chain not in set(ligand))
    )
    if not receptor:
        raise PpiPrepError(
            ErrorCode.INVALID_CHAINS,
            f"受容体側の鎖が無い（リガンド {', '.join(ligand)}、ある鎖 {', '.join(present)}）",
            "LIGAND_CHAINS が全鎖を指していないか確かめること。PPI には相互作用する相手が要る",
        )
    overlap = set(ligand) & set(receptor)
    if overlap:
        raise PpiPrepError(
            ErrorCode.INVALID_CHAINS,
            f"鎖 {', '.join(sorted(overlap))} がリガンドと受容体の両方に入っている",
            "LIGAND_CHAINS と RECEPTOR_CHAINS が重ならないようにすること",
        )
    return ligand, receptor


def prepare_pose(row: PpiRow, config: Config, system_dir: str | Path) -> PoseSpec:
    """複合体 1 件から `PoseSpec` を 1 つ作る。系と原子対応を `system_dir` に置く。

    既に置かれていれば作り直さない（**溶媒配置が変わってはいけない**ため、
    再開時に組み直すのは間違い）。
    """
    from ..engines.backend import get_backend
    from ..frame.inputframe import FRAME_JSON, InputFrame, build_input_frame
    from ..prep.reference import (
        check_prep_conditions_unchanged,
        check_reference_unchanged,
    )
    from ..prep.store import META_JSON, load_built, save_built
    from ..prep.system import build_system, prepare_protein

    system_dir = Path(system_dir)
    if (system_dir / META_JSON).exists() and (system_dir / FRAME_JSON).exists():
        built, ligand_indices, meta = load_built(system_dir)
        frame = InputFrame.load(system_dir)
        # **参照構造が変わっていたら使い回さない**（レビュー指摘 [P1]）。
        check_reference_unchanged(
            frame, row.pdb_path, row_id=row.row_id, what="保存した系と原子対応"
        )
        # **調製条件も照合する。** レビュー指摘 [P1]: pH 7.4 で調製した系が
        # pH 5.0 指定で再利用された。プロトン化は仮定であり、設定を変えたのに
        # 古い系を使うと**設定したつもりの条件で計算していない**。
        # **溶媒化の条件も照合する。** レビュー指摘 [P1]: 0.15 M で溶媒化した
        # 系に `md.salt_molar=0.50` を指定しても再利用されていた（塩濃度は
        # 静電遮蔽を変えるので塩橋の寿命に効く）。条件の記録が無い古い系は
        # 「確認できない」ので拒否する。
        # **保存した辞書をそのまま渡す。** 階層を呼び出し側で崩すと、
        # 照合側が鍵を見つけられず黙って読み飛ばす（レビュー指摘 [P1]:
        # `provenance.solvation.salt_molar` を 1 段浅く渡していた）。
        check_prep_conditions_unchanged(None, config, row_id=row.row_id, meta=meta)
        ligand_chains, receptor_chains = resolve_chains(built.topology, row)
        jsonio.progress(
            "prep_ppi_reuse",
            row=row.row_id,
            system_dir=str(system_dir),
            n_atoms=built.n_atoms,
            note="既に組んだ系を使う（組み直すと溶媒配置が変わる）",
        )
        return _pose_for(row, ligand_chains, receptor_chains, system_dir, frame, meta)

    # **リガンドの鎖を部位の基準として渡す。** 切断端をリガンドの隣で荷電末端に
    # すると偽の Anionic / Cationic が出る（実測で GPCR の切断端はペプチドから
    # 4–7 Å）。近い切断だけ中性キャップにする判定に使う（`prep/conditioning.py`）。
    topology, positions, prep_info = prepare_protein(
        row.pdb_path,
        config,
        site_chains=row.ligand_chains,
        cofactor_resnames=row.cofactor_resnames,
    )
    ligand_chains, receptor_chains = resolve_chains(topology, row)

    # **原子対応は溶媒化の前に取る。** 溶媒化すると水が加わって原子番号が伸びるが、
    # 溶質側の番号は変わらないので、どちらで取っても同じ写像になる。先に取るのは、
    # 失敗したときに重い溶媒化を無駄にしないため。
    frame = build_input_frame(topology, row.pdb_path)

    built = build_system(topology, positions, config, get_backend(config.md.backend))
    ligand_indices = chain_atom_indices(built.topology, ligand_chains)
    if len(ligand_indices) == 0:
        raise PpiPrepError(
            ErrorCode.INVALID_CHAINS,
            f"リガンド鎖 {', '.join(ligand_chains)} に原子が無い",
            "鎖 ID を確かめること",
        )

    save_built(built, system_dir, ligand_indices=ligand_indices, prep=prep_info)
    # **溶媒化後のトポロジで対応を取り直す。** 溶質の番号は変わらないが、
    # `n_topology_atoms` を溶媒化後の値にしておかないと `reference_positions()` の
    # 長さが軌道と合わない。
    frame = build_input_frame(built.topology, row.pdb_path, sha256=frame.input_pdb_sha256)
    frame.save(system_dir)

    jsonio.progress(
        "prep_ppi_done",
        row=row.row_id,
        ligand_chains=list(ligand_chains),
        receptor_chains=list(receptor_chains),
        n_atoms=built.n_atoms,
        n_ligand_atoms=len(ligand_indices),
        mapped_heavy_fraction=frame.provenance.get("mapped_heavy_fraction"),
    )
    meta = {
        "prep": prep_info,
        "n_atoms": built.n_atoms,
        "has_membrane": built.has_membrane,
        "solvation": built.provenance,
    }
    return _pose_for(row, ligand_chains, receptor_chains, system_dir, frame, meta)


def _pose_for(
    row: PpiRow,
    ligand_chains: tuple[str, ...],
    receptor_chains: tuple[str, ...],
    system_dir: Path,
    frame: Any,
    meta: dict[str, Any],
) -> PoseSpec:
    return PoseSpec(
        row_id=row.row_id,
        pose_index=POSE_INDEX,
        receptor_chains=receptor_chains,
        ligand=LigandSpec(kind="chain", chains=ligand_chains, resid_range=row.ligand_resid_range),
        system_dir=system_dir,
        frame_dir=system_dir,
        provenance={
            "source": "input_complex",
            "input_pdb": str(row.pdb_path),
            "input_pdb_sha256": frame.input_pdb_sha256,
            "ligand_resid_range": list(row.ligand_resid_range or ()),
            "atom_mapping": frame.provenance,
            "system": meta,
            # **ポーズは探索していない。** ドッキングのスコアに相当するものが無いので、
            # 出力でそれを期待されないようにここで明示する。
            "note": "PPI はポーズが入力そのもので、探索もスコアも無い",
        },
    )


__all__ = [
    "POSE_INDEX",
    "PpiPrepError",
    "chain_atom_indices",
    "prepare_pose",
    "resolve_chains",
]
