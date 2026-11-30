"""低分子モード固有の検査: SMILES とドッキングボックス。

ここで落とせる誤りのうち最も高くつくのは「**ボックスが溶媒の中に浮いている**」。
典型的な誤りで、走らせてから気付くとドッキング1回分を無駄にする。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode
from .checks import check_chains_exist, warn_about_metals
from .report import Issue, ValidationReport
from .rows import BOX_COLUMNS, SMILES_COLUMN, Box, SmallMoleculeRow, split_chains
from .structure import StructureInfo, count_atoms_in_box

#: 回転可能結合がこの数を超えたら警告する（20 ns では配座を探索しきれない）。
MAX_ROTATABLE_BONDS = 10

#: ボックス内のタンパク質重原子がこの数を下回ると警告する。
MIN_ATOMS_IN_BOX_WARN = 20


def build_row(
    record: dict[str, str],
    row_number: int,
    row_id: str,
    structure: StructureInfo | None,
    overrides: dict[str, Any],
    config: Config,
    report: ValidationReport,
) -> SmallMoleculeRow | None:
    """低分子モードの1行を検査して組み立てる。問題があれば None。"""
    ok = True
    smiles = (record.get(SMILES_COLUMN) or "").strip()
    if not _check_smiles(smiles, row_number, row_id, report):
        ok = False

    box = _check_box(record, row_number, row_id, config, report)
    if box is None:
        ok = False

    if not _check_n_poses(overrides.get("N_POSES"), row_number, row_id, config, report):
        ok = False

    chains = split_chains(record.get("CHAIN") or "")
    if (
        structure is not None
        and chains
        and not check_chains_exist(chains, structure, row_number, row_id, "CHAIN", report)
    ):
        ok = False

    if structure is not None and box is not None:
        if not _check_box_covers_protein(structure, box, chains, row_number, row_id, report):
            ok = False
        warn_about_metals(structure, row_number, row_id, report)

    if not ok or box is None:
        return None
    return SmallMoleculeRow(
        row_number=row_number,
        row_id=row_id,
        pdb_path=Path((record.get("PDB") or "").strip()),
        smiles=smiles,
        box=box,
        receptor_chains=chains,
        ref_ligand_resname=(record.get("REF_LIGAND") or "").strip(),
        cofactor_resnames=split_chains(record.get("COFACTOR") or ""),
        md_ns=overrides.get("MD_NS"),
        replicas=overrides.get("REPLICAS"),
        n_poses=overrides.get("N_POSES"),
        notes=(record.get("NOTES") or "").strip(),
    )


def _check_n_poses(
    n_poses: int | None,
    row_number: int,
    row_id: str,
    config: Config,
    report: ValidationReport,
) -> bool:
    """行単位の `N_POSES` が、Vina が保持するポーズ数を超えていないか。

    `Config` は `docking.top_n > docking.n_poses` を拒否するが、**行単位の上書きは
    そこを通らない**。超えたまま走らせると選択は黙って少ない数に落ち、
    `--dry-run` の見積り（`row.n_poses` を読む）と実行が食い違う。
    ここで落とせば MD を 1 本も流す前に分かる。
    """
    if n_poses is None or n_poses <= config.docking.n_poses:
        return True
    report.add(
        Issue(
            ErrorCode.INPUT_ROW_INVALID,
            f"N_POSES ({n_poses}) が docking.n_poses ({config.docking.n_poses}) より多い。"
            "Vina が保持しないポーズは選べない",
            f"N_POSES を {config.docking.n_poses} 以下にするか、"
            "設定の docking.n_poses を増やすこと",
            row=row_number,
            column="N_POSES",
            row_id=row_id,
        )
    )
    return False


def _check_smiles(smiles: str, row_number: int, row_id: str, report: ValidationReport) -> bool:
    if not smiles:
        report.add(
            Issue(
                ErrorCode.INVALID_SMILES,
                "SMILES が空",
                "配位子の SMILES を書くこと",
                row=row_number,
                column=SMILES_COLUMN,
                row_id=row_id,
            )
        )
        return False
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import Descriptors
    except ImportError:  # pragma: no cover - 環境の問題
        return True

    # RDKit は解釈できない SMILES について標準エラー出力に直接書く。こちらの
    # 構造化エラーと混ざると機械可読性が壊れるので黙らせる。
    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        report.add(
            Issue(
                ErrorCode.INVALID_SMILES,
                f"SMILES を RDKit で解釈できない: {smiles!r}",
                "SMILES の綴りを確かめること",
                row=row_number,
                column=SMILES_COLUMN,
                row_id=row_id,
            )
        )
        return False
    if molecule.GetNumHeavyAtoms() == 0:
        report.add(
            Issue(
                ErrorCode.INVALID_SMILES,
                "SMILES に重原子が無い",
                "配位子として意味のある分子を書くこと",
                row=row_number,
                column=SMILES_COLUMN,
                row_id=row_id,
            )
        )
        return False

    rotatable = Descriptors.NumRotatableBonds(molecule)
    if rotatable > MAX_ROTATABLE_BONDS:
        report.add(
            Issue(
                ErrorCode.INVALID_SMILES,
                f"回転可能結合が {rotatable} 本ある",
                "20 ns では配座を探索しきれない。レプリカを増やすか、"
                "結果の reproducibility 列を注意して読むこと",
                severity="warning",
                row=row_number,
                column=SMILES_COLUMN,
                row_id=row_id,
            )
        )
    return True


def _check_box(
    record: dict[str, str],
    row_number: int,
    row_id: str,
    config: Config,
    report: ValidationReport,
) -> Box | None:
    values: dict[str, float] = {}
    ok = True
    for column in BOX_COLUMNS:
        raw = (record.get(column) or "").strip()
        if not raw:
            # **既定値で補完しない。** Uni-Dock2 が黙って 30³ を使い利用者が気付かない、
            # という ankyra の教訓を継承する。
            report.add(
                Issue(
                    ErrorCode.INVALID_BOX,
                    f"{column} が空",
                    "ボックスは既定値で補完しない。6 つの値を全て書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
            continue
        try:
            values[column] = float(raw)
        except ValueError:
            report.add(
                Issue(
                    ErrorCode.INVALID_BOX,
                    f"{column} が数値でない: {raw!r}",
                    f"{column} に数値を Å で書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
    if not ok:
        return None

    for column in ("DX", "DY", "DZ"):
        if values[column] <= 0:
            report.add(
                Issue(
                    ErrorCode.INVALID_BOX,
                    f"{column} が正の長さでない（{values[column]} が渡された）",
                    f"{column} に正の辺長を Å で書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
    if not ok:
        return None

    box = Box(values["X"], values["Y"], values["Z"], values["DX"], values["DY"], values["DZ"])
    if box.volume > config.docking.max_box_volume_a3:
        report.add(
            Issue(
                ErrorCode.INVALID_BOX,
                f"ボックスの体積 {box.volume:.0f} Å³ が上限 "
                f"{config.docking.max_box_volume_a3:.0f} Å³ を超えている",
                "ボックスを小さくすること。Vina のマップは RAM に載り体積に比例するので、"
                "大きすぎるとワーカーが OOM で落ちる",
                row=row_number,
                column="DX",
                row_id=row_id,
            )
        )
        return None
    return box


def _check_box_covers_protein(
    structure: StructureInfo,
    box: Box,
    chains: tuple[str, ...],
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> bool:
    """**ボックスが溶媒に浮いているという典型的な誤りをここで落とす。**"""
    n_inside = count_atoms_in_box(structure, box.center, box.size, chains or None)
    if n_inside == 0:
        report.add(
            Issue(
                ErrorCode.INVALID_BOX,
                "ボックスの中にタンパク質の重原子が1個も無い（溶媒の中に浮いている）",
                "ボックス中心をポケットに合わせること。結晶リガンドがあれば "
                "REF_LIGAND でその重心を基準にできる",
                row=row_number,
                column="X",
                row_id=row_id,
            )
        )
        return False
    if n_inside < MIN_ATOMS_IN_BOX_WARN:
        report.add(
            Issue(
                ErrorCode.INVALID_BOX,
                f"ボックス内のタンパク質重原子が {n_inside} 個しかない",
                "ボックスが小さすぎるか端にある。ポケットを覆っているか確かめること",
                severity="warning",
                row=row_number,
                column="X",
                row_id=row_id,
            )
        )
    return True


__all__ = ["MAX_ROTATABLE_BONDS", "MIN_ATOMS_IN_BOX_WARN", "build_row"]
