"""PPI モード固有の検査: 鎖の指定と、界面が実在すること。

ここで落とせる誤りのうち最も高くつくのは「**指定した2つの鎖が接触していない**」。
MD を流し終えてから「相互作用ゼロ」として現れるので、入口で落とす。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config.schema import Config
from ..errors import ErrorCode
from .checks import check_chains_exist, warn_about_metals
from .report import Issue, ValidationReport
from .rows import PpiRow, split_chains
from .structure import (
    AMINO_ACID_NAMES,
    StructureInfo,
    count_interface_contacts,
    find_chain_breaks,
    keepable_residue_names,
    read_source_residues,
    substitutable_residue_names,
)

#: 「界面を作っている」とみなす重原子接触の最小数。
MIN_INTERFACE_CONTACTS = 10


def build_row(
    record: dict[str, str],
    row_number: int,
    row_id: str,
    structure: StructureInfo | None,
    overrides: dict[str, Any],
    config: Config,
    report: ValidationReport,
) -> PpiRow | None:
    """PPI モードの1行を検査して組み立てる。問題があれば None。"""
    ok = True
    ligand_chains = split_chains(record.get("LIGAND_CHAINS") or "")
    if not ligand_chains:
        report.add(
            Issue(
                ErrorCode.INVALID_CHAINS,
                "LIGAND_CHAINS が空",
                "リガンドとして見る鎖を書くこと（例 B、複数なら B,C）",
                row=row_number,
                column="LIGAND_CHAINS",
                row_id=row_id,
            )
        )
        ok = False

    receptor_chains = split_chains(record.get("RECEPTOR_CHAINS") or "")
    if structure is not None and not receptor_chains:
        # 既定は「リガンド以外の全ポリマー鎖」。
        receptor_chains = tuple(
            name for name in structure.polymer_chain_names if name not in ligand_chains
        )

    overlap = set(ligand_chains) & set(receptor_chains)
    if overlap:
        report.add(
            Issue(
                ErrorCode.INVALID_CHAINS,
                f"同じ鎖が両側にある: {', '.join(sorted(overlap))}",
                "LIGAND_CHAINS と RECEPTOR_CHAINS を重ならないようにすること",
                row=row_number,
                column="LIGAND_CHAINS",
                row_id=row_id,
            )
        )
        ok = False

    if structure is not None and ligand_chains:
        if not check_chains_exist(
            ligand_chains, structure, row_number, row_id, "LIGAND_CHAINS", report
        ):
            ok = False
        elif not receptor_chains:
            report.add(
                Issue(
                    ErrorCode.INVALID_CHAINS,
                    "受容体側の鎖が無い（LIGAND_CHAINS が全てのポリマー鎖を占めている）",
                    "複合体の PDB を渡し、片側だけをリガンドに指定すること",
                    row=row_number,
                    column="LIGAND_CHAINS",
                    row_id=row_id,
                )
            )
            ok = False
        elif not check_chains_exist(
            receptor_chains, structure, row_number, row_id, "RECEPTOR_CHAINS", report
        ) or not _check_interface_exists(
            structure, ligand_chains, receptor_chains, row_number, row_id, report
        ):
            ok = False
        warn_about_metals(structure, row_number, row_id, report)
        warn_about_preparation(
            structure.path,
            ligand_chains,
            split_chains(record.get("COFACTOR") or ""),
            config,
            row_number,
            row_id,
            report,
        )

    resid_range = _check_resid_range(record, row_number, row_id, report)

    if not ok:
        return None
    return PpiRow(
        row_number=row_number,
        row_id=row_id,
        pdb_path=Path((record.get("PDB") or "").strip()),
        ligand_chains=ligand_chains,
        receptor_chains=receptor_chains,
        ligand_resid_range=resid_range,
        cofactor_resnames=split_chains(record.get("COFACTOR") or ""),
        md_ns=overrides.get("MD_NS"),
        replicas=overrides.get("REPLICAS"),
        notes=(record.get("NOTES") or "").strip(),
    )


def warn_about_preparation(
    pdb_path: Path,
    ligand_chains: tuple[str, ...],
    cofactor_resnames: tuple[str, ...],
    config: Config,
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> None:
    """**調製で構造に手が入ることを、MD の前に言う。**

    `analysis.water_bridge` を設定検証で拒否しているのと同じ理由。100 ns の MD が
    終わってから「鎖が切れていた」「残基が置換されていた」と気付かせない。

    どれも警告であって拒否ではない（調製は扱える）。`--strict` のときだけ落ちる。
    """
    try:
        residues, n_models = read_source_residues(pdb_path)
    except OSError:
        return

    keepable = keepable_residue_names(config.prep.keep_waters, cofactor_resnames)
    kept = [residue for residue in residues if residue.name in keepable]
    site = np.concatenate(
        [residue.heavy() for residue in kept if residue.chain.strip() in set(ligand_chains)]
        or [np.zeros((0, 3))]
    )

    for left_index, right_index, distance in find_chain_breaks(kept, config.prep.chain_break_a):
        left, right = kept[left_index], kept[right_index]
        flanking = np.concatenate([left.heavy(), right.heavy()])
        if site.size and flanking.size:
            gap = np.sqrt(((flanking[:, None, :] - site[None, :, :]) ** 2).sum(axis=-1)).min()
            treatment = (
                f"中性キャップ（ACE / NME）を置く。リガンドから {gap:.1f} Å"
                if gap <= config.prep.cap_breaks_within_a
                else f"荷電末端にする。リガンドから {gap:.1f} Å"
            )
        else:
            treatment = "荷電末端にする（リガンド側の基準が取れない）"
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"鎖 {left.chain} が {left.label} と {right.label} の間で切れている"
                f"（C–N {distance:.2f} Å）。調製は鎖を分けて{treatment}",
                "未観測の残基は建てない。その領域の接触は「無い」ではなく"
                "「測れない」ので、結果を読むときに区別すること",
                row=row_number,
                column="PDB",
                row_id=row_id,
                severity="warning",
            )
        )

    dropped = sorted({residue.name for residue in residues if residue.name not in keepable})
    if dropped:
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"力場に渡せないので落とす残基: {', '.join(dropped)}",
                "残したい補因子は COFACTOR 列に残基名を書くこと",
                row=row_number,
                column="PDB",
                row_id=row_id,
                severity="warning",
            )
        )

    replaced = sorted(
        {
            residue.name
            for residue in kept
            if residue.name in substitutable_residue_names()
            and residue.name not in AMINO_ACID_NAMES
        }
    )
    if replaced:
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"標準残基に置換される非標準残基: {', '.join(replaced)}",
                "置換後の化学は元と違う（例: Aib は Ala になり α-メチルが消える）。"
                "置換の一覧は provenance の prep.nonstandard_replaced に出る",
                row=row_number,
                column="PDB",
                row_id=row_id,
                severity="warning",
            )
        )

    if n_models > 1:
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"MODEL が {n_models} 個ある。調製は先頭モデルだけを使う",
                "使うモデルを 1 つだけ含む PDB を渡すこと",
                row=row_number,
                column="PDB",
                row_id=row_id,
                severity="warning",
            )
        )


def _check_interface_exists(
    structure: StructureInfo,
    ligand_chains: tuple[str, ...],
    receptor_chains: tuple[str, ...],
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> bool:
    """**2つの鎖が実際に接触しているか。**

    していなければ MD を流し終えてから「相互作用ゼロ」として気付くことになる。
    """
    contacts = count_interface_contacts(structure, ligand_chains, receptor_chains)
    if contacts >= MIN_INTERFACE_CONTACTS:
        return True
    report.add(
        Issue(
            ErrorCode.NO_INTERFACE,
            f"指定した鎖が界面を作っていない（重原子接触 {contacts} 件 < "
            f"{MIN_INTERFACE_CONTACTS} 件）",
            "鎖の指定を確かめること。接触していない2鎖を流しても相互作用は出ない",
            row=row_number,
            column="LIGAND_CHAINS",
            row_id=row_id,
        )
    )
    return False


def _check_resid_range(
    record: dict[str, str], row_number: int, row_id: str, report: ValidationReport
) -> tuple[int, int] | None:
    """リガンド側をペプチド断片に限定する場合の残基範囲。"""
    raw = (record.get("LIGAND_RESID_RANGE") or "").strip()
    if not raw:
        return None
    parts = raw.replace("..", "-").split("-")
    try:
        first, last = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"LIGAND_RESID_RANGE を解釈できない: {raw!r}",
                "`19-26` の形で書くこと",
                row=row_number,
                column="LIGAND_RESID_RANGE",
                row_id=row_id,
            )
        )
        return None
    if first > last:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"LIGAND_RESID_RANGE の順序が逆: {raw!r}",
                "小さい番号を先に書くこと",
                row=row_number,
                column="LIGAND_RESID_RANGE",
                row_id=row_id,
            )
        )
        return None
    return (first, last)


__all__ = ["MIN_INTERFACE_CONTACTS", "build_row", "warn_about_preparation"]
