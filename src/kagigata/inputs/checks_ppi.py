"""PPI モード固有の検査: 鎖の指定と、界面が実在すること。

ここで落とせる誤りのうち最も高くつくのは「**指定した2つの鎖が接触していない**」。
MD を流し終えてから「相互作用ゼロ」として現れるので、入口で落とす。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config.schema import Config
from .checks import (
    check_complex_chains,
    check_resid_range,
    warn_about_metals,
    warn_about_preparation,
)
from .report import ValidationReport
from .rows import PpiRow, split_chains
from .structure import StructureInfo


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
    cofactors = split_chains(record.get("COFACTOR") or "")
    receptor_chains, chains_ok = check_complex_chains(
        ligand_chains,
        split_chains(record.get("RECEPTOR_CHAINS") or ""),
        structure,
        row_number,
        row_id,
        report,
        cofactor_resnames=cofactors,
    )
    if not chains_ok:
        ok = False

    if structure is not None and ligand_chains:
        warn_about_metals(structure, row_number, row_id, report)
        warn_about_preparation(
            structure.path,
            site_chains=ligand_chains,
            cofactor_resnames=cofactors,
            config=config,
            row_number=row_number,
            row_id=row_id,
            report=report,
        )

    resid_range = check_resid_range(record, row_number, row_id, report)

    if not ok:
        return None
    return PpiRow(
        row_number=row_number,
        row_id=row_id,
        pdb_path=Path((record.get("PDB") or "").strip()),
        ligand_chains=ligand_chains,
        receptor_chains=receptor_chains,
        ligand_resid_range=resid_range,
        cofactor_resnames=cofactors,
        md_ns=overrides.get("MD_NS"),
        replicas=overrides.get("REPLICAS"),
        notes=(record.get("NOTES") or "").strip(),
    )


__all__ = ["build_row"]
