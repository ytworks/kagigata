"""スナップショットモード固有の検査。**2 形を受け、片方だけであることを保証する。**

| 書いた列 | 形 | 配位子はどこに |
|---|---|---|
| `LIGAND_SDF` | 低分子 | 入力 PDB の**外**（SDF が化学と座標を決める） |
| `LIGAND_CHAINS` | PPI | 入力 PDB の**中**の鎖 |

## ここで落とせる誤りのうち最も高くつくのは「座標系の不一致」

低分子の形は**別の座標系の SDF を渡される**ことが最も起きやすい誤りである。MD を
流さないので速く終わり、意味のない成果物がすぐ出てしまう。不一致は 2 通りに現れ、
**片方だけ見るともう片方を素通りする**:

- 遠くに落ちる → 接触が 0 件（`NO_INTERFACE`）
- タンパク質の内部に入る → 最短距離が化学的にあり得ない（`INVALID_LIGAND_SDF`）

PPI の形ではこの誤りが**原理的に起きない**（両側が同じファイルの中にある）ので、
距離の床は当てない。代わりに界面の検査は PPI モードと**同じ関数・同じ閾値**を使う
（`checks.check_complex_chains`）。

`checks_smallmol` / `checks_ppi` とは互いに import しない（規約）。共有する検査は
`checks.py` にある。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode
from ..specs import LIGAND_CHAIN_ID, LIGAND_RESNAME
from .checks import (
    check_complex_chains,
    check_resid_range,
    warn_about_metals,
    warn_about_preparation,
)
from .contacts import MIN_INTERFACE_CONTACTS, count_contacts_near, min_distance_to
from .ligand_file import LigandFileError, PosedLigand, read_posed_ligand
from .report import Issue, ValidationReport
from .rows import LIGAND_SDF_COLUMN, SnapshotRow, normalized_cofactors, split_chains
from .structure import StructureInfo

#: これ未満の最短距離は**原子が重なっている**（Å）。
#:
#: どの化学的距離より小さい — 重原子どうしの H 結合が約 2.6 Å、Zn–O の配位が
#: 約 2.0 Å。下回ったら座標系が違う（あるいは配位子がタンパク質を貫いている）。
MIN_LIGAND_CONTACT_A = 1.2

#: これ未満は近すぎるが、**本物の金属配位ではあり得る**（Å）。警告に留める。
WARN_LIGAND_CONTACT_A = 2.0


def build_row(
    record: dict[str, str],
    row_number: int,
    row_id: str,
    structure: StructureInfo | None,
    overrides: dict[str, Any],
    config: Config,
    report: ValidationReport,
) -> SnapshotRow | None:
    """スナップショットの1行を検査して組み立てる。問題があれば None。

    **途中で返らず全部の検査を通す**（問題をまとめて返すため）。
    """
    sdf_raw = (record.get(LIGAND_SDF_COLUMN) or "").strip()
    ligand_chains = split_chains(record.get("LIGAND_CHAINS") or "")
    cofactor_resnames = normalized_cofactors(split_chains(record.get("COFACTOR") or ""))
    receptor_chains = split_chains(record.get("RECEPTOR_CHAINS") or "")
    resid_range = check_resid_range(record, row_number, row_id, report)

    ok = _check_exactly_one_shape(sdf_raw, ligand_chains, row_number, row_id, report)

    posed: PosedLigand | None = None
    if ligand_chains and not sdf_raw:
        receptor_chains, chains_ok = check_complex_chains(
            ligand_chains,
            receptor_chains,
            structure,
            row_number,
            row_id,
            report,
            cofactor_resnames=cofactor_resnames,
        )
        if not chains_ok:
            ok = False
        if structure is not None:
            _warn_about_the_structure(
                structure,
                site_chains=ligand_chains,
                site_points=None,
                cofactor_resnames=cofactor_resnames,
                config=config,
                row_number=row_number,
                row_id=row_id,
                report=report,
            )
    elif sdf_raw and not ligand_chains:
        if resid_range is not None:
            report.add(
                Issue(
                    ErrorCode.CONFLICTING_ARGUMENTS,
                    "LIGAND_RESID_RANGE は鎖をリガンドにする形だけの列である",
                    "列を消すこと（SDF の配位子に残基範囲という概念は無い）",
                    row=row_number,
                    column="LIGAND_RESID_RANGE",
                    row_id=row_id,
                )
            )
            ok = False
            resid_range = None

        posed = _read_ligand(sdf_raw, row_number, row_id, report)
        if posed is None:
            ok = False

        if structure is not None:
            resolved, chains_ok = _check_receptor_chains(
                receptor_chains, structure, row_number, row_id, report, cofactor_resnames
            )
            receptor_chains = resolved
            if not chains_ok or (
                posed is not None
                and not _check_placement(
                    posed, structure, receptor_chains, row_number, row_id, report
                )
            ):
                ok = False
            _warn_about_the_structure(
                structure,
                site_chains=(),
                site_points=None if posed is None else posed.heavy_coordinates,
                cofactor_resnames=cofactor_resnames,
                config=config,
                row_number=row_number,
                row_id=row_id,
                report=report,
            )

    if not ok:
        return None
    return SnapshotRow(
        row_number=row_number,
        row_id=row_id,
        pdb_path=Path((record.get("PDB") or "").strip()),
        ligand_sdf=Path(sdf_raw) if sdf_raw else None,
        ligand_chains=ligand_chains,
        receptor_chains=receptor_chains,
        ligand_resid_range=resid_range,
        cofactor_resnames=cofactor_resnames,
        notes=(record.get("NOTES") or "").strip(),
    )


def _check_exactly_one_shape(
    sdf_raw: str,
    ligand_chains: tuple[str, ...],
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> bool:
    """**ちょうど 1 つ。** 両方ある・どちらも無いは拒否する。

    両方あるときに片方を黙って採ってはいけない — どちらを解析したのかが成果物から
    分からなくなる（`source_mode` はどちらの形でも `snapshot` である）。
    """
    if sdf_raw and ligand_chains:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"{LIGAND_SDF_COLUMN} と LIGAND_CHAINS の両方が埋まっている",
                f"どちらか一方だけ書くこと。配置済みの配位子を解析するなら "
                f"{LIGAND_SDF_COLUMN}、複合体の鎖をリガンドと見るなら LIGAND_CHAINS",
                row=row_number,
                column=LIGAND_SDF_COLUMN,
                row_id=row_id,
            )
        )
        return False
    if not sdf_raw and not ligand_chains:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"{LIGAND_SDF_COLUMN} と LIGAND_CHAINS のどちらも空",
                f"{LIGAND_SDF_COLUMN} に配置済み配位子の SDF を、"
                "または LIGAND_CHAINS にリガンドとして見る鎖を書くこと",
                row=row_number,
                column=LIGAND_SDF_COLUMN,
                row_id=row_id,
            )
        )
        return False
    return True


def _read_ligand(
    sdf_raw: str, row_number: int, row_id: str, report: ValidationReport
) -> PosedLigand | None:
    """SDF を読む。**頭部と同じ関数を使う**（検証が通った入力で頭部が落ちないため）。"""
    try:
        return read_posed_ligand(Path(sdf_raw))
    except LigandFileError as error:
        report.add(
            Issue(
                error.code,
                error.message,
                error.hint,
                row=row_number,
                column=LIGAND_SDF_COLUMN,
                row_id=row_id,
            )
        )
        return None


def _check_receptor_chains(
    receptor_chains: tuple[str, ...],
    structure: StructureInfo,
    row_number: int,
    row_id: str,
    report: ValidationReport,
    cofactor_resnames: tuple[str, ...],
) -> tuple[tuple[str, ...], bool]:
    """低分子の形の受容体鎖。空ならポリマー鎖と明示保持した金属の鎖を返す。

    **空のまま下流に渡してはいけない。** 近さの計算では `()` が「どの鎖も選ばない」
    を意味するので（`heavy_atoms` と同じ規約）、界面の検査が必ず 0 件になる。

    併せて**配位子を置く鎖 ID の衝突**を見る。入力 PDB に既に `X` 鎖があると、
    頭部が足した配位子と同じ鎖になり、解析が鎖で切り出すときに混ざる。
    """
    present = tuple(structure.chain_names)
    if LIGAND_CHAIN_ID in present or (
        LIGAND_RESNAME in cofactor_resnames and LIGAND_RESNAME in structure.hetero_resnames
    ):
        report.add(
            Issue(
                ErrorCode.INVALID_CHAINS,
                f"入力 PDB の鎖 {LIGAND_CHAIN_ID} または保持する残基 {LIGAND_RESNAME} が"
                "配位子と衝突するので、解析が両者を区別できない",
                "受容体の鎖 X または残基 LIG の名前を変更すること",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return receptor_chains, False

    if receptor_chains:
        missing = [name for name in receptor_chains if name not in present]
        if missing:
            report.add(
                Issue(
                    ErrorCode.INVALID_CHAINS,
                    f"RECEPTOR_CHAINS の鎖 {', '.join(missing)} が入力 PDB に無い"
                    f"（ある鎖: {', '.join(present)}）",
                    "鎖 ID を確かめること",
                    row=row_number,
                    column="RECEPTOR_CHAINS",
                    row_id=row_id,
                )
            )
            return receptor_chains, False
        return receptor_chains, True

    resolved = structure.default_receptor_chains(cofactor_resnames)
    if not resolved:
        report.add(
            Issue(
                ErrorCode.INVALID_CHAINS,
                f"受容体になるポリマー鎖が無い（ある鎖: {', '.join(present) or 'なし'}）",
                "タンパク質を含む PDB を渡すこと",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return resolved, False
    return resolved, True


def _check_placement(
    posed: PosedLigand,
    structure: StructureInfo,
    receptor_chains: tuple[str, ...],
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> bool:
    """**配位子が受容体の上に本当に載っているか。**

    座標系の不一致を両方向で捕まえる（遠い / めり込んでいる）。どちらも
    「MD を流さないので速く終わり、意味のない成果物が出る」形の誤りである。
    """
    points = posed.heavy_coordinates
    closest = min_distance_to(structure, receptor_chains, points)

    if closest < MIN_LIGAND_CONTACT_A:
        report.add(
            Issue(
                ErrorCode.INVALID_LIGAND_SDF,
                f"配位子が受容体にめり込んでいる（最短の重原子間距離 {closest:.2f} Å < "
                f"{MIN_LIGAND_CONTACT_A} Å）",
                f"{LIGAND_SDF_COLUMN} が入力 PDB と同じ座標系にあるか確かめること。"
                "どの化学結合よりも短い距離なので、原子が重なっている",
                row=row_number,
                column=LIGAND_SDF_COLUMN,
                row_id=row_id,
            )
        )
        return False

    contacts = count_contacts_near(structure, receptor_chains, points)
    if contacts < MIN_INTERFACE_CONTACTS:
        report.add(
            Issue(
                ErrorCode.NO_INTERFACE,
                f"配位子が受容体と接触していない（重原子接触 {contacts} 件 < "
                f"{MIN_INTERFACE_CONTACTS} 件、最短 "
                f"{'測れない' if closest == float('inf') else f'{closest:.1f} Å'}）",
                f"{LIGAND_SDF_COLUMN} が入力 PDB と同じ座標系にあるか、"
                "RECEPTOR_CHAINS が正しいかを確かめること。接触が無い配位子からは"
                "ファーマコフォアが 1 点も出ない",
                row=row_number,
                column=LIGAND_SDF_COLUMN,
                row_id=row_id,
            )
        )
        return False

    if closest < WARN_LIGAND_CONTACT_A:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"配位子が受容体に近すぎる（最短 {closest:.2f} Å）。"
                "本物の金属配位ならあり得るが、座標系の取り違えでも同じ値になる",
                f"金属に配位しているなら COFACTOR 列に金属の残基名を書くこと。"
                f"そうでなければ {LIGAND_SDF_COLUMN} の座標系を確かめること",
                row=row_number,
                column=LIGAND_SDF_COLUMN,
                row_id=row_id,
                severity="warning",
            )
        )
    return True


def _warn_about_the_structure(
    structure: StructureInfo,
    *,
    site_chains: tuple[str, ...],
    site_points: Any,
    cofactor_resnames: tuple[str, ...],
    config: Config,
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> None:
    """金属と調製の予告。**MODEL の複数はこのモードでは誤りである。**

    前提が「投入したこの 1 枚」なので、黙って先頭モデルを使うと、どのモデルを
    解析したのかが成果物から分からなくなる（MD モードでは警告に留めている）。
    """
    warn_about_metals(structure, row_number, row_id, report)
    warn_about_preparation(
        structure.path,
        site_chains=site_chains,
        site_points=site_points,
        cofactor_resnames=cofactor_resnames,
        config=config,
        row_number=row_number,
        row_id=row_id,
        report=report,
        single_model_is_fatal=True,
    )


__all__ = ["MIN_LIGAND_CONTACT_A", "WARN_LIGAND_CONTACT_A", "build_row"]
