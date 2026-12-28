"""両モードに共通の検査。

ここに置くのは「ID」「PDB」「数値の任意列」「鎖の存在」「金属」「調製の予告」
「ディスク」。モード固有の検査は `checks_smallmol.py` / `checks_ppi.py` /
`checks_snapshot.py` にあり、**互いを import しない**（どれもこのモジュールと
`report.py` だけに依存する）。

`warn_about_preparation` がここに在るのは 3 つのモードが共有するからで、
**調製が構造に何をするか**の予告は入力の種類に依らない。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..config.schema import Config
from ..errors import ErrorCode
from ..files import free_disk_gb
from .contacts import MIN_INTERFACE_CONTACTS, count_interface_contacts
from .report import Issue, ValidationReport
from .rows import ID_PATTERN, normalized_cofactors
from .structure import (
    AMINO_ACID_NAMES,
    StructureInfo,
    StructureReadError,
    find_chain_breaks,
    keepable_residue_names,
    read_source_residues,
    read_structure,
    substitutable_residue_names,
)

#: 1 run あたりのディスク見積り（約 1,400 原子 × 2,000 フレーム ≈ 17 MB）に余裕を見た値。
PER_RUN_GB = 0.025


def check_id(
    row_id: str, row_number: int, seen_ids: dict[str, int], report: ValidationReport
) -> bool:
    """ID が空でなく、ファイル名に使えて、一意であること。

    文字を制限するのは ID が run ディレクトリの名前になるため。`../` を書かれたときに
    外へ書き出さないための防御でもある。
    """
    if not row_id:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                "ID が空",
                "行を区別できる一意な ID を書くこと",
                row=row_number,
                column="ID",
            )
        )
        return False
    if not ID_PATTERN.match(row_id):
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"ID {row_id!r} に使えない文字が入っている",
                "英数字で始め、英数字と . _ - だけを使うこと（64 文字以内）。"
                "ID は run ディレクトリの名前になる",
                row=row_number,
                column="ID",
                row_id=row_id,
            )
        )
        return False
    if row_id in seen_ids:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                f"ID {row_id!r} が {seen_ids[row_id]} 行目と重複している",
                "ID を一意にすること（出力はこれで区別される）",
                row=row_number,
                column="ID",
                row_id=row_id,
            )
        )
        return False
    seen_ids[row_id] = row_number
    return True


def check_pdb(
    record: dict[str, str], row_number: int, row_id: str, report: ValidationReport
) -> StructureInfo | None:
    """PDB が存在して読めること。読めたら以降の構造的な検査に使う。"""
    raw = (record.get("PDB") or "").strip()
    if not raw:
        report.add(
            Issue(
                ErrorCode.INPUT_ROW_INVALID,
                "PDB が空",
                "入力構造のパスを書くこと",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return None
    path = Path(raw)
    if not path.exists():
        report.add(
            Issue(
                ErrorCode.INPUT_NOT_FOUND,
                f"PDB が無い: {path}",
                "パスを確かめること（CSV からの相対ではなく実行時の作業ディレクトリ基準）",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return None
    try:
        return read_structure(path)
    except StructureReadError as error:
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"PDB を読めない: {error}",
                "構造ファイルが壊れていないか確かめること",
                row=row_number,
                column="PDB",
                row_id=row_id,
            )
        )
        return None


#: 数値の任意列と、その条件。(列名, 変換, 条件, 条件の説明)
_NUMERIC_OPTIONAL: tuple[tuple[str, Callable[[str], Any], Callable[[Any], bool], str], ...] = (
    ("MD_NS", float, lambda v: np.isfinite(v) and v > 0, "正の有限な値"),
    ("REPLICAS", int, lambda v: v >= 1, "1 以上の整数"),
    ("N_POSES", int, lambda v: v >= 1, "1 以上の整数"),
)


def check_numeric_optionals(
    record: dict[str, str], row_number: int, row_id: str, report: ValidationReport
) -> dict[str, Any] | None:
    """行ごとに MD の長さなどを上書きする任意列。空なら設定の値を使う。"""
    values: dict[str, Any] = {}
    ok = True
    for column, caster, condition, why in _NUMERIC_OPTIONAL:
        raw = (record.get(column) or "").strip()
        if not raw:
            continue
        try:
            value = caster(raw)
        except ValueError:
            report.add(
                Issue(
                    ErrorCode.INPUT_ROW_INVALID,
                    f"{column} が数値でない: {raw!r}",
                    f"{column} には{why}を書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
            continue
        if not condition(value):
            report.add(
                Issue(
                    ErrorCode.INPUT_ROW_INVALID,
                    f"{column} が {value} になっている",
                    f"{column} には{why}を書くこと",
                    row=row_number,
                    column=column,
                    row_id=row_id,
                )
            )
            ok = False
            continue
        values[column] = value
    return values if ok else None


def check_chains_exist(
    chains: tuple[str, ...],
    structure: StructureInfo,
    row_number: int,
    row_id: str,
    column: str,
    report: ValidationReport,
) -> bool:
    """指定した鎖が PDB に実在すること。"""
    available = set(structure.chain_names)
    missing = [name for name in chains if name not in available]
    if not missing:
        return True
    report.add(
        Issue(
            ErrorCode.INVALID_CHAINS,
            f"PDB に無い鎖を指定している: {', '.join(missing)}"
            f"（あるのは {', '.join(sorted(available))}）",
            "PDB に実在する鎖を指定すること",
            row=row_number,
            column=column,
            row_id=row_id,
        )
    )
    return False


def warn_about_metals(
    structure: StructureInfo, row_number: int, row_id: str, report: ValidationReport
) -> None:
    """ポケット内の金属を警告する。

    金属は通常の非結合パラメータでは流れ出し、目的の相互作用の幾何を壊す。
    プロダクトは直せないが、見えるようにはできる。
    """
    if not structure.metals:
        return
    report.add(
        Issue(
            ErrorCode.INVALID_RECEPTOR,
            f"金属が入っている: {', '.join(name for name, _ in structure.metals)}",
            "金属は通常の非結合パラメータでは流れ出し、目的の相互作用の幾何を壊す。"
            "拘束または専用パラメータの指定が要る",
            severity="warning",
            row=row_number,
            column="PDB",
            row_id=row_id,
        )
    )


def check_disk(
    config: Config,
    n_rows: int,
    report: ValidationReport,
    *,
    estimated_gb: float | None = None,
    output: str | Path = ".",
) -> None:
    """投入前にディスクを見る。

    run の開始時だけでは足りない（共有ファイルシステムなので途中で消える）ので、
    MD ジョブ側でも検査する。ここはあくまで入口の確認。
    """
    needed = estimated_gb
    if needed is None:
        needed = n_rows * config.docking.top_n * config.md.replicas * PER_RUN_GB
    if needed > config.retention.max_project_gb:
        report.add(
            Issue(
                ErrorCode.DISK_BUDGET_EXCEEDED,
                f"見積り {needed:.4g} GB が retention.max_project_gb を超える",
                "出力先を分けるか、計画を縮小すること",
            )
        )
    directory = Path(output).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    try:
        free = free_disk_gb(directory)
    except OSError:
        return
    if free - needed < config.retention.min_free_gb:
        report.add(
            Issue(
                ErrorCode.DISK_SPACE_LOW,
                f"見積り {needed:.1f} GB（{n_rows} 行）に対し空きが {free:.1f} GB しかない"
                f"（下限 {config.retention.min_free_gb:.1f} GB を確保できない）",
                "空きを作るか、docking.top_n か md.replicas を下げるか、"
                "output.keep を results にすること",
                severity="warning",
            )
        )


def warn_about_preparation(
    pdb_path: Path,
    *,
    site_chains: tuple[str, ...] = (),
    site_points: Any = None,
    cofactor_resnames: tuple[str, ...] = (),
    config: Config,
    row_number: int,
    row_id: str,
    report: ValidationReport,
    single_model_is_fatal: bool = False,
) -> None:
    """**調製で構造に手が入ることを、計算の前に言う。**

    `analysis.water_bridge` を設定検証で拒否しているのと同じ理由。100 ns の MD が
    終わってから「鎖が切れていた」「残基が置換されていた」と気付かせない。

    どれも警告であって拒否ではない（調製は扱える）。`--strict` のときだけ落ちる。
    例外は `single_model_is_fatal` で、スナップショットのように**前提が
    「投入したこの 1 枚」**であるモードでは MODEL の複数は誤りである。

    ## 部位の基準は鎖でも点でもよい

    切断端を中性キャップにするか荷電末端にするかは**リガンド・結合部位からの
    距離**で決まる（`prep.cap_breaks_within_a`）。その基準を:

    - `site_chains` で渡す（PPI。リガンドが入力 PDB の中の鎖）
    - `site_points` で渡す（配置済み配位子。リガンドが入力 PDB の外）

    **両方を受けられるようにしてあるのは、検証と調製が同じ基準を使うため。**
    `prepare_protein` は `site_chains` と `site_points` の両方を取るので、
    片方しか渡せないと「検証は荷電末端と予告し、調製は中性キャップを置く」
    というずれが起きる。
    """
    try:
        residues, n_models = read_source_residues(pdb_path)
    except OSError:
        return

    cofactor_resnames = normalized_cofactors(cofactor_resnames)
    keepable = keepable_residue_names(config.prep.keep_waters, cofactor_resnames)
    kept = [residue for residue in residues if residue.name in keepable]
    if site_points is not None and len(site_points):
        site = np.asarray(site_points, dtype=float)
    else:
        site = np.concatenate(
            [residue.heavy() for residue in kept if residue.chain.strip() in set(site_chains)]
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
            and residue.name not in cofactor_resnames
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
        detail = (
            "このモードは投入した 1 つの構造を解析するので、どのモデルを解析したのかが"
            "成果物から分からなくなる"
            if single_model_is_fatal
            else "調製は先頭モデルだけを使う"
        )
        report.add(
            Issue(
                ErrorCode.INVALID_RECEPTOR,
                f"MODEL が {n_models} 個ある。{detail}",
                "使うモデルを 1 つだけ含む PDB を渡すこと",
                row=row_number,
                column="PDB",
                row_id=row_id,
                severity="error" if single_model_is_fatal else "warning",
            )
        )


def check_complex_chains(
    ligand_chains: tuple[str, ...],
    receptor_chains: tuple[str, ...],
    structure: StructureInfo | None,
    row_number: int,
    row_id: str,
    report: ValidationReport,
    *,
    cofactor_resnames: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], bool]:
    """複合体の鎖を両側に分けて、界面があることまで確かめる。

    返すのは (解決した受容体鎖, 全部通ったか)。**`RECEPTOR_CHAINS` が空なら
    「リガンド以外のポリマー鎖と明示保持した金属の鎖」**に解決する。空のまま下流に渡すと、
    近さの計算で受容体が空集合になり界面が必ず 0 件になる。

    PPI と、MD を流さないスナップショットの PPI 形が共有する。**同じ閾値・同じ
    数え方で判定させる**ためで、別々に持つと一方で界面と認めた近さが他方では
    認められないという食い違いが静かに生まれる。
    """
    ok = True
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

    if structure is not None and not receptor_chains:
        receptor_chains = structure.default_receptor_chains(cofactor_resnames, ligand_chains)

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
        ) or not check_interface_exists(
            structure, ligand_chains, receptor_chains, row_number, row_id, report
        ):
            ok = False
    return receptor_chains, ok


def check_interface_exists(
    structure: StructureInfo,
    ligand_chains: tuple[str, ...],
    receptor_chains: tuple[str, ...],
    row_number: int,
    row_id: str,
    report: ValidationReport,
) -> bool:
    """**2つの鎖が実際に接触しているか。**

    していなければ MD を流し終えてから「相互作用ゼロ」として気付くことになる。
    スナップショットでも同じで、接触していない 2 鎖から出る成果物は空である。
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


def check_resid_range(
    record: dict[str, str], row_number: int, row_id: str, report: ValidationReport
) -> tuple[int, int] | None:
    """リガンド側をペプチド断片に限定する場合の残基範囲。"""
    raw = (record.get("LIGAND_RESID_RANGE") or "").strip()
    if not raw:
        return None
    match = re.fullmatch(r"([+-]?\d+)\s*(?:-|\.\.)\s*([+-]?\d+)", raw)
    if match is None:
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
    first, last = map(int, match.groups())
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


__all__ = [
    "PER_RUN_GB",
    "check_chains_exist",
    "check_complex_chains",
    "check_disk",
    "check_id",
    "check_interface_exists",
    "check_numeric_optionals",
    "check_pdb",
    "check_resid_range",
    "warn_about_metals",
    "warn_about_preparation",
]
