"""受容体を Vina が受け取れる形（PDBQT）にする。

**Vina は PDBQT しか受け取らない。** 変換は Meeko 0.8 の Python API で行う
（`Polymer.from_pdb_string` → `PDBQTWriterLegacy.write_string_from_polymer`）。
CLI（`mk_prepare_receptor.py`）を叩かないのは、終了コードと標準出力の解析に
依存したくないため — AI エージェント向けの CLI 設計と同じ理由で、内部でも
例外で失敗を受け取れるほうがよい。

**入力は水素付きの調製後構造である。** PDBQT の原子型は極性水素の有無で決まるので、
生の PDB（水素なし）を渡すと電荷と型が狂う。したがって `prep/system.py` の
`prepare_protein`（PDBFixer）を通したあとに呼ぶ。

**ドッキングは入力 PDB の座標系で起きる。** 溶媒化しないので座標は動かず、
得られたポーズはそのまま入力 PDB の座標系にある。これが、低分子経路で
剛直コアのアンカーにドッキングのポーズを使える理由（`frame/rigidcore.py`）。
"""

from __future__ import annotations

import io
from typing import Any

from ..config.schema import Config
from ..errors import ErrorCode, KagigataError


class ReceptorPrepError(KagigataError):
    """受容体を PDBQT にできない。"""


def write_pdb_string(topology: Any, positions: Any) -> str:
    """OpenMM のトポロジと座標を PDB の文字列にする。

    `keepIds=True` にするのは、**残基番号と鎖 ID を保つ**ため。振り直されると
    入力 PDB との対応（`frame/inputframe.py`）が壊れる。
    """
    from openmm import app

    buffer = io.StringIO()
    app.PDBFile.writeFile(topology, positions, buffer, keepIds=True)
    return buffer.getvalue()


def prepare_receptor_pdbqt(
    topology: Any, positions: Any, config: Config
) -> tuple[str, dict[str, Any]]:
    """調製後の受容体を PDBQT にする。`(pdbqt, 記録)` を返す。"""
    from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates

    pdb_text = write_pdb_string(topology, positions)
    try:
        polymer = Polymer.from_pdb_string(
            pdb_text,
            chem_templates=ResidueChemTemplates.create_from_defaults(),
            mk_prep=MoleculePreparation(),
            # 調製で保持した補因子などを黙って落とすと、MD と異なる受容体になる。
            allow_bad_res=False,
        )
        pdbqt, problem = PDBQTWriterLegacy.write_string_from_polymer(polymer)
    except Exception as error:
        raise ReceptorPrepError(
            ErrorCode.RECEPTOR_PREPARATION_FAILED,
            f"受容体を Meeko で読めない: {type(error).__name__}: {error}",
            "非標準残基や補因子が含まれていないか確かめること。"
            "COFACTOR 列で明示するか、入力 PDB から除くこと",
        ) from error

    if not pdbqt or not pdbqt.strip():
        raise ReceptorPrepError(
            ErrorCode.RECEPTOR_PREPARATION_FAILED,
            f"受容体の PDBQT が空になった: {problem or '理由は報告されていない'}",
            "入力 PDB に水素が付いているか（prepare_protein を通したか）確かめること",
        )

    # Meeko がエラーを返さずに残基を省いた場合にも、欠けたまま探索させない。
    atoms = [line for line in pdbqt.splitlines() if line.startswith(("ATOM", "HETATM"))]
    n_heavy = sum(line.split()[-1].upper() not in {"H", "HD", "HS"} for line in atoms)
    expected = sum(
        str(getattr(atom.element, "symbol", "")).upper() not in {"H", "D", "T"}
        for atom in topology.atoms()
    )
    if n_heavy != expected:
        raise ReceptorPrepError(
            ErrorCode.RECEPTOR_PREPARATION_FAILED,
            f"受容体の重原子数が PDBQT 作成で変わった（{expected} → {n_heavy}）",
            "保持した補因子を含め、Meeko が扱える残基か確かめること",
        )
    n_atoms = len(atoms)
    return pdbqt, {
        "n_pdbqt_atoms": n_atoms,
        "n_heavy_atoms": n_heavy,
        "n_input_atoms": sum(
            1 for line in pdb_text.splitlines() if line.startswith(("ATOM", "HETATM"))
        ),
        # **非極性水素は統合される**ので、PDBQT の原子数は入力より少ない。
        # 数が合わないことを異常と読まないよう、両方記録する。
        "note": "Meeko が非極性水素を統合するので PDBQT の原子数は入力より少ない",
        "meeko_problem": str(problem or ""),
        "allow_bad_res": False,
        "ph": config.prep.ph,
    }


__all__ = ["ReceptorPrepError", "prepare_receptor_pdbqt", "write_pdb_string"]
