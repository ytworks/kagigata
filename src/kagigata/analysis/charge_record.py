"""電荷の割り当てを記録に残す。`stages/analyze.py` から切り出した（`analysis` 層に置く。`stages/*` は互いを import しない規約のため）。

**これが無いと「塩橋が無い」と「塩橋が検出できない」を区別できない。**
`analysis/charges.py` に実測の経緯がある（1BNA の 1 本鎖が 0 と出ていた）。
結合次数が知覚されなかった残基はここに名前で出る。
"""

from __future__ import annotations

from typing import Any


def _charge_record(templates: Any, inputs: Any) -> dict[str, Any]:
    """鎖ごとの形式電荷の割り当てと、次数が知覚されなかった残基。

    配位子の鎖は SDF の既知の化学に差し替えるので、トポロジから読んだ割り当ては
    使われない。記録でもそう明示する（読む人が取り違えないように）。
    """
    unperceived = sorted(
        {
            name
            for chain, record in templates.charges.items()
            if chain not in inputs.ligand_chains or inputs.ligand_sdf is None
            for name in record.get("unperceived_residues", ())
        }
    )
    from ..analysis.charges import charge_summary

    return {
        "by_chain": templates.charges,
        # 鎖ごとの正味の形式電荷。**読む人が真っ先に検算する数字**
        # （「この鎖は +4 のはず」が合っているかで、割り当て全体の妥当性が分かる）。
        "net_by_chain": {
            chain: charge_summary(template.molecule)
            for chain, template in templates.by_chain.items()
        },
        "ligand_from_sdf": inputs.ligand_sdf is not None,
        # 次数が入らなかった残基。電荷を付けていないので、イオン性接触は出ない。
        "unperceived_residues": unperceived,
        "n_unperceived_residues": len(unperceived),
    }
