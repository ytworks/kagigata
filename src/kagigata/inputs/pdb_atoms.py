"""PDB の検証、調製と参照座標で同じモデル・同じ代替位置を使う。"""

from __future__ import annotations

from collections.abc import Sequence


def altloc_priority(occupancy: float, altloc: str) -> tuple[float, bool, str]:
    """高占有率を優先し、同率なら空欄・A・辞書順で選ぶ。"""
    label = altloc.strip(" \0")
    return -occupancy, label not in ("", "A"), label


def selected_atoms(lines: Sequence[str]) -> list[int]:
    """先頭モデルで採用する ATOM/HETATM の行番号。真の重複は呼び出し側で検査する。"""
    groups: dict[str, list[int]] = {}
    for index, line in enumerate(lines):
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM  ", "HETATM")):
            groups.setdefault(line[12:16] + line[17:27], []).append(index)

    def priority(index: int) -> tuple[float, bool, str]:
        line = lines[index]
        return altloc_priority(float(line[54:60].strip() or 0.0), line[16:17])

    selected = []
    for indices in groups.values():
        if len(indices) == 1:
            selected.extend(indices)
            continue
        winner = lines[min(indices, key=priority)][16:17]
        selected.extend(i for i in indices if lines[i][16:17] == winner)
    return sorted(selected)
