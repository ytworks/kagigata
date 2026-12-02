"""provenance。**何をどう測ったかを全部残す。**

出力の数字が将来変わったとき、何が原因かを追えるようにするためのもの。版数・シード・
全カットオフ・スコア式・GPU の UUID を書く。

**スコアが主張できないことの本文もここに入れる。** 出力 CSV のヘッダ、`schema
output-csv`、そしてここの 3 箇所に同じ文を置く。1 箇所では足りない — 利用者は CSV を
直接開くことも、スキーマだけ読むことも、sidecar を機械で読むこともある。
"""

from __future__ import annotations

import platform
import sys
import time
from pathlib import Path
from typing import Any

from .. import __version__
from ..config.schema import PRESENCE_CUTOFFS, STRICT_CUTOFFS, Config
from ..files import atomic_write_json
from ..io.schema import ANALYSIS_VERSION, CLAIMS, COORD_FRAME, RANKING_VERSION


def build_provenance(
    config: Config,
    *,
    mode: str,
    inputs: dict[str, str],
    versions: dict[str, str],
    seeds: dict[str, int],
    gpu_uuids: list[str],
    frame_diagnostics: dict[str, Any] | None = None,
    qc: dict[str, Any] | None = None,
    preparation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """provenance の中身を組み立てる。

    `preparation` は調製の記録（ポーズごと）。**入力の構造に何をしたか**が
    入る: 鎖の切断とその処置、建てなかった未観測の残基、落とした残基、
    残した/置いたキャップ、置換した非標準残基、張られたジスルフィド。
    これが無いと「接触が無い」と「測れない」を読者が区別できない。
    """
    return {
        "kagigata_version": __version__,
        "analysis_version": ANALYSIS_VERSION,
        "ranking_version": RANKING_VERSION,
        "coord_frame": COORD_FRAME,
        "claims": CLAIMS,
        "created_at": time.time(),
        "mode": mode,
        "host": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "inputs": inputs,
        "preparation": preparation or {},
        "software_versions": versions,
        "gpu_uuids": gpu_uuids,
        "seeds": seeds,
        "config": config.dump(),
        "prolif_cutoffs": {
            "presence": _jsonable(PRESENCE_CUTOFFS),
            "strict": _jsonable(STRICT_CUTOFFS),
        },
        "score_formula": {
            "expression": (
                "w_occ*occupancy + w_rep*reproducibility + w_pers*persistence "
                "+ w_geo*geom_quality + w_pre*precision, then × interaction_prior"
            ),
            "weights": {
                "w_occupancy": config.ranking.w_occupancy,
                "w_reproducibility": config.ranking.w_reproducibility,
                "w_persistence": config.ranking.w_persistence,
                "w_geometry": config.ranking.w_geometry,
                "w_precision": config.ranking.w_precision,
            },
            "interaction_prior": config.ranking.interaction_prior,
            "profile": config.ranking.profile,
            "note": (
                "interaction_prior は既定で空（全種 1.0）。cuFEP の重みは Boresch 拘束の"
                "アンカー選択用に調整されたもので、ファーマコフォア重要度の事前分布では"
                "ない。流用すると疎水・芳香が系統的に沈む"
            ),
        },
        "frame_diagnostics": frame_diagnostics or {},
        "qc": qc or {},
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def write_provenance(path: str | Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    atomic_write_json(target, payload)
    return target


__all__ = ["build_provenance", "write_provenance"]
