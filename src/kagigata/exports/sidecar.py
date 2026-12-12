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
from ..io.claims import SNAPSHOT_CLAIMS
from ..io.schema import ANALYSIS_VERSION, CLAIMS, COORD_FRAME, RANKING_VERSION
from ..io.versions import SNAPSHOT_SCORE_VERSION
from ..io.vocabulary import SNAPSHOT_MODE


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

    **投入構造 1 つ（`mode=snapshot`）では別の式と別のクレームを書く。**
    レビュー指摘 [P2]: モードに関わらず MD の式・MD のクレーム・
    `ranking_version=3` を書いていたので、MD を 1 ns も流していない run の
    来歴が「占有率 0.40・再現性 0.25 …の重み付き和でスコアを付けた」と
    名乗っていた。出力 CSV のヘッダは同じ区別を既にしている（あちらは
    `ranking_version` を落として `snapshot_score_version` を出す）ので、
    **3 箇所のうち 1 箇所だけが MD のふりをしていた**ことになる。
    """
    single_frame = mode == SNAPSHOT_MODE
    payload: dict[str, Any] = {
        "kagigata_version": __version__,
        "analysis_version": ANALYSIS_VERSION,
        "coord_frame": COORD_FRAME,
        "claims": SNAPSHOT_CLAIMS if single_frame else CLAIMS,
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
        "score_formula": _snapshot_formula(config)
        if single_frame
        else {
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
    if single_frame:
        # **順位付けの版は名乗らない。** `score` が空のファイルに
        # `ranking_version=3` と書くのは「順位付けの版を当てた」という主張に
        # なる（出力 CSV のヘッダが同じ理由で落としている）。代わりに
        # 幾何スコアの版を出す。
        payload["snapshot_score_version"] = SNAPSHOT_SCORE_VERSION
    else:
        payload["ranking_version"] = RANKING_VERSION
    return payload


def _snapshot_formula(config: Config) -> dict[str, Any]:
    """投入構造 1 つの幾何スコアの式。**重みは有効値をそのまま出す。**

    `score_of` は計算できた項の重みで**再正規化する**ので、ここに書いた重みの
    和が 1 でも、個々の行で実際に効いた比率は違う。それを言わずに重みだけを
    出すと、読み手が行の値を手で再現できない。
    """
    settings = config.snapshot
    return {
        "expression": (
            "(w_geometry*Q_geom + w_strict*Q_strict + w_burial*Q_burial) / (計算できた項の重みの和)"
        ),
        "weights": {
            "w_geometry": settings.w_geometry,
            "w_strict": settings.w_strict,
            "w_burial": settings.w_burial,
        },
        "burial_saturate_a2": settings.burial_saturate_a2,
        "coord_tolerance_a": settings.coord_tolerance_a,
        "profile": settings.profile,
        "version": SNAPSHOT_SCORE_VERSION,
        "note": (
            "**MD の score とは別の量で、同じ尺度で比べてはいけない。** 入力も式も"
            "版定数も違う。順位付けるのは、投入した 1 つの構造でその接触の幾何が"
            "presence と strict のカットオフの窓のどこに入っているかであって、"
            "持続性でも再現性でも重要度でもない。欠けた項は 0 で埋めず、計算できた"
            "項の重みで再正規化する（測っていないものを「最低」として扱わないため）。"
            "観測されていない候補の行には合成値を出さない。"
            "相互作用種の事前重みは置かない（MD 経路と同じ理由）"
        ),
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
