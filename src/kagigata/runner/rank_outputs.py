"""再順位付け後、同じ CSV に依存する出力を行単位で作り直す。"""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..config.schema import Config
from ..exports import write_csv
from ..exports.sidecar import build_provenance, write_provenance
from ..exports.viewer_html import VIEWER_NAME
from ..files import read_json
from ..io.frames import COVERAGE_NAME, FRAMES_NAME
from ..io.schema import RANKING_VERSION
from .rows import CSV_NAME, PYMOL_NAME, RowOutputs

_QUERY = re.compile(r"(?:kagiana_query|query_map)(?:\.pose_\d+)?\.csv")
_NETWORK = re.compile(r"lignetwork\.pose_\d+\.html")


def publish_rank(
    root: Path, output: RowOutputs, rows: list[dict[str, Any]], config: Config, version: str
) -> None:
    """派生物の生成に失敗しても、旧 CSV と来歴の組を壊さない。"""
    from .postrun import _write_report

    exports = output.exports_dir
    prior = exports / "provenance.json"
    provenance = read_json(prior) if prior.is_file() else {"analysis_version": version}
    updated = build_provenance(
        config,
        mode=str(rows[0].get("source_mode") or ""),
        inputs={},
        versions={},
        seeds={},
        gpu_uuids=[],
    )
    provenance["score_formula"] = updated["score_formula"]
    provenance["ranking_version"] = RANKING_VERSION
    recorded = provenance.get("config") or {}
    if recorded:
        recorded["ranking"] = updated["config"]["ranking"]
    settings = recorded.get("output") or {}

    # 行ディレクトリの直下で組み立てる。report が参照する md/ も元のまま引ける。
    with TemporaryDirectory(dir=exports.parent, prefix=".rank-") as work:
        staging = Path(work)
        csv = staging / CSV_NAME
        write_csv(csv, rows, analysis_version=version or None)
        write_provenance(staging / prior.name, provenance)
        files = {path.name for path in exports.iterdir() if path.is_file()}
        queries = {name for name in files if _QUERY.fullmatch(name)}
        diagrams = {name for name in files if _NETWORK.fullmatch(name)}
        if queries or diagrams or VIEWER_NAME in files or PYMOL_NAME in files:
            # 大きな parquet は読み取り専用の入力。コピーせず再出力器に渡す。
            for name in (FRAMES_NAME, Path(FRAMES_NAME).with_suffix(".csv").name, COVERAGE_NAME):
                if name in files:
                    (staging / name).symlink_to((exports / name).resolve())
            _write_report(
                root,
                outputs=[RowOutputs(output.row_id, staging, csv)],
                query=bool(queries),
                viewer=VIEWER_NAME in files,
                pymol=PYMOL_NAME in files,
                lignetwork=bool(diagrams),
                top_k=settings.get("kagiana_top_k", config.output.kagiana_top_k),
                min_occupancy=settings.get(
                    "lignetwork_min_occupancy", config.output.lignetwork_min_occupancy
                ),
            )
        generated = {
            path.name for path in staging.iterdir() if not path.is_symlink() and path.is_file()
        }
        for name in generated - {CSV_NAME}:
            (staging / name).replace(exports / name)
        for name in (queries | diagrams) - generated:
            (exports / name).unlink()
        csv.replace(output.csv_path)
