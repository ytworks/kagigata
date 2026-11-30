"""フレーム単位の生記録（`frames.parquet`）。**統計はここから再計算できる。**

レビュー指摘 [P1] `runner/postrun.py:410`: `gc --level results` と
`run --keep results` が XTC を消すのに、**`frames.parquet` を書き出す経路が
無かった**。集計 CSV だけでは共起・寿命・別のブロック長による信頼区間を復元
できない。README と `output.keep` の説明が約束していたものが存在しなかった。

計画 §1.3 が求めているのはこれである —「`frames.parquet`（フレーム単位の生記録。
**統計は全てここから再計算できる**）」。§7 の保持レベルも、この前提で
「軌道を捨てても parquet があるから統計は再計算できる」と言っている。

## 何を記録するか

1 行 = (run, frame, 相互作用の束, 成立したか)。束の同定は出力 CSV と同じ鍵
（鎖・残基番号・相互作用種・リガンドフィーチャ）で、**出力 CSV の行と突き合わせ
られる**ようにする。

**欠測と「接触なし」を区別する。** `present=False` は「そのフレームを解析して
接触が無かった」であり、行が存在しないのは「そのフレームを解析していない」。
混ぜると占有率の分母が狂う。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: `frames.parquet` の列。**出力 CSV と同じ鍵**で束を同定する。
FRAME_COLUMNS: tuple[str, ...] = (
    "run_id",
    "frame",
    "protein_chain",
    "protein_resseq",
    "protein_resname",
    "interaction_type",
    "ligand_feature_id",
    # 成立したか。**欠測（行が無い）とは別**である。
    "present",
    # strict のカットオフでも成立したか。
    "strict",
    # 幾何。再解析で別のカットオフを当てるのに要る。
    "distance_a",
    "angle_deg",
    # 参照座標系に戻した点。**座標まで残すので、別のブロック長での位置統計も
    # 再計算できる。**
    "x",
    "y",
    "z",
)

FRAMES_NAME = "frames.parquet"


def frame_rows(groups: list[Any]) -> list[dict[str, Any]]:
    """束からフレーム単位の行を作る。

    `series_by_run` は run ごとの成立／不成立の列なので、そこから全フレームを
    出す。**成立していないフレームも書く**（`present=False`）。書かないと
    「解析していない」と区別できない。
    """
    rows: list[dict[str, Any]] = []
    for group in groups:
        points = {
            (run_id, int(frame)): point
            for run_id, frames in group.frames_by_run.items()
            for frame, point in zip(frames, group.points_by_run.get(run_id, []), strict=False)
        }
        for run_id, series in group.series_by_run.items():
            for frame, present in enumerate(series.tolist()):
                point = points.get((run_id, frame))
                rows.append(
                    {
                        "run_id": run_id,
                        "frame": int(frame),
                        "protein_chain": group.protein_chain,
                        "protein_resseq": int(group.protein_resseq),
                        "protein_resname": group.protein_resname,
                        "interaction_type": group.interaction,
                        "ligand_feature_id": group.ligand_feature_id,
                        "present": bool(present),
                        "strict": (run_id, int(frame)) in group.strict_frames,
                        "distance_a": None,
                        "angle_deg": None,
                        "x": float(point[0]) if point is not None else None,
                        "y": float(point[1]) if point is not None else None,
                        "z": float(point[2]) if point is not None else None,
                    }
                )
    return rows


def write_frames(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """`frames.parquet` を書く。pyarrow が無ければ CSV に落とす。

    **落とすときも書く。** 書かずに済ませると、`gc --level results` が
    「parquet があるから軌道を捨ててよい」という前提のまま軌道を消す。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return _write_csv_fallback(target.with_suffix(".csv"), rows)

    table = pa.table({name: [row.get(name) for row in rows] for name in FRAME_COLUMNS})
    pq.write_table(table, target)
    return target


def _write_csv_fallback(path: Path, rows: list[dict[str, Any]]) -> Path:
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FRAME_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_frames(path: str | Path) -> list[dict[str, Any]]:
    """`frames.parquet` を読む。再解析と検査に使う。"""
    target = Path(path)
    if target.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(target).to_pylist()
    import csv

    with target.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


__all__ = ["FRAMES_NAME", "FRAME_COLUMNS", "frame_rows", "read_frames", "write_frames"]
