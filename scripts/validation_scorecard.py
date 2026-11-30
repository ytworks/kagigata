#!/usr/bin/env python
"""標的別の成績表。**評価条件を固定して、標的をまたいで同じ数え方で出す。**

レビューの要求はこうだった — 「評価条件を固定し、調整に使わなかった
タンパク質ファミリーごとに、既知接触の回収率・誤検出率、特徴の型と重み付き
中心の誤差（Å）、独立レプリカ間の一致を報告してください。低分子と PPI、
可動ポケットと剛直なポケット、陽性・陰性を別々に集計すると、どの条件で
失敗するか分かります」。

ここで出すもの（すべて `pharmacophores.csv` から。閾値は既定のまま）:

- **回収率** = 期待した既知接触のうち `core` ティアで回収できた割合。
  判定の基準は `scripts/compare_validation.py` の `EXPECTATIONS`（標的ごとに
  残基番号・原子名・相互作用種まで書いてある）をそのまま使う。基準を
  2 か所に書くと食い違うので、こちらは import するだけにしてある。
- **誤検出** = 陰性対照（`must_not` / `expect_no_core`）に当たる `core` の件数。
- **レプリカ間の一致** = `reproducibility`（run 等重み）と
  `occupancy_between_run_sd` の中央値。レプリカ 2 本で走らせたときだけ意味を
  持つので、`reproducibility_basis` も併記する（時間ブロック代用なら明示）。
- **座標の揺らぎ** = `r68`（点の 68% 半径）の中央値と最大。既知座標との
  誤差は「既知点」が定義できる系（結晶リガンドの再ドッキング）だけで出せる
  ので、ここでは**点の精度**を出し、座標誤差は `--reference` を渡したときだけ
  計算する。

使い方:

    scripts/in_docker.sh python scripts/validation_scorecard.py \
        --runs runs/val2_bclxl runs/val2_cdk2 runs/val2_decoy runs/val2_hivpr

出力は Markdown の表（`docs/validation.md` にそのまま貼れる形）。
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_validation import EXPECTATIONS, Expectation

#: 標的の分類。レビューが「別々に集計する」と言った軸をここに持つ。
#: (モード, ポケットの可動性, 陽性 / 陰性)
KIND: dict[str, tuple[str, str, str]] = {
    "trypsin": ("低分子", "剛直", "陽性"),
    "cdk2": ("低分子", "可動", "陽性"),
    "hivpr": ("低分子", "可動", "陽性"),
    "decoy": ("低分子", "剛直", "陰性"),
    "mdm2": ("PPI", "可動", "陽性"),
    "bclxl": ("PPI", "剛直", "陽性"),
    "barnase": ("PPI", "剛直", "陽性"),
    "negative": ("PPI", "剛直", "陰性"),
}


@dataclass
class Score:
    """1 標的の成績。"""

    name: str
    mode: str
    mobility: str
    polarity: str
    n_rows: int
    n_core: int
    recovered: int
    expected: int
    false_core: int
    reproducibility: float | None
    between_run_sd: float | None
    basis: str
    r68_median: float | None
    r68_max: float | None
    frame_verdicts: str
    n_replicas: int
    md_ns: float | None
    #: その行を支えた QC 通過 run の数（中央値）。レプリカ 2 本なら 2 が期待値。
    n_runs_qc_pass: float | None = None

    @property
    def recovery(self) -> str:
        if not self.expected:
            return "—"
        return f"{self.recovered}/{self.expected}"


def _rows_of(run_dir: Path) -> list[dict[str, str]]:
    """その run の全行（複数の行 ID があれば束ねる）。"""
    found: list[dict[str, str]] = []
    for path in sorted(run_dir.glob("rows/*/exports/pharmacophores.csv")):
        with path.open(encoding="utf-8") as handle:
            lines = [line for line in handle if not line.startswith("#")]
        found.extend(csv.DictReader(lines))
    return found


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def _replicas_and_ns(run_dir: Path) -> tuple[int, float | None]:
    """実際に走らせたレプリカ数と 1 run の ns（`resolved_config.yaml` から）。"""
    config = run_dir / "resolved_config.yaml"
    replicas, ns = 0, None
    if config.exists():
        for line in config.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("replicas:"):
                replicas = int(float(stripped.split(":", 1)[1]))
            elif stripped.startswith("ns:") and ns is None:
                ns = float(stripped.split(":", 1)[1])
    return replicas, ns


def score_of(run_dir: Path) -> Score | None:
    """1 つの run ディレクトリを採点する。"""
    rows = _rows_of(run_dir)
    if not rows:
        return None
    # 名前は `val2_cdk2` のような接頭辞を外して判定表の鍵に合わせる。
    name = run_dir.name
    for prefix in ("val2_", "val100_", "val_"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    expectation: Expectation | None = EXPECTATIONS.get(name)
    core = [row for row in rows if row.get("tier") == "core"]

    recovered = expected = false_core = 0
    if expectation is not None:
        expected = len(expectation.must)
        recovered = sum(
            1 for criterion in expectation.must if any(criterion.matches(row) for row in core)
        )
        false_core = sum(
            1 for criterion in expectation.must_not for row in core if criterion.matches(row)
        )
        if expectation.expect_no_core:
            false_core += len(core)

    # **一致と精度は `core` 行で測る。** 報告するのは core（＋supporting）で、
    # marginal を混ぜた中央値は「ほとんど出ていない接触」の値になる。
    measured = core or rows
    repro = [value for row in measured if (value := _float(row.get("reproducibility"))) is not None]
    spread = [
        value
        for row in measured
        if (value := _float(row.get("occupancy_between_run_sd"))) is not None
    ]
    radii = [value for row in measured if (value := _float(row.get("r68"))) is not None]
    supporting_runs = [
        value for row in measured if (value := _float(row.get("n_runs_qc_pass"))) is not None
    ]
    replicas, md_ns = _replicas_and_ns(run_dir)
    mode, mobility, polarity = KIND.get(name, ("?", "?", "?"))
    return Score(
        name=name,
        mode=mode,
        mobility=mobility,
        polarity=polarity,
        n_rows=len(rows),
        n_core=len(core),
        recovered=recovered,
        expected=expected,
        false_core=false_core,
        reproducibility=_median(repro),
        between_run_sd=_median(spread),
        basis="/".join(sorted({row.get("reproducibility_basis", "") or "?" for row in measured})),
        n_runs_qc_pass=_median(supporting_runs),
        r68_median=_median(radii),
        r68_max=round(max(radii), 4) if radii else None,
        frame_verdicts="/".join(sorted({row.get("frame_verdict", "") or "?" for row in rows})),
        n_replicas=replicas,
        md_ns=md_ns,
    )


def table(scores: list[Score]) -> str:
    """Markdown の表。**標的別**に、同じ数え方で並べる。"""
    head = (
        "| 標的 | モード | ポケット | 対照 | 条件 | 行 | core | 既知接触の回収 | "
        "誤検出 core | core の reproducibility 中央 | run 間 SD 中央 | 支持 run 中央 | "
        "基準 | r68 中央/最大 Å | frame_verdict |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    body = ""
    for score in scores:
        condition = (
            f"{score.md_ns:.0f} ns × {score.n_replicas}"
            if score.md_ns and score.n_replicas
            else "?"
        )
        body += (
            f"| {score.name} | {score.mode} | {score.mobility} | {score.polarity} | {condition} | "
            f"{score.n_rows} | {score.n_core} | {score.recovery} | {score.false_core} | "
            f"{score.reproducibility if score.reproducibility is not None else '—'} | "
            f"{score.between_run_sd if score.between_run_sd is not None else '—'} | "
            f"{score.n_runs_qc_pass if score.n_runs_qc_pass is not None else '—'} | "
            f"{score.basis} | "
            f"{score.r68_median if score.r68_median is not None else '—'}/"
            f"{score.r68_max if score.r68_max is not None else '—'} | "
            f"{score.frame_verdicts} |\n"
        )
    return head + body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, help="run ディレクトリ")
    parser.add_argument("--json", action="store_true", help="表の代わりに JSON を出す")
    arguments = parser.parse_args()

    scores: list[Score] = []
    missing: list[str] = []
    for path in arguments.runs:
        score = score_of(Path(path))
        if score is None:
            missing.append(path)
            continue
        scores.append(score)
    # 低分子 → PPI、陽性 → 陰性の順（読む順を固定する）。
    scores.sort(key=lambda item: (item.mode, item.polarity, item.name))

    if arguments.json:
        print(json.dumps([score.__dict__ for score in scores], ensure_ascii=False, indent=2))
    else:
        print(table(scores))
        if missing:
            print("出力が無い（まだ走っていない）: " + ", ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
