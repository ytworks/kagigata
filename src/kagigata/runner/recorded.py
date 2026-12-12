"""完成した run が**自分で宣言した記録**を読む。

`report` と `reanalyze` は軌道も解析もやり直さない口なので、分母や宣言値を
**数え直さずに記録から取る**。数え直すと、記録が欠けたときに分母も一緒に縮んで
欠落が見えなくなる（実測: `rep1` の 1 フレームを抜くと 23/23 になった）。

読むのは成果物のディレクトリだけで、設定もマニフェストも見ない。読めないときは
`None` を返し、**現在の既定で埋めない** — 別の設定で作られた成果物に今の値を
書き込むと、成果物が「この run はこの値で作られた」と嘘を言う。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..files import read_json


def declared_frames_of(exports_dir: Path) -> dict[str, dict[str, int]] | None:
    """`frames_coverage.json` が宣言する**ポーズごと**の解析フレーム数。

    **照合対象（`frames.parquet`）とは独立した記録**である。無ければ `None`
    （そのときは記録から数えるしかなく、run まるごとの欠落しか見えない）。

    `runs_by_mode` を持たない旧記録では、`runs`（全 run）を**単一ポーズの
    宣言として**扱う。ポーズが 1 つなら同じものだからで、複数ポーズの旧成果物
    では分母が広くなる（その場合は再解析すれば正しくなる）。
    """
    from ..io.frames import COVERAGE_NAME, read_coverage

    path = exports_dir / COVERAGE_NAME
    if not path.exists():
        return None
    try:
        coverage = read_coverage(path)
    except (OSError, ValueError):
        return None

    def counts(raw: Any) -> dict[str, int]:
        found: dict[str, int] = {}
        for name, count in (raw or {}).items():
            try:
                found[str(name)] = int(count)
            except (TypeError, ValueError):
                continue
        return found

    by_mode = coverage.get("runs_by_mode")
    if isinstance(by_mode, dict) and by_mode:
        found = {str(mode): counts(runs) for mode, runs in by_mode.items()}
        return {mode: runs for mode, runs in found.items() if runs} or None
    runs = counts(coverage.get("runs"))
    if not runs:
        return None
    # **旧記録（形式 8 以前）はポーズの対応を持たない。** ここでは `None` を
    # 返し、ポーズごとの割り当ては `_declared_runs_of` の全 run 宣言と
    # **各ポーズの行**から書き出し側が決める（`_declared_for`）。
    #
    # レビュー指摘 [P2] 2 巡: 最初は推測で全ポーズに全 run を割り当てたので
    # 別ポーズのフレームが分母に入り（各 12/12 が 12/24）、次に記録から所属を
    # 復元して確定できない run を**落としたら**、後段が残った記録から分母を
    # 作り直して誤った値を検証済みと報告した。**行は記録が欠けても残る**ので、
    # 所属は行から取るのが正しい。
    del runs
    return None


def declared_runs_of(exports_dir: Path) -> dict[str, int] | None:
    """`frames_coverage.json` が宣言する run ごとの解析フレーム数（全ポーズ分）。

    ポーズの対応は持たないので、書き出し側が**各ポーズの行**と突き合わせる。
    """
    from ..io.frames import COVERAGE_NAME, read_coverage

    path = exports_dir / COVERAGE_NAME
    if not path.exists():
        return None
    try:
        coverage = read_coverage(path)
    except (OSError, ValueError):
        return None
    found: dict[str, int] = {}
    for name, count in (coverage.get("runs") or {}).items():
        try:
            found[str(name)] = int(count)
        except (TypeError, ValueError):
            continue
    return found or None


def frame_records_of(exports_dir: Path) -> list[dict[str, Any]] | None:
    """その行のフレーム記録。無ければ `None`（共起は未検証になる）。

    `None` のときは `select_points` が共起を確かめずに選ぶ（記録を書く前に
    作られた run のため）。記録があるのに読めないときも `None` に倒すが、
    その場合は `gc` が軌道を消さないので再解析で作り直せる。

    **ポーズごとの絞り込みは `write_queries_per_mode` が行う**（記録の
    `binding_mode_id` を見る）。ここで表に畳むとポーズ間で流用される。
    """
    from ..io.frames import FRAMES_NAME, read_frames

    path = exports_dir / FRAMES_NAME
    if not path.exists():
        path = path.with_suffix(".csv")
    if not path.exists():
        return None
    try:
        return read_frames(path)
    except Exception:  # pragma: no cover - 読めない記録は使わない
        return None


def recorded_reference_pdb(exports_dir: Path) -> str:
    """その行が解析した入力 PDB のパス。来歴から読む。無ければ空。

    **行が 0 件の成果物のために在る。** 普通は行の `reference_pdb` 列から取るが、
    接触が 1 件も無い行（`LIGAND_RESID_RANGE` で範囲を絞ったときなど）では
    行そのものが無い。実測（レビュー指摘 2 巡目 [P2]）— `report --pymol` が
    `load , receptor` という参照の無いスクリプトを書き、ビューアも参照構造なしで
    MD 用の説明文になった。
    """
    path = exports_dir / "provenance.json"
    if not path.is_file():
        return ""
    try:
        inputs = read_json(path).get("inputs") or {}
    except (OSError, ValueError):
        return ""
    return str(inputs.get("pdb") or "") if isinstance(inputs, dict) else ""


def recorded_config_of(exports_dir: Path) -> dict[str, Any] | None:
    """**その行を解析したときの設定**。`provenance.json` の `config` から読む。

    `resolved_config.yaml` は run に 1 つしか無く、**最後に走らせた設定**を持つ。
    `run --rows ben1` で 1 行だけ別の重みや半径で作り直すと、そのあとの
    `analyze --reanalyze --row ben2` が**他の行の設定で ben2 を採点する**
    （レビュー指摘 3 巡目 [P1]。実測で 48 行中 28 行のスコアと 48 行すべての
    順位が変わり、`A13-Hydrophobic-c2-s0` が 0.707296・4 位から 1.0・1 位に
    なった。シードでも再現し、ben2 の来歴に別の行のシードが載った）。

    行の来歴にはその行を解析したときの設定が丸ごと入っているので、そちらを使う。
    """
    path = exports_dir / "provenance.json"
    if not path.is_file():
        return None
    try:
        found = read_json(path).get("config")
    except (OSError, ValueError):
        return None
    return dict(found) if isinstance(found, dict) else None


def recorded_burial_of(meta: dict[str, Any]) -> tuple[dict[str, float], str]:
    """保存した記録から**面積と、それを測った版を一緒に**取る。

    レビュー指摘 3 巡目 [P2]: 版は `system.json` から、面積は `pose.json` の
    `provenance.system.snapshot` から読んでいた。**別の記録なので食い違う** —
    実測で、新しい `system.json`（A:13 が 37.9155 Å²）を書いたあと
    `pose.json` を更新する前に中断した状態では、`--reanalyze` が版の検査を通り、
    旧値 109.42 Å²・スコア 0.576792 を版 44 の結果として出した（同じ座標から
    計算した正しいスコアは 0.558553）。

    **1 つの記録から両方を読む。** 版が無ければ空文字を返す（呼び手が拒否する）。
    """
    snapshot = dict((meta or {}).get("snapshot") or {})
    found = snapshot.get("receptor_burial_a2")
    areas = (
        {str(key): float(value) for key, value in found.items()} if isinstance(found, dict) else {}
    )
    return areas, str(snapshot.get("burial_analysis_version") or "")


def recorded_coord_tolerance(root: Path) -> float | None:
    """その run の `resolved_config.yaml` が宣言した許容半径。無ければ `None`。

    **現在の既定で埋めない。** 別の設定で作られた成果物に今の値を書き込むと、
    絵が「この run はこの半径で作られた」と嘘を言う。

    これは run の**最後の**設定なので、行ごとの来歴より弱い
    （`row_coord_tolerance`）。行の来歴が引けないときの後退先である。
    """
    from ..config.load import load_recorded_config

    path = root / "resolved_config.yaml"
    if not path.is_file():
        return None
    try:
        return float(load_recorded_config(str(path), {}).snapshot.coord_tolerance_a)
    except Exception:  # pragma: no cover - 読めない設定は再解析が名指しで落とす
        return None


def row_coord_tolerance(exports_dir: Path) -> float | None:
    """**その行を解析したときの**宣言半径。`provenance.json` から読む。

    レビュー指摘 2 巡目 [P2]: `resolved_config.yaml` は run に 1 つしか無く、
    **最後に走らせた設定**を持つ。2 行を 1.5 Å で完走させたあと
    `run --rows ben1` で 1 行だけ 3.0 Å にすると、再計算していない `ben2` の
    来歴は 1.5 Å のままなのに、`report` はその行の絵も 3.0 Å で描いていた
    （run 全体の最後の設定を全行に当てていた）。

    行の来歴にはその行を解析したときの値が入っている（`score_formula`）ので、
    そちらを優先する。
    """
    from ..files import read_json

    path = exports_dir / "provenance.json"
    if not path.is_file():
        return None
    try:
        formula = read_json(path).get("score_formula") or {}
    except (OSError, ValueError):
        return None
    value = formula.get("coord_tolerance_a") if isinstance(formula, dict) else None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):  # pragma: no cover - 数値で書いている
        return None


__all__ = [
    "declared_frames_of",
    "declared_runs_of",
    "frame_records_of",
    "recorded_burial_of",
    "recorded_config_of",
    "recorded_coord_tolerance",
    "recorded_reference_pdb",
    "row_coord_tolerance",
]
