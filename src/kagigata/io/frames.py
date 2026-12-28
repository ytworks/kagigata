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

import json
import os
from pathlib import Path
from typing import Any

from ..files import atomic_write

#: `frames.parquet` の列。**出力 CSV と同じ鍵**で束を同定する。
FRAME_COLUMNS: tuple[str, ...] = (
    "run_id",
    "frame",
    # **どの結合モード（ポーズ）の観測か。**
    #
    # レビュー指摘 [P1]: 共起の照合表をポーズ間で共用していたので、
    # `pose_1` で共起する 2 点があると `report --query` が `pose_0` にも
    # 2 点を出した。モードを記録に持てば、照合を対象ポーズに絞れる。
    "binding_mode_id",
    "protein_chain",
    "protein_resseq",
    # **挿入コード。** これが無いと記録から入力 PDB の残基へ戻れない
    # （`113` と `113A` が同じ行に見える。レビュー指摘 [P1]）。
    "protein_icode",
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
    "angles_json",
    "observation_id",
    # 関与した原子名（`;` 区切り）。**別のカットオフを当てるには、どの原子対が
    # その距離だったのかが要る。**
    "protein_atoms",
    "ligand_atoms",
    # **その点の座標を決めた fdef フィーチャの定義原子**（`;` 区切り）。
    #
    # 接触原子（`ligand_atoms`）とは別の量である。レビュー指摘 [P1]:
    # 「同じ点か」を接触原子で判定して両方向に誤った — トルエンの同じ環への
    # C2 と C4 の接触は接触原子が互いに素なので 1 つの環中心に 2 点を要求し、
    # 中性酢酸の二座観測では 2 つの酸素の記録に観測全体の `X2;X3` が共通で
    # 書かれるので 2.30 Å 離れた 2 座標を 1 点に畳んだ。
    "point_atoms",
    # 参照座標系に戻した点。**座標まで残すので、別のブロック長での位置統計も
    # 再計算できる。**
    "x",
    "y",
    "z",
)

FRAMES_NAME = "frames.parquet"

#: 網羅性の記録。`frames.parquet` の隣に置く。
COVERAGE_NAME = "frames_coverage.json"

#: 記録の形式。**列を増やしたら、または網羅性の記録に項目を足したら上げる。**
#: `gc` が「古い形式で原子対・幾何の列が足りない記録」や「セグメントの一覧を
#: 持たない網羅性の記録」を受け取らないようにするための番号（レビュー指摘 [P1]）。
#:
#: 9 — 網羅性の記録に `runs_by_mode`（ポーズごとの run とフレーム数）を足した。
#: 共起の照合はポーズごとなのに宣言がポーズを持たず、**別ポーズの run が
#: 分母に入っていた**（各 12/12 が 12/24 になった）。
#: 8 — フレーム記録に `point_atoms`（その点の座標を決めた fdef フィーチャの
#: 定義原子）を足した。接触原子しか無かったので、「同じ点か」の判定が
#: 両方向に誤っていた（同じ環への別面の接触を 2 点、二座観測の 2 座標を 1 点）。
#: 7 — 出力 CSV に `ligand_icode` を足した（PPI の `505` と `505A`）。
#: 6 — フレーム記録に `protein_icode` を足した。無かったので、記録から
#: 入力 PDB の残基へ戻れなかった（`113` と `113A` が同じ行に見えた）。
#: 5 — セグメントの同定に SHA-256 と相対パスを足した。**同名・同サイズで
#: 内容の違うファイル**（強制再実行で退避した旧試行と現行）を区別できて
#: いなかったので、未解析の軌道が消えていた。
#: 4 — フレーム記録に `binding_mode_id` を足した（共起の照合をポーズに絞る）。
#: 3 — 網羅性の記録に `segments`（解析したセグメントの名前と大きさ）を足した。
#: 2 — フレーム記録に原子対と幾何の列を足した。
FRAMES_FORMAT = 10

#: この列が無い記録は使えない。**再解析に必須の列だけ**を挙げる。
#: 統計を再計算するには (run, frame) と成立・幾何・関与原子が要る。
REQUIRED_FRAME_COLUMNS: tuple[str, ...] = (
    "run_id",
    "frame",
    # **どの結合モード（ポーズ）の観測か。**
    #
    # レビュー指摘 [P1]: 共起の照合表をポーズ間で共用していたので、
    # `pose_1` で共起する 2 点があると `report --query` が `pose_0` にも
    # 2 点を出した。モードを記録に持てば、照合を対象ポーズに絞れる。
    "binding_mode_id",
    "present",
    "strict",
    "distance_a",
    "angle_deg",
    "protein_atoms",
    "ligand_atoms",
)


def segment_identity(path: str | Path, root: str | Path | None = None) -> dict[str, Any]:
    """軌道セグメントの同定情報。**内容のハッシュまで取る。**

    レビュー指摘 [P1]: (名前, バイト数) で同一性を見ていたので、**強制再実行で
    旧試行を `previous.0/` へ退避し、同じ名前・同じ大きさで内容の違う XTC を
    置くと、未解析の現行ファイルが削除された**。実測 — 40 フレームの 2 本は
    どちらも 122,152 バイトで、SHA-256 だけが違う。

    セグメントは追記しない設計なので中身は変わらない。だから**内容のハッシュが
    同一性の証拠**になる。17 MB × ポーズ数を解析のたびに 1 回読むコストは、
    「未解析の軌道を失う」という取り返しのつかない損失に対して安い。

    `root` を渡すとそこからの相対パスも残す（`previous.<n>/` の下にある
    同名ファイルと区別するため）。
    """
    import hashlib

    target = Path(path)
    try:
        size = int(target.stat().st_size)
    except OSError:
        size = -1
    digest = ""
    try:
        hasher = hashlib.sha256()
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
    except OSError:
        digest = ""
    identity: dict[str, Any] = {"name": target.name, "size": size, "sha256": digest}
    if root is not None:
        try:
            identity["path"] = str(target.resolve().relative_to(Path(root).resolve()))
        except (OSError, ValueError):
            identity["path"] = target.name
    return identity


def write_coverage(
    path: str | Path,
    frames_by_run: dict[str, int],
    segments_by_run: dict[str, list[dict[str, Any]]] | None = None,
    runs_by_mode: dict[str, dict[str, int]] | None = None,
    sampling: dict[str, Any] | None = None,
) -> Path:
    """**何を解析したか**を書く。`gc` がこれと記録を突き合わせる。

    レビュー指摘 [P1]: 記録に run ID があるかだけを見ていたので、
    **40 フレームの軌道に対してフレーム 0 だけを記録しても軌道を消せた**。
    「どれだけ解析したか」は記録からは分からない（接触 0 のフレームも書くが、
    書き漏らしと区別が付かない）ので、解析した側が宣言する。

    **セグメントの一覧も要る。** レビュー指摘 [P1]（2 巡目）: 40 フレームを
    解析して記録も 40 フレームある run に、あとから `traj.001.xtc` を足すと、
    記録同士は 40/40 で合うのに**実軌道は 80 フレーム**になる。それでも
    `gc --level results` が両方消していた。どのセグメントを解析したのかを
    残しておけば、未解析のセグメントを残せる。
    """
    from ..files import atomic_write_json

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        target,
        {
            "format": FRAMES_FORMAT,
            "sampling": sampling or {},
            "columns": list(FRAME_COLUMNS),
            "runs": {str(name): int(count) for name, count in frames_by_run.items()},
            # **ポーズごとの run とフレーム数。**
            #
            # レビュー指摘 [P2]: 共起の照合は結合モードごとに行うのに、解析
            # フレーム数の宣言はポーズを持っていなかった。実測（`pose_0` と
            # `pose_1` に各 1 レプリカ・12 フレーム）— 各ポーズのレポートに
            # **別ポーズの run が 0/12 として載り**、分母が 24 になった。
            # `runs` は `gc` が使う全 run の一覧なので変えず、ここに対応を足す。
            "runs_by_mode": {
                str(mode): {str(name): int(count) for name, count in runs.items()}
                for mode, runs in (runs_by_mode or {}).items()
            },
            # run ごとに解析したセグメント（名前と大きさ）。
            "segments": {str(name): list(items) for name, items in (segments_by_run or {}).items()},
        },
    )
    return target


def read_coverage(path: str | Path) -> dict[str, Any]:
    """網羅性の記録を読む。無ければ空の辞書。"""
    from ..files import read_json

    target = Path(path)
    if not target.exists():
        return {}
    try:
        return read_json(target)
    except (OSError, ValueError):
        return {}


def frame_rows(groups: list[Any], binding_mode_id: str = "") -> list[dict[str, Any]]:
    """束から**観測単位**の行を作る。

    **1 行 = 1 観測の 1 点**である。ほとんどの観測は点が 1 つなので 1 行だが、
    二座配位（ProLIF が 1 観測で 2 つの酸素を返す）では点が 2 つになるので
    2 行書く。サブサイトへの紐づけは座標の近さで行うので（`exports/cooccurrence.py`）、
    片方を落とすとそのサブサイトを支持する記録が 0 件になり、共起が未検証に倒れる。

    レビュー指摘 [P1]: 以前は `(run, frame)` を鍵に
    した辞書から書いていたので、(a) `distance_a` / `angle_deg` が常に空で、
    (b) **同一 run・同一フレームに 2 つの原子対があると最後の 1 件だけが
    残った**。`gc --level results` はこのファイルの存在だけで XTC を消すので、
    消えたあとで幾何統計を再現できない — 「統計は全てここから再計算できる」
    （計画 §1.3）が嘘になっていた。

    成立しなかったフレームも 1 行書く（`present=False`）。書かないと
    「解析していない」と区別できず、占有率の分母が狂う。
    """
    rows: list[dict[str, Any]] = []
    for group in groups:
        # **候補の行は書かない。** あれは主の行から導いたもので、観測そのものでは
        # ない（`analysis/candidates.py`）。位置は「主の行が観測したフレーム」と
        # fdef の定義（`point_definition` 列）から決まるので、ここに書かなくても
        # 再現できる。書くとフレーム数 × 候補数の行が増えるだけで、新しい観測は
        # 1 つも入らない（実測: インドールの 1 接触で記録が 200 → 1,400 行）。
        if getattr(group, "candidate_of", None) is not None:
            continue
        base = {
            "binding_mode_id": binding_mode_id,
            "protein_chain": group.protein_chain,
            "protein_resseq": int(group.protein_resseq),
            # **挿入コードも残す。** これが無いと Parquet から入力 PDB の
            # 残基へ戻れない（`113` と `113A` が同じ行に見える）。
            "protein_icode": group.protein_icode,
            "protein_resname": group.protein_resname,
            "interaction_type": group.interaction,
            "ligand_feature_id": group.ligand_feature_id,
        }
        # 1) 観測のあったものを全部書く（同一フレームに複数あっても全部）。
        seen: set[tuple[str, int]] = set()
        for record in getattr(group, "records", ()):
            point = record.point
            seen.add((record.run_id, int(record.frame)))
            rows.append(
                {
                    **base,
                    "run_id": record.run_id,
                    "frame": int(record.frame),
                    "present": True,
                    "strict": bool(record.strict),
                    "distance_a": _finite(record.distance_a),
                    "angle_deg": _finite(record.angle_deg),
                    "angles_json": json.dumps(
                        {key: _finite(value) for key, value in getattr(record, "angles", ())},
                        sort_keys=True,
                        allow_nan=False,
                    ),
                    "observation_id": getattr(record, "observation_id", None),
                    "protein_atoms": record.protein_atoms,
                    "ligand_atoms": record.ligand_atoms,
                    "point_atoms": record.point_atoms,
                    "x": float(point[0]) if point is not None else None,
                    "y": float(point[1]) if point is not None else None,
                    "z": float(point[2]) if point is not None else None,
                }
            )
        # 2) 解析したが成立しなかったフレームを書く。
        for run_id, series in group.series_by_run.items():
            for frame in range(len(series)):
                if (run_id, frame) in seen:
                    continue
                rows.append(
                    {
                        **base,
                        "run_id": run_id,
                        "frame": int(frame),
                        "present": False,
                        "strict": False,
                        "distance_a": None,
                        "angle_deg": None,
                        "angles_json": None,
                        "observation_id": None,
                        "protein_atoms": "",
                        "ligand_atoms": "",
                        "point_atoms": "",
                        "x": None,
                        "y": None,
                        "z": None,
                    }
                )
    return rows


def _finite(value: Any) -> float | None:
    """NaN は None にする。**「測っていない」と 0 を混ぜない。**"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else number


def frame_records_path(exports_dir: str | Path) -> Path | None:
    """フレーム単位の記録の場所。parquet が無ければ CSV フォールバック。

    **読み分けを 1 か所にする。** レビュー指摘 [P1]: `gc` は CSV
    フォールバックも読むのに、完了判定は parquet しか見ていなかったので、
    **正しい 0〜499 の CSV があるのに再計算へ戻された**。
    """
    exports = Path(exports_dir)
    parquet = exports / FRAMES_NAME
    if parquet.exists():
        return parquet
    fallback = parquet.with_suffix(".csv")
    return fallback if fallback.exists() else None


def analysed_frames(exports_dir: str | Path, run_id: str) -> set[int]:
    """その run について**記録に実在するフレーム番号**。読めなければ空。

    完了判定（`runner/md_job.py`）と `gc` が同じ読み方をするための入口。
    """
    path = frame_records_path(exports_dir)
    if path is None:
        return set()
    try:
        records = read_frames(path)
    except (OSError, ValueError, KeyError):
        return set()
    found: set[int] = set()
    for record in records:
        if str(record.get("run_id") or "") != run_id:
            continue
        try:
            found.add(int(record.get("frame")))
        except (TypeError, ValueError):
            continue
    return found


def write_frames(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """`frames.parquet` を書く。pyarrow が無ければ CSV に落とす。

    **落とすときも書く。** 書かずに済ませると、`gc --level results` が
    「parquet があるから軌道を捨ててよい」という前提のまま軌道を消す。

    **アトミックに置く**（一時ファイル → `os.replace`）。直接書くと、
    ディスクが尽きたり落ちたりしたときに**途中まで書かれたファイルが残り、
    `gc` がそれを完成品と誤認して軌道を消す** — 計画 §7 が挙げる最悪の
    失敗モードがこれである。読めるかどうかの検査は `gc` 側にもあるが、
    そこに頼る前にここで作らないほうがよい。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return _write_csv_fallback(target.with_suffix(".csv"), rows)

    table = pa.table({name: [row.get(name) for row in rows] for name in FRAME_COLUMNS})
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        pq.write_table(table, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _write_csv_fallback(path: Path, rows: list[dict[str, Any]]) -> Path:
    import csv

    with atomic_write(path, newline="") as handle:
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


__all__ = [
    "COVERAGE_NAME",
    "FRAMES_FORMAT",
    "FRAMES_NAME",
    "FRAME_COLUMNS",
    "REQUIRED_FRAME_COLUMNS",
    "analysed_frames",
    "frame_records_path",
    "frame_rows",
    "read_coverage",
    "read_frames",
    "segment_identity",
    "write_coverage",
    "write_frames",
]
