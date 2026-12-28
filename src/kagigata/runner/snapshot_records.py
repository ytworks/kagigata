"""投入構造 1 つの run を**再解析してよいか**の門。

`analyze --reanalyze` は構造を作り直さない口なので、保存した記録と設定が
食い違ったまま採点すると**成果物の来歴が構造と合わなくなる**。`run` 側は
構造を作り直せるが、こちらはできないので**名指しで拒否して作り直しを案内する**。

検めるのは 3 つ:

1. **整形条件**（`prep.ph` など）— 参照構造の照合はファイルの中身しか見ない
   ので、条件の違いは素通りする
2. **埋没度の版と、2 つの記録の一致** — 採点が読むのは `pose.json` で、版だけを
   `system.json` から読んでいたので**片方だけ新しい状態で検査を通っていた**
3. **調製シード** — 行の来歴が引けず run の設定で採点するときに、保存構造と
   食い違っていないかを見る
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config.schema import Config
from ..files import read_json
from ..inputs.ligand_file import read_posed_ligand
from ..inputs.rows import SnapshotRow
from ..io.versions import ANALYSIS_VERSION, PREP_CONDITIONING_VERSION
from ..prep.reference import check_snapshot_conditions_unchanged
from ..prep.snapshot_reuse import (
    check_snapshot_reusable_seed,
    check_snapshot_selection,
    compatible_snapshot_versions,
)
from .recorded import recorded_burial_of
from .retention import PostRunError


def check_recorded_formula(exports_dir: Any, config: Config, *, row_id: str) -> None:
    """行が記録した**採点式**と、これから使う設定が同じか。

    レビュー指摘 4 巡目 [P2]: 行の来歴から `config` だけが欠けた成果物では、
    シードと pH が同じなら門を通ってしまい、**`score_formula` に元の重み
    （0.45 / 0.20 / 0.35）と半径 1.5 Å が残っていても他の行の設定で再採点して
    いた**（48 件中 28 件のスコア、全 48 件の順位）。

    **「復元できたか」で飛ばしてはいけない**（レビュー指摘 5 巡目 [P2]）。
    `provenance.config.snapshot` **だけ**が欠けた記録では、復元した設定の
    欠けた項目が**既定値で埋まる**ので「復元済み」になり、照合を飛ばして
    既定の採点で上書きしていた（実測: geometry-only で走らせた行の
    `score_formula` に重み 1/0/0・半径 3.0 Å が残っているのに、A13 が
    1.0・1 位から 0.71349・4 位になった）。

    だから**常に照合する**。記録が完全なら自明に一致するので、通る行は通る。
    `score_formula` はその行を採点したときの重みと半径を持っているので、
    設定がどう復元されたかに関わらず食い違いは見える。
    """
    path = Path(exports_dir) / "provenance.json"
    if not path.is_file():
        return
    try:
        formula = read_json(path).get("score_formula") or {}
    except (OSError, ValueError):
        return
    if not isinstance(formula, dict):
        return
    settings = config.snapshot
    wanted: dict[str, float] = {
        "w_geometry": float(settings.w_geometry),
        "w_strict": float(settings.w_strict),
        "w_burial": float(settings.w_burial),
    }
    stored_weights = formula.get("weights")
    differs: dict[str, Any] = {}
    if isinstance(stored_weights, dict):
        for name, now in wanted.items():
            was = stored_weights.get(name)
            if was is not None and float(was) != now:
                differs[name] = {"stored": float(was), "requested": now}
    for name, now in (
        ("coord_tolerance_a", float(settings.coord_tolerance_a)),
        ("burial_saturate_a2", float(settings.burial_saturate_a2)),
    ):
        was = formula.get(name)
        if was is not None and float(was) != now:
            differs[name] = {"stored": float(was), "requested": now}
    if not differs:
        return
    raise PostRunError(
        "scoring_settings_differ",
        f"行 {row_id} をこれから採点する設定が、**その行を採点した式と食い違う**"
        f"（{differs}）。"
        "このまま上書きすると、来歴に残っている式と出力の数値が合わなくなる",
        "その行を `kagigata run --mode snapshot --rows " + row_id + "` で"
        "作り直すか、来歴の式と同じ設定を `resolved_config.yaml` に書くこと",
    )


def check_snapshot_reanalyzable(
    poses: list[Any], config: Config, *, row_id: str, row: SnapshotRow
) -> None:
    """保存した記録で再解析してよいか。**駄目なら名指しで拒否する。何も書かない。**"""
    # **整形条件も検める**（レビュー指摘 [P1]）。
    #
    # ここは `resolved_config.yaml` を読んで解析をやり直す口なので、
    # 設定と保存した構造が食い違っていたら、**成果物に書く来歴が
    # 構造と合わなくなる**（pH 7.4 で作られた構造の provenance に
    # 「pH 5.0」と書く）。参照構造の照合（上の (a)(b)）はファイルの
    # 中身しか見ないので、整形条件の違いは素通りする。
    #
    # `run` 側は書く前に同じ門を通すようにしたが、設定ファイルは
    # 人が手で直せるので、読む側でも検める。

    posed = read_posed_ligand(row.ligand_sdf) if row.ligand_sdf is not None else None
    for pose in poses:
        # **採点に使う面積と、その版を同じ記録から読む**
        # （レビュー指摘 3 巡目 [P2]）。
        #
        # 版は `system.json`、面積は `pose.json` の
        # `provenance.system.snapshot` から読んでいた。**別の記録なので
        # 食い違う** — 実測で、新しい `system.json`（A:13 が 37.9155 Å²）を
        # 書いたあと `pose.json` を更新する前に中断した状態では、版の検査を
        # 通って旧値 109.42 Å²・スコア 0.576792 が版 44 の結果として出た
        # （同じ座標からの正しいスコアは 0.558553）。
        #
        # 採点が読むのは `pose.json` なので、**そちらを基準にする**。
        # `system.json` も読めるなら面積の一致まで照合する。
        used = dict((pose.provenance or {}).get("system") or {})
        areas, was = recorded_burial_of(used)
        meta_path = pose.system_dir / "system.json"
        stored_meta: dict[str, Any] = {}
        if meta_path.is_file():
            stored_meta = read_json(meta_path)
            stored_areas, stored_was = recorded_burial_of(stored_meta)
            if (stored_areas, stored_was) != (areas, was):
                raise PostRunError(
                    "burial_records_disagree",
                    f"行 {row_id} の埋没度が 2 つの記録で違う"
                    f"（`pose.json` は版 {was or '不明'} の {len(areas)} 残基、"
                    f"`system.json` は版 {stored_was or '不明'} の"
                    f" {len(stored_areas)} 残基）。**採点が読むのは"
                    " `pose.json` なので、どちらが現在のものか決められない**",
                    "`kagigata run --mode snapshot --force-rerun prep_snapshot` で"
                    "構造を作り直すこと（数秒で終わる）",
                )
        # **埋没度を測った版を検める**（レビュー指摘 2 巡目 [P1]）。
        #
        # 面積は構造の隣に保存してあり、ここは**作り直さない口**なので、
        # 別の版で測った値をそのまま新しい版の CSV に載せることになる
        # （実測: 版 42 で作った構造を版 44 で再解析すると、A:13 が
        # 108.60 Å²・スコア 0.576792 のまま残る。正しくは 37.4539 Å²・
        # 0.554514）。`run` は構造を作り直せるが、こちらはできないので
        # 名指しで拒否して作り直しを案内する。
        #
        # **`system.json` が無くても飛ばさない。** 採点は `pose.json` から
        # 読むので、こちらの版だけで判定できる。
        # **調製の仕方も検める**（レビュー指摘 6 巡目 [P2]）。
        #
        # `run` の再開は構造の記録の `planar_nh_aligned` を見て作り直すが、
        # ここは埋没度の版しか見ていなかった。**古い記録にも版 45 がある**ので
        # 素通りし、古い水素配置のまま成功していた（実測: 同じ MDM2 の出力で、
        # 通常再開は 61 行で Trp23 のドナーがクエリ先頭に入るのに、
        # `analyze --reanalyze` は 59 行のまま成功し、両方が解析版 45 を名乗った）。
        #
        # こちらは作り直せないので、名指しで拒否して再調製を案内する。
        snapshot = (stored_meta or used).get("snapshot", {})
        conditioning = str(snapshot.get("conditioning_version") or "")
        pose_conditioning = str((used.get("snapshot") or {}).get("conditioning_version") or "")
        if pose_conditioning != conditioning:
            raise PostRunError(
                "conditioning_records_disagree",
                f"行 {row_id} の整形版が pose.json と system.json で一致しない",
                "run --mode snapshot --force-rerun prep_snapshot で再調製すること",
            )
        structure_ok, burial_ok = compatible_snapshot_versions(row, snapshot)
        if not structure_ok:
            raise PostRunError(
                "stale_hydrogens",
                f"行 {row_id} の保存した構造は整形の版 {conditioning or '不明'} で"
                f"作られていて、いまの版は {PREP_CONDITIONING_VERSION} である。"
                "**別の整形で作った構造**を新しい版の結果として出すことになる",
                "`kagigata run --mode snapshot --force-rerun prep_snapshot` で"
                "構造を作り直すこと（数秒で終わる）",
            )
        if not burial_ok:
            raise PostRunError(
                "stale_burial",
                f"行 {row_id} の保存した埋没度は解析版 {was or '不明'} で"
                f"測ったもので、いまの版は {ANALYSIS_VERSION} である。"
                "**別の定義で測った面積を新しい版の結果として出すことになる**",
                "`kagigata run --mode snapshot --force-rerun prep_snapshot` で"
                "構造を作り直すこと（数秒で終わる）",
            )
        # **調製シードも検める。** 行の来歴が引けなかったときは run の
        # 設定で採点するので、保存構造と食い違っていないかをここで見る
        # （レビュー指摘 3 巡目 [P1] の後半: ben2 の来歴に別の行のシードが
        # 載り、その値から導くシード 824338759 と、使った構造の記録
        # 128950770 が違っていた）。
        # **`system.json` が無くても飛ばさない**（レビュー指摘 4 巡目 [P2]）。
        # 採点が読む `pose.json` にも `hydrogen_seed` が残っているので、そちらで
        # 照合できる（実測: `system.json` が欠けると、`pose.json` に
        # `hydrogen_seed=128950770` が残るのに照合が省かれ、新しい来歴の基準
        # シード 91234 から導く 824338759 と食い違ったまま通った）。
        # **整形条件もシードも、`system.json` が無ければポーズの記録で照合する**
        # （レビュー指摘 5 巡目 [P2]）。`system.json` だけを退避すると、
        # `pose.json` に pH 7.4 が残っているのに再解析が成功し、来歴に pH 5.0 を
        # 書いていた。採点が読むのは `pose.json` なので、**そちらが最後の砦**である。
        for meta in [used, stored_meta] if stored_meta else [used]:
            check_snapshot_conditions_unchanged(meta, config, row_id=row_id)
            check_snapshot_reusable_seed(meta, config, row_id=row_id)
            check_snapshot_selection(row, posed, meta.get("snapshot") or {})
        selected = used.get("snapshot") or {}
        if (
            tuple(selected["receptor_chains"]) != pose.receptor_chains
            or tuple(selected["ligand_chains"]) != pose.ligand_chains
            or row.ligand_resid_range != pose.ligand.resid_range
        ):
            raise PostRunError(
                "input_changed",
                f"{row_id}: ポーズの選択が保存構造と一致しない",
                "run --mode snapshot --force-rerun prep_snapshot で再調製すること",
            )


__all__ = ["check_recorded_formula", "check_snapshot_reanalyzable"]
