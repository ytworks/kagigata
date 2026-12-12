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

from typing import Any

from ..config.schema import Config
from ..files import read_json
from ..io.versions import ANALYSIS_VERSION
from ..prep.reference import check_snapshot_conditions_unchanged
from ..prep.snapshot_reuse import check_snapshot_reusable_seed
from .recorded import recorded_burial_of
from .retention import PostRunError


def check_snapshot_reanalyzable(poses: list[Any], config: Config, *, row_id: str) -> None:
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
            check_snapshot_conditions_unchanged(stored_meta, config, row_id=row_id)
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
        if was != str(ANALYSIS_VERSION):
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
        if stored_meta:
            check_snapshot_reusable_seed(stored_meta, config, row_id=row_id)


__all__ = ["check_snapshot_reanalyzable"]
