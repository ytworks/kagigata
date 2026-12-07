#!/usr/bin/env python3
"""視覚出力を実在の成果物で組んでみて、中身を読んで報告する。

    scripts/in_docker.sh python spikes/viewer_render_check.py runs/ff-verify

**なぜ単体テストではなくこれが要るか。** ノートブックの最終的な見え方は
ブラウザの中で決まる（py3Dmol が 3Dmol.js を、2D 図が vis-network を CDN から
読んで描く）。公式イメージには py3Dmol も Jupyter も無いので（ロックを触らない
判断）、**CI はノートブックを実行できない**。CPU の単体テストが縛るのは
「正しい ipynb か」「指し示すデータが CSV と合っているか」「構造が隣に在るか」
までで、そこから先は人が 1 回見る。これはその 1 回のための補助で、
**人に何を見るべきかを並べて出す**。

出力は `spikes/out/`（追跡しない）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    run_dir = Path(argv[1])

    from kagigata.runner.postrun import report

    result = report(run_dir, notebook=True, lignetwork=True)
    for entry in result["rows"]:
        print(f"=== 行 {entry['row_id']}（{entry['n_interactions']} 行）===", file=sys.stderr)
        notebook = Path(entry["notebook"])
        print(f"ノートブック: {notebook}（{notebook.stat().st_size} バイト）", file=sys.stderr)

        document = json.loads(notebook.read_text(encoding="utf-8"))
        print(
            f"セル: {[cell['cell_type'] for cell in document['cells']]}",
            file=sys.stderr,
        )
        viewer = json.loads(
            (notebook.parent / "viewer" / "viewer.json").read_text(encoding="utf-8")
        )
        print(
            f"frame_verdict={viewer['frame_verdict']} "
            f"接触残基={len(viewer['residues'])} "
            f"参照={viewer['reference']['path'] or '（無し）'} "
            f"配位子={sorted(viewer['ligands'])}",
            file=sys.stderr,
        )
        for note in viewer["notes"]:
            print(f"  注意: {note['reason']}", file=sys.stderr)
        for mode, record in sorted(entry.get("lignetwork", {}).items()):
            if not record.get("path"):
                print(f"  2D {mode}: 書いていない — {record.get('note')}", file=sys.stderr)
                continue
            print(
                f"  2D {mode}: {record['path']} "
                f"辺 {record['n_edges']} / 残基 {record['n_residues']} "
                f"{record['residues']}",
                file=sys.stderr,
            )
            for item in record["dropped"]:
                print(f"    落とした: {item['reason']} — {item['what']}", file=sys.stderr)

        print("", file=sys.stderr)
        print("**人が見ること**（ブラウザでしか決まらないもの）:", file=sys.stderr)
        print("  1. 点がポケットの中にあるか（外に飛んでいれば座標系の復元）", file=sys.stderr)
        print("  2. 低分子のリガンドが棒で映っているか", file=sys.stderr)
        print("  3. 2D 図の残基名が CSV の protein_resname/resseq と一致するか", file=sys.stderr)
        print("  4. `save_png()` のセルで PNG が落ちるか", file=sys.stderr)
        print(f"  → jupyter lab {notebook}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
