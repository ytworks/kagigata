#!/usr/bin/env python3
"""視覚出力を実在の成果物で組んでみて、中身を読んで報告する。

    scripts/in_docker.sh python spikes/viewer_render_check.py runs/ff-verify

**なぜ単体テストではなくこれが要るか。** ページの最終的な見え方はブラウザの中で
決まる（3Dmol.js を CDN から読んで描く）。**この箱にはブラウザが無い**ので、
CI も手元も描画そのものを確かめられない。CPU の単体テストが縛るのは

- 埋め込んだデータが CSV と合っているか
- **JS が触る `id` と `DATA` の鍵がページに在るか**（契約の照合。JS は run に
  依らない定数なので、変わるのはデータとテンプレートだけ）

までで、そこから先は人が 1 回開いて見る。これはその 1 回のための補助で、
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

    result = report(run_dir, viewer=True, lignetwork=True)
    for entry in result["rows"]:
        record = entry["viewer"]
        print(f"=== 行 {entry['row_id']}（{entry['n_interactions']} 行）===", file=sys.stderr)
        print(
            f"ページ: {record['path']}（{record['bytes']:,} バイト）",
            file=sys.stderr,
        )
        print(
            f"frame_verdict={record['frame_verdict']} "
            f"点={record['n_points']} 接触残基={record['n_residues']} "
            f"参照を埋め込んだ={record['reference']['embedded']} "
            f"配位子={record['ligands_embedded']}",
            file=sys.stderr,
        )
        for note in record["notes"]:
            print(f"  注意: {note['reason']} — {note['what']}", file=sys.stderr)
        for mode, diagram in sorted(entry.get("lignetwork", {}).items()):
            if not diagram.get("path"):
                print(f"  2D {mode}: 書いていない — {diagram.get('note')}", file=sys.stderr)
                continue
            print(
                f"  2D {mode}: 辺 {diagram['n_edges']} / 残基 {diagram['n_residues']} "
                f"{diagram['residues']}",
                file=sys.stderr,
            )
            for item in diagram["dropped"]:
                print(f"    落とした: {item['reason']} — {item['what']}", file=sys.stderr)
        if entry.get("lignetwork_note"):
            print(f"  2D: {entry['lignetwork_note']}", file=sys.stderr)

        # 埋め込んだデータを取り出して、形が崩れていないことを見る。
        text = Path(record["path"]).read_text(encoding="utf-8")
        marker = "window.KAGIGATA_DATA = "
        start = text.index(marker) + len(marker)
        data = json.loads(text[start : text.index(";</script>", start)].replace("<\\/", "</"))
        print(
            f"  埋め込み: 鍵 {len(data)} 個 / 点 {len(data['points'])} / "
            f"ポーズ {data['poses']} / 参照 {len(data['reference']['text']):,} 文字",
            file=sys.stderr,
        )

        print("", file=sys.stderr)
        print("**人が見ること**（ブラウザでしか決まらないもの）:", file=sys.stderr)
        print("  1. 点がポケットの中にあるか（外に飛んでいれば座標系の復元）", file=sys.stderr)
        print("  2. 低分子のリガンドが棒で映っているか", file=sys.stderr)
        print("  3. つまみと箱で表示が実際に変わるか、行を押すと寄るか", file=sys.stderr)
        print("  4. 2D 図の残基名が CSV の protein_resname/resseq と一致するか", file=sys.stderr)
        print("  5. 「PNG で保存」で画像が落ちるか", file=sys.stderr)
        print(f"  → ブラウザで開く: {record['path']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
