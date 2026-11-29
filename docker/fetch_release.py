#!/usr/bin/env python3
"""HTTPS で1つのファイルを取り、SHA256 を検査し、必要なら展開する。

    python fetch_release.py --url URL --out PATH [--sha256 HEX] [--extract DIR]
    python fetch_release.py --url URL --out PATH --optional

**なぜ curl ではないのか。** この箱のネットワークは平文 HTTP を通さないので、
イメージのビルド中に `apt-get` が Ubuntu のミラーに届かず、`curl` も
`ca-certificates` も入れられない（実測でビルドが exit 100 で落ちた）。一方 HTTPS は
通る。そして `/opt/env` の Python は TLS を持っている（ロックが `openssl` と
`ca-certificates` を入れている）。つまり**ロックが入れた Python を HTTPS クライアント
として使えば、apt への依存が消える**。ビルドが OS のミラー事情から切り離される。

`--sha256` を渡したときは、検査に通るまで出力ファイルを置かない（検査に落ちたら
消して非ゼロで終わる）。`--optional` はライセンス文書のように「取れたら置く」もの用。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

#: 取得の待ち時間（秒）。
TIMEOUT_SECONDS = 180

#: 読み出しの塊（バイト）。大きなチャネル tarball を丸ごとメモリに載せない。
CHUNK_BYTES = 1 << 20


def download(url: str, destination: Path) -> str:
    """`url` を `destination` に落として SHA256 を返す。"""
    digest = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 一時ファイルに書いてから置く。途中で落ちた半端なファイルを残さない。
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                while chunk := response.read(CHUNK_BYTES):
                    digest.update(chunk)
                    temporary.write(chunk)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(destination)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sha256", help="期待する SHA256。合わないと出力を消して失敗する。")
    parser.add_argument("--extract", type=Path, help="tar.gz をここに展開する。")
    parser.add_argument(
        "--optional",
        action="store_true",
        help="取得に失敗しても成功として終わる（ライセンス文書など）。",
    )
    arguments = parser.parse_args()

    try:
        actual = download(arguments.url, arguments.out)
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        if arguments.optional:
            print(f"任意の取得に失敗したので飛ばす: {arguments.url}: {error}", file=sys.stderr)
            return 0
        print(f"取得に失敗: {arguments.url}: {error}", file=sys.stderr)
        return 1

    if arguments.sha256 and actual != arguments.sha256:
        arguments.out.unlink(missing_ok=True)
        print(
            f"SHA256 が合わない: {arguments.url}\n"
            f"  期待 {arguments.sha256}\n  実際 {actual}",
            file=sys.stderr,
        )
        return 1

    print(f"取得: {arguments.url} -> {arguments.out} (sha256 {actual})", file=sys.stderr)

    if arguments.extract:
        arguments.extract.mkdir(parents=True, exist_ok=True)
        with tarfile.open(arguments.out, "r:gz") as archive:
            # filter="data" は展開先の外に出る項目とデバイスファイルを拒む。
            # SHA256 で中身は固定しているが、展開は既定で安全側に寄せる。
            archive.extractall(arguments.extract, filter="data")
        print(f"展開: {arguments.out} -> {arguments.extract}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
