#!/usr/bin/env bash
# CI の `harness` ジョブと同じ検査を手元で回す。**コミット前にこれを通すこと。**
#
#   scripts/in_docker.sh scripts/harness.sh
#
# なぜ要るか: 個別のスクリプトを思い出して並べていたら `check_module_size.py` を
# 落とし、行数超過のブランチを push した（実測で踏んだ）。CI が回す一式は
# 1 つのコマンドで回せるべきである。
set -u
cd "$(dirname "$0")/.."
status=0
run() {
    printf '== %s\n' "$1"
    shift
    "$@" || status=1
}
run "ruff check" scripts/lint.sh
run "モジュール行数の上限" python scripts/check_module_size.py
run "層の規約" python scripts/check_layering.py
run "README の対応" python scripts/check_readme_pair.py
run "設定の既定値とドキュメントの byte 一致" python scripts/check_config_docs.py
if [ "$status" -eq 0 ]; then
    echo "== harness 全部 OK"
else
    echo "== harness に失敗がある" >&2
fi
exit "$status"
