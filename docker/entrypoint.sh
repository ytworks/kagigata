#!/bin/sh
# kagigata の公式イメージの入口。
#
# やることは2つだけ。
# 1. 書けるキャッシュ場所を確保する。`--user "$(id -u):$(id -g)"` で起動されると
#    passwd エントリが無く $HOME も書けないことがあり、OpenMM・matplotlib・RDKit が
#    キャッシュを書こうとして落ちる。
# 2. 渡されたコマンドをそのまま exec する。**何も足さない。**
#    標準出力は1回の起動につき JSON 1個という約束があるので、ここで1行でも出すと
#    AI エージェントの解析が壊れる。診断を出したいときは標準エラー出力へ。
set -eu

for dir in "${MPLCONFIGDIR:-/tmp/mpl}" "${XDG_CACHE_HOME:-/tmp/cache}" "${HOME:-/tmp}"; do
    mkdir -p "$dir" 2>/dev/null || true
done

# 引数が無ければ Dockerfile の CMD が渡ってくる。
exec "$@"
