#!/usr/bin/env bash
# 公式イメージの中でコマンドを走らせる（ハウスルール: 実行は Docker 内のみ）。
#
#   scripts/in_docker.sh python -m pytest -q
#   scripts/in_docker.sh --gpus 6,7 kagigata doctor --require-cuda --gpu-ids 0,1
#
# --gpus に渡すのは**ホストの** GPU 番号。コンテナの中ではそれが 0 から振り直される
# ので、中で使う --gpu-ids は 0,1,... になる。この読み替えが要るのが
# 「GPU の同一性は UUID」という設計判断の理由（src/kagigata/gpu.py）。
#
# この箱では GPU 0-5 を cuFEP が使っている。空きは `kagigata doctor` で確かめる。
set -euo pipefail

IMAGE="${IMAGE:-kagigata:dev}"
GPUS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        --gpus=*)
            GPUS="${1#*=}"
            shift
            ;;
        *)
            break
            ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "使い方: $0 [--gpus 6,7] <コマンド...>" >&2
    exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${KAGIGATA_STATE_DIR:-$HOME/.cache/kagigata}"
mkdir -p "$STATE_DIR"

ARGS=(
    run --rm
    --user "$(id -u):$(id -g)"
    # spawn ベースの multiprocessing と torch が共有メモリを使う（cuFEP も同じ）
    --shm-size=16g
    # ディスクの苦しいファイルシステムにコアダンプを置かない
    --ulimit core=0
    -v "$REPO_ROOT:/work"
    # ホストとコンテナの run が GPU ロックを共有できるようにする
    -v "$STATE_DIR:/state"
    -w /work
    # **作業ツリーをイメージに焼かれたコピーより先に置く。**
    # これが無いと `import kagigata` が /opt/env/lib/.../site-packages を拾い、
    # イメージのビルド後に編集したコードが**黙って無検査になる**（実測で踏んだ:
    # 01:28 に書いた charges.py に対して 00:32 ビルドのコピーがテストされていた）。
    # イメージが持つのは科学スタックの版であって、製品コードではない。
    -e PYTHONPATH=/work/src
)

if [[ -n "$GPUS" ]]; then
    ARGS+=(--gpus "\"device=${GPUS}\"")
fi

exec docker "${ARGS[@]}" "$IMAGE" "$@"
