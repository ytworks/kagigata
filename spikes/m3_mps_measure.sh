#!/usr/bin/env bash
# `jobs_per_gpu` の効果を MPS 有り／無しで実測する。**M3 の完了条件の 1 つ。**
#
#   scripts/in_docker.sh --gpus 6,7 bash spikes/m3_mps_measure.sh
#
# ## なぜスクリプトにしてあるか
#
# MPS は**マシン全体の共有状態**で、この箱では隣でオーナーの cuFEP 本番ジョブが
# GPU 0〜5 を使っている（計画のリスク 6）。触り方を手順として固定しておかないと、
# 次に測る人が他テナントを巻き込む。守っていることは 3 つ:
#
# 1. **デーモンをコンテナの中で動かす。** コンテナには `--gpus 6,7` で 2 枚しか
#    注入されていないので、デーモンは**物理的に GPU 0〜5 に触れない**。
#    ホストで動かすと、その保証が構成の正しさに依存してしまう。
# 2. **専用の pipe ディレクトリを使う。** 既に走っているデーモン
#    （cuFEP の `/tmp/cufep-mps-*/pipe`）とは別の口にする。
# 3. **終わったら必ず落とす。** `trap` で、途中で失敗しても落ちるようにする。
#
# ## 読み方
#
# 比べるのは `jobs_per_gpu=1`（既定）と `=2`（MPS 有り）で、**本番が支配する
# 長さ**で測る。短い run では起動と平衡化の GPU 空き時間が埋まるぶんだけ速く
# 見えるので、20 ns の本番には外挿できない（実測済み: 0.05 ns だと 1.23 倍、
# 1.0 ns だと 0.65 倍）。
set -euo pipefail

# 各条件を何回測るか。**揺れを見るために 1 回では足りない。** 同じ条件の基準値が
# 別のセッションで 93 秒と 133 秒になった実例があり、GPU は専有でも CPU は
# 他テナントと共有なので、起動と平衡化の部分がマシンの負荷を拾う。
REPEATS="${REPEATS:-2}"
NS="${NS:-1.0}"
REPLICAS="${REPLICAS:-4}"
GPU_IDS="${GPU_IDS:-0,1}"
OUT_BASE="${OUT_BASE:-spikes/out/mps}"

MPS_ROOT="$(mktemp -d /tmp/kagigata-mps-XXXXXX)"
export CUDA_MPS_PIPE_DIRECTORY="${MPS_ROOT}/pipe"
export CUDA_MPS_LOG_DIRECTORY="${MPS_ROOT}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

mps_running=0

cleanup() {
    if [[ "$mps_running" == "1" ]]; then
        echo "MPS デーモンを落とす" >&2
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
        sleep 2
    fi
    rm -rf "$MPS_ROOT"
}
trap cleanup EXIT

report() {
    python - "$1" "$2" <<'REPORT'
import json, sys
label, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
print(f"  {label:<30} wall={d['wall_seconds']:>7.1f}s  本番ns/day={d['production_ns_per_day']:>8.1f}  "
      f"s/job={d['seconds_per_job']:>6.1f}  mps={d['mps']['mode']}  失敗={d['summary']['n_failed']}")
REPORT
}

run_case() {
    local label="$1" jobs_per_gpu="$2" extra="$3" out="$4"
    echo "--- ${label} ---" >&2
    local attempt target
    for attempt in $(seq 1 "$REPEATS"); do
        target="${out}_${attempt}"
        # shellcheck disable=SC2086
        python spikes/m3_supervisor_e2e.py \
            --gpu-ids "$GPU_IDS" --out "$target" --ns "$NS" --replicas "$REPLICAS" \
            --jobs-per-gpu "$jobs_per_gpu" $extra --fresh \
            > "${target}.json" 2> "${target}.err" \
            || { tail -5 "${target}.err" >&2; return 1; }
        report "${label} #${attempt}" "${target}.json"
    done
}

echo "他テナント（GPU 0-5、コンテナからは見えない）に触っていないことは、" >&2
echo "ホスト側で nvidia-smi を測定の前後に比べて確かめる。" >&2
echo >&2

# 1) 基準: 1 枚 1 ジョブ。MPS を使わない。
run_case "jobs_per_gpu=1（基準）" 1 "" "${OUT_BASE}_j1"

# 2) 1 枚 2 ジョブ、MPS 無し（時分割）。
#
# **これは製品が拒否する構成である。** `mps=true` なのにデーモンが居なければ
# スーパーバイザが止める（実測で 0.67 倍に落ち、cuPotential が Xid 43 で落ちた）。
# ここは「止めなければどうなるか」を測るための比較なので、ガードを外して走らせる。
# `KAGIGATA_ALLOW_SILENT_TIME_SLICING=1` はこのスクリプト専用の抜け道。
if [[ "${MEASURE_TIME_SLICING:-0}" == "1" ]]; then
    KAGIGATA_SKIP_MPS_CHECK=1 run_case "jobs_per_gpu=2 時分割" 2 "--mps" "${OUT_BASE}_j2_ts"
else
    echo "--- jobs_per_gpu=2 時分割: 飛ばす（製品が拒否する構成。" >&2
    echo "    MEASURE_TIME_SLICING=1 で測れるが、Xid 43 を踏む可能性がある） ---" >&2
fi

# 3) MPS デーモンを立てて 1 枚 2 ジョブ。
echo "--- MPS デーモンを起動（pipe=${CUDA_MPS_PIPE_DIRECTORY}） ---" >&2
nvidia-cuda-mps-control -d
mps_running=1
sleep 2
if ! echo get_default_active_thread_percentage | nvidia-cuda-mps-control >/dev/null 2>&1; then
    echo "MPS デーモンに届かない。測定を中止する" >&2
    exit 1
fi
echo "  デーモンに届いた" >&2

run_case "jobs_per_gpu=2 MPS 有り" 2 "--mps" "${OUT_BASE}_j2_mps"

echo >&2
echo "MPS が実際に使われたかは各 run の mps=... で確かめる" >&2
