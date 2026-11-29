# kagigata の公式イメージ。
#
# ベースは ubuntu:24.04 で、**CUDA イメージではない**。conda-forge の OpenMM が
# `cuda-version` メタパッケージ経由で自前の CUDA ランタイムを持ち込み、ホストの
# ドライバは NVIDIA Container Toolkit が注入するので、`nvidia/cuda:*-devel` ベースは
# それを二重化して最終層にビルドツールチェーンを足すだけになる（約 3-4 GB の無駄）。
# 必要なのは NVIDIA_DRIVER_CAPABILITIES だけ。
#
# 使い方（この箱では GPU 0-5 を cuFEP が使っているので 6,7 を指定する）:
#
#   docker run --rm --gpus '"device=6,7"' --user "$(id -u):$(id -g)" \
#     --shm-size=16g --ulimit core=0 \
#     -v "$PWD/inputs:/work/inputs:ro" -v "$PWD/runs:/work/runs" \
#     -v "$HOME/.cache/kagigata:/state" \
#     kagigata:dev kagigata doctor --require-cuda --gpu-ids 0,1 --format json
#
# `--gpus device=6,7` で起動したコンテナの中では、その2枚は CUDA から 0,1 に見える。
# だから中で渡す --gpu-ids は 0,1 になる。この番号の読み替えが要るので、
# マニフェストに記録する GPU の同一性は常に UUID（src/kagigata/gpu.py）。

# ---------- builder ----------
FROM mambaorg/micromamba:2-ubuntu24.04 AS builder
USER root

# **コミットしたロックからのみ作る。** environment.yml から解き直すと、solve の時期で
# 版が動く。実際に cuda-version が 13.2 から上に動くとドライバが PTX を読めなくなる
# （PROGRESS.md の M0 の結果）。再現性はロックで担保する。
COPY docker/conda-linux-64.lock /tmp/conda-linux-64.lock
RUN micromamba create -y -p /opt/env -f /tmp/conda-linux-64.lock \
 && micromamba clean -afy

COPY pyproject.toml README.md LICENSE /src/
COPY src/ /src/src/
# --no-deps: 重い科学スタックは conda が入れた。pip に解決させない。
RUN /opt/env/bin/python -m pip install --no-deps --no-build-isolation /src

# 実行に要らないものを削る
RUN find /opt/env -name "*.a" -delete \
 && find /opt/env -name "__pycache__" -type d -prune -exec rm -rf {} + \
 && find /opt/env -path "*/tests" -type d -prune -exec rm -rf {} + \
 && rm -rf /opt/env/share/doc /opt/env/include /opt/env/lib/cmake

# ---------- final ----------
FROM ubuntu:24.04

COPY --from=builder /opt/env /opt/env

ENV PATH=/opt/env/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    KAGIGATA_IN_CONTAINER=1 \
    KAGIGATA_STATE_DIR=/state \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # documented な起動は --user "$(id -u):$(id -g)" を渡すので、passwd エントリが無く
    # $HOME が書けない未知の UID で動くことになる。OpenMM・matplotlib・RDKit はいずれも
    # キャッシュを書こうとするため、書ける場所に向けておく。これを忘れると
    # 「root では動くが --user で落ちる」になる。
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    XDG_CACHE_HOME=/tmp/cache

RUN useradd -m -u 1000 -s /bin/bash kagigata \
 && mkdir -p /work /state /tmp/mpl /tmp/cache \
 && chmod 1777 /tmp/mpl /tmp/cache \
 && chown kagigata:kagigata /work /state

WORKDIR /work
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

USER kagigata
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["kagigata", "doctor", "--format", "json"]
