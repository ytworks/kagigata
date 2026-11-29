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

# cuPotential（NVIDIA の OpenMM プラグイン）の版。conda-forge に無く、NVIDIA の
# GitHub リリースのチャネルから取る。**版と SHA256 を固定する**（cuFEP と同じ手順で、
# SHA256 もあちらの記録と一致することを確認済み）。
#
# WITH_CUPOTENTIAL=0 で stock OpenMM だけのイメージになる。NVIDIA 独自ランタイムを
# 含まない変種が要るときに使う。
ARG WITH_CUPOTENTIAL=1
ARG CUPOTENTIAL_VERSION=0.3.5
ARG CUPOTENTIAL_CHANNEL_SHA256=5689ab3d002bb9b068c802225a810f5342e93f6b9f65ce6b4cbfcb722c7a4e87

# ---------- builder ----------
FROM mambaorg/micromamba:2-ubuntu24.04 AS builder
USER root
ARG WITH_CUPOTENTIAL
ARG CUPOTENTIAL_VERSION
ARG CUPOTENTIAL_CHANNEL_SHA256

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*

# **コミットしたロックからのみ作る。** environment.yml から解き直すと solve の時期で
# 版が動く。ここは実際に痛い目を見た箇所で、**CUDA の構成要素が版ごとに別の要求を
# 持つ**（docker/environment.yml に経緯）。要点だけ繰り返すと:
#
#   cuda-nvrtc 13.2 … ドライバ（CUDA 13.2 まで）に合わせる。13.4 だと OpenMM の
#                     kernel の PTX が載らず CUDA_ERROR_UNSUPPORTED_PTX_VERSION。
#   libcufft 12.4 / libnvjitlink 13.4 … cuPotential の要求。欠けると
#                     CUFFT_NVJITLINK_FAILURE。
#
# 版が違う構成要素を**意図的に混ぜている**ので、ロックから外れると静かに壊れる。
COPY docker/conda-linux-64.lock /tmp/conda-linux-64.lock
RUN micromamba create -y -p /opt/env -f /tmp/conda-linux-64.lock \
 && micromamba clean -afy

# --- cuPotential を NVIDIA のリリースチャネルから入れる ----------------------
# ライセンスは NVIDIA Software License Agreement。テキストを /licenses に置く。
# **イメージを公開する前に docs/LICENSING.md を読むこと**（GPL の ProLIF/MDAnalysis
# と合わせて、公開は「配布」に当たる）。
RUN mkdir -p /licenses \
 && if [ "${WITH_CUPOTENTIAL}" = "1" ]; then \
      set -e; \
      cd /tmp; \
      base=https://github.com/NVIDIA/cuPotential; \
      ch=nv-openmm-plugin-conda-channel-${CUPOTENTIAL_VERSION}; \
      curl -fsSL -o ${ch}.tar.gz ${base}/releases/download/v${CUPOTENTIAL_VERSION}/${ch}.tar.gz; \
      echo "${CUPOTENTIAL_CHANNEL_SHA256}  ${ch}.tar.gz" | sha256sum -c -; \
      tar -xzf ${ch}.tar.gz; \
      # **--no-deps で入れる。** プラグイン 0.3.5 は cuda-nvrtc >=13.4,<13.5 を
      # 宣言するが、この箱のドライバでは 13.4 の NVRTC が使える PTX を吐けない
      # （上の注記）。依存を解かせると nvrtc が 13.4 に上がり、cuPotential は
      # 動くのに **stock OpenMM が落ちる**。プラグインが実際に要るのは
      # libcufft 12.4 と libnvjitlink 13.4 で、どちらもロックが入れている。
      micromamba install -y -p /opt/env --no-deps -c /tmp/${ch} \
          "nv-openmm-plugin=${CUPOTENTIAL_VERSION}"; \
      # 上の --no-deps が効いていること（= nvrtc が 13.4 に戻っていないこと）を
      # ビルド時に検査する。黙って戻ると実行時まで分からない。
      test -n "$(ls -d /opt/env/lib/libnvrtc.so.13.2.* 2>/dev/null)" \
        || { echo "cuda-nvrtc が 13.2 でない。--no-deps が効いていない"; exit 1; }; \
      test -n "$(ls -d /opt/env/lib/libcufft.so.12.4.* 2>/dev/null)" \
        || { echo "libcufft 12.4 が無い。cuPotential が CUFFT で落ちる"; exit 1; }; \
      for f in LICENSE NOTICE THIRD-PARTY.txt; do \
        curl -fsSL -o /licenses/cuPotential-${f} \
          ${base}/raw/v${CUPOTENTIAL_VERSION}/${f} || true; \
      done; \
      rm -rf /tmp/${ch} /tmp/${ch}.tar.gz; \
      micromamba clean -afy; \
    fi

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
COPY --from=builder /licenses /licenses

ENV PATH=/opt/env/bin:$PATH \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    CONDA_PREFIX=/opt/env \
    OPENMM_PLUGIN_DIR=/opt/env/lib/plugins \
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
