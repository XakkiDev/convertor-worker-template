# syntax=docker/dockerfile:1.7
# AI worker — CUDA/GPU flavor. Self-contained runnable image.
# Pulls the published code artifact from Harbor via COPY --from; installs its own
# Python + CUDA ML stack on top of the nvidia/cuda cuDNN runtime base.
# Python is installed EXACTLY ONCE (via apt on the nvidia/cuda Ubuntu base).
# LOCAL build on the GPU host — NOT published to Harbor.
#
# Build args:
#   AI_BASE_IMAGE    published code artifact (default: registry.example.invalid/convertor/worker-ai-base:latest)
#   CUDA_DEVEL_IMAGE CUDA devel image used to compile llama-cpp-python (default: docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04)
#   CUDA_ARCH        GPU compute capability as integer (e.g. 86 for RTX 3080/3090).
#                    Wired into CMAKE_CUDA_ARCHITECTURES and TORCH_CUDA_ARCH_LIST.
#   TORCH_CUDA_ARCH  TORCH_CUDA_ARCH_LIST dotted form (e.g. "8.6" when CUDA_ARCH=86).
#                    Derived automatically in the Makefile via sed.
#   WITH_LLAMACPP    0 (default) | 1 — compile and install llama-cpp-python with CUDA.
#                    The llama.cpp code path (providers/llm.py) is always present (lazy import);
#                    the binary is gated by this flag to keep the default image smaller.
#   TORCH_INDEX_URL  PyTorch wheel index (default: .../whl/cu128). cu128 wheels ship no
#                    sm_50–sm_70 kernels: Volta (V100, CUDA_ARCH=70) and older need .../whl/cu126.
#
# Usage (via Makefile):
#   make build-ai-cuda                          # RTX 3080/3090, no llama.cpp binary
#   make build-ai-cuda CUDA_ARCH=75             # RTX 20xx / T4
#   make build-ai-cuda CUDA_ARCH=86 WITH_LLAMACPP=1   # with embedded llama.cpp GGUF
#
# Note: even when WITH_LLAMACPP=0 the devel stage pulls nvidia/cuda:*-devel (large
# image) but skips compilation entirely; the image is cached after the first pull.

# Global ARGs — must be declared before any FROM that references them
ARG AI_BASE_IMAGE=registry.example.invalid/convertor/worker-ai-base:latest
ARG CUDA_DEVEL_IMAGE=docker.io/nvidia/cuda:12.9.1-devel-ubuntu24.04@sha256:e542739fcaa4f45da5add8c4cf5769783a61628b2518304a5bbe4ace468b8c8f

# ── Stage 1: optional llama.cpp CUDA compilation ─────────────────────────────
FROM ${CUDA_DEVEL_IMAGE} AS llamacpp-build

ARG WITH_LLAMACPP=0
ARG CUDA_ARCH=86

RUN mkdir -p /build/wheels && \
    if [ "$WITH_LLAMACPP" = "1" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends \
            python3-full python3-pip build-essential cmake ninja-build && \
        rm -rf /var/lib/apt/lists/* && \
        CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}" \
        pip3 wheel --no-cache-dir --no-deps -w /build/wheels llama-cpp-python; \
    fi

# ── Stage 2: code artifact from Harbor ───────────────────────────────────────
FROM ${AI_BASE_IMAGE} AS aibase

# ── Stage 3: runtime — nvidia cuDNN + Python from apt ────────────────────────
FROM docker.io/nvidia/cuda:12.9.1-cudnn-runtime-ubuntu24.04@sha256:bcf8f5037535884fffbde1c1584af29e9eccc3f432d1cb05a5216a1184af12d8

ARG CUDA_ARCH=86
ARG WITH_LLAMACPP=0
# TORCH_CUDA_ARCH_LIST dotted form, e.g. "8.6" for CUDA_ARCH=86.
# Set automatically by Makefile; override manually if needed.
ARG TORCH_CUDA_ARCH=8.6
# cu128 has no sm_50–sm_70 kernels (V100 → "no kernel image"); Volta and older need cu126.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app \
    HF_HOME=/home/app/.cache/huggingface \
    PATH=/opt/venv/bin:$PATH \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-pip \
        tini \
        ffmpeg \
        espeak-ng \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# App user at a stable, host-matchable UID/GID (default 1000 so host bind mounts and
# the /data volume stay writable). Configurable via build args, e.g.
# `make build-ai-cuda APP_UID=$(id -u)`. The Ubuntu 24.04 CUDA base ships a default
# `ubuntu` user at UID 1000, so free any pre-existing occupant of the target uid/gid
# before creating `app` — keeps the RUN idempotent across Ubuntu and Debian bases.
ARG APP_UID=1000
ARG APP_GID=1000
RUN set -eux; \
    if u="$(getent passwd "${APP_UID}" | cut -d: -f1)"; [ -n "$u" ]; then userdel -r "$u" 2>/dev/null || true; fi; \
    if g="$(getent group "${APP_GID}" | cut -d: -f1)"; [ -n "$g" ]; then groupdel "$g" 2>/dev/null || true; fi; \
    groupadd -g "${APP_GID}" app; \
    useradd -m -u "${APP_UID}" -g "${APP_GID}" app; \
    mkdir -p /work /data /home/app/.cache/huggingface; \
    chown -R app:app /work /data /home/app

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m venv /opt/venv && \
    PIP_CACHE_DIR=/root/.cache/pip PIP_NO_CACHE_DIR=0 /opt/venv/bin/pip install --upgrade pip setuptools wheel

# Pull ONLY the requirements files from the code artifact first. aibase is a single
# FROM-scratch layer holding code + requirements, so its digest changes on every
# source edit — but COPY --from is keyed on the copied PATHS' content, not the whole
# stage, so this narrow copy stays CACHED across pure code changes and the ~2GB
# torch/pip layers below don't get invalidated by them.
COPY --from=aibase /app/requirements-ai-base.txt /app/requirements-ai-ml.txt /app/

# CUDA-enabled PyTorch — bundles CUDA runtime; no separate nvidia/cuda runtime layer needed
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_CACHE_DIR=/root/.cache/pip PIP_NO_CACHE_DIR=0 pip install torch \
    --index-url ${TORCH_INDEX_URL}

RUN --mount=type=cache,target=/root/.cache/pip \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH}" \
    PIP_CACHE_DIR=/root/.cache/pip PIP_NO_CACHE_DIR=0 pip install \
    -r /app/requirements-ai-base.txt \
    -r /app/requirements-ai-ml.txt

# Install llama-cpp-python wheel if compiled in Stage 1 (empty dir is harmless).
# Wheel + install are independent of application code (only WITH_LLAMACPP/CUDA_ARCH
# affect them), so they stay above the code COPY too.
COPY --from=llamacpp-build /build/wheels/ /tmp/llama_wheels/
RUN --mount=type=cache,target=/root/.cache/pip \
    set -- /tmp/llama_wheels/*.whl; [ -f "$1" ] && PIP_CACHE_DIR=/root/.cache/pip PIP_NO_CACHE_DIR=0 pip install "$@" || true

# Application code — the LAST content layer pulled from aibase. A pure source-code
# change now only invalidates cache from HERE down; all pip installs above stay CACHED.
COPY --from=aibase /app /app

WORKDIR /app

# Запекаем WORKER_TYPE в образ — этот образ ВСЕГДА ai-воркер, передавать флаг
# руками (bare `docker run`) не нужно; при желании всё ещё переопределим -e/compose.
ENV WORKER_TYPE=ai

# WHISPER_DEVICE/WHISPER_COMPUTE_TYPE больше НЕ запекаются — автоопределяются в
# workers/ai/config.py (_autodetect_device): cuda+float16, если torch видит GPU, иначе
# cpu+int8. Запечённый ENV замаскировал бы автодетект; переопределяются через -e/compose.

# Запекаем version в образ (§4/§8): ARG объявлены В финальной stage, ПОСЛЕ всех COPY
# (иначе бьётся кэш ~3GB ML-слоёв выше). APP_VER → ENV (ws_client читает os.getenv);
# WORKER_BUILD → /app/.i (ws_client читает файл).
ARG APP_VER=0
ARG WORKER_BUILD=0
ARG GIT_REVISION=unknown
ARG SOURCE_STATE=unknown
ARG IMAGE_REPOSITORY=unknown
ENV APP_VER=${APP_VER}
ENV GIT_REVISION=${GIT_REVISION} SOURCE_STATE=${SOURCE_STATE} IMAGE_REPOSITORY=${IMAGE_REPOSITORY}
LABEL org.opencontainers.image.version=${APP_VER} \
      org.opencontainers.image.revision=${GIT_REVISION} \
      org.opencontainers.image.source-state=${SOURCE_STATE} \
      org.opencontainers.image.repository=${IMAGE_REPOSITORY}
RUN printf '%s' "${WORKER_BUILD}" > /app/.i

# Import-based healthcheck — образ самодостаточен вне compose (параметры согласованы
# с worker-ai в docker-compose.yml). Обязательно python3 (не python).
HEALTHCHECK --interval=60s --timeout=15s --start-period=60s --retries=3 \
    CMD python3 -c "import faster_whisper, webrtcvad, workers.common" || exit 1

USER app
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python3", "-m", "workers.ai"]
