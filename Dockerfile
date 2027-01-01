# ── CoffeeShop MARL — GCP Training Container ─────────────────────────────────
#
# Build (defaults to the crafter extra, including numba):
#   docker build -t coffeeshop-train .
#
# Build with other extras (comma-separated: crafter, overcooked, nethack, all):
#   docker build --build-arg EXTRAS=overcooked -t coffeeshop-train .
#   docker build --build-arg EXTRAS=nethack -t coffeeshop-train .
#
# Run locally:
#   docker run --rm coffeeshop-train env=crafter run.steps=5000
#
# Run on GCP (pass GCS bucket for checkpoint sync):
#   docker run --rm \
#     -e GOOGLE_APPLICATION_CREDENTIALS=/secrets/sa.json \
#     -v /path/to/sa.json:/secrets/sa.json:ro \
#     coffeeshop-train env=crafter gcs.bucket=my-bucket run.steps=1000000

ARG BASE_IMAGE=pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime
FROM ${BASE_IMAGE}

# Optional extras from pyproject.toml to install (empty installs core only).
ARG EXTRAS=crafter

# ── System dependencies ───────────────────────────────────────────────────────
# NLE (NetHack Learning Environment) compiles a NetHack binary at pip-install
# time and needs cmake, bison, flex, and ncurses headers. Only install them when
# the nethack extra is requested.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
    && case ",${EXTRAS}," in \
        *,nethack,*) \
            apt-get install -y --no-install-recommends \
                build-essential \
                cmake \
                bison \
                flex \
                make \
                libncurses5-dev \
                libncursesw5-dev \
                libbz2-dev \
            ;; \
    esac \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# This base image uses Ubuntu's own Python, where pip refuses to install
# system-wide unless told to.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# ── Python dependencies ───────────────────────────────────────────────────────
# Install from pyproject.toml (single source of truth, including numba for
# Crafter) using stub packages so source edits don't bust this cached layer.
# Remove orjson afterwards to match pyproject.toml's override-dependencies note
# (tensordict falls back to stdlib json without it).
COPY pyproject.toml README.md ./
RUN mkdir -p agents core_marl envs models scripts conf utils \
    && touch agents/__init__.py core_marl/__init__.py envs/__init__.py \
             models/__init__.py scripts/__init__.py conf/__init__.py utils/__init__.py \
    && if [ -n "${EXTRAS}" ]; then target=".[${EXTRAS}]"; else target="."; fi \
    && pip install --no-cache-dir "${target}" \
    && pip uninstall -y coffeeshop-marl \
    && if pip show orjson >/dev/null 2>&1; then pip uninstall -y orjson; fi \
    && rm -rf agents core_marl envs models scripts conf utils *.egg-info

# GCS client — installed separately so it can be omitted for non-GCP images
# without changing pyproject.toml.
RUN pip install --no-cache-dir google-cloud-storage

# ── Project source ────────────────────────────────────────────────────────────
COPY . .

# Install the project itself without re-installing deps from PyPI.
RUN pip install --no-deps -e .

# ── Entrypoint ────────────────────────────────────────────────────────────────
# All Hydra overrides are passed as extra arguments:
#   docker run ... coffeeshop-train env=crafter gcs.bucket=my-bucket
ENTRYPOINT ["python", "scripts/train.py"]
