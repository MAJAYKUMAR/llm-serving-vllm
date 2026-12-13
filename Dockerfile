# syntax=docker/dockerfile:1

# ---- builder: install dependencies into a venv ----
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1
WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip "setuptools>=78.1.1" && pip install -r requirements.txt

# ---- runtime: slim image, non-root, only the venv + app code ----
# For GPU inference, swap the runtime base for a CUDA image, e.g.
# nvidia/cuda:12.4.1-runtime-ubuntu22.04 with Python 3.12 installed;
# the builder stage and everything below stay the same.
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct \
    LOAD_MODEL_ON_STARTUP=1 \
    PORT=8000

# The python:3.12-slim tag lags Debian security updates; upgrade the
# base OS packages (glibc/openssl/zstd) so fixed HIGH CVEs do not ship,
# and keep setuptools past CVE-2025-47273 (fixed in 78.1.1): upgrade
# the installed copy and drop ensurepip, whose bundled setuptools
# 70.3.0 wheel Trivy still flags. The runtime never creates venvs.
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip install --no-cache-dir --upgrade "setuptools>=78.1.1" \
    && rm -rf /usr/local/lib/python3.12/ensurepip \
    && groupadd --system app && useradd --system --gid app --home /srv app
WORKDIR /srv

COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app app/ ./app/

# pip is a build-time tool; the runtime never installs packages.
# Removing it also drops pip's vendored pkg_resources, whose
# vendor.txt pins setuptools 70.3.0 (CVE-2025-47273) and which
# Trivy flags even though installed setuptools is patched.
RUN rm -rf /opt/venv/lib/python3.12/site-packages/pip \
        /opt/venv/lib/python3.12/site-packages/pip-*.dist-info \
        /usr/local/lib/python3.12/site-packages/pip \
        /usr/local/lib/python3.12/site-packages/pip-*.dist-info

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
