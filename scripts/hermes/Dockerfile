# syntax=docker/dockerfile:1.7
#
# xomoxcc/hermes-agent-tools:<tag> — nousresearch/hermes-agent:<tag> plus the CLI tools the agent's terminal /
# execute_code reach for (OCR, PDF, images, documents, himalaya mail CLI), and rootless package paths (micromamba, pip) for the rest.
#
# The agent runs as the unprivileged `hermes` user (s6-setuidgid), so it can never apt-get at runtime; whatever it
# needs routinely has to be in the image; micromamba and pip install into the persistent /opt/data.
#
# Image contract of the base is kept untouched: no USER/ENTRYPOINT/CMD here, only additional files and packages.
# Tag = the base tag, so hermes.image_tag drives both images. Build: repo_scripts/build-hermes-image.sh (amd64 + arm64 manifest).

ARG BASE_TAG=v0.23.1
FROM docker.io/nousresearch/hermes-agent:${BASE_TAG}

ARG TARGETARCH
ARG MICROMAMBA_VERSION=2.10.0-0
ARG MICROMAMBA_SHA256_AMD64=701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd
ARG MICROMAMBA_SHA256_ARM64=3bb56786e21b9b24024f599fe9185b4a59dc3f9f59937a42311ee583adbbb23c
# Bundled hermes skill email/himalaya targets the 1.x CLI and config schema; 2.x/3.x lack template/folder, 2.x ignores 1.x keys, 3.x rejects them.
ARG HIMALAYA_VERSION=v1.2.0
ARG HIMALAYA_SHA256_AMD64=e04e6382e3e664ef34b01afa1a2216113194a2975d2859727647b22d9b36d4e4
ARG HIMALAYA_SHA256_ARM64=643020b220991fac67726f3be11310fcf806e757feadbbab3efbddd713597872

USER root

RUN apt-get -o Acquire::Retries=3 update && \
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-deu tesseract-ocr-eng tesseract-ocr-osd \
        ocrmypdf unpaper pngquant \
        poppler-utils qpdf ghostscript \
        imagemagick \
        pandoc \
        jq file unzip zip p7zip-full \
        msmtp && \
    rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    case "${TARGETARCH:-amd64}" in \
      amd64) arch=linux-64;      sha="${MICROMAMBA_SHA256_AMD64}" ;; \
      arm64) arch=linux-aarch64; sha="${MICROMAMBA_SHA256_ARM64}" ;; \
      *) echo "unsupported arch ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    test -n "$sha" || { echo "MICROMAMBA_SHA256 for ${TARGETARCH} not set" >&2; exit 1; }; \
    curl -fsSL --retry 3 -o /usr/local/libexec/micromamba \
      "https://github.com/mamba-org/micromamba-releases/releases/download/${MICROMAMBA_VERSION}/micromamba-${arch}"; \
    echo "${sha}  /usr/local/libexec/micromamba" | sha256sum -c -; \
    chmod 0755 /usr/local/libexec/micromamba

RUN set -eu; \
    case "${TARGETARCH:-amd64}" in \
      amd64) arch=x86_64;  sha="${HIMALAYA_SHA256_AMD64}" ;; \
      arm64) arch=aarch64; sha="${HIMALAYA_SHA256_ARM64}" ;; \
      *) echo "unsupported arch ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    tmp="$(mktemp -d)"; \
    curl -fsSL --retry 3 -o "$tmp/himalaya.tgz" \
      "https://github.com/pimalaya/himalaya/releases/download/${HIMALAYA_VERSION}/himalaya.${arch}-linux.tgz"; \
    echo "${sha}  $tmp/himalaya.tgz" | sha256sum -c -; \
    tar -xzf "$tmp/himalaya.tgz" -C "$tmp" himalaya; \
    install -m 0755 "$tmp/himalaya" /usr/local/bin/himalaya; \
    rm -rf "$tmp"

COPY --chmod=0755 micromamba-wrapper.sh /usr/local/bin/micromamba
COPY --chmod=0755 no-root-hint.sh /usr/local/sbin/apt-get
COPY --chmod=0755 no-root-hint.sh /usr/local/sbin/apt
COPY --chmod=0755 no-root-hint.sh /usr/local/sbin/sudo

COPY --chmod=0755 pip-wrapper.sh /usr/local/sbin/pip
COPY --chmod=0755 pip-wrapper.sh /usr/local/sbin/pip3
COPY --chmod=0644 hermes_user_site.py /tmp/hermes_user_site.py
RUN set -eu; \
    uv="$(ls /opt/hermes/tools/uv-*/uv)"; \
    test "$(printf '%s\n' "$uv" | wc -l)" = 1; \
    ln -s "$uv" /usr/local/libexec/uv; \
    site="$(/opt/hermes/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"; \
    mv /tmp/hermes_user_site.py "$site/hermes_user_site.py"; \
    echo "import hermes_user_site" > "$site/zz_hermes_user_site.pth"; \
    mkdir -p /usr/local/share/hermes-pip; \
    /usr/local/libexec/uv pip freeze --python /opt/hermes/.venv/bin/python \
      | grep -v -E '^(-e |#)|@ file:' > /usr/local/share/hermes-pip/constraints.txt

ENV MAMBA_ROOT_PREFIX=/opt/data/.micromamba
# /opt/data/.local/bin holds the console scripts the pip shim links (pip-wrapper.sh relink_bins).
ENV PATH="${PATH}:/opt/data/.local/bin:/opt/data/.micromamba/bin"

RUN tesseract --list-langs && ocrmypdf --version && pdftoppm -v && micromamba --version && himalaya --version && msmtp --version && \
    /opt/hermes/.venv/bin/python -c 'import hermes_user_site' && test -s /usr/local/share/hermes-pip/constraints.txt
