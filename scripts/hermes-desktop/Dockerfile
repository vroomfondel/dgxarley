# syntax=docker/dockerfile:1.7
# Image contract of the base stays untouched: no USER/ENTRYPOINT/CMD here. Tag = BASE_TAG. Build: repo_scripts/build-hermes-image.sh desktop.

ARG BASE_TAG=unset-BASE_TAG
ARG TOOLS_IMAGE=docker.io/xomoxcc/hermes-agent-tools
# empty = BASE_TAG
ARG TOOLS_TAG=

FROM docker.io/library/debian:trixie-slim AS desktop-app
ARG TARGETARCH
# Resolved from BASE_TAG by repo_scripts/build-hermes-image.sh.
ARG HERMES_DESKTOP_VERSION
ARG HERMES_DESKTOP_RELEASE
ARG VIRTUALGL_VERSION=3.1.5
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
# The install stamp is compiled into the main bundle: unpatched, the app expects the removed agent-payload.
RUN set -eu; \
    fail() { echo "ERROR: $*" >&2; exit 1; }; \
    [ -n "${HERMES_DESKTOP_VERSION}" ] && [ -n "${HERMES_DESKTOP_RELEASE}" ] || fail "HERMES_DESKTOP_VERSION/_RELEASE unset: build with repo_scripts/build-hermes-image.sh"; \
    case "${TARGETARCH:-amd64}" in \
      amd64) arch=x86_64 ;; \
      arm64) arch=arm64 ;; \
      *) fail "unsupported arch ${TARGETARCH}" ;; \
    esac; \
    curl -fsSL --retry 3 -o /tmp/hermes.AppImage \
      "https://hermes-assets.nousresearch.com/releases/tag/${HERMES_DESKTOP_RELEASE}/HermesBundled-${HERMES_DESKTOP_VERSION}-linux-${arch}.AppImage" \
      || fail "no ${arch} desktop AppImage for release ${HERMES_DESKTOP_RELEASE}"; \
    chmod 0755 /tmp/hermes.AppImage; \
    cd /tmp; ./hermes.AppImage --appimage-extract >/dev/null; \
    rm -rf squashfs-root/resources/agent-payload squashfs-root/resources/app-update.yml squashfs-root/chrome-sandbox; \
    f="$(grep -l 'payload:"bundled"' squashfs-root/resources/app.asar.unpacked/dist/*.mjs)" || fail "install stamp patch: no bundle with payload:\"bundled\""; \
    sed -i 's/payload:"bundled"/payload:"bootstrap"/; s/updateMechanism:"electron-updater"/updateMechanism:"external"/' "$f"; \
    grep -q 'payload:"bootstrap"' "$f" && grep -q 'updateMechanism:"external"' "$f" || fail "install stamp patch no longer matches $f"; \
    sed -i -E 's/("payload": *)"bundled"/\1"bootstrap"/; s/("updateMechanism": *)"electron-updater"/\1"external"/' squashfs-root/resources/install-stamp.json; \
    grep -qE '"payload": *"bootstrap"' squashfs-root/resources/install-stamp.json && grep -qE '"updateMechanism": *"external"' squashfs-root/resources/install-stamp.json \
      || fail "install stamp patch no longer matches install-stamp.json"; \
    mv squashfs-root /opt/hermes-desktop; \
    cp "/opt/hermes-desktop/Hermes Agent.png" /opt/hermes-desktop/hermes.png; \
    chmod -R a+rX,go-w /opt/hermes-desktop; \
    rm /tmp/hermes.AppImage
RUN curl -fsSL --retry 3 -o /tmp/virtualgl.deb \
      "https://github.com/VirtualGL/virtualgl/releases/download/${VIRTUALGL_VERSION}/virtualgl_${VIRTUALGL_VERSION}_${TARGETARCH:-amd64}.deb"

# NVDEC bridge for Chromium: pinned upstream commit plus patches/. The build fails if the patch does not apply.
FROM docker.io/library/debian:trixie-slim AS nvd-bridge
ARG NVD_COMMIT=c5733e1bfee3196a030acf4db25029d790852b84
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl patch meson ninja-build pkg-config gcc libc6-dev \
        libva-dev libegl-dev libdrm-dev libffmpeg-nvenc-dev libgstreamer-plugins-bad1.0-dev && rm -rf /var/lib/apt/lists/*
COPY patches/nvidia-vaapi-driver/ /patches/
RUN set -eu; \
    curl -fsSL --retry 3 -o /tmp/nvd.tar.gz "https://github.com/elFarto/nvidia-vaapi-driver/archive/${NVD_COMMIT}.tar.gz"; \
    mkdir /src; tar -xzf /tmp/nvd.tar.gz -C /src --strip-components=1; cd /src; \
    for p in /patches/*.patch; do patch -p1 --fuzz=0 < "$p"; done; \
    meson setup build --prefix=/usr --buildtype=release; ninja -C build; \
    DESTDIR=/nvd meson install -C build; \
    install -D -m 0644 COPYING /nvd/usr/share/doc/nvidia-vaapi-driver-patched/COPYING; \
    test -f "/nvd/usr/lib/$(gcc -dumpmachine)/dri/nvidia_drv_video.so"

FROM ${TOOLS_IMAGE}:${TOOLS_TAG:-${BASE_TAG}}

ARG TARGETARCH
USER root

# VirtualGL, Vulkan and the NVDEC bridge (stage nvd-bridge) only serve NVIDIA GPUs; the driver itself comes from the container toolkit.
# /usr/bin/apt-get: the base image shadows apt-get with a hint script in /usr/local/sbin.
RUN --mount=type=bind,from=desktop-app,source=/tmp,target=/mnt/desktop-app \
    /usr/bin/apt-get -o Acquire::Retries=3 update && \
    DEBIAN_FRONTEND=noninteractive /usr/bin/apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
        tigervnc-standalone-server tigervnc-tools \
        xfce4-session xfwm4 xfdesktop4 xfce4-panel xfce4-settings xfconf xfce4-terminal xfce4-appfinder \
        thunar mousepad ristretto adwaita-icon-theme librsvg2-common \
        dbus dbus-x11 gvfs gvfs-daemons libglib2.0-bin xdg-utils x11-xserver-utils x11-xkb-utils xkb-data xauth \
        locales \
        fonts-crosextra-carlito fonts-crosextra-caladea fonts-noto-color-emoji fonts-liberation2 fonts-dejavu \
        libreoffice-writer libreoffice-calc libreoffice-impress libreoffice-gtk3 \
        libreoffice-l10n-de libreoffice-help-de hunspell-de-de hyphen-de mythes-de python3-uno \
        chromium chromium-l10n \
        libegl1 libegl-mesa0 libgl1-mesa-dri mesa-va-drivers libpci3 vainfo mesa-utils \
        $([ "${TARGETARCH:-amd64}" != amd64 ] || echo intel-media-va-driver i965-va-driver mesa-vulkan-drivers) \
        libvulkan1 vulkan-tools libegl1 libgles2 libgbm1 libgstreamer-plugins-bad1.0-0 /mnt/desktop-app/virtualgl.deb \
        openssh-server openssh-sftp-server && \
    sed -i -E 's/^# *(de_DE.UTF-8 UTF-8|en_US.UTF-8 UTF-8)/\1/' /etc/locale.gen && \
    locale-gen && \
    rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* /usr/share/applications/xfce4-session-logout.desktop && \
    ln -s /usr/bin/python3 /usr/local/bin/python3-uno

COPY --from=desktop-app /opt/hermes-desktop /opt/hermes-desktop
COPY --from=nvd-bridge /nvd/ /
RUN ! ldd "/usr/lib/$(uname -m)-linux-gnu/dri/nvidia_drv_video.so" | grep -q 'not found'
COPY rootfs/ /

# DISPLAY also keeps Hermes' Bot Screen from starting a second X server.
ENV DISPLAY=:1
ENV DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/hermes-desktop/bus
ENV LANG=de_DE.UTF-8 LANGUAGE=de_DE:de

RUN Xvnc -version && vncpasswd -h 2>&1 | head -1 && command -v vncconfig startxfce4 soffice chromium hermes-chromium hermes-soffice hermes-soffice-headless && \
    /usr/bin/python3 -c 'import uno' && /usr/bin/python3 -c 'import ctypes; ctypes.CDLL("libcrypto.so.3").DES_ecb_encrypt' && test -x /opt/hermes-desktop/AppRun && sshd -V 2>&1 | head -1
