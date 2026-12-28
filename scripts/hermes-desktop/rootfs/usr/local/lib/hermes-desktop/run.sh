#!/bin/sh
# s6 service body: starts as root, execs as hermes with the gateway's HOME.
set -eu
PATH=/command:/usr/sbin:/usr/bin:/sbin:/bin
export PATH
lib=/usr/local/lib/hermes-desktop

case "$1" in
    sshd)
        if [ -z "${HERMES_DESKTOP_SSH_AUTHORIZED_KEY:-}" ]; then
            exit 0
        fi
        ;;
    *)
        if [ -z "${HERMES_DESKTOP_VNC_PASSWORD:-}" ]; then
            [ "$1" != xvnc ] || echo "[desktop] HERMES_DESKTOP_VNC_PASSWORD is empty: no X server, no VNC" >&2
            exit 0
        fi
        ;;
esac

export HOME=/opt/data USER=hermes LOGNAME=hermes SHELL=/bin/bash
cd /opt/data
if [ "$(id -u)" = 0 ]; then
    exec /command/s6-setuidgid hermes "$lib/$1.sh"
fi
exec "$lib/$1.sh"
