#!/bin/sh
set -eu
umask 077
# VNC auth uses at most 8 characters.
printf '%s\n' "$HERMES_DESKTOP_VNC_PASSWORD" | vncpasswd -f > /tmp/hermes-desktop/vncpasswd
unset HERMES_DESKTOP_VNC_PASSWORD
umask 022
. /usr/local/lib/hermes-desktop/gpu.sh
echo "[desktop] render node: ${rendernode:-none (software rendering)}"
# The abstract X socket is shared with every container of the pod, hence -nolisten local.
exec Xvnc "${DISPLAY:-:1}" -rfbport 5901 -SecurityTypes VncAuth -PasswordFile /tmp/hermes-desktop/vncpasswd \
    -rendernode "$rendernode" \
    -AcceptSetDesktopSize -AlwaysShared -nolisten tcp -nolisten local \
    -geometry "${HERMES_DESKTOP_GEOMETRY:-1600x900}" -depth 24 -desktop Hermes
