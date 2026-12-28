#!/bin/sh
set -eu
unset HERMES_DESKTOP_VNC_PASSWORD HERMES_DESKTOP_SSH_AUTHORIZED_KEY
[ "${HERMES_DESKTOP_FRAME_CLOCK:-auto}" != off ] || exit 100
. /usr/local/lib/hermes-desktop/gpu.sh
# Only DRI3 clients wait for the Present clock.
[ -n "$rendernode" ] || exit 100
exec /usr/bin/python3 /usr/local/lib/hermes-desktop/frameclock.py
