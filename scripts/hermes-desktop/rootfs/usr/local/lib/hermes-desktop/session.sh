#!/bin/sh
set -eu
export PATH="/usr/local/bin:/usr/bin:/bin:/opt/hermes/bin:/opt/data/.local/bin"
export LANG=de_DE.UTF-8 LANGUAGE=de_DE:de XDG_CURRENT_DESKTOP=XFCE XDG_SESSION_TYPE=x11 NO_AT_BRIDGE=1
unset HERMES_DESKTOP_VNC_PASSWORD HERMES_DESKTOP_SSH_AUTHORIZED_KEY
. /usr/local/lib/hermes-desktop/gpu.sh

i=0
until xset q >/dev/null 2>&1 && [ -S /tmp/hermes-desktop/bus ]; do
    i=$((i + 1))
    [ "$i" -lt 150 ] || { echo "[desktop] X server or session bus not ready" >&2; exit 1; }
    sleep 0.2
done
setxkbmap -model pc105 -layout de -variant nodeadkeys || echo "[desktop] setxkbmap failed" >&2
xset s off || true

# Locks on the persistent volume name the previous pod's host and block the next start.
rm -rf "$HOME/.cache/sessions"
rm -f "$HOME"/.config/hermes-chromium/Singleton* "$HOME"/.config/hermes-webapp/Singleton* \
    "$HOME"/desktop/hermes-app/Singleton* "$HOME"/.config/libreoffice/4/.lock

mkdir -p "$HOME/Desktop" "$HOME/desktop-plugins"
[ -e "$HOME/Desktop/workspace" ] || [ -L "$HOME/Desktop/workspace" ] || ln -s /workspace "$HOME/Desktop/workspace"
cp -r /usr/local/share/hermes-desktop/desktop-plugins/. "$HOME/desktop-plugins/"

# A saved session on the persistent volume would replace the image's session.
xfconf-query -c xfce4-session -p /general/SaveOnExit -n -t bool -s false || true

exec startxfce4
