#!/bin/sh
# Copies the launchers onto the desktop and marks them trusted for xfdesktop.
set -eu
mkdir -p "$HOME/Desktop"
# Copies of launchers the image no longer ships, unless their command still exists (a user's own launcher).
for old in "$HOME"/Desktop/hermes-*.desktop "$HOME"/.config/autostart/hermes-*.desktop; do
    [ -f "$old" ] || continue
    [ ! -e "/usr/local/share/applications/${old##*/}" ] && [ ! -e "/etc/xdg/autostart/${old##*/}" ] || continue
    cmd=$(sed -n 's/^Exec=\([^ ]*\).*/\1/p' "$old" | head -n 1)
    [ -n "$cmd" ] && ! command -v "$cmd" >/dev/null 2>&1 || continue
    rm -f "$old"
done
for src in /usr/local/share/applications/hermes-*.desktop /usr/share/applications/libreoffice-writer.desktop \
    /usr/share/applications/libreoffice-calc.desktop /usr/share/applications/libreoffice-impress.desktop; do
    dst="$HOME/Desktop/${src##*/}"
    cp -f "$src" "$dst"
    chmod 0755 "$dst"
    gio set -t string "$dst" metadata::xfce-exe-checksum "$(sha256sum "$dst" | cut -d' ' -f1)" || true
done
xfdesktop --reload >/dev/null 2>&1 || true
