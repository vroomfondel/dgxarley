#!/bin/sh
# Adopts the Chromium profile and drops the plugin copies of images that used another name prefix (run as hermes).
set -eu
data=${1:-/opt/data}
new=$data/.config/hermes-chromium
if [ ! -e "$new" ]; then
    for old in "$data"/.config/*-chrome; do
        # only a profile written by the image's launcher carries chrome.log
        [ -f "$old/chrome.log" ] && [ ! -L "$old" ] || continue
        mv "$old" "$new"
        mv "$new/chrome.log" "$new/chromium.log"
        echo "[desktop] Chromium profile moved to $new"
        break
    done
fi
# Only plugins whose header marks them as shipped by those images.
for name in no-voice reasoning-collapsed; do
    for dir in "$data"/desktop-plugins/*-"$name"; do
        [ "${dir##*/}" != "hermes-desktop-$name" ] && [ -f "$dir/plugin.js" ] || continue
        head -n 1 "$dir/plugin.js" | grep -q '^// Hermes Desktop: ' || continue
        rm -f "$dir/plugin.js"
        rmdir "$dir" 2>/dev/null || true
    done
done
