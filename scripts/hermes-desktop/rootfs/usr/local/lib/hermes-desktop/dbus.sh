#!/bin/sh
set -eu
rm -f /tmp/hermes-desktop/bus
exec dbus-daemon --session --nofork --nopidfile --address=unix:path=/tmp/hermes-desktop/bus
