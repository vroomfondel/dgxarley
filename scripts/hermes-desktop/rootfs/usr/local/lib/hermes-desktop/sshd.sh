#!/bin/sh
set -eu
umask 077
keys="$HOME/desktop/ssh"
mkdir -p "$keys"
# guacd needs an ECDSA host key.
[ -f "$keys/ssh_host_ecdsa_key" ] || ssh-keygen -q -t ecdsa -b 256 -N '' -f "$keys/ssh_host_ecdsa_key"
[ -f "$keys/ssh_host_ed25519_key" ] || ssh-keygen -q -t ed25519 -N '' -f "$keys/ssh_host_ed25519_key"
printf '%s\n' "$HERMES_DESKTOP_SSH_AUTHORIZED_KEY" > /tmp/hermes-desktop/authorized_keys
exec /usr/sbin/sshd -D -e -f /etc/hermes-desktop/sshd_config
