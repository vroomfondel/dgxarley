#!/bin/bash
# Deletes unpacked k3s versions under <data-dir>/data that nothing uses any more.
# Keeps current, previous and every version a running process, mount, CNI link or containerd task refers to.
# Usage: k3s_prune_data.sh [--dry-run]
set -uo pipefail

DATA=/var/lib/rancher/k3s/data
HASH='^[0-9a-f]{64}$'
DRY_RUN=false
case "${1:-}" in
  "") ;;
  --dry-run) DRY_RUN=true ;;
  *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

renice -n 19 -p $$ >/dev/null 2>&1
ionice -c3 -p $$ 2>/dev/null

cd "$DATA" 2>/dev/null || { echo "skip: $DATA does not exist"; exit 0; }
[ -L current ] || { echo "skip: no current link"; exit 0; }
[ -L previous ] || { echo "skip: no previous link"; exit 0; }

current=$(basename "$(readlink -f current)")
previous=$(basename "$(readlink -f previous)")
[[ $current =~ $HASH && -d $current ]] || { echo "current does not point to a version directory" >&2; exit 1; }
[[ $previous =~ $HASH ]] || { echo "previous does not point to a version directory" >&2; exit 1; }

references() {
  local p
  cat /proc/mounts
  for p in /proc/[0-9]*; do
    readlink "$p/exe" "$p/cwd"
    cat "$p/maps"
    tr '\0' '\n' <"$p/cmdline"
    tr '\0' '\n' <"$p/environ"
  done
  readlink cni/*
  grep -rhs k3s/data /var/lib/rancher/k3s/agent/etc /etc/systemd/system /etc/cni /etc/rancher
  cat /run/k3s/containerd/io.containerd.runtime.v2.task/k8s.io/*/{config.json,shim-binary-path}
}
used=$(references 2>/dev/null | grep -aoE 'k3s/data/[0-9a-f]{64}' | cut -d/ -f3 | sort -u)
grep -qx "$current" <<<"$used" || { echo "skip: current is not in use, k3s is not running"; exit 0; }

failed=0
for dir in *; do
  [[ $dir =~ $HASH && -d $dir && ! -L $dir ]] || continue
  [[ $dir == "$current" || $dir == "$previous" ]] && continue
  if grep -qx "$dir" <<<"$used"; then
    echo "keep (in use): $dir"
    continue
  fi
  extra=$(ls -A "$dir" | grep -vxE 'bin|etc|\.links|\.sha256sums')
  if [ -n "$extra" ]; then
    echo "keep (unexpected content): $dir"
    continue
  fi
  if $DRY_RUN; then
    echo "would remove: $dir"
  elif rm -rf --one-file-system -- "${DATA:?}/$dir"; then
    echo "removed: $dir"
    sleep 1
  else
    echo "failed to remove: $dir" >&2
    failed=1
  fi
done
exit "$failed"
