#!/bin/bash
# Annotates every node with allocated/free GPUs (sum of pod requests on *gpu* resources).
set -euo pipefail
P=${ANNOTATION_PREFIX:?}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
kubectl get nodes -o json >"$tmp/nodes.json"
kubectl get pods -A --field-selector=status.phase!=Succeeded,status.phase!=Failed -o json >"$tmp/pods.json"

jq -r --slurpfile p "$tmp/pods.json" --arg P "$P" '
  def isgpu: test("gpu");
  def shared: endswith("shared");
  def podgpu: [.spec.containers[] | .resources as $r
               | (($r.limits // {}) + ($r.requests // {})) | to_entries[] | select(.key | isgpu)
               | {key, value: (.value | tonumber)}];
  ([$p[0].items[] | select(.spec.nodeName) | {node: .spec.nodeName, r: podgpu} | select(.r != [])]) as $pods
  | .items[]
  | .metadata.name as $n
  | (.status.allocatable // {} | to_entries | map(select(.key | isgpu) | {key, value: (.value | tonumber)})) as $alloc
  | ([$pods[] | select(.node == $n) | .r[]]) as $used
  | ([$alloc[] | select(.key | shared | not) | .value] | add // 0) as $a
  | ([$alloc[] | select(.key | shared) | .value] | add // 0) as $sa
  | ([$used[] | select(.key | shared | not) | .value] | add // 0) as $u
  | ([$used[] | select(.key | shared) | .value] | add // 0) as $su
  | {used: $u, free: ($a - $u), "shared-used": $su, "shared-free": ($sa - $su)} as $want
  | (.metadata.annotations // {}) as $have
  | [$want | to_entries[] | select(($have[$P + "/" + .key] // "") != (.value | tostring)) | "\($P)/\(.key)=\(.value)"]
  | select(length > 0)
  | "\($n) \(join(" "))"
' "$tmp/nodes.json" | while read -r node annotations; do
  echo "$node: $annotations"
  # shellcheck disable=SC2086
  kubectl annotate node "$node" --overwrite $annotations >/dev/null
done
