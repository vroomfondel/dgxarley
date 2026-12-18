#!/bin/sh
set -e

apk add --no-cache curl sed jq

mkdir -p /var/lib/grafana/dashboards

# --- Persistent dashboard cache (two-step: raw cache + always-patch) -
# The grafana-dashboards volume is a hostPath that survives pod restarts.
# IMPORTANT: the TTL cache lives on the RAW upstream download (in
# $SRC_DIR), NOT on the transformed result. The sed/jq patch is
# re-applied on EVERY run, so editing a patch always takes effect on the
# next restart while a warm raw is not re-downloaded. (Previously the TTL
# guarded the post-jq file, so a patch change was silently ignored until
# the cache expired.) A failed/offline pull (cluster is partly airgapped)
# never clobbers a good cached raw or a good provisioned dashboard.
# The hostPath-backed mount root. Grafana's file provider scans its
# configured path RECURSIVELY, so the committed dashboards and the raw cache
# MUST live in SEPARATE subtrees — otherwise the provider also provisions the
# src/ copies, which share each dashboard's uid → duplicate entries (when a
# patch reassigns the uid) or the raw/unpatched version being served (when it
# doesn't). The provider is pointed at $DASH_DIR (provisioned/); $SRC_DIR
# (src/) is a sibling it never scans. Keep dashboards.yaml's `path` in sync.
DASH_ROOT=/var/lib/grafana/dashboards
DASH_DIR="$DASH_ROOT/provisioned"   # committed dashboards — provider scans THIS
SRC_DIR="$DASH_ROOT/src"            # raw upstream JSON, pre-transform (NOT scanned)
mkdir -p "$DASH_DIR" "$SRC_DIR"
# One-time migration from the old flat layout: drop stale committed copies that
# sat directly under $DASH_ROOT next to src/, where the recursive provider
# scanned BOTH and produced the duplicates. They are rebuilt into $DASH_DIR
# below; src/ is kept as the warm cache.
find "$DASH_ROOT" -maxdepth 1 -type f -name '*.json' -delete 2>/dev/null || true
rm -f "$DASH_DIR/k8s-addons-trivy-operator-16337.json" "$SRC_DIR/k8s-addons-trivy-operator-16337.json"
# Re-fetch a cached RAW download only if older than this many days.
#   N>0 : refresh after N days  |  0 : always re-fetch  |  -1 : cache forever
CACHE_TTL_DAYS="${GRAFANA_DASHBOARD_CACHE_TTL_DAYS:-7}"

# fetch_src <name> <url>: ensure $SRC_DIR/<name> holds the raw upstream
# JSON. TTL-cached; atomic; keep-on-failure. All chatter to stderr so it
# never pollutes the JSON on stdout. Returns 0 if a usable raw exists.
fetch_src() {
  _name="$1"; _url="$2"; _s="$SRC_DIR/$_name"
  if [ "$CACHE_TTL_DAYS" != "0" ] && [ -s "$_s" ] && jq empty "$_s" >/dev/null 2>&1 \
     && { [ "$CACHE_TTL_DAYS" = "-1" ] || [ -z "$(find "$_s" -mtime +"$CACHE_TTL_DAYS" 2>/dev/null)" ]; }; then
    return 0   # warm raw within TTL — skip the network pull
  fi
  _t="$SRC_DIR/.$_name.$$.tmp"
  if curl -fsS --connect-timeout 5 --max-time 60 "$_url" -o "$_t" \
     && [ -s "$_t" ] && jq empty "$_t" >/dev/null 2>&1; then
    mv -f "$_t" "$_s"; echo "  fetched raw $_name" >&2; return 0
  fi
  rm -f "$_t"
  [ -s "$_s" ] && { echo "  WARN: fetch of $_name failed/invalid — keeping cached raw" >&2; return 0; }
  echo "  ERROR: fetch of $_name failed and no cached raw exists" >&2; return 1
}

# raw <name> <url>: emit the (cached or freshly-fetched) raw upstream JSON
# to stdout for the transform pipeline. Used as:
#   raw X.json "<url>" | sed … | jq … | commit X.json
# On fetch failure with no cached raw it emits nothing → the downstream
# commit keeps the previous good provisioned copy.
raw() {
  fetch_src "$1" "$2" || return 1
  cat "$SRC_DIR/$1"
}

# commit <file>: read a freshly-built dashboard from stdin, validate it is
# non-empty valid JSON, then atomically replace the provisioned copy. On
# any failure the existing file is kept — a bad build never wins. Always
# returns 0 so `set -e` and the pipeline don't abort on a failure.
commit() {
  _f="$DASH_DIR/$1"; _t="$DASH_DIR/.$1.$$.tmp"
  cat > "$_t"
  if [ -s "$_t" ] && jq empty "$_t" >/dev/null 2>&1; then
    mv -f "$_t" "$_f"; echo "  updated $1"
  else
    rm -f "$_t"
    [ -s "$_f" ] && echo "  WARN: build of $1 failed/invalid — keeping previous copy" \
                 || echo "  ERROR: build of $1 failed and no previous copy exists"
  fi
  return 0
}
# --------------------------------------------------------------------

# Dashboard downloads with datasource variable replacements
# https://github.com/dotdc/grafana-dashboards-kubernetes?tab=readme-ov-file#install-manually

# CronJobs dashboard (14279)
raw cronjobs-14279.json "https://grafana.com/api/dashboards/14279/revisions/latest/download" \
  | sed 's/${DS_PROMETHEUS}/Prometheus/g' \
  | commit cronjobs-14279.json

# Kubernetes dashboard (15661)
raw kubernetes-15661.json "https://grafana.com/api/dashboards/15661/revisions/latest/download" \
  | sed 's/${DS__VICTORIAMETRICS-PROD-ALL}/Prometheus/g' \
  | commit kubernetes-15661.json

# https://github.com/dotdc/grafana-dashboards-kubernetes?tab=readme-ov-file#install-manually
# Additional dashboards from dotdc/grafana-dashboards-kubernetes
# Format: "ID:filename"
DOTDC_DASHBOARDS="
  19105:k8s-addons-prometheus
  15761:k8s-system-api-server
  15762:k8s-system-coredns
  15757:k8s-views-global
  15758:k8s-views-namespaces
  15759:k8s-views-nodes
  15760:k8s-views-pods
"

for entry in $DOTDC_DASHBOARDS; do
  id="${entry%%:*}"
  name="${entry#*:}"
  echo "Downloading dashboard ${name} (${id})..."
  if [ "$id" = "15759" ]; then
    # k8s-views-nodes dashboard fixes:
    # 1. Replace instance="$instance" with node="$node" for node-exporter metrics (CPU, RAM, etc.)
    #    Our node-exporter has node label with hostname, but dashboard queries use instance
    # 2. Replace node="$node" with instance="$node" for kubelet_volume_stats metrics (PV panels)
    #    Our kubelet metrics have instance label with hostname, but dashboard queries use node
    # JSON contains escaped quotes: =\"$var\"
    raw "${name}-${id}.json" "https://grafana.com/api/dashboards/${id}/revisions/latest/download" \
      | sed 's/${DS_PROMETHEUS}/Prometheus/g' \
      | sed 's/instance=\\"$instance\\"/node=\\"$node\\"/g' \
      | sed 's/kubelet_volume_stats_\([a-z_]*\){node=\\"$node\\"/kubelet_volume_stats_\1{instance=\\"$node\\"/g' \
      | sed 's/cluster=\\"$cluster\\", //g' \
      | sed 's/, cluster=\\"$cluster\\"//g' \
      | commit "${name}-${id}.json"
  else
    # Strip cluster="$cluster" filter — single-cluster setup has no cluster label.
    # Handle both mid-selector (with trailing comma) and end-of-selector (with leading comma).
    # kube_hpa_labels is the KSM v1 name; v2 exposes kube_horizontalpodautoscaler_labels.
    raw "${name}-${id}.json" "https://grafana.com/api/dashboards/${id}/revisions/latest/download" \
      | sed 's/${DS_PROMETHEUS}/Prometheus/g' \
      | sed 's/cluster=\\"$cluster\\", //g' \
      | sed 's/, cluster=\\"$cluster\\"//g' \
      | sed 's/kube_hpa_labels/kube_horizontalpodautoscaler_labels/g' \
      | commit "${name}-${id}.json"
  fi
done

# NUT UPS dashboard for DRuggeri nut_exporter (19308)
# Patches:
# - Manufacturer/Model: use "labelsToFields" transformation so the stat panel
#   can display the mfr/model Prometheus label as a field value. Values come
#   from NUT overrides (override.device.mfr/model in ups.conf).
# - Beeper: remove misleading noValue="0" default
# - Status Change: one query per flag with value mappings (text + color),
#   extra rows for RB/OVER/BYPASS, ups selector; header tiles re-spaced so
#   Status/Beeper get 3 columns.
# - Power/Runtime/realpower.nominal all work natively via NUT config.
# - ups template variable: enable includeAll + multi for "All" dropdown option
# - Query selectors: ups="$ups" → ups=~"$ups" for multi-value/All regex matching
#   The ups label is injected by Prometheus via per-UPS scrape jobs.
raw nut-ups-19308.json "https://grafana.com/api/dashboards/19308/revisions/latest/download" \
  | sed 's/ups=\\"$ups\\"/ups=~\\"$ups\\"/g; s/ups=\\"${ups}\\"/ups=~\\"${ups}\\"/g' \
  | jq '
    .panels |= map(
      if .title == "Manufacturer" then
        .transformations = [{"id":"labelsToFields","options":{}}]
        | .options.reduceOptions = {"calcs":["lastNotNull"],"fields":"/^mfr$/","values":false}
        | .options.textMode = "value"
      elif .title == "Model" then
        .transformations = [{"id":"labelsToFields","options":{}}]
        | .options.reduceOptions = {"calcs":["lastNotNull"],"fields":"/^model$/","values":false}
        | .options.textMode = "value"
      elif .title == "Status" then
        .targets[0].legendFormat = "{{ups}}: {{flag}}"
        | .gridPos += {"w": 3, "x": 0}
      elif .title == "Beeper Status" then
        .fieldConfig.defaults |= del(.noValue)
        | .gridPos += {"w": 3, "x": 3}
      elif .title == "Input Voltage" then .gridPos += {"w": 3, "x": 6}
      elif .title == "Charge" then .gridPos += {"x": 9}
      elif .title == "Load" then .gridPos += {"x": 13}
      elif .title == "Runtime" then .gridPos += {"x": 17}
      elif .title == "Power" then .gridPos += {"w": 3, "x": 21}
      elif .title == "Status Change" then
        .targets = ([
          ["OL", "Online"], ["OB", "On Battery"], ["LB", "Low Battery"],
          ["RB", "Replace Battery"], ["OVER", "Overload"], ["BYPASS", "Bypass"]
        ] | to_entries | map({
          "datasource": {"type": "prometheus", "uid": "prometheus"},
          "editorMode": "code", "range": true,
          "refId": ("ABCDEF"[.key:.key+1]),
          "expr": "network_ups_tools_ups_status{ups=~\"$ups\", flag=\"\(.value[0])\"}",
          "legendFormat": "{{ups}}: \(.value[1])"
        }))
        | .options.showValue = "auto"
        | .fieldConfig.defaults.color = {"mode": "fixed", "fixedColor": "green"}
        | .fieldConfig.defaults.thresholds.steps = [{"color": "green", "value": null}]
        | .fieldConfig.defaults.mappings = [{"type": "value", "options": {
            "0": {"text": "nein", "color": "green", "index": 0},
            "1": {"text": "ja", "color": "red", "index": 1}}}]
        | .fieldConfig.overrides = [{
            "matcher": {"id": "byRegexp", "options": "/: Online$/"},
            "properties": [{"id": "mappings", "value": [{"type": "value", "options": {
              "0": {"text": "Netz weg", "color": "red", "index": 0},
              "1": {"text": "Netz ok", "color": "green", "index": 1}}}]}]
          }]
      else . end
    )
    | .templating.list |= map(
        if .name == "ups" then .includeAll = true | .multi = true
        else . end
      )
    | .panels += [
        {
          "id": 100, "type": "row", "title": "Combined UPS Summary",
          "collapsed": false,
          "gridPos": {"h": 1, "w": 24, "x": 0, "y": 31},
          "panels": []
        },
        {
          "id": 101, "type": "stat", "title": "Total Power",
          "gridPos": {"h": 4, "w": 6, "x": 0, "y": 32},
          "datasource": {"type": "prometheus", "uid": "prometheus"},
          "targets": [{"datasource": {"type": "prometheus", "uid": "prometheus"}, "expr": "sum(network_ups_tools_ups_realpower_nominal * network_ups_tools_ups_load / 100)", "instant": true, "refId": "A"}],
          "fieldConfig": {"defaults": {"unit": "watt", "thresholds": {"mode": "absolute", "steps": [{"color": "green", "value": null}, {"color": "yellow", "value": 1350}, {"color": "red", "value": 1620}]}, "min": 0, "max": 1800}, "overrides": []},
          "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": false}, "colorMode": "value", "graphMode": "area", "textMode": "auto", "orientation": "auto", "justifyMode": "auto"}
        },
        {
          "id": 102, "type": "stat", "title": "Total Capacity",
          "gridPos": {"h": 4, "w": 6, "x": 6, "y": 32},
          "datasource": {"type": "prometheus", "uid": "prometheus"},
          "targets": [{"datasource": {"type": "prometheus", "uid": "prometheus"}, "expr": "sum(network_ups_tools_ups_realpower_nominal)", "instant": true, "refId": "A"}],
          "fieldConfig": {"defaults": {"unit": "watt", "thresholds": {"mode": "absolute", "steps": [{"color": "blue", "value": null}]}}, "overrides": []},
          "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": false}, "colorMode": "value", "graphMode": "none", "textMode": "auto", "orientation": "auto", "justifyMode": "auto"}
        },
        {
          "id": 103, "type": "stat", "title": "Min Runtime",
          "gridPos": {"h": 4, "w": 6, "x": 12, "y": 32},
          "datasource": {"type": "prometheus", "uid": "prometheus"},
          "targets": [{"datasource": {"type": "prometheus", "uid": "prometheus"}, "expr": "min(network_ups_tools_battery_runtime)", "instant": true, "refId": "A"}],
          "fieldConfig": {"defaults": {"unit": "s", "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": null}, {"color": "orange", "value": 300}, {"color": "green", "value": 600}]}}, "overrides": []},
          "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": false}, "colorMode": "value", "graphMode": "area", "textMode": "auto", "orientation": "auto", "justifyMode": "auto"}
        },
        {
          "id": 104, "type": "stat", "title": "Min Charge",
          "gridPos": {"h": 4, "w": 6, "x": 18, "y": 32},
          "datasource": {"type": "prometheus", "uid": "prometheus"},
          "targets": [{"datasource": {"type": "prometheus", "uid": "prometheus"}, "expr": "min(network_ups_tools_battery_charge)", "instant": true, "refId": "A"}],
          "fieldConfig": {"defaults": {"unit": "percent", "min": 0, "max": 100, "thresholds": {"mode": "absolute", "steps": [{"color": "red", "value": null}, {"color": "orange", "value": 15}, {"color": "green", "value": 30}]}}, "overrides": []},
          "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": false}, "colorMode": "value", "graphMode": "area", "textMode": "auto", "orientation": "auto", "justifyMode": "auto"}
        }
      ]
  ' | commit nut-ups-19308.json

# NVIDIA DCGM Exporter dashboard (12239)
# Patches:
# - Datasource: ${DS_PROMETHEUS} → "Prometheus" (our provisioned name)
# - Templating "gpu": original query "label_values(gpu)" returns empty
#   in Grafana 12 — needs a metric reference. Use DCGM_FI_DEV_GPU_TEMP_CELSIUS.
# - Metric names: dcgm-exporter >= 4.7 renamed the series with unit suffixes
#   (GPU_TEMP→GPU_TEMP_CELSIUS, POWER_USAGE→BOARD_POWER_WATTS,
#   SM_CLOCK[MHz]→SM_CLOCK_HERTZ, GPU_UTIL[%]→GPU_UTIL_RATIO [0..1]); the
#   upstream dashboard still queries the old names, so rewrite them and the
#   scaling (percent*100, no more MHz→Hz multiplier).
# - Drop __inputs/__requires/iteration/gnetId; id:null so provisioning owns it.
# - Drop "GPU Framebuffer Mem Used" and "Tensor Core Utilization" panels:
#   on GB10/Spark (Grace-Blackwell unified memory) DCGM_FI_DEV_FB_USED is
#   not exported (no discrete framebuffer) and DCGM_FI_PROF_* profiling
#   metrics aren't enabled by the DCGM module on Spark hardware.
# - Migrate panels from Grafana 6.x schema:
#   * "graph" panel type (removed in Grafana 11) → "timeseries"; lift
#     yaxes[0].format/min/max → fieldConfig.defaults.{unit,min,max}.
#   * "gauge" panels use deprecated options.fieldOptions.defaults →
#     promote to fieldConfig.defaults + options.reduceOptions.
# - Per-pod-attribution dedup: dcgm-exporter's K8s integration USED to emit
#   one series per GPU-holding pod (exporter itself + every time-sliced
#   consumer like sglang/ollama) — identical gpu+instance, different
#   pod/container labels — so the panels showed duplicate legend rows and
#   sum() double-counted. Fixed at TWO layers (2026-06-05):
#     (a) SOURCE: dcgm_exporter.yml now runs DCGM_EXPORTER_KUBERNETES=false
#         → exactly one series per physical GPU, stable across pod restarts
#         (the dcgm scrape adds no `pod` label, so identity is restart-safe).
#     (b) DASHBOARD (here, belt-and-suspenders): wrap every DCGM selector in
#         `max by (gpu, instance)(…)`. Collapses any residual duplicate
#         series (e.g. if the K8s integration is ever re-enabled, or two
#         exporter pods overlap during a restart's staleness window) into
#         one line per GPU, and keeps avg()/sum() gauges from double-counting.
#   The old `,container="dcgm-exporter"` selector injection is REMOVED — with
#   K8s integration off there is no `container` label, so that filter would
#   match nothing and blank every panel.
raw dcgm-exporter-12239.json "https://grafana.com/api/dashboards/12239/revisions/latest/download" \
  | sed 's/${DS_PROMETHEUS}/Prometheus/g' \
  | jq '
    def migrate_graph:
      . + {
        type: "timeseries",
        fieldConfig: {
          defaults: {
            unit: (.yaxes[0].format // "short"),
            min: (.yaxes[0].min // null),
            max: (.yaxes[0].max // null),
            custom: {
              drawStyle: "line",
              lineWidth: (.linewidth // 1),
              fillOpacity: (if (.fill // 0) > 0 then 10 else 0 end),
              showPoints: "never",
              spanNulls: true
            }
          },
          overrides: []
        },
        options: {
          tooltip: { mode: (if .tooltip.shared then "multi" else "single" end) },
          legend: {
            displayMode: (if .legend.alignAsTable then "table" else "list" end),
            placement: (if .legend.rightSide then "right" else "bottom" end),
            showLegend: (.legend.show // true),
            calcs: ([
              (if .legend.avg then "mean" else empty end),
              (if .legend.current then "lastNotNull" else empty end),
              (if .legend.max then "max" else empty end),
              (if .legend.min then "min" else empty end)
            ])
          }
        }
      }
      | del(.yaxes, .xaxis, .lines, .fill, .linewidth, .legend, .tooltip,
            .nullPointMode, .percentage, .points, .pointradius, .renderer,
            .seriesOverrides, .spaceLength, .stack, .steppedLine, .thresholds,
            .timeFrom, .timeRegions, .timeShift, .aliasColors, .bars,
            .dashLength, .dashes);
    def migrate_gauge:
      # Force calcs=lastNotNull on all gauges. Original dashboard uses
      # "mean" / "sum" which reduce over the dashboard time-window —
      # nonsensical for a "current value" gauge whose Prometheus query
      # already aggregates across series (sum(...) / avg(...)).
      # The original "GPU Power Total" sum-over-time showed ~567 W for
      # spark1 idle (real current sum is ~12 W) — pure rendering bug.
      . + {
        fieldConfig: {
          defaults: (.options.fieldOptions.defaults // {}),
          overrides: (.options.fieldOptions.overrides // [])
        },
        options: {
          reduceOptions: {
            calcs: ["lastNotNull"],
            fields: "",
            values: (.options.fieldOptions.values // false)
          },
          orientation: (.options.orientation // "auto"),
          showThresholdLabels: (.options.showThresholdLabels // false),
          showThresholdMarkers: (.options.showThresholdMarkers // true)
        }
      };
    del(.__inputs, .__requires, .iteration, .gnetId)
    | .id = null
    | .uid = "dcgm-exporter-12239"
    | .panels |= map(
        select(.title != "GPU Framebuffer Mem Used"
               and .title != "Tensor Core Utilization")
      )
    | .panels |= map(
        if .type == "graph" then migrate_graph
        elif .type == "gauge" then migrate_gauge
        else . end
      )
    | .templating.list |= map(
        if .name == "gpu" then
          .query = "label_values(DCGM_FI_DEV_GPU_TEMP_CELSIUS, gpu)"
          | .definition = "label_values(DCGM_FI_DEV_GPU_TEMP_CELSIUS, gpu)"
        elif .name == "instance" then
          # Upstream ships instance with includeAll:false, so the dashboard
          # opens on a single/multi-select of explicit sparks. Add an "All"
          # option (like gpu already has) and make it the default selection
          # so the dashboard shows every node out of the box.
          .includeAll = true
          | .current = { "selected": true, "text": ["All"], "value": ["$__all"] }
          | .query = "label_values(DCGM_FI_DEV_GPU_TEMP_CELSIUS, instance)"
          | .definition = "label_values(DCGM_FI_DEV_GPU_TEMP_CELSIUS, instance)"
        else . end
      )
    | .panels |= map(
        .targets |= map(
          .expr |= (
            gsub("DCGM_FI_DEV_GPU_TEMP\\b"; "DCGM_FI_DEV_GPU_TEMP_CELSIUS")
            | gsub("DCGM_FI_DEV_POWER_USAGE\\b"; "DCGM_FI_DEV_BOARD_POWER_WATTS")
            | gsub("DCGM_FI_DEV_SM_CLOCK\\b"; "DCGM_FI_DEV_SM_CLOCK_HERTZ")
            | gsub("DCGM_FI_DEV_GPU_UTIL\\b"; "DCGM_FI_DEV_GPU_UTIL_RATIO")
            | sub(" \\* 1000000$"; "")
            | if test("DCGM_FI_DEV_GPU_UTIL_RATIO") then . + " * 100" else . end
          )
        )
      )
    | .panels |= map(
        .targets |= map(
          .expr |= gsub("(?<m>DCGM_FI_[A-Z0-9_]+\\{.*\\})";
                        "max by (gpu, instance) (" + .m + ")")
        )
      )
    | .panels |= map(
        .targets |= map(
          if .legendFormat == "GPU {{gpu}}" then
            .legendFormat = "GPU {{gpu}} ({{instance}})"
          else . end
        )
      )
  ' | commit dcgm-exporter-12239.json

# SGLang inference dashboard (official, from the SGLang repo:
# examples/monitoring/grafana/dashboards/json/sglang-dashboard.json).
# Panels: E2E latency (+heatmap), TTFT (+heatmap), running reqs, gen
# throughput, cache hit rate, queued reqs. Pinned to v0.5.12 (matches
# default_sglang_image). Patches:
# - Datasource: upstream hardcodes uid "ddyfngn31dg5cf" → our "prometheus".
# - id:null so file-provisioning owns it (stable uid "sglang-dashboard").
# - Every panel expr gets an {instance=~"$instance",model_name=~"$model_name"}
#   selector so the template vars actually FILTER (model_name is auto-
#   stamped by SGLang = served model → models served on one instance over
#   time stay separable). First gsub widens the heatmaps' existing
#   model_name selector to add instance; second adds the full selector to
#   bare metrics (handles the [rate-interval] and end-of-expr cases).
# - METRIC-NAME NORMALISATION: upstream's example JSON uses underscore
#   names (sglang_e2e_request_latency_…), but the SGLang server emits a
#   COLON namespace (sglang:e2e_request_latency_…) — querying underscore
#   matches nothing → every panel "No data". Third gsub rewrites each
#   already-selectored metric to {__name__=~"sglang[:_]<name>", <sel>}
#   so BOTH separators match: covers the colon-emitting default instance
#   AND any future/other instance that emits underscore. label_values()
#   below uses the same sglang[:_] regex for the same reason.
# - instance/model_name template vars: scope label_values() to a real
#   metric (bare label_values() returns empty in Grafana 12) + includeAll
#   + multi so the "All" option works.
# - INSTANCE NAME not pod IP: the "instance" var + every selector use the
#   `sglang_instance` label (the sglang_instances key, e.g. "default")
#   instead of the Prometheus `instance` label (pod IP:port). The label is
#   stamped on the head pod template (sglang_instance.yml) and flows in via
#   the kubernetes-pods labelmap. The 4 gauge panels also get
#   legendFormat={{sglang_instance}} so their legend shows
#   the name. REQUIRES the head pod to carry the label (redeploy sglang, or
#   `kubectl label pod <head> sglang_instance=<key>` for an existing pod).
# - UNITS: timeseries latency (E2E/TTFT) → "s" (metric is _seconds). HEATMAPS get
#   the cell value → "short" (it's a request COUNT; the duration is the Y-axis,
#   already secs via options.yAxis.unit — putting "s" on the field mislabels the
#   count as seconds). running/queued/throughput → "short"; cache hit rate →
#   "percentunit" (a 0–1 fraction).
# - CACHE HIT RATE is DERIVED, not the gauge: SGLang's sglang:cache_hit_rate gauge
#   is stuck at 0 in this build (max_over_time 1h = 0) even when the scheduler logs
#   large #cached-token. We override the panel expr to the real ratio from the
#   COUNTERS: rate(sglang:cached_tokens_total) / rate(sglang:prompt_tokens_total)
#   over $__rate_interval (both carry sglang_instance + model_name). Matches the
#   logs (~0.86 cumulative / ~0.96 recent). Idle → 0/0 = gaps, which is correct.
# - Rename "End-to-End Request Latency" (+ Heatmap) → "Total Request Duration":
#   sglang:e2e_request_latency_seconds is the FULL request duration (queue +
#   prefill + complete decode), dominated by output length — a response time,
#   not a latency. TTFT panels keep their name (that IS the latency). Rename
#   runs LAST so the unit/legend stages above still match the original titles.
raw sglang-dashboard.json "https://raw.githubusercontent.com/sgl-project/sglang/v0.5.12/examples/monitoring/grafana/dashboards/json/sglang-dashboard.json" \
  | sed 's/ddyfngn31dg5cf/prometheus/g' \
  | jq '
    .panels |= map(
      if .targets then
        .targets |= map(
          .expr |= (
            gsub("\\{model_name=~\"\\$model_name\"\\}";
                 "{sglang_instance=~\"$instance\", model_name=~\"$model_name\"}")
            | gsub("(?<m>sglang_[a-z0-9_]+)(?<a>[^={a-z0-9_]|$)";
                   .m + "{sglang_instance=~\"$instance\", model_name=~\"$model_name\"}" + .a)
            | gsub("sglang_(?<name>[a-z0-9_]+)\\{(?<sel>[^}]*)\\}";
                   "{__name__=~\"sglang[:_]" + .name + "\", " + .sel + "}")
          )
        )
      else . end
    )
    | .id = null
    # allValue=".*" so "All" expands to a wildcard regardless of what
    # label_values() currently returns. The variable queries probe a live
    # gauge (sglang:num_running_reqs); right after a head-pod restart that
    # metric is briefly absent → without allValue, $__all would resolve to
    # the empty alternation "()" → every selector matches nothing → every
    # panel "No data" until the next manual refresh. ".*" is restart-proof.
    | .templating.list |= map(
        if .name == "instance" then
          .query = {"qryType":1,"query":"label_values({__name__=~\"sglang[:_]num_running_reqs\"}, sglang_instance)","refId":"PrometheusVariableQueryEditor-VariableQuery"}
          | .definition = "label_values({__name__=~\"sglang[:_]num_running_reqs\"}, sglang_instance)"
          | .includeAll = true | .multi = true | .allValue = ".*" | .current = {"text":"All","value":"$__all"}
        elif .name == "model_name" then
          .query = {"qryType":1,"query":"label_values({__name__=~\"sglang[:_]num_running_reqs\"}, model_name)","refId":"PrometheusVariableQueryEditor-VariableQuery"}
          | .definition = "label_values({__name__=~\"sglang[:_]num_running_reqs\"}, model_name)"
          | .includeAll = true | .multi = true | .allValue = ".*" | .current = {"text":"All","value":"$__all"}
        else . end
      )
    | .panels |= map(
        # Timeseries latency: the Y-axis IS the duration → unit "s".
        if (.title == "End-to-End Request Latency" or .title == "Time-To-First-Token Latency")
          then .fieldConfig.defaults.unit = "s"
        # Heatmaps: the Y-axis (duration buckets) is already secs via options.yAxis.unit.
        # The CELL value/colour is a request COUNT, so it must be "short", NOT "s"
        # (otherwise the tooltip/legend mislabel the count as seconds).
        elif (.title == "End-to-End Request Latency(s) Heatmap" or .title == "Time-To-First-Token Seconds Heatmap")
          then (.fieldConfig.defaults.unit = "short" | .options.cellValues.unit = "short" | .options.yAxis.unit = "s")
        elif .title == "Cache Hit Rate" then (.fieldConfig.defaults.unit = "percentunit" | .fieldConfig.defaults.max = 1 | .fieldConfig.defaults.min = 0)
        elif (.title == "Num Running Requests" or .title == "Number Queued Requests"
              or .title == "Token Generation Throughput (Tokens / S)")
          then .fieldConfig.defaults.unit = "short"
        else . end
      )
    | .panels |= map(
        if (.title == "Num Running Requests" or .title == "Number Queued Requests"
            or .title == "Cache Hit Rate" or .title == "Token Generation Throughput (Tokens / S)")
          then .targets |= map(.legendFormat = "{{sglang_instance}}")
        else . end
      )
    # INSTANCE-LEVEL DEDUP — collapse to ONE line per sglang_instance.
    # DEDUP NOTE: do NOT use apostrophes anywhere in this jq program (it is
    # wrapped in shell single-quotes; a stray apostrophe terminates the quote
    # and the rest of the line becomes shell words -> "Could not open file ..."
    # jq errors).
    # The gauge selectors above resolve to one series per
    # (sglang_instance, model_name, instance=pod-IP, pod_template_hash). Two
    # things split a single logical instance into multiple legend rows, and the
    # legendFormat "{{sglang_instance}}" renders ALL of them with the same name
    # (e.g. "default" two+ times):
    #   1. POD ROLLOVER — Prometheus keeps the OLD pod series through its ~5min
    #      staleness window, so the overlap has two pod IPs / pod_template_hash.
    #   2. MODEL SWAP — serving a different model on the SAME instance changes
    #      the model_name label (instance "default" served Super-120B then
    #      Nano-Omni within the lookback), so the window holds two model_name
    #      series, both sglang_instance="default".
    # These are instance-level panels (legend = {{sglang_instance}}), so collapse
    # by sglang_instance ALONE — `max by (sglang_instance)` takes the live pod
    # and the currently-served model (one model per GPU-exclusive instance at a
    # time), never double-counts a gauge, and renders a model swap as one
    # continuous "default" line. The $model_name template selector still filters
    # upstream, so picking a model in the dropdown narrows what is aggregated.
    # Same dedup idea as the dcgm dashboard `max by (gpu, instance)`. Cache Hit
    # Rate aggregates via its own sum-by override below (also sglang_instance only).
    | .panels |= map(
        if (.title == "Num Running Requests" or .title == "Number Queued Requests"
            or .title == "Token Generation Throughput (Tokens / S)")
          then .targets |= map(.expr |= "max by (sglang_instance) (" + . + ")")
        else . end
      )
    | (.. | objects | select(.title == "Cache Hit Rate") | .targets[0].expr) |=
        "sum by (sglang_instance) (rate({__name__=~\"sglang[:_]cached_tokens_total\", sglang_instance=~\"$instance\", model_name=~\"$model_name\"}[$__rate_interval])) / sum by (sglang_instance) (rate({__name__=~\"sglang[:_]prompt_tokens_total\", sglang_instance=~\"$instance\", model_name=~\"$model_name\"}[$__rate_interval]))"
    | (.. | objects | select(.title == "End-to-End Request Latency") | .title) |= "Total Request Duration"
    | (.. | objects | select(.title == "End-to-End Request Latency(s) Heatmap") | .title) |= "Total Request Duration Heatmap"
  ' | commit sglang-dashboard.json

# LiteLLM proxy dashboard (official, grafana.com 24965).
# Panels: request volume, spend, tokens, deployment success/failure +
# latency, TTFT. Template vars: job / model (instance dropped, see below). Patches:
# - Datasource: the dashboard parameterises via a "datasource" template
#   var referenced as ${datasource} (uid form) + the ${DS_PROMETHEUS}
#   input + a stray uid "ad8llmv" → all rewritten to our uid "prometheus",
#   then the now-unused "datasource" var is dropped (no empty picker).
# - Drop __inputs/__requires; id:null + stable uid so provisioning owns it.
# - Drop the "instance" template var + strip instance=~"$instance" from every
#   expr → panels aggregate over ALL litellm pods. instance is just the pod
#   IP:port (a replica discriminator); LiteLLM runs a single replica, so the
#   picker only ever showed one real pod (+ a stale one during rollover) and
#   added no value. Re-add if LiteLLM is ever scaled to multiple replicas.
# - Rename "Models Latency" → "Total Request Duration": the panel uses
#   litellm_llm_api_latency_metric = the FULL upstream call duration (queue +
#   prefill + complete decode), dominated by output length — a response time,
#   not a latency. The actual latency is the TTFT panel
#   (litellm_llm_api_time_to_first_token_metric), left as-is.
# - Spend tied to the time range: the "Total Spend per Team/User/Model/User
#   Agent" panels summed the bare litellm_spend_metric_total COUNTER → the
#   all-time cumulative spend, ignoring the dashboard time range. Wrap the metric
#   in increase(…[$__range]) so they show spend WITHIN the selected window (and
#   it's counter-reset-safe across pod restarts). "Spend Rate" is left untouched
#   (already a rate()); only titles starting "Total Spend per" are rewritten.
# - "per User" → "per Key": upstream groups by (user, user_email) = the
#   LiteLLM-internal user a virtual key is BOUND to. Our keys are team-scoped
#   with user_id null (attribution is per key/team), so both labels are the
#   literal "None" on every series and the panel collapsed to one nameless bar.
#   Regroup by (api_key_alias, hashed_api_key) — the key alias IS our per-user
#   identity — and retitle. The rate panels (Spend/Tokens/Requests Rate) keep
#   their upstream user labels.
# - Bar-gauge names for a single row: stat/bargauge panels HIDE the row title
#   when exactly one value is displayed and no displayName is set (Grafana
#   fieldDisplay "don't show title for single item"), so with one model / one
#   key the "per Model"/"per Key" bars were nameless. displayName
#   "${__field.name}" (the rowsToFields label value) forces it. Verified live.
# NOTE: the hermes-default alias is a router model_group_alias (see
# litellm_router_settings), NOT a duplicate model_list deployment, so it adds no
# extra litellm_deployment_state series. BUT a litellm POD ROLLOVER does: the old
# pod's series lingers through Prometheus' staleness window, so the deployment-
# state panel shows TWO "healthy" tiles per model during the lookback. That IS
# deduped per-panel below (max by litellm_model_name, model_id, api_base).
raw litellm-24965.json "https://grafana.com/api/dashboards/24965/revisions/latest/download" \
  | sed 's/${datasource}/prometheus/g; s/${DS_PROMETHEUS}/prometheus/g; s/ad8llmv/prometheus/g' \
  | jq '
    del(.__inputs, .__requires)
    | .id = null
    | .uid = "litellm-24965"
    | .templating.list |= map(select(.name != "datasource" and .name != "instance"))
    | walk(if type == "string" then
             (gsub(", instance=~\"\\$instance\""; "")
              | gsub("instance=~\"\\$instance\", "; "")
              | gsub("\\{instance=~\"\\$instance\"\\}"; "{}"))
           else . end)
    # POD-ROLLOVER DEDUP (panel id=1 "LLM Deployment Analytics"): litellm_deployment_state
    # is one series per (litellm_model_name, model_id, api_base, instance=pod-IP,
    # pod_template_hash). On a litellm pod rollover Prometheus keeps the OLD pod
    # series through its staleness window, so within the panel lookback there are
    # TWO series per model (same model_id, different pod_template_hash + instance)
    # -> two "healthy" tiles. Collapse to one per real backend with max by
    # (litellm_model_name, model_id, api_base) -> drops the pod-identity labels.
    # Same dedup idea as the sglang/dcgm dashboards. (The instance selector was
    # already stripped above; this wraps whatever expr remains.)
    # api_base!="": pre-routing failures set state=1 under the alias name (no api_base) and no success ever resets it.
    # Panel 1 repeats over $model, so the variable gets the same filter; allValue keeps "All" unrestricted elsewhere.
    | .panels |= map(
        if .id == 1 then
          .targets |= map(.expr |= "max by (litellm_model_name, model_id, api_base) ("
            + gsub("litellm_deployment_state\\{"; "litellm_deployment_state{api_base!=\"\", ") + ")")
        else . end
      )
    | .templating.list |= map(
        if .name == "model" then
          .query.query |= gsub("litellm_deployment_state\\{"; "litellm_deployment_state{api_base!=\"\", ")
          | .definition = .query.query
          | .allValue = ".*"
        else . end
      )
    # SECOND Y-AXIS (panel id=8 "Tokens Rate"): INPUT (refId A) and OUTPUT
    # (refId B) differ by ~100x (huge prompts, short completions in agent
    # traffic), so on a shared axis OUTPUT is an invisible sliver. Upstream ships
    # a negative-Y transform on B (diverging view) which is useless at that
    # ratio. Replace it: put OUTPUT on its OWN right axis (own scale, positive),
    # label both axes. Overrides are REPLACED wholesale (upstream had only the
    # negative-Y override on B), which also drops the now-unwanted transform.
    | .panels |= map(
        if .id == 8 then
          .fieldConfig.defaults.custom.axisLabel = "input tokens/s"
          | .fieldConfig.overrides = [
              {"matcher": {"id": "byFrameRefID", "options": "B"},
               "properties": [
                 {"id": "custom.axisPlacement", "value": "right"},
                 {"id": "custom.axisLabel", "value": "output tokens/s"}
               ]}
            ]
        else . end
      )
    | (.. | objects | select(.title == "Models Latency") | .title) |= "Total Request Duration"
    | .panels |= map(
        if .title == "Total Spend per User" then
          .title = "Total Spend per Key"
          | .description = "Total spend per LiteLLM virtual key (key alias)"
          | .targets |= map(
              (.expr |= gsub("sum by \\(user, user_email\\)"; "sum by (api_key_alias, hashed_api_key)"))
              | .legendFormat = "{{api_key_alias}}"
            )
        else . end
      )
    | .panels |= map(if .type == "bargauge" then .fieldConfig.defaults.displayName = "${__field.name}" else . end)
    # Failed-requests panels: per-step deltas, "unless offset" catches the first (already non-zero) sample that increase() misses.
    | ("litellm_proxy_failed_requests_metric_total{job=~\"$job\"}") as $f
    | .panels |= map(
        if .id == 9 then
          .interval = "1m"
          | .targets |= map(.expr = "(\($f) - \($f) offset $__interval) > 0 or (\($f) unless \($f) offset $__interval)")
          | .transformations |= map(select(.id != "seriesToRows"))
        elif .id == 17 then
          .title = "Failed Requests (top 10, range)"
          | .targets |= map(.expr = "sum by (route, exception_class, exception_status, api_key_alias, user_agent, client_ip) (sum_over_time(((\($f) - \($f) offset 1m) > 0 or (\($f) unless \($f) offset 1m))[$__range:1m]))")
        else . end
      )
    | (.. | objects | select((.title? // "") | startswith("Total Spend per")) | .targets[]?.expr) |=
        gsub("(?<m>litellm_spend_metric_total\\{[^}]*\\})"; "increase(" + .m + "[$__range])")
    | ([.panels[] | select(.title == "Total Spend per Team" or .title == "Total Spend per Key" or .title == "Total Spend per Model")]) as $spend
    | .panels |= map(if .gridPos.y >= 21 then (.gridPos.y += 9) else . end)
    | .panels += ($spend | map(
        (.title |= sub("Total Spend per"; "Total Tokens per"))
        | (.id = ((.id // 0) + 5000))
        | (.gridPos.y = 21)
        | (.fieldConfig.defaults.unit = "short")
        | (.fieldConfig.defaults.decimals = 0)
        | (.targets |= map(.expr |= gsub("litellm_spend_metric_total"; "litellm_total_tokens_metric_total")))
      ))
    | .panels += [{
        "id": 5100, "type": "stat", "title": "Total Tokens (range)",
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "gridPos": {"h": 9, "w": 6, "x": 18, "y": 21},
        "targets": [{"datasource": {"type": "prometheus", "uid": "prometheus"}, "expr": "sum(increase(litellm_total_tokens_metric_total{job=~\"$job\", model=~\"$model\"}[$__range]))", "refId": "A", "instant": true}],
        "fieldConfig": {"defaults": {"unit": "short", "decimals": 0, "color": {"mode": "thresholds"}, "thresholds": {"mode": "absolute", "steps": [{"color": "blue", "value": null}]}}, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": false}, "colorMode": "value", "graphMode": "none", "textMode": "auto", "orientation": "auto", "justifyMode": "auto"}
      }]
  ' | commit litellm-24965.json

# --- JuiceFS + Valkey (gated: JUICEFS_DASHBOARDS_ENABLED from grafana.yml ---
# --- <- juicefs_metrics_enabled) ---------------------------------------------
# The metrics only exist once the JuiceFS stack runs with metrics on (scrape
# jobs `juicefs` / `juicefs-valkey` in prometheus.yml); while disabled the
# dashboards are REMOVED from provisioned/ so the picker shows no dead entries.
if [ "${JUICEFS_DASHBOARDS_ENABLED:-false}" = "true" ]; then

  # JuiceFS Dashboard (official, grafana.com 20794, by Juicedata).
  # Covers the client-mount metric family (`juicefs_*` on :9567): IOPS,
  # throughput, latency, block cache, metadata transactions, object requests
  # (= RustFS seen from the client — RustFS has no native /metrics itself).
  # Patches:
  # - Datasource: the JSON is inconsistent — the `name` var uses ${datasource},
  #   most panels the brace-less "$datasource", and the Uptime panel a stray
  #   hardcoded uid "P3DC81DD2E812B130" → rewrite ALL THREE to our uid
  #   "prometheus", then drop the now-unused datasource var (no empty picker;
  #   litellm precedent).
  # - id:null + stable uid so file-provisioning owns it.
  # - No query patches needed: `name` (volume) pivots off
  #   label_values(juicefs_uptime, vol_name); our scrape relabels instance to
  #   the hostname, which the per-(instance,mp) group-bys pick up as-is.
  raw juicefs-20794.json "https://grafana.com/api/dashboards/20794/revisions/latest/download" \
    | sed 's/${datasource}/prometheus/g; s/"$datasource"/"prometheus"/g; s/P3DC81DD2E812B130/prometheus/g' \
    | jq '
      del(.__inputs, .__requires)
      | .id = null
      | .uid = "juicefs-20794"
      | .templating.list |= map(select(.name != "datasource"))
    ' | commit juicefs-20794.json

  # Valkey — JuiceFS metadata engine (oliver006 redis_exporter dashboard,
  # grafana.com 763; redis_exporter supports Valkey upstream). Server-side view
  # (memory, keyspace, command latency) complementing the client-side
  # transaction panels in 20794. Patches:
  # - Datasource input ${DS_PROM} → uid "prometheus"; drop __inputs/__requires.
  # - id:null + stable uid; retitle so the picker says what it monitors.
  # - Drop the `namespace` template var (a k8s-helm-ism): our bare-metal
  #   exporter has no namespace label, so label_values(redis_up, namespace)
  #   is empty and the dependent instance-var query would match nothing.
  #   The panel exprs themselves never use $namespace.
  raw valkey-redis-763.json "https://grafana.com/api/dashboards/763/revisions/latest/download" \
    | sed 's/${DS_PROM}/prometheus/g' \
    | jq '
      del(.__inputs, .__requires)
      | .id = null
      | .uid = "juicefs-valkey-763"
      | .title = "Valkey (JuiceFS Metadata)"
      | .templating.list |= map(select(.name != "namespace"))
      | .templating.list |= map(
          if .name == "instance" then
            .query = "label_values(redis_up, instance)"
            | .definition = "label_values(redis_up, instance)"
          else . end
        )
    ' | commit valkey-redis-763.json

else
  rm -f "$DASH_DIR/juicefs-20794.json" "$DASH_DIR/valkey-redis-763.json"
fi

echo "Dashboards downloaded successfully."