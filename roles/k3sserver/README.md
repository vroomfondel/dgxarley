# K3s Server Role

Ansible role for deploying and configuring a K3s Kubernetes cluster with master/agent node support. Handles K3s installation, NFS shared storage, HAProxy load balancing, rsyslog for pod log collection, Helm chart extensions for bundled components, and scheduled maintenance tasks.

## Requirements

- Debian/Ubuntu target hosts
- Network access to `https://get.k3s.io`
- NFS server available (if `nfsmasterip` is defined)

## Role Variables

### Required Variables

These are typically set in `group_vars/k3sserver.yml` or `host_vars/`:

| Variable       | Description                                     |
|----------------|-------------------------------------------------|
| `k3smasterip`  | IP address of the K3s master node               |
| `nfsmasterip`  | IP address of the NFS server for shared storage |
| `cluster_cidr` | Pod network CIDR (e.g., `10.42.0.0/16`)         |
| `service_cidr` | Service network CIDR (e.g., `10.43.0.0/16`)     |

### Host Variables

| Variable            | Description                             |
|---------------------|-----------------------------------------|
| `isk3smaster: true` | Designates the K3s master (server) node |
| `isnfsmaster: true` | Host provides NFS storage               |

## Task Files

### `main.yml`

Orchestrates all subtasks in order:

1. **Install packages** (`installbasicpackages.yml`)
2. **Mount NFS** -- creates `/mnt/nfs` and mounts `{{ nfsmasterip }}:/k3shared` (skipped if `nfsmasterip` is undefined)
3. **Install K3s** (`k3sinstall.yml`)
4. **Prune old versions** (`prune_data.yml`)
5. **Cron jobs** (`crontab.yml`)
6. **HAProxy** (`haproxy.yml`) -- master only
7. **Rsyslog** (`rsyslog.yml`)
8. **k9s** (`k9s.yml`) -- master only, tag `k9s`

### `k9s.yml`

Installs [k9s](https://github.com/derailed/k9s) (Kubernetes TUI) on the K3s master (`ansible-playbook k3sserver.yml --tags k9s`). Version-aware and idempotent: the binary is only replaced when missing or when `k9s version --short` differs from the target.

1. **Version** -- `k9s_version: latest` queries the GitHub releases API; if that fails (e.g. rate limit) an installed k9s is kept with a warning, otherwise the play fails. A pinned `vX.Y.Z` skips the lookup
2. **Download** -- `k9s_Linux_<amd64|arm64>.tar.gz` from the release, verified against the release's `checksums.sha256`
3. **Install** -- extracts only the `k9s` binary into a temp dir, copies it to `k9s_install_dir` (mode `0755`), removes the temp dir and verifies `k9s version --short`

| Variable          | Default          | Description                                      |
|-------------------|------------------|--------------------------------------------------|
| `k9s_enabled`     | `true`           | Install k9s on the master                        |
| `k9s_version`     | `v0.60.0`        | `latest` or a pinned release tag, e.g. `v0.60.0` |
| `k9s_install_dir` | `/usr/local/bin` | Target directory of the binary                   |
| `k9s_github_repo` | `derailed/k9s`   | GitHub `owner/repo` of the releases              |

### `installbasicpackages.yml`

Installs system packages on all cluster nodes.

**All nodes:** `nfs-common`, `curl`, `runc`

**Master only:** `python3-kubernetes`, `knxd`, `knxd-tools`, `golang-go`, `wakeonlan`, `haproxy`, `rsyslog`

### `k3sinstall.yml`

Handles the full K3s cluster bootstrap:

1. **Hosts file** -- adds `k3smaster` entry pointing to `{{ k3smasterip }}` on agents, or `127.0.0.1` on the master
2. **K3s config** -- deploys `/etc/rancher/k3s/config.yaml` from template (different content for master vs agent)
3. **Master installation** -- runs the K3s server installer script (version `v1.37.4+k3s1`), then copies Helm extension manifests to `/var/lib/rancher/k3s/server/manifests/`
4. **Token distribution** -- reads the node token from the master and distributes it to all agent nodes
5. **Agent installation** -- runs the K3s agent installer on non-master nodes using the distributed token

Installation is idempotent: scripts only run if the k3s service does not already exist.

### `prune_data.yml`

K3s unpacks every version to `/var/lib/rancher/k3s/data/<hash>` and never deletes old ones. `files/k3s_prune_data.sh` removes all versions except `current`, `previous` and those still referenced by a running process (containerd shims survive a K3s upgrade), mount, CNI link or containerd task. `--check` only lists what would be removed.

### `haproxy.yml`

Configures HAProxy on the master node as a TCP proxy in front of Traefik. All frontends use PROXY protocol v2 to preserve client IPs.

| Frontend | Port | Backend Port | Purpose                   |
|----------|------|--------------|---------------------------|
| HTTP     | 80   | 8181         | Web traffic to Traefik    |
| HTTPS    | 443  | 4430         | TLS traffic to Traefik    |
| MQTT     | 1883 | 1882         | Mosquitto unencrypted     |
| MQTT TLS | 8883 | 8882         | Mosquitto TLS             |
| Stats    | 8123 | --           | Admin UI (localhost only) |

The stats interface is accessible via SSH tunnel:
```bash
ssh -L 8123:127.0.0.1:8123 root@acerrevo.local
```

### `rsyslog.yml`

Configures rsyslog on all nodes to receive remote pod logs over UDP/TCP port 514 and forward them to systemd journal via `omjournal`. This allows pod logs shipped by Fluent Bit to appear in `journalctl`.

### `crontab.yml`

Deploys maintenance scripts and cron jobs on the master node (excluding `carneades` cluster).

| Schedule    | Script / Command      | Purpose                                           |
|-------------|-----------------------|---------------------------------------------------|
| Daily 17:00 | `crictl rmi --prune`  | Prune unused container images                     |
| Daily 22:00 | `dumpclusterstate.sh` | Backup cluster state and SQLite DB to RustFS (S3) |
| Daily 11:30 | `updatemosquittos.sh` | Sync Mosquitto TLS certs to relay instances       |
| Daily 13:30 | `updatepiholetls.sh`  | Sync Pi-hole TLS certs to relay instances         |
| Sat 16:30   | `wakeonlan`           | Wake `revo` machine                               |

## K3s Configuration

The master node `config.yaml` sets:

- **Disabled components:** `servicelb` (HAProxy is used instead), `traefik` (own deployment in `k8s_infra`)
- **Network policy:** disabled
- **Node port range:** `30000-32767`; kube-router lets pods reach every port of this range on their own node before any NetworkPolicy applies, so keep it narrow
- **Flannel:** IPv6 masquerade disabled
- **Kubelet:** allows unsafe sysctls (`net.ipv4.*`, `net.ipv6.*`)
- **kube-proxy:** `nodeport-addresses=127.0.0.0/8` (NodePorts only on localhost)
- **Bind/node IP:** set to the host's default IPv4 address

Agent nodes set `node-ip`, `node-external-ip`, and the same `kube-proxy-arg: nodeport-addresses=127.0.0.0/8`.

## Traefik

K3s' bundled Traefik is disabled (`disable: traefik`). Traefik is deployed by the `k8s_infra` role (`roles/k8s_infra/tasks/core/traefik.yml`, tag `traefik`): a DaemonSet in namespace `traefik` on nodes labelled `node-role=<traefik.node_role>` (default `k3smaster`), image `traefik:<traefik.version>`, only the `kubernetescrd` provider. There is no Service: the HAProxy on the same node targets the hostPorts on `127.0.0.1`, Prometheus scrapes via pod service discovery (job `traefik`, port `metrics`). `k3sinstall.yml` only removes the old `traefik-extend.yaml`/`traefik-netpol.yaml` manifests and their HelmChartConfig/Addon objects (tag `traefik-legacy-cleanup`), and only once the k3s `traefik` HelmChart is gone.

PROXY protocol is trusted from `cluster_cidr`, because portmap masquerades HAProxy's `127.0.0.1` connections to the node's `cni0` address; the NetworkPolicy `traefik-ingress-node-local-only` therefore lets other pods reach only `metrics`. `forwardedHeaders.trustedIPs` is set only when `traefik_forwarded_trusted_ips` is non-empty.

CRDs: `roles/k8s_infra/files/traefik/<version>_kubernetes-crd-definition-v1.yml` is the upstream file `docs/content/reference/dynamic-configuration/kubernetes-crd-definition-v1.yml` at the release tag (source URL in its header). On a version bump fetch the file for the new tag, rename it and change `traefik.version` together.

| Entrypoint       | Container Port | hostPort (127.0.0.1) | Protocol                 |
|------------------|----------------|----------------------|--------------------------|
| `traefik` (ping) | 8080           | 30808                | HTTP (no PROXY protocol) |
| `web`            | 8181           | 30080                | HTTP + PROXY protocol    |
| `websecure`      | 4430           | 30443                | HTTPS + PROXY protocol   |
| `metrics`        | 9100           | --                   | Prometheus               |

The remaining NodePort Services are restricted to localhost via `kube-proxy-arg: nodeport-addresses=127.0.0.0/8`.

### hostPort vs. NodePort

|                        | hostPort                                                                        | NodePort                                                                   |
|------------------------|---------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| Defined on             | the pod (`containers[].ports[].hostPort`, optional `hostIP`)                    | the Service (`spec.ports[].nodePort`)                                      |
| Implemented by         | CNI `portmap` plugin (iptables DNAT, chains `CNI-HOSTPORT-*`)                   | kube-proxy (iptables DNAT, chains `KUBE-NODEPORTS`/`KUBE-SVC-*`)           |
| Exists on              | only the node(s) running such a pod                                             | every node                                                                 |
| Forwards to            | the pod on this node, nothing else                                              | any endpoint in the cluster, load-balanced, also across nodes              |
| Traffic from 127.0.0.1 | masqueraded to `cni0` (`.1` of the node's pod CIDR)                             | masqueraded and sent cluster-wide even with `externalTrafficPolicy: Local` |
| Scheduling             | at most one pod per node per hostIP:port (scheduler enforces)                   | no effect                                                                  |
| Port range             | any port; not visible in `ss -ltn`, shadows a host listener on the same IP:port | `service-node-port-range` (here `30000-32767`), auto-allocated if unset       |

Rollouts: with a hostPort a surge pod cannot start on the node that still runs the old pod, hence a DaemonSet with `maxUnavailable: 1`. Since `service-node-port-range` includes the hostPorts, a NodePort auto-allocated later for another Service could collide with them.

## Maintenance Scripts

### `dumpclusterstate.sh`

Backs up the full cluster state nightly:
1. Runs `kubectl cluster-info dump --all-namespaces`
2. Exports all secrets
3. Creates tarballs (cluster state + K3s SQLite DB)
4. Uploads to the external backup S3 at `{{ rustfs_rc_alias }}/{{ rustfs_rc_backup_bucket }}/clusterstate/<date>/`

### `updatemosquittos.sh`

Syncs Mosquitto TLS certificates and config from the K8s Mosquitto TLS secret to external relay instances. Compares MD5 hashes and only restarts the remote service when files change.

### `updatepiholetls.sh`

Syncs Pi-hole TLS certificates from the K8s Pi-hole TLS secret to external relay instances. Same hash-based change detection as the Mosquitto script.

## Tags

| Tag                      | Scope                                                  |
|--------------------------|--------------------------------------------------------|
| `installbasicpackages`   | Package installation only                              |
| `k3sinstall`             | K3s server/agent installation                          |
| `k3s_prune`              | Delete unused old K3s versions                         |
| `crontab`                | Cron job setup                                         |
| `haproxy`                | HAProxy configuration (master only)                    |
| `rsyslog`                | Rsyslog configuration                                  |
| `traefik-legacy-cleanup` | Remove old k3s Traefik manifests/objects (master only) |

## Handlers

| Handler                 | Action                                |
|-------------------------|---------------------------------------|
| `restart knxd`          | Restarts KNX daemon                   |
| `stop knxd and disable` | Stops and disables KNX daemon         |
| `restart rsyslog`       | Restarts rsyslog service              |
| `restart haproxy`       | Restarts HAProxy service              |
| `sysctl reload`         | Reloads sysctl settings (`sysctl -p`) |

## Playbook Usage

The role is applied to the `k3sserver` host group:

```yaml
# k3sserver.yml
- hosts: k3sserver
  roles:
    - k3sserver
```

```bash
# Full cluster setup
ansible-playbook k3sserver.yml

# Install/update K3s only
ansible-playbook k3sserver.yml --tags k3sinstall

# Reconfigure HAProxy
ansible-playbook k3sserver.yml --tags haproxy

# Target specific node
ansible-playbook k3sserver.yml --limit acerrevo.local
```

Also included in the site-wide playbook:
```bash
ansible-playbook site.yml
```

## Directory Structure

```
roles/k3sserver/
├── defaults/
│   └── main.yml
├── handlers/
│   └── main.yml                           # Service restart handlers
├── meta/
│   └── main.yml
├── tasks/
│   ├── main.yml                           # Orchestration
│   ├── installbasicpackages.yml           # System packages
│   ├── k3sinstall.yml                     # K3s master/agent setup
│   ├── prune_data.yml                     # Delete unused old K3s versions
│   ├── haproxy.yml                        # HAProxy load balancer
│   ├── rsyslog.yml                        # Remote log collection
│   └── crontab.yml                        # Maintenance cron jobs
├── templates/
│   ├── etc_rancher_k3s_config.yaml.j2     # K3s node configuration
│   ├── k3s_install_server.sh.j2           # Master install script
│   ├── k3s_install_agent.sh.j2            # Agent install script
│   └── etc_haproxy_haproxy.cfg.j2         # HAProxy configuration
├── files/
│   ├── dumpclusterstate.sh                # Cluster backup script
│   ├── k3s_prune_data.sh                  # Prune script run by prune_data.yml
│   ├── updatepihole.sh                    # Pi-hole command wrapper
│   ├── updatemosquittos.sh                # Mosquitto TLS sync
│   ├── updatepiholetls.sh                 # Pi-hole TLS sync
│   ├── etc_rsyslog.d_10-remote-to-journal.conf
│   └── etc_rsyslog.d_49-haproxy.conf
└── vars/
    └── main.yml
```
