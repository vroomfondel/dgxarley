# rustfs_server

Native [RustFS](https://github.com/rustfs/rustfs) S3 server as a systemd service (`rustfs.service`),
outside k3s. Standalone (`rustfs_server.yml`) or as the object store under JuiceFS (`storage.yml`
runs it before `juicefs_storage`).

| Piece        | Where                        | What                                                               |
|--------------|------------------------------|--------------------------------------------------------------------|
| **install**  | `rustfs_server_nodes`        | binary, system user, disk checks / fstab / writecache, env, unit   |
| **users**    | `rustfs_server_primary_node` | extra S3 users with bucket-scoped policies (`rustfs_server_users`) |
| **teardown** | former nodes (opt-in)        | stops and removes unit, config, credentials, binary                |

## Single-node vs. distributed object store

`rustfs_server_distributed` (default **false**) selects the RustFS topology:

- **OFF (single-node):** RustFS runs only on `rustfs_server_primary_node`, one local
  volume, no erasure coding.
- **ON (distributed):** RustFS runs on **every** node in `rustfs_server_members`,
  forming one erasure-coded S3 cluster. Object data is striped + made redundant
  across all their USB-SSDs, so no single USB bus carries every write.

`rustfs_server_members` is a **structured, ordered** list — one entry per node,
each listing its USB disk(s) as dicts; heterogeneous paths and disk counts allowed:

```yaml
rustfs_server_members:
  - node: spark1
    disks: [{ path: /mnt/rustfs, uuid: "<blkid-UUID>", fstype: ext4 }]
  - node: spark2                                        # two disks on this node
    disks:
      - { path: /mnt/usb-a, uuid: "<uuid>", fstype: ext4 }
      - { path: /mnt/usb-b, uuid: "<uuid>", fstype: ext4 }
  - node: spark3
    disks: [{ path: /mnt/rustfs, uuid: "<uuid>", fstype: ext4 }]
  - node: spark4
    disks: [{ path: /mnt/rustfs, uuid: "<uuid>", fstype: ext4 }]
```

Per disk, `path` is always required (RustFS data dir = `<path>/rustfs`);
`uuid`/`fstype`/`options`/`dump`/`passno` are consulted only when `rustfs_server_manage_fstab` is on.
Order matters (positional erasure membership; `RUSTFS_VOLUMES` is rendered
identically on every node). The list is the sole disk source in both modes; a node absent from
it runs no RustFS. The **primary** (`rustfs_server_primary_node`) must be a
member; it is the single S3 endpoint clients dial (in distributed mode any member
serves S3, the primary is just the address clients and the user tasks use).
Every member opens `rustfs_server_s3_port` in the firewall (see Firewall). Redundancy level via
`rustfs_server_raid_level` (default `raid5`, distributed only):

| `raid_level` | `EC:M` | usable (n drives) | tolerates         |
|--------------|--------|-------------------|-------------------|
| `raid0`      | `EC:0` | 100 %             | 0 (striping only) |
| `raid5`      | `EC:1` | (n−1)/n           | 1 node/disk       |
| `raid6`      | `EC:2` | (n−2)/n           | 2 nodes/disks     |

**Constraints (verified upstream):** ≥4 total drives counted across all members (the example
above has 5); RAID6 needs ≥4 drives.
Distributing RustFS does not distribute JuiceFS metadata (Valkey stays single-node).

**Mounting the disks — `rustfs_server_manage_fstab`** (default **false**):

- **OFF:** you own `/etc/fstab` (mount each USB by hand, e.g.
  `UUID=… /mnt/rustfs ext4 defaults,nofail 0 2`); the role only verifies the
  mountpoints and fails if one is missing.
- **ON:** the role writes a **UUID-keyed** fstab entry (via `ansible.posix.mount`,
  `state: mounted`, opts default `defaults,nofail`) and mounts each disk that
  carries a `uuid` before the mountpoint check. UUID is mandatory — USB `/dev/sdX`
  names reorder across boots and a wrong name would drop a disk into the wrong
  erasure slot. Get the UUID with `blkid /dev/sdX1`. Works single-node too (the
  primary is itself a `rustfs_server_members` entry); a disk without a `uuid` is
  skipped. Optional per-disk `dump`/`passno` (default 0) — set `passno` to match a
  pre-existing hand-written line so the first managed run doesn't rewrite it.

## Writecache (slow disk behind a fast cache file)

Optional per disk: a `writecache` block puts a [dm-writecache](https://docs.kernel.org/admin-guide/device-mapper/writecache.html)
device in front of the data disk. The cache is a loop device on a file, so a fast OS disk without a
free partition works. Writes land in the cache first and are written back to the disk in the
background; reads of blocks not in the cache still come from the disk. Needs
`rustfs_server_manage_fstab: true` and a disk `uuid`.

```yaml
rustfs_server_members:
  - node: spark1
    disks:
      - path: /mnt/rustfs
        uuid: "<blkid-UUID>"
        fstype: ext4
        writecache:
          name: rustfs-wc                           # /dev/mapper/<name>
          file: /var/lib/rustfs-writecache/wc.img   # on the fast disk
          size_gb: 50
          # pause_writeback_ms: 0                   # default 3000
          # writeback_jobs: 65536                   # default 65536
          # high_watermark_pct: 50                  # default 50
          # low_watermark_pct: 45                   # default 45
          # state: absent                           # flush and remove again
```

| Piece        | Where                                    | What                                            |
|--------------|------------------------------------------|-------------------------------------------------|
| **helper**   | `/usr/local/sbin/rustfs-writecache`      | `start` / `stop` / `flush` / `status <name>`    |
| **unit**     | `rustfs-writecache-<name>.service`       | assembles loop device and mapper device at boot |
| **env file** | `/etc/rustfs-writecache/<name>.env`      | backing UUID, cache file, boot wait             |
| **fstab**    | `/dev/mapper/<name>` instead of `UUID=…` | plus `x-systemd.requires=` on the unit          |

- **First run on a populated disk:** the role stops RustFS, unmounts the disk, assembles the
  device, mounts it through the mapper and starts RustFS again. The filesystem is not reformatted.
  S3 clients see an outage of about a minute. Copies of the mount that pods with a host-root
  volume keep in their own mount namespace are unmounted there too, the pods keep running.
- **Boot:** the mount waits for the unit. If the cache file or the disk is missing the unit fails,
  the disk stays unmounted and RustFS does not start.
- **Never mount the backing partition directly** while the cache file exists: blocks still in the
  cache would be missing and the filesystem can break. The mapper device carries the same
  filesystem UUID, so a `UUID=` fstab line is ambiguous; the role rewrites it.
- **Cache file:** created once, never resized or recreated by the role. Losing it loses the blocks
  not yet written back. To resize: `state: absent`, run, new `size_gb`, drop `state`, run.
- **Removal (`state: absent`):** stops RustFS, unmounts, writes the whole cache back
  (`rustfs_server_writecache_flush_timeout`, default 12 h), removes device, unit and cache file,
  restores the `UUID=` fstab line and starts RustFS. Delete the `writecache` block afterwards.
- **Writeback:** all tuning options are always written into the table, with the kernel defaults
  as role defaults. Override them globally or per disk (`writecache.pause_writeback_ms`,
  `writecache.writeback_jobs`).
  - `rustfs_server_writecache_pause_writeback_ms` (3000): writeback waits until no write or flush
    reached the disk for this long. A filesystem that flushes more often never gets written back
    and the cache only fills; `0` disables the pause, writeback then runs between 50 % and 45 % fill
    and competes with reads from the disk.
  - `rustfs_server_writecache_writeback_jobs` (65536): cap on the 4k blocks in flight; a lower value
    trades writeback speed for read latency.
  - `rustfs_server_writecache_high_watermark_pct` / `_low_watermark_pct` (50 / 45): writeback starts
    at the high fill level and stops at the low one. A wider gap writes back less often but in
    longer runs. Per disk `writecache.high_watermark_pct` / `writecache.low_watermark_pct`.
  - An existing device keeps its table until it is assembled again (reboot or stop/start of the
    unit).
- **Limits:** once the cache is full, writes run at disk speed again. The cache file shares the fast
  disk with everything else on it, so keep `size_gb` well below the free space.

**⚠ Migration — enabling distributed is NOT in-place.** Single-node (SNSD) has no
erasure coding and its on-disk layout is incompatible with distributed mode.
Flipping `rustfs_server_distributed` to true on a populated store means the existing
object data is abandoned (for JuiceFS: a fresh `juicefs format`). Move data off first, then wipe the old single-node data dir before deploying
the cluster.

## Extra S3 users (`rustfs_server_users`)

Each entry gets its own buckets (created if missing) and a policy `<name>-policy` limited to them:

```yaml
rustfs_server_users:
  - name: example-access          # = S3 access key
    secret_key: "<>= 8 chars>"
    buckets: [example]
    access: readwrite             # readwrite (s3:*) | readonly (list + get)
```

The role creates missing users, re-applies changed policies and resets the secret when the user no
longer authenticates with the vault value. Buckets in `rustfs_server_protected_buckets` are refused
(JuiceFS sets it to its `juicefs_bucket`). Removing an entry does **not** delete the user or bucket.

Prerequisite: the `rc` CLI (`/usr/local/bin/rc`), installed by the k3sserver role
(`roles/k3sserver/tasks/rustfs_client.yml`, e.g. `k8s_infra`/`common` runs of that role). The users
tasks and the JuiceFS format step assert its presence and fail otherwise.

## Key variables

Cross-role knobs live in `group_vars/all/main/rustfs_server.yml` (common's iptables template and
`juicefs_storage` read them): `rustfs_server_enabled`, `rustfs_server_primary_node`,
`rustfs_server_distributed`, `rustfs_server_members`, `rustfs_server_manage_fstab`,
`rustfs_server_s3_port`, `rustfs_server_ready_timeout`, `rustfs_server_access_key`/`_secret_key`,
`rustfs_server_users`. The
default `rustfs_server_protected_buckets: []` is set to `["{{ juicefs_bucket }}"]` in
`group_vars/all/main/juicefs.yml` (`juicefs_bucket` is promoted there too). Real values
go in `group_vars/all/vault/rustfs_server.sops.yml`. Everything else is in `defaults/main.yml`.

## Firewall

`common` (iptables) opens `rustfs_server_s3_port` on the primary (and every member in distributed
mode) from `k3snodes` and from `cluster_cidr` (same-node pods arrive with their pod IP). Apply with
`common.yml --tags iptables`.

## Deploy

```bash
ansible-playbook rustfs_server.yml                              # install + users
ansible-playbook rustfs_server.yml --tags rustfs_server_users   # users only
```

Before install the role validates `rustfs_server_members` once (primary is a member, unique node
names, non-empty disk lists with unique paths, exactly one primary disk in single-node mode, and the
raid/drive-count constraints in distributed mode).

## Teardown

`rustfs_server_teardown=true` stops and removes the unit, config, credentials, state dir and binary.
Object data on the disks and the fstab entries are never touched. Install and users tasks do not run
while it is set. Two modes:

| Mode                              | Precondition                             | Effect                                                               |
|-----------------------------------|------------------------------------------|----------------------------------------------------------------------|
| **Former node, cluster stays on** | `rustfs_server_enabled: true`            | hosts still in `rustfs_server_nodes` are skipped                     |
| **Full decommission**             | set `rustfs_server_enabled: false` first | `rustfs_server_nodes` is empty, every host in the limit is torn down |

```bash
# former node while the cluster stays enabled
ansible-playbook rustfs_server.yml -e rustfs_server_teardown=true --limit <former-node>

# full decommission (after setting rustfs_server_enabled: false)
ansible-playbook rustfs_server.yml -e rustfs_server_teardown=true
```

`juicefs_backend_teardown` (Valkey, role `juicefs_storage`) and `rustfs_server_teardown` are
independent flags. Decommissioning a former combined storage node needs both:

```bash
ansible-playbook storage.yml -e juicefs_backend_teardown=true -e rustfs_server_teardown=true --limit <former-node>
```

RustFS has no native `/metrics` endpoint (OTel push only, rustfs#3154).
