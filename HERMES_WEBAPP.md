# Hermes: switching a user from the dashboard to the Webapp

Switch: `ui: dashboard | webapp` per `hermes_users` entry (default `hermes.agent.ui_default`, `dashboard`).
Upstream has deprecated the standalone dashboard; the Webapp is served by the gateway itself.

## What `ui: webapp` changes

- One hermes container, `hermes-gateway` (also the `kubectl` default container), running `gateway run`.
  It serves the Webapp on port 9119: same Service, IngressRoutes, hostnames and login as before.
- `webapp:` comes from ConfigMap `hermes-webapp-managed` through `$HERMES_MANAGED_DIR`, not from
  `/opt/data/config.yaml`, so switching back leaves no key behind that would keep the Webapp on.
- Gateway limits default to 2 CPU / 2Gi (`hermes.agent.webapp_cpu_limit` / `webapp_memory_limit`);
  a per-user `gateway.cpu_limit` / `memory_limit` (else `cpu_limit` / `memory_limit`) wins.
- The dashboard theme is not installed.
- Chats from before the gateway owned sessions are read-only in the Webapp until adopted.

## Switching one user

`U` is the username. Named profiles have their own `state.db` under `/opt/data/profiles/<name>/`.

```bash
U=alice
K="kubectl -n hermes"
X="$K exec deploy/hermes-agent-$U -c hermes-gateway --"
```

1. Back up the session database (consistent while Hermes runs):

   ```bash
   $X /command/s6-setuidgid hermes /opt/hermes/.venv/bin/python -c "
   import glob, sqlite3
   for p in glob.glob('/opt/data/state.db') + glob.glob('/opt/data/profiles/*/state.db'):
       s = sqlite3.connect(p); d = sqlite3.connect(p + '.pre-webapp'); s.backup(d); d.close()
       print(p + '.pre-webapp')
   "
   ```

2. Set `ui: "webapp"` in the user's entry: `sops group_vars/all/vault/hermes.sops.yml` (private overlay).
3. Deploy: `ansible-playbook k8s_infra.yml --tags hermes`. The tag runs over every active user; there is no
   per-user limit (`--limit` selects hosts). Unchanged users get an unchanged spec and keep their pod, but
   any other undeployed change in the repo or overlay is rolled out to them too.
4. Wait and check:

   ```bash
   $K rollout status deploy/hermes-agent-$U --timeout=11m
   $X hermes webapp --status          # Serving at http://127.0.0.1:9119
   ```

5. Adopt the old chats (`hermes` in the container drops to the gateway's user by itself):

   ```bash
   $X hermes sessions adopt --dry-run
   $X hermes sessions adopt
   $X hermes -p <profile> sessions adopt --dry-run   # per named profile, then without --dry-run
   ```

6. Sign in at `https://$U.hermes.<domain>` with the same credentials; open an old chat and send a message,
   check mail / Matrix, and `!pwd` (expected `/workspace`).

## Switching back

Set `ui: "dashboard"` (or remove the key) and deploy as in step 3. Nothing else is needed; chats stay,
adopted ones included. The `.pre-webapp` copies are only for a damaged database: restore one with the pod
scaled to 0, and everything written since the backup is lost.
