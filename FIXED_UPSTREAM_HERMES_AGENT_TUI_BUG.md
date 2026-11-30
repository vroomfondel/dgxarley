# NousResearch/hermes-agent Upstream Bug: Spurious npm install at every `dashboard --tui` launch breaks chat tab in non-root containers

## Status (re-verified 2026-06-22)

**CLOSED 2026-11-30: no longer applicable to this deployment. The original bug is resolved or moot, the Action Items below are closed, and the doc is kept as history only.** Resolution per Action Item (each point is recorded in the dated entries below, last checked 2026-11-30):

- Action Item 1 (verify `_tui_need_npm_install()` still returns `True`): moot. The function no longer exists since v0.23.0 (only `_tui_need_rebuild`), and v0.23.1 switched the JS workspaces from npm to pnpm.
- Action Item 2 (confirm `/opt/hermes/ui-tui` ownership): moot. The runtime image carries no workspace `node_modules`, and `ENV HERMES_TUI_DIR=/opt/hermes/ui-tui` (since v0.22.0) makes the launcher use the prebuilt `entry.js`, so no npm reinstall runs in the pod. The `--tui` flag itself (the original trigger) was removed upstream by PR #38591 (v0.16.0), and the per-user `dashboard_tui` gate was removed here in 2026-07.
- Action Item 3 (EACCES re-test with a UID other than 10000 and `copy-ui-tui` disabled): NOT run, and dropped as moot rather than passed. The `copy-ui-tui` initContainer has been commented out in `hermes_agent_deployment.yaml.j2` since 2026-06-11 and the live pods run per-user UID remaps on v0.23.5 (3/3 Running, 0 restarts), but no dedicated EACCES test was ever performed.
- Action Item 4 (drop the initContainer and update the template comment): the initContainer is commented out (not deleted) in `hermes_agent_deployment.yaml.j2`; the template comment block was not re-verified in this close-out.
- Action Item 5 (upstream issue for Trigger 2): resolved upstream without our filing. Issues #18800, #45657, #66978 and #81620 are CLOSED, PR #94729 is MERGED, PR #67011 is CLOSED/unmerged.

Not resolved by this close-out: PR #61753 is still OPEN upstream (unchanged since 2026-08-03). The `GATEWAY_HEALTH_URL` deprecation (open issue #83131) is unrelated to this bug and keeps being tracked through the "re-check on image bumps" note in CLAUDE.md.

> **Update 2026-06-22 — pinned image is now `v2026.6.19` (v0.17.0); the
> version references in the older blocks below (v2026.6.5 / v2026.5.16) are
> STALE.** `hermes.image_tag` in `roles/k8s_infra/defaults/main/hermes.yml` is
> **`v2026.6.19`** (verified in-repo), i.e. **v0.17.0**, currently the latest
> upstream release (published 2026-06-19). Consequences:
> - **`--tui` removal (PR #38591, merged 2026-06-04, shipped v0.16.0 /
>   v2026.6.5) is fully active** in the pinned image — the deployment template
>   must not emit `--tui` (it doesn't; `dashboard_tui` is a documented no-op).
> - **Entrypoint chown (PR #33045, v0.15.0 / v2026.5.28)** and the build-time
>   `npm_config_install_links=false` are both present in v2026.6.19, so the
>   `copy-ui-tui` initContainer-removal action items (§1–4) remain **actionable
>   but still pending** as of 2026-06-22 — not yet executed.
> - Trigger 2 (workspace-link entries) still unfixed in the reinstall logic
>   upstream; no follow-up issue filed (Action Item §5 still pending).

> **Update 2026-06-08 — the `--tui` flag itself was REMOVED upstream, and the
> repo is now pinned past the chown fix.** Two material changes since the
> 2026-05-31 check:
>
> 1. **`--tui` is gone.** [PR #38591](https://github.com/NousResearch/hermes-agent/pull/38591)
>    (merged 2026-06-04, shipped in **v0.16.0 / v2026.6.5**) removed the
>    `--tui` flag from `hermes dashboard`. Passing it now aborts with
>    `unrecognized arguments: --tui` → pod crash-loop. This repo's
>    `hermes.image_tag` is now **`v2026.6.5`**, so any user with
>    `dashboard_tui: true` in vault would crash-loop. **Fixed in
>    `hermes_agent_deployment.yaml.j2`**: the template no longer emits `--tui`
>    (the `dashboard_tui` gate is now a documented no-op until an upstream
>    replacement flag is identified). The original npm-reinstall bug this doc
>    is named for is moot on v2026.6.5+ because the flag that triggered it no
>    longer exists.
> 2. **`copy-ui-tui` initContainer is now removable.** Condition (a) (PR #33045,
>    entrypoint chown after UID remap) shipped in v0.15.0 and is present in our
>    now-pinned v2026.6.5; the stage2-hook chowns `.venv`, `ui-tui`, `gateway`,
>    `node_modules`. Trigger 2 stays structurally neutralised by
>    `npm_config_install_links=false`. Drop the initContainer + its volume/mount
>    and confirm chat still loads (see Action Items). Latest upstream release:
>    **v0.16.0 / v2026.6.5**.

> **Update 2026-05-31 — entrypoint chown fix has shipped (condition (a) met).**
> [PR #33045](https://github.com/NousResearch/hermes-agent/pull/33045)
> ("fix(docker): chown ui-tui and node_modules on UID remap so TUI esbuild
> works") **merged 2026-05-27, shipped in v0.15.0 / v2026.5.28**. It extends
> `docker/stage2-hook.sh` to `chown -R hermes:hermes $INSTALL_DIR/ui-tui
> $INSTALL_DIR/node_modules` **after** the `usermod` UID remap — exactly the
> "condition (a)" this doc was waiting for (entrypoint-level chown after
> remap). **Practical consequence:** the `copy-ui-tui` initContainer can be
> dropped **once `hermes.image_tag` is bumped to v2026.5.28+**. The repo is
> currently still pinned at `hermes.image_tag: "v2026.5.16"` (v0.14.0), which
> does NOT contain #33045, so the initContainer remains mandatory for now.
> Latest upstream release is **v2026.5.29.2 / v0.15.2** (2026-05-29).
> Trigger 2 (workspace-link entries) is structurally neutralised at build time
> by `npm_config_install_links=false` (present since v2026.5.16), so in
> practice the spurious-reinstall divergence no longer appears.

- **v2026.4.30 (v0.12.0) — BROKEN** in non-root container deployments.
  `hermes dashboard --tui` triggers an npm reinstall on every start; if
  `node_modules` is root-owned (as in the upstream image), the reinstall
  fails with `EACCES` and the TUI chat tab is permanently broken.

- **Partial upstream fix (logic):** [PR #19520](https://github.com/NousResearch/hermes-agent/pull/19520)
  merged 2026-05-04 — fixes Trigger 1 only (peer-flag field-diff).
  Trigger 2 (workspace-link entries) is **unfixed** in `main`, so the
  spurious reinstall still fires every start.

- **Partial upstream fix (image):** [PR #21267](https://github.com/NousResearch/hermes-agent/pull/21267)
  merged 2026-05-07 (issue [#18800](https://github.com/NousResearch/hermes-agent/issues/18800)
  closed via this PR; salvages [#19303](https://github.com/NousResearch/hermes-agent/pull/19303)).
  `chown`s `/opt/hermes/ui-tui` and `/opt/hermes/node_modules` to
  `hermes:hermes` (UID 10000) at image build time so the spurious
  reinstall can write through. **Helps Docker-compose users running as
  the image's baked-in `hermes` user (UID 10000)**; does **not** help
  our deployment (see next section).

- **First tagged release with both fixes: v2026.5.7 / v0.13.0** ("The Tenacity
  Release"), published 2026-05-07T16:23 UTC — about 3 h after PR #21267 merged
  (2026-05-07T13:17 UTC) and 3 days after PR #19520 (2026-05-04). Both fixes are
  in this tag. **Current latest release: v2026.5.29.2 / v0.15.2 (2026-05-29)** (re-checked 2026-05-31).
  Note: **PR #33045 (entrypoint chown after UID remap) merged 2026-05-27, in v0.15.0 / v2026.5.28** —
  see the Status update at the top; once we bump `hermes.image_tag` to v2026.5.28+ the initContainer
  is removable. Trigger 2 (workspace-link entries) is **still not fixed in the reinstall logic** in v0.15.x — only
  Trigger 1 is fixed by #19520; no follow-up issue specifically for Trigger 2 has been
  filed (two adjacent open issues #20739 and #25351 cover other TUI chat-tab bugs, not
  Trigger 2). **Our deployment still requires the workaround** because (a) the
  build-time `chown` from #21267 doesn't propagate through our `usermod`-based
  UID remap (see "Why PR #21267 Alone …" below), and (b) Trigger 2 (workspace-link
  entries) is still unfixed. Re-check on next image bump regardless.

- **Workaround applied** in this repo via `copy-ui-tui` initContainer in
  `roles/k8s_dgx/templates/hermes/hermes_agent_deployment.yaml.j2`. See
  Workaround section below. Workaround stays mandatory until **both**
  the logic fix (Trigger 2) ships **and** we drop the per-user UID
  remap, OR upstream extends the build-time `chown` to cover arbitrary
  runtime UIDs (e.g. world-writable `node_modules`, or entrypoint-time
  `chown -R` of `/opt/hermes/ui-tui`).

## Affected Versions

| Version                               | Status            |
|---------------------------------------|-------------------|
| v2026.4.30 (v0.12.0)                  | Confirmed broken  |
| Earlier releases (npm 9 in toolchain) | Presumed affected |

npm 9 introduced a changed hidden-lock-file schema (`"peer"` key omission)
that activates Trigger 1. Trigger 2 (workspace-link entries) is a structural
issue independent of npm version.

## Symptoms

- Browser: chat tab shows orange `Chat unavailable: 1` or briefly
  `[session ended]`.
- Container stdout (default log level):
  ```
  Installing TUI dependencies…
  npm install failed.
  ```
- Container stdout with `loglevel=error`:
  ```
  npm ERR! code EACCES
  npm ERR! syscall rename
  npm ERR! path /opt/hermes/ui-tui/node_modules/@hermes/ink
  npm ERR! dest /opt/hermes/ui-tui/node_modules/@hermes/.ink-XXXX
  npm ERR! errno -13
  ```
- Reproducible on **every** container start, not just first-run.

## Root Cause

`hermes_cli.main._tui_need_npm_install()` compares the root lockfile
(`ui-tui/package-lock.json`) against npm's installed-state marker
(`ui-tui/node_modules/.package-lock.json`) and returns `True` on any
discrepancy. It has **two independent bugs** that each produce false
positives:

### Trigger 1: peer-flag field-diff (fixed in `main`, not yet released)

npm 9 omits `"peer": true` from the hidden lockfile for dev-dependencies
that are also declared as peers. The root `package-lock.json` retains
`"peer": true`; `node_modules/.package-lock.json` does not. The `comparable()`
helper in `_tui_need_npm_install()` sees a field difference → returns "different"
→ triggers reinstall on every start.

**Fix in [PR #19520](https://github.com/NousResearch/hermes-agent/pull/19520)**
(merged 2026-05-04): adds `"peer"` to `_NPM_LOCK_RUNTIME_KEYS` (alongside the
existing `"ideallyInert"` exclusion), so the field is ignored during comparison.

### Trigger 2: npm workspace-link entries not present in hidden lockfile (UNFIXED)

`ui-tui/` is an npm workspace with `packages/hermes-ink/` as a local
workspace package. The root `package-lock.json` lists workspace packages as
explicit entries (`packages/hermes-ink`, `packages/hermes-ink/node_modules/...`)
with `"link": true, "resolved": "packages/hermes-ink"`.

The hidden `node_modules/.package-lock.json` does **not** list these as
separate entries — only the symlink wrapper under
`node_modules/@hermes/ink` appears, with `"resolved": "file:packages/hermes-ink"`.

The "missing key" detection in `_tui_need_npm_install()` fires for the 9
workspace + transitive link entries:

```python
missing = [k for k in wanted if k not in installed
           and not (wanted[k].get("optional") or wanted[k].get("peer"))]
# → 9 entries in v2026.4.30: workspace links are neither optional nor peer
```

The current filter (`optional` or `peer`) does not cover `"link": true`
entries. PR #19520 does not address this — workspace-aware filtering is absent.

## Why Upstream Maintainers Don't Hit This

- **Local dev install**: running as the file owner → `npm install` has write
  access → the spurious refresh completes in ~1–2 s with no error.
- **`docker run` as root** (default): same — root owns everything in the image,
  no EACCES.
- **Docker-compose with the baked `hermes` user (UID 10000)**: PR
  #21267 shipped in v2026.5.7 (2026-05-07), so the build-time
  `chown hermes:hermes` now matches the runtime UID → `npm install` succeeds
  on that release and later.
- The failure still bites whenever the runtime UID does **not** equal
  numeric 10000 — typical in hardened K8s deployments and any setup
  that remaps the in-container user to a host-owned UID
  (e.g. `runAsUser: 1000`, NFS subPath ownership, our `usermod`-based
  entrypoint).

## Why PR #21267 Alone Does Not Fix Our Deployment

PR #21267 sets ownership of `/opt/hermes/ui-tui` and
`/opt/hermes/node_modules` to `hermes:hermes` at build time. The image's
entrypoint then `usermod`s the `hermes` user from UID 10000 to
`HERMES_UID/HERMES_GID` (per-user value from `hermes_users` vault). The
build-time `chown` is **resolved to numeric UID 10000** at layer
creation, so after `usermod` the files are still numerically owned by
10000 while our process runs as the per-user UID → EACCES persists.

Concretely: a deployment with `hermes_users[*].uid = 1001` keeps hitting
the same `npm ERR! code EACCES` on `rename(2)`, because the build-time
`chown` does not propagate through the entrypoint's UID remap.

The `copy-ui-tui` initContainer in this repo was therefore still
required after #21267 lands. Removing it would only be safe if upstream
either (a) extends the entrypoint to `chown -R "$HERMES_UID:$HERMES_GID"
/opt/hermes/ui-tui /opt/hermes/node_modules` after `usermod`, or (b)
makes those trees world-writable, or (c) ships the Trigger 2 logic fix
so `_tui_need_npm_install()` stops returning `True` spuriously and the
reinstall never fires.

> **Condition (a) is now satisfied (2026-05-31).** PR #33045 (merged
> 2026-05-27, in v0.15.0 / v2026.5.28) adds exactly `chown -R hermes:hermes
> $INSTALL_DIR/ui-tui $INSTALL_DIR/node_modules` to `docker/stage2-hook.sh`
> **after** the UID remap. So on v2026.5.28+ the initContainer is removable.
> We are still pinned at `hermes.image_tag: "v2026.5.16"` (v0.14.0), so it
> stays mandatory until that bump. The deployment comment "only chowns
> $HERMES_HOME, not /opt/hermes/" is correct for v0.14.0 but will be stale
> once we move to v0.15.0+.

## Why PR #19520 Alone Does Not Fix Our Deployment

PR #19520 eliminates Trigger 1 (peer-flag diff). After release, the "different"
count drops by 1. However, empirically in v2026.4.30:

```
missing entries  : 9   (workspace-link entries — Trigger 2, unfixed)
peer-flag diffs  : 1   (Trigger 1, fixed by #19520)
```

With only Trigger 1 patched, `_tui_need_npm_install()` still returns `True` due
to the 9 missing workspace-link entries → npm reinstall → EACCES → broken chat tab.

## Diagnostic Snippet

Run inside the pod to reproduce the decision logic:

```python
# /opt/hermes/.venv/bin/python
import json
from pathlib import Path

root = Path('/opt/hermes/ui-tui')
wanted    = json.loads((root / 'package-lock.json').read_text()).get('packages') or {}
installed = json.loads((root / 'node_modules/.package-lock.json').read_text()).get('packages') or {}

missing = [k for k in wanted if k not in installed
           and not (wanted[k].get('optional') or wanted[k].get('peer'))]
print('missing:', len(missing))  # 9 in v2026.4.30

peer_diff = [k for k in wanted if k in installed
             and wanted[k].get('peer') != installed[k].get('peer')]
print('peer-flag diff:', len(peer_diff))  # 1 in v2026.4.30 (fixed by PR #19520)
```

## Workaround in This Repo

**File:** `roles/k8s_dgx/templates/hermes/hermes_agent_deployment.yaml.j2`

A `copy-ui-tui` initContainer copies `/opt/hermes/ui-tui/` from the
image layer into an `emptyDir` volume and `chown`s it to the container's
run UID. The main container mounts the `emptyDir` at
`/opt/hermes/ui-tui`, shadowing the image's root-owned directory.

When `_tui_need_npm_install()` returns `True`, npm now writes into the
user-owned `emptyDir` → no EACCES → spurious refresh completes silently
in ~2 s → TUI chat tab functions normally.

The `emptyDir` is ephemeral (cleared on pod restart), so the copy +
chown runs fresh on every pod start — acceptable given the directory is
small (~50 MB) and the node has fast local storage.

## Tracking

- Issue: [hermes-agent#18800](https://github.com/NousResearch/hermes-agent/issues/18800)
  — **closed** 2026-05-07 as completed via PR #21267. Note: only the
  image-permission symptom is resolved; the underlying logic bug
  (Trigger 2) remains and the issue was closed without addressing it.
- Logic fix PR (Trigger 1 only): [hermes-agent#19520](https://github.com/NousResearch/hermes-agent/pull/19520)
  — merged 2026-05-04. Trigger 2 still unfixed in `main`.
- Image-permission fix PR: [hermes-agent#21267](https://github.com/NousResearch/hermes-agent/pull/21267)
  — merged 2026-05-07; salvages original PR
  [#19303](https://github.com/NousResearch/hermes-agent/pull/19303).
  Adds `chown -R hermes:hermes /opt/hermes/ui-tui /opt/hermes/node_modules`
  to the Dockerfile. Validated with `tests/tools/test_dockerfile_node_modules_perms.py`.
- First release containing both fixes: **v2026.5.7 / v0.13.0** (2026-05-07,
  "The Tenacity Release"). Current latest release: **v2026.6.19 / v0.17.0
  (2026-06-19)** — Trigger 2 still unfixed in the reinstall logic, but
  neutralised at build time by `npm_config_install_links=false` (unchanged).
  Re-checked 2026-06-24.
- **Entrypoint chown fix:** [hermes-agent#33045](https://github.com/NousResearch/hermes-agent/pull/33045)
  — merged 2026-05-27, shipped in **v0.15.0 / v2026.5.28**. Adds
  `chown -R hermes:hermes $INSTALL_DIR/ui-tui $INSTALL_DIR/node_modules` to
  `docker/stage2-hook.sh` **after** the UID remap → satisfies condition (a).
  `copy-ui-tui` initContainer becomes removable once `hermes.image_tag` ≥ v2026.5.28.
- Our Trigger 2 report (workspace-link entries) posted 2026-05-04 as
  comment on #18800:
  [#issuecomment-4371280956](https://github.com/NousResearch/hermes-agent/issues/18800#issuecomment-4371280956).
  Includes the diagnostic snippet from this document and a one-line
  patch suggestion (add `wanted[k].get("link")` to the missing-check
  filter). Since #18800 is now closed and no follow-up issue has been
  filed upstream, **this report still needs to be re-filed as a fresh
  issue** if we want upstream to act on Trigger 2. Re-checked 2026-06-11:
  no matching open issue found — filing is still pending.
  **Update 2026-06-26:** an adjacent OPEN issue now exists —
  [#45657](https://github.com/NousResearch/hermes-agent/issues/45657)
  "TUI and dashboard rebuild/reinstall on every launch — monorepo workspace
  lockfile mismatch" (filed 2026-06-13 by Asanilo). It covers the same
  `_tui_need_npm_install()` workspace-lockfile false-positive mechanism that is
  the root of Trigger 2 (it quantifies ~490 "missing" packages across all
  workspaces vs our 9 workspace-link entries — same function, different
  scope). Filing a fresh Trigger 2 issue (Action Item §5) may now be redundant;
  at minimum cross-reference our #18800 comment to #45657.
- **PR #38591** (removes `--tui` flag from `hermes dashboard`) — merged
  2026-06-04, shipped in v0.16.0 / v2026.6.5. Re-verified 2026-06-11.
- **PRs #19520 / #21267** — merged (2026-05-04 / 2026-05-07). Re-verified 2026-06-11.
- **Issue #18800** — closed 2026-05-07 via PR #21267. Re-verified 2026-06-11.
- **PR #19303** — closed unmerged. Re-verified 2026-06-11.
- **Re-verified 2026-06-19:** hermes-agent **v2026.6.5** (2026-06-06) is still
  the latest release — no newer tag published. All tracked merges (#33045,
  #38591, #19520, #21267 merged; #18800 closed) still hold. The `copy-ui-tui`
  initContainer-removal action item (Action Items §1–4) remains pending —
  not yet executed.
- **Re-verified 2026-06-24:** latest release is now **v2026.6.19 / v0.17.0** (2026-06-19);
  PR #38591 (`--tui` removal) and PR #33045 (entrypoint chown) confirmed merged; action
  items §1–5 remain pending.
- **Re-verified 2026-06-26:** still v2026.6.19 / v0.17.0 (no newer tag). New adjacent
  upstream issue **#45657** (OPEN, filed 2026-06-13) covers the `_tui_need_npm_install()`
  workspace-lockfile mismatch behind Trigger 2 — Action Item §5 (file a fresh Trigger 2
  issue) may now be redundant; cross-reference instead. All other tracked merges/closures
  still hold.
- **Re-verified 2026-07-06:** hermes-agent released **v2026.7.1 / v0.18.0**
  ("The Judgment Release") on **2026-07-01** — now the latest release. Issue
  **#45657 is still OPEN** (updatedAt 2026-06-23), unaffected by this release.
  All previously-tracked merges (#33045, #38591, #19520, #21267) and the
  closure of #18800 still hold (they predate this tag). Action Items §1–5
  remain pending/unexecuted.
- **Re-verified 2026-07-23:** three newer releases have shipped since the
  2026-07-06 check — **v2026.7.7 / v0.18.1** (2026-07-08, infra patch tag),
  **v2026.7.7.2 / v0.18.2** (2026-07-08, WhatsApp Baileys dependency fix,
  PR #60643), and **v2026.7.20 / v0.19.0** ("The Quicksilver Release",
  2026-07-20, large perf/feature release). None of the three touch the TUI
  npm/lockfile bug. `hermes.image_tag` was bumped the same day (2026-07-23)
  from v2026.7.7.2 to **v2026.7.20** after a patch-fit check — email adapter
  byte-identical, health-patch anchor (`APIServerAdapter._check_auth`) intact,
  all BASIC_AUTH/TERMINAL_CWD/API_SERVER_KEY/EMAIL_*/MATRIX_* env + gateway.lock
  unchanged; v0.19.0 adds only optional extras. Issue **#45657 is still OPEN**,
  unchanged since 2026-06-23
  (no new comments). All previously-tracked merges/closures still hold.
  **Action Items reconciliation:** the wording above ("Action Items §1–5
  remain pending/unexecuted") is inconsistent with the repo's actual state —
  `roles/k8s_infra/templates/hermes/hermes_agent_deployment.yaml.j2` shows
  the `copy-ui-tui` initContainer (plus its volume/mount) already
  commented out/disabled, per an in-template comment dated 2026-06-11
  ("copy-ui-tui disabled for a test deploy"). This doc has not been updated
  to reflect that the initContainer removal (Action Item §4) was already
  applied in-repo. Whether the underlying test (§3: verify no EACCES with a
  non-10000 UID) was confirmed successful is NOT re-validated by this
  check — flagging the discrepancy only, not claiming a pass.
- **Re-verified 2026-07-28:** no new hermes-agent release since v2026.7.20 (2026-07-20). Issue
  #45657 (Trigger 2) is still open and still unfixed, but it saw two rounds of activity not
  previously logged here. On 2026-06-23 a second reporter posted an independent reproduction,
  with a one-character fix note (a `_NON_TUI_WORKSPACE_PREFIXES` frozenset does not work with
  `str.startswith()`, needs a tuple instead) for one of the candidate patches, and flagged that
  approach as fragile compared to a dependency-closure fix. Then on 2026-07-27 (after this doc's
  2026-07-23 check) an automated triage bot comment surveyed three competing fix PRs for the
  issue: #45732 (closed, unmerged, marked by the bot as the best fix), #45671 (still open,
  unmerged, last updated 2026-07-14), and #45660 (closed, unmerged). None of the three is merged,
  so upstream still has no landed fix for Trigger 2, and this doc's conclusion is unchanged: the
  `copy-ui-tui` workaround status and the rest of the tracked merges/closures all still hold.
- **Re-verified 2026-08-03:** new release **v2026.7.30** (v0.19.1, published 2026-07-30) — a
  generic rollup with no curated changelog (details deferred to v0.20.0); its notes call out no
  TUI/dashboard/npm-install fix. All tracked refs unchanged: issue #45657 (Trigger 2) still OPEN
  with exactly the same 3 comments (latest the 2026-07-27 bot triage), none of the candidate fix
  PRs (#45732 / #45671 / #45660) merged, all previously tracked merges/closures identical, and
  the `copy-ui-tui` initContainer still commented out in
  `roles/k8s_infra/templates/hermes/hermes_agent_deployment.yaml.j2`. Conclusions unchanged.
- **Re-verified 2026-08-07:** new release **v2026.8.3** (v0.20.0, "The Herald Release",
  published 2026-08-03) — release notes grepped for
  `tui|npm|lockfile|reinstall|EACCES|package-lock|workspace lock` and the four tracked
  issue/PR numbers: zero hits (the only startup-related item, PR #71637 `hermes -w`
  14s → 1.8s, is a warm-start optimization, not the workspace-lockfile bug). Issue #45657
  (Trigger 2) still OPEN with exactly the same 3 comments (`updatedAt` unchanged,
  2026-07-27); #45671 still open unmerged, #45732/#45660 still closed unmerged; all
  previously tracked merges/closures identical; `copy-ui-tui` initContainer still
  commented out. Conclusions unchanged — Trigger 2 remains unfixed upstream.
- **Re-verified 2026-08-09:** no new release since v2026.8.3; all previously tracked refs
  unchanged (#45657 still OPEN with the same 3 comments, `updatedAt` 2026-07-27; #45671 still
  open unmerged; #45732/#45660 still closed unmerged; `copy-ui-tui` still commented out).
  Two new data points: (1) **new duplicate issue #81620** (filed 2026-08-08T08:56Z, "hermes
  dashboard: repeated 'Installing TUI dependencies…' on every reconnect"), triaged the same
  day by the AI-triage bot as a duplicate of #45657 — no new mechanism, but a fresh
  independent confirmation the bug is live on v0.20.0. (2) A **third, independent root-cause
  layer** surfaced on the previously untracked issue **#66978** ("_tui_need_npm_install
  triggers npm install on every TUI launch", filed 2026-07-18; near-duplicate #66084,
  2026-07-17 — both predate this doc's 08-07 cutoff and only name the same symptom): a
  comment from 2026-08-08T21:56Z shows that `comparable()`'s field *blacklist*
  (`{ideallyInert, peer}`) does not exclude npm-version-dialect metadata churn
  (`dev`/`devOptional`/`libc`/`engines`/`hasInstallScript` — ~900 differing entries in that
  repro), so even the closure-scoping fix in open PR **#67011** (filed 2026-07-18, unmerged,
  last updated 2026-08-03) would still trigger a reinstall on every launch; the proposed
  (locally verified by that reporter) fix is a field *whitelist*
  (`{name, version, resolved, integrity, link}`) combined with closure scoping. This is a
  more precise statement of why "Trigger 2 remains unfixed" than the PR-status tracking
  alone. Conclusions unchanged; the `copy-ui-tui` workaround is unaffected either way.
- **Re-verified 2026-08-15:** new release **v2026.8.13** (v0.20.1, published 2026-08-13),
  release notes contain no TUI/npm/lockfile/reinstall fix (grepped for
  `tui|npm|lockfile|reinstall|EACCES|package-lock|workspace lock`, zero hits). All tracked
  refs unchanged since 08-09: #66978 same 4 comments (`updatedAt` 2026-08-08T21:56Z), #81620
  same duplicate-triage comment, #45657 idle since 2026-07-27, #67011 still OPEN unmerged
  (`updatedAt` 2026-08-03), #45671 still OPEN unmerged, #45732/#45660 still closed unmerged.
  Our `hermes.image_tag` was bumped to v2026.8.13 the same day (email-adapter re-sync,
  separate doc); the deployment-level TUI mitigations (no `--tui`, `copy-ui-tui` commented
  out, build-time `npm_config_install_links=false`) are unaffected by the bump. Conclusions
  unchanged.
- **Re-verified 2026-08-21:** two new releases since v2026.8.13, **v2026.8.16.2** (2026-08-17)
  and **v2026.8.18** (2026-08-18), both changelog-deferred rollups; grepped for
  `tui|npm|lockfile|reinstall|EACCES|package-lock|workspace lock`, zero hits on both. Fresh
  third-party evidence landed on all four tracked issues since the 08-15 check: #45657 gained
  two comments (jhon-triana 08-19, an independent full-install repro isolating the
  npm-metadata-churn layer from workspace-scoping; mooserini 08-19, confirms the bug still
  reproduces on v0.20.4/`main@13ce0c5c6` and offers a small salvage patch for a related
  `_tui_need_rebuild` gap); #66978 gained the same mooserini cross-post; #81620 gained a
  brand-new macOS repro (PhuWaisayarat, 2026-08-21) describing a second gap and a smaller fix;
  #67011 (the closure-scoping fix PR) is still OPEN/unmerged (confirmed via API: `closed:false`,
  `mergedAt:null`) but now has independent third-party validation (enzo-adami, 2026-08-15: clean
  cherry-pick onto current `main`, `tests/hermes_cli/test_tui_npm_install.py` 27/27 PASS, ruff
  clean) plus an automated AI code review (Enough1122, 08-16) and a draft follow-up PR for a
  remaining composition gap. Trigger 2 is still unfixed upstream and the `copy-ui-tui` workaround
  status is unchanged. Side checks at v2026.8.18: `plugins/dashboard_auth/{basic,drain,nous,
  self_hosted}` unchanged; `HERMES_DASHBOARD_BASIC_AUTH_*` env vars confirmed present (a
  `PASSWORD_HASH` alternative is now documented as preferred over our plaintext `PASSWORD`,
  which remains a supported fallback, no action needed); `GATEWAY_HEALTH_URL` still present and
  still explicitly deprecated with the same auth-gated `/health/detailed` to unauthenticated
  `/health` fallback probe behavior; `hermes_health_patch.py`'s anchor
  (`APIServerAdapter._check_auth` in `gateway/platforms/api_server.py`, `/health` unauthenticated,
  `/health/detailed` authenticated) confirmed intact and still required.
- **Re-verified 2026-08-28:** major status change on Trigger 2. Two new releases since v2026.8.18:
  v2026.8.19 (2026-08-21) and v2026.8.27 (2026-08-27). **v2026.8.27 contains the Trigger 2 fix**:
  commit 0c47cd5 ("fix(cli): scope TUI npm-install check to the ui-tui workspace closure", closes
  #66978) and commit 76d8f876f3 ("fix(cli): reconcile scoped-closure and reduced-lockfile
  freshness checks", 2026-08-25) are both ancestors of v2026.8.27 (git compare confirms both fully
  contained, 0 commits ahead of the tag). Issue **#66978 is now CLOSED** (2026-08-25, "closed as
  completed via 0c47cd5"), and independent commenters (JElfferich, mooserini, 47Hunter47) confirm
  the closure-scoping fix plus the follow-up reconciling the npm-version-field-churn layer (the
  "second root cause" flagged 2026-08-09) are both live on `main`. Issue **#45657 is still OPEN**
  (10 comments, latest 2026-08-26) but its last three comments (47Hunter47, mooserini, 08-26)
  independently confirm `_tui_need_npm_install()` now returns `False` on a clean checkout on
  Windows, macOS, and Linux against current `main` (76d8f876f3), effectively resolved though not
  yet closed by a maintainer. **PR #67011 itself is still shown OPEN/unmerged** by the GitHub API
  (mergedAt: null, head 95c061ff unchanged), the fix landed via a separate maintainer-authored
  commit (0c47cd5) rather than a formal merge of that PR, so the PR row is stale relative to the
  actual code state. Confirmed at the code level, not just via comments:
  `tests/hermes_cli/test_tui_npm_install.py` at `main` now contains dedicated closure-scoping
  tests (`test_no_install_when_only_other_workspace_deps_missing`,
  `test_workspace_closure_includes_dev_deps_of_scoped_workspace`,
  `test_need_install_when_linked_workspace_dep_missing`). **Issue #81620** unchanged since 08-21
  (still 2 comments, no new activity). Health-patch anchor re-checked on `main`:
  `_check_auth`/`_handle_health`/`_handle_health_detailed`/`/v1/health` unchanged in shape and
  position. Our pinned image (`v2026.8.16`) is two releases behind this fix and the
  `copy-ui-tui` initContainer stays commented out as before (no template change forced by this
  entry). **This is the first point since this doc's inception where Trigger 2 has a real,
  landed, release-shipped fix upstream**, the long-standing "Trigger 2 remains unfixed upstream"
  refrain no longer holds as of v2026.8.27. Action item: on the next `hermes.image_tag` bump to
  v2026.8.27 or later, re-verify EACCES is actually gone with a non-10000 UID (Action Items 1-4)
  before treating the workaround as permanently retirable.
- **Re-verified 2026-09-02:** one new release since v2026.8.27, **v2026.8.31** (v0.21.0, "The
  Pantheon Release", published 2026-08-31), a large feature rollup. Release notes grepped for
  `tui|npm install|lockfile|reinstall|EACCES|package-lock|workspace lock|node_modules`: the only
  hit is the "CLI & TUI" section heading itself, no npm-install or lockfile content, no
  regression mentioned. Issue #66978 (Trigger 2 fix) remains CLOSED, not reopened
  (closedAt/updatedAt unchanged since 2026-08-25). Issue #45657 remains OPEN with the same 10
  comments (updatedAt unchanged since 2026-08-26). PR #67011 remains OPEN/unmerged (updatedAt
  unchanged since 2026-08-16). **Deployment note:** `hermes.image_tag` in
  `roles/k8s_infra/defaults/main/hermes.yml` is now `v2026.8.27`, not `v2026.8.16` as the
  2026-08-28 entry assumed. v2026.8.27 is the release confirmed (2026-08-28 entry) to fully
  contain both Trigger 2 fix commits (0c47cd5, 76d8f876f3), so the pinned deployment is already
  running the fixed release. This makes the pending Action Item ("re-verify EACCES is actually
  gone with a non-10000 UID before treating the workaround as permanently retirable") directly
  actionable now, rather than waiting on a future bump. No config change made here, verification
  and any `copy-ui-tui` initContainer removal still require explicit approval per this repo's
  conventions.
- **Re-verified 2026-09-04:** `hermes.image_tag` in `roles/k8s_infra/defaults/main/hermes.yml`
  bumped from `v2026.8.27` to `v2026.8.31` in commit 5066c62 (2026-09-03, the same commit that
  re-synced the email gateway patch; unrelated to Trigger 2, an incidental bump). No new
  hermes-agent release since v2026.8.31 (still latest, 2026-08-31). Confirmed via commit-graph
  compare that v2026.8.31 is a strict linear descendant of v2026.8.27 (0 behind, 911 ahead) and of
  both Trigger 2 fix commits (0c47cd5, 76d8f876f3, each 0 behind), so the pinned deployment still
  contains the fix, no regression from this bump. Issue #66978 remains CLOSED, unchanged since
  2026-08-25. Issue #45657 remains OPEN, same 10 comments, unchanged since 2026-08-26. PR #67011
  remains OPEN/unmerged, head 95c061ff unchanged since 2026-08-16. No commits touched any TUI
  npm-install path since the 2026-09-02 check. This makes the pending Action Item (EACCES
  re-verification with a non-10000 UID) applicable to v2026.8.31 as well as v2026.8.27; the
  verification itself remains deferred by the user and is NOT performed here.
- **Re-verified 2026-09-10:** new release **v2026.9.7** (v0.21.1, published 2026-09-07), release
  notes grepped for `tui|npm install|lockfile|reinstall|EACCES|package-lock|workspace lock|
  node_modules`: zero hits. Issue #66978 (Trigger 2 fix) remains CLOSED, unchanged since
  2026-08-25. Issue #45657 remains OPEN, same 10 comments, unchanged since 2026-08-26.
  **PR #67011 closed 2026-09-09T18:57Z, unmerged, as superseded:** a `hermes-autotriage` bot
  comment confirms both its commits (0c47cd5260, already tracked as the Trigger 2 fix, plus
  a96bad8e71 "fix(cli): scope TUI npm-install closure to all selected workspaces", dated
  2026-07-19 and already an ancestor of both v2026.8.27 and v2026.8.31, so nothing new for our
  pin) are already on `main`; a rebase of the PR branch onto `upstream/main` produced zero delta.
  This is administrative cleanup, not a regression: the fix already shipped in the release this
  doc tracked as fixed on 2026-08-28, and this closure just retires the now-redundant PR.
  `hermes.image_tag` unchanged at `v2026.8.31` (no bump this cycle). Conclusions unchanged; the
  Action Item (EACCES re-verification with a non-10000 UID) remains outstanding and deferred by
  the user, not performed here.
- **Re-verified 2026-09-16:** two new releases since v2026.9.7, **v2026.9.11** (v0.21.2,
  published 2026-09-11) and **v2026.9.14** (v0.21.3, published 2026-09-14, latest). Release
  notes for both grepped for `tui|npm install|lockfile|reinstall|EACCES|package-lock|workspace
  lock|node_modules`: zero hits in either. v2026.9.11's only CLI/TUI-adjacent item is a
  prompt-cache fix on Desktop<->TUI surface switching (#105844/#105842), unrelated to npm-install.
  v2026.9.14's only CLI/TUI-adjacent item is a JSON-RPC/wire-contract registry for the TUI/Desktop
  gateway (#110521/#110522) plus a "multiplexed-profile isolation and gateway-liveness fixes"
  line item (the same allow-all fix already logged in HERMES_EMAIL_UPSTREAM.md's 2026-09-16
  entry), neither touches the npm-install/lockfile path. Issue #66978 (Trigger 2 fix) remains
  CLOSED, unchanged since 2026-08-25. Issue #45657 remains OPEN, same 10 comments, unchanged
  since 2026-08-26. PR #67011 remains CLOSED/unmerged as superseded, unchanged since 2026-09-09
  (no new movement this cycle). `hermes.image_tag` unchanged at `v2026.8.31` (confirmed by grep,
  no bump this cycle). Conclusions unchanged; the Action Item (EACCES re-verification with a
  non-10000 UID) remains outstanding and deferred by the user, not performed here.
- **Re-verified 2026-09-22:** `hermes.image_tag` bumped from `v2026.8.31` to **`v2026.9.21`** in
  commit 31c2a35 (2026-09-22, the same commit that re-synced the email gateway patch and confirmed
  no `adapter.py` change was needed; unrelated to Trigger 2, an incidental bump). Only one new
  release shipped since the last check, **v2026.9.21** (v0.21.4, published 2026-09-21). Its
  release notes grepped for `tui|npm install|lockfile|reinstall|EACCES|package-lock|workspace
  lock|node_modules` return zero hits. Confirmed via the compare API that v2026.9.21 is a strict
  linear descendant of both the previous pin v2026.9.14 (5173 ahead, 0 behind) and the Trigger 2
  fix commit 0c47cd5 (14650 ahead, 0 behind), so the new pin still carries the fix, no regression
  from this bump. Issue #66978 (Trigger 2 fix) remains CLOSED, unchanged since 2026-08-25.
  **Issue #45657 is now CLOSED** (2026-09-20T07:23:29Z, by @kshitijk4poor): "Closing as fixed on
  `main`... v0.21.0 ships it," crediting @Asanilo's #45671 as first submitter and noting #66978
  tracked the same mechanism; the closure also flags that remaining open PRs on the same root
  cause are superseded and will be closed with credit, except @toughCSB's #61753 (a separate
  `_make_tui_argv` fresh-bundle-skip improvement), which stays open on its own merits. This is the
  tracking issue's formal resolution, not new information: the underlying fix chain (0c47cd5 ->
  a96bad8e71 -> def7bdc638 -> 76d8f876f3) was already confirmed shipped in v0.21.0 by this doc's
  2026-09-04 entry. PR #67011 remains CLOSED/unmerged as superseded, unchanged since 2026-09-09.
  No new TUI npm-install/lockfile regression surfaced this cycle. The Action Item (EACCES
  re-verification with a non-10000 UID) remains outstanding and deferred by the user, not
  performed here.
- **Re-verified 2026-09-28:** new release v2026.9.24 (v0.21.5, published 2026-09-24), release
  notes grepped for `tui|npm install|lockfile|reinstall|EACCES|package-lock|workspace
  lock|node_modules`: no npm-install/lockfile content (the sole hit is a generic "CLI and TUI"
  mention in an unrelated feature blurb). `hermes.image_tag` remains `v2026.9.21` (confirmed by
  grep in `roles/k8s_infra/defaults/main/hermes.yml`, no bump this cycle). Issue #66978
  (Trigger 2 fix) remains CLOSED, unchanged since 2026-08-25. Issue #45657 remains CLOSED,
  unchanged since 2026-09-20. Issue #81620 remains OPEN, same 2 comments, unchanged since
  2026-08-21. PR #67011 remains CLOSED/unmerged as superseded, unchanged since 2026-09-09. PR
  #61753 remains OPEN, unchanged since 2026-08-03. Checked `hermes_cli/web_server.py`,
  `hermes_cli/tui_gateway/server.py` and `hermes_cli/subcommands/dashboard.py` for new commits
  since the 09-22 check: `tui_gateway/server.py` and `subcommands/dashboard.py` have zero commits
  in that window; `web_server.py` has several (reap-grace gating, cron-ticker standdown,
  serve-loop fixes, inject_message routing, 09-24 to 09-27), none touching npm-install, lockfile
  handling or EACCES. The Action Item (EACCES re-verification with a non-10000 UID) remains
  outstanding and deferred by the user, not performed here.
- **Re-verified 2026-10-03:** no new release since v2026.9.24 (v0.21.5, 2026-09-24);
  `hermes.image_tag` is now `v2026.9.24` (bumped from `v2026.9.21` after the 09-28 entry; the
  v2026.9.24 release notes were already grepped on 09-28, no tui/npm install/lockfile/EACCES
  content). **Issue #81620 is now CLOSED** (2026-09-28T19:32:03Z by @OutThisLife); closing
  comment: same cause as #45657, fixed by PR #94729 (check scoped to the ui-tui workspace
  closure; launcher reuses a completed install through a receipt in
  `scripts/build/node-deps.mjs` and only prepares dependencies when the TUI build is stale,
  `hermes_cli/main_tui_launch.py`), so dashboard reconnects no longer trigger an npm install.
  The 09-28 entry's "remains OPEN" for #81620 is superseded. PR #94729 per the API:
  `state: MERGED`, `mergedAt: 2026-08-25T19:09:09Z`. #66978 and #45657 remain CLOSED, PR
  #67011 remains CLOSED/unmerged, PR #61753 remains OPEN (unchanged since 2026-08-03). No
  commits to `tui_gateway/server.py` or `subcommands/dashboard.py`; `web_server.py` commits
  since 09-28 (cron-ticker gating, serve shutdown, telemetry opt-in, local-backend retire on
  code skew) do not touch npm-install, lockfile or EACCES. The Action Item (EACCES
  re-verification with a non-10000 UID) remains outstanding and deferred by the user, not
  performed here.
- **Re-verified 2026-10-11:** new release **v0.21.6** (published 2026-10-08; upstream switched
  from date tags like v2026.9.24 to a plain semver tag, no date alias), and `hermes.image_tag`
  is now `v0.21.6` (bumped from `v2026.9.24` in 4fc3a46 on 2026-10-10). Release notes grepped
  for `tui|npm install|lockfile|reinstall|EACCES|package-lock|node_modules`: no
  npm-install/lockfile content (only generic "CLI, TUI and Desktop" mentions in feature
  blurbs). #66978, #45657 and #81620 remain CLOSED (unchanged since 2026-08-25, 2026-09-20,
  2026-09-28), PR #94729 remains MERGED (2026-08-25), PR #67011 remains CLOSED/unmerged, PR
  #61753 remains OPEN (unchanged since 2026-08-03). Since 10-03: no commits to
  `tui_gateway/server.py`, `subcommands/dashboard.py` or `main_tui_launch.py`;
  `scripts/build/node-deps.mjs` gained `1d6b2786e2` (2026-10-06, refuse a completed-install
  receipt whose packages lost their manifests; tightens the PR #94729 receipt, no EACCES
  change); `web_server.py` commits touch none of npm-install, lockfile or EACCES. The Action
  Item (EACCES re-verification with a non-10000 UID) remains outstanding and deferred by the
  user, not performed here.
- **Re-verified 2026-10-12:** new release **v0.21.7** (published 2026-10-12, 777 commits over v0.21.6); `hermes.image_tag` and all four hermes-agent pods remain on `v0.21.6`. Scan of the v0.21.6...v0.21.7 commits for tui/npm/lockfile/EACCES finds no change to `scripts/build/node-deps.mjs`, `docker/stage2-hook.sh` or `main_tui_launch.py`; `Dockerfile` gains only `--record-selection` on the sealed venv build (venv extras persistence), and `web_server.py` only lint commits. #18800, #45657, #66978 and #81620 remain CLOSED, PR #94729 remains MERGED, PR #67011 remains CLOSED/unmerged, PR #61753 remains OPEN (unchanged since 2026-08-03). The 2026-08-18 statement that `hermes_health_patch.py` is "still required" is superseded: the file was removed in 7675330 (2026-10-11) after the upstream Bearer probe (`c061068b26`) was verified live with `API_SERVER_KEY`; `GATEWAY_HEALTH_URL` stays set on the dashboard container. The Action Item (EACCES re-verification with a non-10000 UID) remains outstanding and deferred by the user, not performed here.
- **Re-verified 2026-10-14:** `hermes.image_tag` bumped to **v0.22.0** (deploy pending). v0.21.7...v0.22.0 leaves `scripts/build/node-deps.mjs`, `docker/stage2-hook.sh`, `main_tui_launch.py` and `Dockerfile` untouched. #18800, #45657, #66978 and #81620 remain CLOSED, PR #67011 remains CLOSED/unmerged, PR #61753 remains OPEN. The Action Item (EACCES re-verification with a non-10000 UID) remains outstanding.
- **Re-verified 2026-11-10:** `hermes.image_tag` is `v0.23.0` and rolled out (`hermes-agent-ht` runs 1 replica, the other three are scaled to 0 on purpose). New release **v0.23.1** (published 2026-11-10, ~618 PRs over v0.23.0; image on Docker Hub for amd64 + arm64). #18800, #45657, #66978 and #81620 remain CLOSED, PR #94729 remains MERGED, PR #67011 remains CLOSED/unmerged, PR #61753 remains OPEN (unchanged since 2026-08-03); no comments on #18800, #33045 or #19520 since 2026-10-12. v0.23.0...v0.23.1 switches the JS workspaces from npm to pnpm (`7062229090`, `scripts/build/node-deps.mjs` plus lock/heartbeat fixes, `Dockerfile` drops `npm_config_install_links=false`, `main_tui_launch.py` falls back to the previous TUI build when dependency preparation fails, `f53d66145c`). `_tui_need_npm_install()` no longer exists in v0.23.0 or v0.23.1 (only `_tui_need_rebuild`), and the runtime image carries neither workspace `node_modules` nor pnpm; `ENV HERMES_TUI_DIR=/opt/hermes/ui-tui` (present since at least v0.22.0) makes the launcher take the prebuilt `entry.js` path, so the npm reinstall (Trigger 1 and 2) does not run in the pod. `docker/stage2-hook.sh` is untouched (entrypoint chown unchanged), `api_server.py` has no commits since 2026-11-05 and the `GATEWAY_HEALTH_URL`, `API_SERVER_KEY` and `/health/detailed` references are unchanged. The Action Item (EACCES re-verification with a non-10000 UID) remains outstanding; Action Item 1 refers to the removed `_tui_need_npm_install()`.
- **Re-verified 2026-11-30:** `hermes.image_tag` is `v0.23.5` (published 2026-11-28, `Latest`; no newer release, only canary pre-releases) and rolled out: `hermes-agent-ht`, `-jst` and `-mvt` run 1 replica, `-ch`, `-ml`, `-og` are scaled to 0 on purpose, all on `xomoxcc/hermes-agent-tools:v0.23.5`. #18800, #45657, #66978 and #81620 remain CLOSED, PR #94729 remains MERGED, PR #67011 remains CLOSED/unmerged, PR #61753 remains OPEN (unchanged since 2026-08-03). `GATEWAY_HEALTH_URL` is still read from the environment in `hermes_cli/web_server.py` at v0.23.5 and main (line 647) with no replacing dashboard config key; open issue #83131 (deprecated probe without Authorization header) is untouched since 2026-10-17. New dashboard TUI issues since 11-10 (#147547 live refresh, #150273 session.info, #156117 TUI without PTY) are feature or UX reports and none concerns npm install, lockfile or EACCES. The Action Item (EACCES re-verification with a non-10000 UID) remains outstanding.


## Action Items

> **2026-06-11 — NOW ACTIONABLE.** `hermes.image_tag` is pinned to
> **v2026.6.5**, which contains **both** PR #33045 (entrypoint chowns
> `$INSTALL_DIR/ui-tui` + `node_modules` after UID remap, merged 2026-05-27,
> shipped v0.15.0) **and** the build-time `npm_config_install_links=false`
> that neutralises Trigger 2. Items 1–4 below are therefore no longer
> hypothetical — they can be executed now.
>
> **Pending config changes (do NOT make without explicit approval):**
> - Test a pod with `copy-ui-tui` initContainer **disabled**; if EACCES is
>   gone, drop the initContainer + its volume + mount from
>   `roles/k8s_dgx/templates/hermes/hermes_agent_deployment.yaml.j2`.
> - The comment block in that template around lines ~172-181 (which states
>   the entrypoint only chowns `$HERMES_HOME`, not `/opt/hermes/`) is now
>   **outdated** for the pinned image (v2026.6.5 chowns `ui-tui` +
>   `node_modules` too). Update or remove that comment block when the
>   initContainer is dropped. Note: the template itself is NOT edited here
>   — this is a pending follow-up action.

1. Verify `_tui_need_npm_install()` still returns `True` in v2026.6.5 (it
   will, Trigger 2 is still unfixed in the reinstall logic — but
   `npm_config_install_links=false` neutralises it at build time).
2. Confirm `/opt/hermes/ui-tui` is owned by numeric UID 10000 inside
   v2026.6.5 (PR #21267 + PR #33045 effect).
3. Re-run a per-user pod with `hermes_users[*].uid != 10000` and the
   `copy-ui-tui` initContainer **disabled**; if no EACCES → initContainer
   is safe to drop. If EACCES still occurs → re-enable and investigate.
4. Once step 3 is green: drop the `copy-ui-tui` initContainer + its
   emptyDir volume + mount from `hermes_agent_deployment.yaml.j2`, and
   update the now-outdated entrypoint comment block in that template
   (lines ~172-181). Update this doc accordingly.
5. Open a fresh upstream issue referencing this document for Trigger 2
   (since #18800 is closed and no follow-up issue has been filed as of
   2026-06-11). **Update 2026-06-26:** adjacent OPEN issue #45657 (filed
   2026-06-13) now covers the `_tui_need_npm_install()` workspace-lockfile
   mismatch — prefer cross-referencing our #18800 comment to #45657 over
   filing a duplicate.
