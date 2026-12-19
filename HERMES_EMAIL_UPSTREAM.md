# Hermes email gateway: local patch and upstream PRs

## Why this exists

The upstream email adapter (`plugins/platforms/email/adapter.py` in
`NousResearch/hermes-agent`) has gaps that make it awkward as a long-lived agent mailbox:

1. **No folder lifecycle.** Processed mail stays in `INBOX` (only `\Seen`). A busy INBOX
   becomes unreadable, and after a crash nothing shows which mail was in progress.
2. **No Sent-folder copy.** Replies go out over SMTP and are never written back to IMAP,
   so there is no audit trail unless the SMTP provider auto-captures sent mail.
3. **Existing INBOX is ignored on startup.** Everything already in INBOX is marked seen and
   dropped, which is wrong for first boot, backlog ingestion or restart after downtime.
4. **Replies do not quote the received mail.**

All four are fixed in a local patch; each fix is also submitted upstream as its own PR.

## Local patch

- File: `roles/k8s_infra/files/hermes_email_gateway_patched.py`, a full copy of upstream
  `adapter.py` with `[PATCH-N]` sections. Its header records the synced upstream tag + blob
  and the per-section account of the last re-sync.
- Delivery (no fork, no rebuild): `roles/k8s_infra/tasks/apps/hermes.yml` renders it into
  ConfigMap `hermes-email-patch` (key `adapter.py`), subPath-mounted over
  `/opt/hermes/plugins/platforms/email/adapter.py` in the `hermes-gateway` sidecar (dashboard
  pod). The `checksum/email-patch` pod annotation
  rolls the pod when the file changes.
- Must stay in lockstep with `hermes.image_tag` in `roles/k8s_infra/defaults/main/hermes.yml`.

### Config keys

All are read from `config.yaml` `platforms.email.extra.*` (not env), rendered by
`roles/k8s_infra/templates/hermes/hermes_config.yaml.j2` from `hermes_users[*].email.*` in
`group_vars/all/vault/hermes.yml`. An empty string opts out of that stage for that user.

| Key                | dgxarley default                      | Effect                                                                                |
|--------------------|---------------------------------------|---------------------------------------------------------------------------------------|
| `working_folder`   | `Hermes_Working`                      | INBOX → Working at fetch. `""` → INBOX → Done directly.                               |
| `done_folder`      | `Hermes_Done`                         | → Done when the mail's turn completes. `""` → no moves (INBOX + `\Seen`).             |
| `failed_folder`    | `Hermes_Failed`                       | Turn failed / dispatch error / retry bound hit. `""` → done_folder.                   |
| `rejected_folder`  | `Hermes_Rejected`                     | Sender rejected (allow-list, self, automated). `""` → done_folder.                    |
| `sent_folder`      | `Sent`                                | IMAP APPEND (`\Seen`) after each successful SMTP send. `""` → SMTP only.              |
| `process_existing` | `true`                                | Process the pre-existing UNSEEN backlog on first poll (upstream PR default: `false`). |
| `quote_original`   | `hermes.email.quote_original_default` | Quote the received mail below the first successful reply to it.                       |

### Folder lifecycle

```
INBOX ──UID MOVE──▶ Hermes_Working ──on_processing_complete──▶ Hermes_Done (SUCCESS)
                                                           └─▶ Hermes_Failed (FAILURE)
                    (visible after a crash =
                     "interrupted mid-processing")
```

The Working MOVE only fires when both folders are set AND the mail has a Message-ID, so mail
is never stranded in Working. `handle_message()` only spawns the background turn and returns,
so `[PATCH-12]` moves a mail from the base hook `on_processing_complete` (SUCCESS → Done,
FAILURE → Failed), not on return. CANCELLED (interrupt/shutdown) leaves it in Working.
Mails merged into a queued follow-up while a turn runs (`absorb_reply_expected`) are finalized
together with the event that absorbed them; `on_processing_start` is overridden so the runner
fires the hooks for queued follow-ups. A fallback sweep in the poll loop moves a tracked mail
whose hook never fired to Done (WARNING with the Message-ID) once its session is idle (300 s
grace, bounded map of 500; overflow leaves the oldest in Working).

Mail no background turn owns is still finalized at once by the `[PATCH-6]` `try/finally`:
sender rejected (self, automated, not allowlisted, unauthenticated From; also the PATCH-5
pre-fetch gate) → Rejected; exception, no handler, identity/route drop → Failed; command
handled inline → Done. An empty failed/rejected folder falls back to Done.

Mail the gateway refused because the sender's session was busy or its queue full
(`run_busy.py` busy-queue cap; shared runtime `queue_full`, whose `QUEUE_FULL_REPLY` the
adapter's `send()` swallows) is not finalized: it stays in Working and is re-dispatched from
the poll loop once the session is idle (max 5 attempts, 2 h; attachment files must still
exist). At the bound (or when attachments are gone) it moves to Failed with a WARNING, or
stays in Working with a WARNING when `failed_folder` is `""` (never Done). The retry list is
in-memory, so after a restart such mail simply stays in Working.

### Move semantics

`_imap_move` prefers `UID MOVE` (RFC 6851), falls back to `UID COPY` + `UID STORE +FLAGS
\Deleted` + `UID EXPUNGE` (UIDPLUS), and finally to a global `EXPUNGE`, which expunges every
`\Deleted` mail in the folder (only legacy servers; Dovecot, Gmail, mailcow, M365, Cyrus 2.5+
support both extensions).

### dgxarley-only sections

- `[PATCH-10]`: upstream defaults `imap_security` to `tls` on every port, which breaks our
  port-143 mailboxes. The patch restores the port-derived default (993 → tls, else starttls);
  an explicit setting still wins.

## Upstream PRs

Opened against `NousResearch/hermes-agent:main` from the fork `vroomfondel/hermes-agent`, one
feature per PR so they can merge independently. All still **open** (no merge yet).

| PR                                                                  | Branch                        | Adds                                                                                                                                          |
|---------------------------------------------------------------------|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| [#28697](https://github.com/NousResearch/hermes-agent/pull/28697)   | `feat/email-sent-folder`      | `platforms.email.sent_folder`, `_imap_append_to_sent()`, APPEND in the adapter senders and `_standalone_send`                                 |
| [#28699](https://github.com/NousResearch/hermes-agent/pull/28699)   | `feat/email-process-existing` | `platforms.email.process_existing`, gating the startup pre-fill (default keeps upstream behaviour)                                            |
| [#28702](https://github.com/NousResearch/hermes-agent/pull/28702)   | `feat/email-folder-lifecycle` | `working_folder` + `done_folder`, `_ensure_folder` / `_imap_move` / `_search_message_id` / `_finalize_message`, `try/finally` around dispatch |
| [#113192](https://github.com/NousResearch/hermes-agent/pull/113192) | `feat/email-quote-original`   | `quote_original` (`[PATCH-11]`), incl. the `sender_granted` gate for pair/decline senders                                                     |

The PRs drift into `CONFLICTING`/`DIRTY` whenever upstream refactors the adapter; they are
then rebased onto `main` and pushed `--force-with-lease`.

### Fork clones

One clone per PR (not scratch worktrees): `~/hermes-fork-sent` (#28697),
`~/hermes-fork-existing` (#28699), `~/hermes-fork-folders` (#28702), `~/hermes-fork-quote`
(#113192); `~/hermes-fork` is the base. `origin` = fork, `upstream` = NousResearch. Run
tests with `env -u VIRTUAL_ENV` (dgxarley's own venv otherwise confuses `uv`):

```bash
cd ~/hermes-fork-<feature>
env -u VIRTUAL_ENV .venv/bin/python -m pytest tests/gateway/test_email.py -v
```

## Re-sync procedure

### On every `hermes.image_tag` bump

Check the live pod image first: keel (`policy: minor`, 24h poll) usually pulls a new tag
before the defaults move, and a `--tags hermes` run with the old pin rolls the pods back.

1. Fetch the new baseline and compare its blob with the one in the patch header:

   ```bash
   gh api "repos/NousResearch/hermes-agent/contents/plugins/platforms/email/adapter.py?ref=<tag>" \
     --jq '.content' | base64 -d > /tmp/adapter_new.py
   ```

   Also check `plugin.yaml` / `__init__.py` in the same directory (the mount target depends on
   the layout).
2. Byte-identical: only update the "synced to upstream tag" line in the patch header.
3. Changed: 3-way merge (`git merge-file`) of the ruff-formatted old baseline, our file and
   the ruff-formatted new baseline; re-apply conflicting `[PATCH-N]` sections by hand. Record
   what moved in the patch header.
4. Verify: `ruff format --check`, `ast.parse`, pyflakes, diff vs the new baseline shows only
   `[PATCH-N]` sections. The patch must add no non-stdlib import beyond upstream's own.
5. Build and push `xomoxcc/hermes-agent-tools:<tag>` with `repo_scripts/build-hermes-image.sh` before the
   rollout: the pods run `hermes.image`, so a tag missing there ends in ImagePullBackOff.
6. Rollout happens with the next `--tags hermes` run (`checksum/email-patch` rolls the pod).

The same bump also re-checks the contracts listed above `hermes.image_tag` (the former
`hermes_health_patch.py` was retired 2026-10-11, see below).

### When an upstream PR merges

1. Bump `hermes.image_tag` to a release containing the merge.
2. Drop the corresponding `[PATCH-N]` section(s) and adapt the `config.yaml` keys if the
   merged shape differs.
3. Once every PR is merged and `[PATCH-10]` is no longer needed: drop the
   `hermes-email-patch` ConfigMap task, the subPath mount, the `checksum/email-patch`
   annotation and the patch file.

### Open watch item

- 2026-10-10: re-synced to v0.21.6 (adapter.py blob 5fb7141781, 60267 B). Upstream now
  authorizes BEFORE the RFC822 fetch (`81706c8b30`, bounded header preflight +
  `_mark_uid_consumed`), so a sender rejected there never reaches `_dispatch_message` and the
  [PATCH-6] finalize. [PATCH-5] gained an INBOX→Done MOVE inside `_mark_uid_consumed` to keep
  rejected mail out of INBOX. Sender authentication (`4f39bd4f35`) now fails CLOSED for every
  sender when `authserv_id` is unset and `require_authenticated_sender` is true (new env
  `EMAIL_AUTHSERV_ID`, warned once per account at connect); our default
  `require_authenticated_sender_default: false` is unaffected, a per-user `true` now also needs
  `authserv_id`. `c13ea774e6` (version_info) taken along. PRs #28697, #28699, #28702 and
  #113192 still open, no maintainer activity (`gh pr view` 2026-10-10).
- 2026-10-11: no change to the email baseline. Deployed tag v0.21.6 is a plain semver tag
  (annotated tag on `818c13be1d`, published 2026-10-08, no v2026.x date alias; upstream moved
  to a stable release pipeline, v0.21.7 only exists as rc tags so far). adapter.py at v0.21.6
  is blob 5fb7141781 (60267 B), identical to the blob named in the patch header. `c13ea774e6`,
  the six 2026-09-27 fix(email) commits, `9bcbe7b5df`, `33c7018054`, `81706c8b30` and
  `4f39bd4f35` are all ancestors of v0.21.6. `main` adapter.py is blob d983fd81c7 (60105 B),
  differing from the tag only by three ruff lint commits (`d76cce4f11`, `aff64c3eeb`,
  `2ff58849f4`, 2026-10-08/09). PRs #28697, #28699, #28702 and #113192 are open, rebased onto
  main `02c9603730` on 2026-10-10, now mergeable (state blocked, awaiting review); last
  maintainer comment remains teknium1 2026-06-15 on the first three, none on #113192. The
  dashboard container now also carries `API_SERVER_KEY` (365d026) so the upstream Bearer probe
  (#76051, `c061068b26`) can authenticate. Verified live 2026-10-11 on v0.21.6 (Bearer with that
  key: `/v1/models` and `/health/detailed` 200, 0 "rejected invalid API key"), after `hermes_env.j2`
  also started writing `API_SERVER_KEY` into `/opt/data/.env` (a stale per-user value there had
  overridden the container env). `hermes_health_patch.py` and the venv-probe pod that fed its
  mounts are retired.
- 2026-10-12: upstream released v0.21.7 (2026-10-12, 777 commits over v0.21.6). Its adapter.py is blob d983fd81c7 (identical to main), differing from the synced v0.21.6 base 5fb7141781 only by the three ruff lint commits (`d76cce4f11`, `aff64c3eeb`, `2ff58849f4`); no functional email change, so no re-sync is needed until `hermes.image_tag` moves (deployed and pinned tag is still v0.21.6). No upstream change to the dashboard gateway-health probe or `API_SERVER_KEY` handling since 10-11. PRs #28697, #28699, #28702 and #113192 are still open with no maintainer activity since 2026-10-10 (heads unchanged); upstream main has advanced to `7318e666c2` since the 10-10 rebase onto `02c9603730`, #28699 reports MERGEABLE, the other three mergeability UNKNOWN.
- 2026-10-12 (bump): `hermes.image_tag` → v0.21.7, patch re-synced to blob d983fd81c7 (60105 B). 3-way merge had two trivial conflicts (`_sender_accepted` docstring, `_send_email_with_attachments(final=)`); our [PATCH-N] sections took the same lint (builtin generics, unquoted annotations, `# noqa: BLE001` dropped), so the diff vs baseline is unchanged in shape. Upstream email tests on v0.21.7 with the patch: same 7 expected divergences as on v0.21.6 (process_existing default, [PATCH-10], `final=` kwarg), unpatched baseline 101/101. Image contracts unchanged (v0.21.6..v0.21.7 touches dashboard/gateway only with lint; `89963452ee` makes TERMINAL_LOCAL_PERSISTENT default true, matching prior real behaviour). PRs rebased onto upstream/main `f594424e58` without conflicts (backups `backup/pre-rebase-2026-10-12-<name>`), RUF100/UP006/UP037 fixups folded into the introducing commits. The blocking `scripts.code_health` ratchet (BLE001 ignores `# noqa`) was cleared: IMAP handlers narrowed to `(imaplib.IMAP4.error, OSError)`, the two best-effort boundaries (`_imap_append_to_sent`, `_finalize_message`) keep a catch-all that logs `exc_info=True`, `_ensure_folder` reads `imap.create(name)[0]` (MagicMock-backed upstream connect tests), the #28702 lifecycle tests moved to `tests/gateway/test_email_folders.py` (`test_email.py` is back to upstream byte-for-byte). Heads existing 68c3bd0f99 / sent f626f877dd / folders d3dfa7d948 / quote e85287cc83: ruff clean, code_health 0 blocking, email tests 108/117/131/137 green; pushed `--force-with-lease` 2026-10-12, all four MERGEABLE (BLOCKED = awaiting review). The local patch keeps its older, simpler [PATCH-3] excepts (not subject to code_health).
- 2026-10-12 (image pin, temporary): the git tag v0.21.7 was out before its image; `nousresearch/hermes-agent:v0.21.7` did not exist on Docker Hub yet (ImagePullBackOff). As a one-off exception `hermes.image_tag` pins `rc.15-v0.21.7` (git tag on the same commit `71d34bad10` as `v0.21.7`, so the patch baseline is identical). Switch back to `v0.21.7` once that image is published.
- 2026-10-14 (bump): `hermes.image_tag` → `v0.22.0` (git tag on `e06df9c2ea`, published 2026-10-14; Docker Hub `v0.22.0` = `latest` = `stable` = `rc.3-v0.22.0`), which also ends the `rc.15-v0.21.7` exception (a plain `v0.21.7` image never appeared). `plugins/platforms/email/` is unchanged v0.21.7..v0.22.0 (adapter.py still blob d983fd81c7, 60105 B), so only the header tag line moved. Upstream email tests on v0.22.0 with the patch give the same 6 expected divergences as on v0.21.7 under the same harness (unpatched baseline 71/71 on both tags). Image contracts unchanged: no commit in the range touches `GATEWAY_HEALTH_URL`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `API_SERVER_KEY`, `HERMES_ORIG_CWD`, `HERMES_GATEWAY_LOCK_DIR`, `/health/detailed` or the dashboard flags; the `TERMINAL_CWD` hits are named-profile resume fixes (`21a9a1f0ec`, `b23600860f`) and tests; `docker/`/`Dockerfile` untouched; `web_server.py` only adds desktop-backend boot hooks; dependency changes are limited to dropping the `langfuse` extra and the uv `exclude-newer` block (ruamel.yaml still pinned). PRs #28697, #28699, #28702 and #113192 still open with heads unchanged since 10-12.
- 2026-10-23 (bump): `hermes.image_tag` → `v0.22.4` (published 2026-10-21; Docker Hub `v0.22.4` = `latest` = `stable`). Live deployments were still on `rc.15-v0.21.7` and scaled to 0, so v0.22.0 was never rolled out and keel had not drifted. adapter.py v0.22.0..v0.22.4: blob d983fd81c7 → 49abaf5f6a (60105 → 61613 B); the directory gained `gateway_env.py` (`__init__.py`/`plugin.yaml` unchanged; only adapter.py is subPath-mounted, so the relative `from . import gateway_env` resolves against the image). Upstream changes are confined to imports, `serial_receive_loop = True` on `EmailAdapter` and `register()` (send-target parser, `StandaloneSendPolicy`, dashboard metadata, `platform_hint`, `env_overrides`, and `allowed_users_env`/`allow_all_env` moved into `**gateway_env.AUTHZ`, which adds `allowlist_suppresses_pairing: True`). 3-way merge without conflicts; the patch delta (diff vs baseline) is byte-identical before and after (693 lines), and no non-stdlib import was added. `serial_receive_loop` (`de526521ab`) only lets `handle_message()` return once a busy-burst input is held; it already returned after spawning a background task, so Working→Done keeps its meaning ("handed to the gateway"). `allowlist_suppresses_pairing` sends fewer pair replies; the adapter-side `sender_granted` computation is unchanged, so the [PATCH-11] gate is unaffected. Upstream email tests on v0.22.4 (py3.14 venv): unpatched 71/71, patched the same 6 expected divergences as the old patch on v0.22.0 (identical test IDs). Image contracts: `GATEWAY_HEALTH_URL`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `HERMES_ORIG_CWD`, `/health/detailed` and the dashboard flags have identical occurrences on both tags; the `API_SERVER_KEY`/`TERMINAL_CWD` deltas are a docstring and CLI/desktop refactors; the `HERMES_GATEWAY_LOCK_DIR` delta is Electron desktop code only. `Dockerfile` (`--cache` for the uv seed) and `docker/entrypoint-dispatch.sh` (`S6_LOGGING` only with a TTY; our pods set none) are harmless. PRs #28697, #28699, #28702 and #113192 still open (heads updated 2026-10-16, mergeability UNKNOWN).
- 2026-10-23 (PR rebase): all four PR branches rebased onto upstream/main `8edc5ea255` without conflicts (backups `backup/pre-rebase-2026-10-23-<name>`), pushed `--force-with-lease`. Heads sent 4872631987 / existing 1d9e4a889e / folders 539f7de229 / quote e064c73d5f: ruff 0.15.22 clean, `scripts/check --only health` 0 blocking, email tests 87/78/101/107 green. All four MERGEABLE (BLOCKED = awaiting review).
- 2026-11-06 (bump): `hermes.image_tag` → `v0.22.7` (published 2026-11-03; on Docker Hub). `plugins/platforms/email/` is unchanged v0.22.4..v0.22.7 (adapter.py still blob 49abaf5f6a, 61613 B), so only the header tag line moved. All base-class methods the patch calls still exist; `base.py` changes are Docker sandbox and media paths. Image contracts: `GATEWAY_HEALTH_URL`, `HERMES_ORIG_CWD`, `/health/detailed` and the `"notify"` marker have identical occurrence counts, api_server still routes `/health` + `/health/detailed`. `plugins/dashboard_auth/basic` now ignores a signing secret containing `$(`, a backtick or `openssl rand` (per-process key instead); our derived sha512 hex contains none, and decoding is unchanged. `Dockerfile`: Debian trixie base, `tmux`, extras `fal` + `documents`, webapp build stage; `stage2-hook.sh` skips the config migration only with `HERMES_CONFIG_BACKEND=remote`, which we do not set. Upstream email tests not re-run (baseline blob identical). Live state via context `ht@kikube-dgx`: all `hermes-agent-*` Deployments still on `rc.15-v0.21.7` and scaled to 0, no pods, so keel has not drifted. PRs #28697, #28699, #28702 and #113192 still open (mergeability UNKNOWN on 2026-11-04).
- 2026-11-06 (bump): `hermes.image_tag` → `v0.23.0` (published 2026-11-05; on Docker Hub for amd64 + arm64), superseding the v0.22.7 pin before it was rolled out. `plugins/platforms/email/` is unchanged v0.22.7..v0.23.0 (adapter.py still blob 49abaf5f6a, 61613 B), so only the header tag line moved. The base-class methods the patch calls still exist; `base.py` only adds `configured_bot_user` to `build_source`. The `"notify"` delta (31 → 36 outside tests) is the unrelated `wake` value in the new `tools/bot_mode_dm*.py`; the stamp in `gateway/platforms/base.py` is unchanged, so [PATCH-11] is unaffected. Image contracts: `GATEWAY_HEALTH_URL`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `API_SERVER_KEY`, `HERMES_ORIG_CWD`, `TERMINAL_CWD`, `HERMES_GATEWAY_LOCK_DIR` and `/health/detailed` have identical occurrence counts. s6: per-profile gateway slots moved from `/run/service` to `/run/hermes-service` under the new `profile-gateways` service (`s6-svscan` as hermes); `015-supervise-perms` narrows to `root:hermes`, `02-reconcile-profiles` now hard-fails on its `chown`. Read against our pods (hermes + hermes-gateway start as root with `HERMES_UID` remap, no capability drop): no blocker. The dashboard container skips the reconcile, `gateway run` still redirects to slot `gateway-default` (one gateway; the adapter subPath mount applies in the same container), the slot run script is byte-identical and skips `s6-setuidgid` when non-root. Not verified by a boot: whether `profile-gateways` (depends on `base` only) starts after cont-init; a longrun should restart until the scandir exists. Release notes: the ten `browser_*` tools and agent-browser are gone (`browser_exec` only), user skills/prompts on `/opt/data` naming them must move; Word/PowerPoint/Excel skills merged into `microsoft-office`. Upstream email tests not re-run (baseline blob identical). Live state unchanged: `rc.15-v0.21.7`, scaled to 0, so this is the first v0.22+ rollout.
- 2026-11-10: upstream released v0.23.1 (published 2026-11-10, ~618 PRs over v0.23.0; Docker Hub `v0.23.1` on amd64 + arm64). `plugins/platforms/email/` has no commits since v0.23.0: adapter.py is blob 49abaf5f6a (61613 B) at v0.23.0, v0.23.1 and main, identical to the patch header, so the v0.23.1 bump only moves the header tag line (bump in progress in the working tree at audit time, see the 11-10 bump bullet below). Image contracts: `API_SERVER_KEY` and `/health/detailed` (22 occurrences in `api_server.py`) and `GATEWAY_HEALTH_URL` (1 in `web_server.py`) are unchanged, `docker/` has no commits in the range; the npm to pnpm switch in `Dockerfile` and `node-deps` does not touch the runtime pods (the prebuilt TUI bundle is used via `HERMES_TUI_DIR`). Live state at audit time: `hermes.image_tag` v0.23.0 is rolled out on all four `hermes-agent-*` Deployments (context `ht@kikube-dgx`); only `hermes-agent-ht` runs (1 replica), the other three are scaled to 0 on purpose, the v0.23.0 s6 `profile-gateways` boot-order caveat from 11-06 is still unverified against the `ht` pod logs. PRs #28697, #28699, #28702 and #113192 still open with heads unchanged since the 10-23 rebase (4872631987 / 1d9e4a889e / 539f7de229 / e064c73d5f); #28699 is MERGEABLE (BLOCKED, awaiting review), the other three UNKNOWN. No maintainer comment or review since 2026-10-12; the only new activity is an external "can this be merged" comment on #28699 (2026-11-10).


## Operational notes

- `imap.create()` runs on every connect; "already exists" returns `NO` and is swallowed.
- Sent-folder APPEND failures are logged as warnings and swallowed; they never turn into a
  failed SMTP send.
- A mail stuck in `Hermes_Working` means the gateway process died before the `finally` ran.
- 2026-11-10 (bump): `hermes.image_tag` → `v0.23.1` (published 2026-11-09, plugin-catalog cap fix; on Docker Hub for amd64 + arm64). `plugins/platforms/email/` and `docker/` are unchanged v0.23.0..v0.23.1 (adapter.py still blob 49abaf5f6a, 61613 B), so only the header tag line moved. Every name the patched adapter imports still exists at v0.23.1 (`base`, `helpers`, `event`, `config`, `utils`, `_shared`, `send_targets`, `agent.async_utils`, `agent.i18n`). `base.py` only moves helpers out (`_looks_like_image`, inline-flag padding) and renames `absorb_reply_expected` → `absorb_turn_input`; the `"notify"` stamp is unchanged, so [PATCH-11] is unaffected. `web_server.py`: `GATEWAY_HEALTH_URL`, `should_require_auth` and `_is_accepted_host` counts unchanged; new gateway-connections and webapp-relay routers, `start_server` now wraps install prompts. Not verified by a boot; live state still scaled to 0.
- 2026-11-23 (bump): `hermes.image_tag` → `v0.23.3`. adapter.py v0.23.1..v0.23.3: blob 49abaf5f6a → 141c903a3c (61613 → 63089 B); `__init__.py`/`plugin.yaml` unchanged. Upstream changes: `_extract_email_address` accepts only one round-tripping `local@domain` (`getaddresses` check, `_SINGLE_ADDR_SPEC_RE` for the bracketed fallback), sender/domain/allowlist folding is ASCII-only (`_ASCII_LOWER`, U+212A KELVIN SIGN), sender addresses in INFO/WARNING logs go through `hash_for_log` (plain address + subject moved to DEBUG), `_standalone_send` imports `_error` from `gateway.outbound.send`. 3-way merge: 7 conflicts (imports, `_sender_accepted` self-check, the three log lines inside [PATCH-6]/[PATCH-11] code), resolved by taking our side and porting the upstream line; the patch delta vs baseline is unchanged apart from those upstream lines. black/ast clean, pyflakes only reports the upstream-unused `typing` imports. Base-class names the patch relies on (`on_processing_start/complete`, `absorb_turn_input`, `_gateway_accepted`, `_pending_messages`, `_active_sessions`, `_shared_runtime_owns_input`, `_event_session_key`, `ProcessingOutcome`, `session_ingress.QUEUE_FULL_REPLY`) still exist. Image contracts (`GATEWAY_HEALTH_URL`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `API_SERVER_KEY`, `/health/detailed`, `TERMINAL_CWD`, `HERMES_GATEWAY_LOCK_DIR`, `HERMES_ORIG_CWD`) have identical counts in `web_server.py`/`api_server.py`. `Dockerfile` drops the world-write bit on uv cache locks; `stage2-hook.sh` seeds `.env` and `auth.json` under umask 077 and makes two chmods best-effort. Upstream email tests not re-run.
- 2026-11-26 (bump): `hermes.image_tag` → `v0.23.4` (on Docker Hub as `nousresearch/hermes-agent:v0.23.4`). `plugins/platforms/email/` is unchanged v0.23.3..v0.23.4 (adapter.py still blob 141c903a3c, 63089 B), so only the header tag line moved. Of the modules the patch imports only `hermes_cli/gateway.py` changed (profile-name regex moved to `hermes_constants.PROFILE_ID_RE`; `get_env_value` untouched). Base-class names the patch relies on have identical counts in `base.py` (file unchanged). Image contracts (`GATEWAY_HEALTH_URL`, `API_SERVER_KEY`, `/health/detailed`, `should_require_auth`, `_is_accepted_host`) have identical counts in `web_server.py`/`api_server.py`; `_is_accepted_host` gains a `loopback_companion` argument that is only set for the gateway's Webapp listener, not for our `0.0.0.0` dashboard bind. `gateway/run.py` now loads the dotenv via `load_launch_home_dotenv`, which only differs for a home a plugin runs "elsewhere" (none in our pods). `docker/`, `Dockerfile`, `pyproject.toml` and `plugins/dashboard_auth/` unchanged. Upstream email tests not re-run (baseline blob identical). Not verified by a boot.
- 2026-11-30 (bump): `hermes.image_tag` → `v0.23.5` (published 2026-11-28; Docker Hub `nousresearch/hermes-agent:v0.23.5` on amd64 + arm64). `plugins/platforms/email/` is unchanged v0.23.4..v0.23.5 (adapter.py still blob 141c903a3c, 63089 B), so only the header tag line moved. Of the modules the patch imports, `gateway/platforms/event.py` only adds `TURN_ORIGINS` / `set_turn_origin` / `turn_origin` / `clear_turn_origin`, `gateway/config.py` adds a per-channel `idle_compact_after_seconds` and the runtime-only `GatewayConfig.loaded_from_home`, `hermes_cli/gateway.py` changes do not touch `get_env_value`; `base.py`, `helpers.py`, `_shared`, `send_targets.py` unchanged. Image contracts (`GATEWAY_HEALTH_URL`, `API_SERVER_KEY`, `/health/detailed`, `should_require_auth`, `_is_accepted_host`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `HERMES_ORIG_CWD`) have identical counts in `web_server.py`/`api_server.py`/`plugins/dashboard_auth`/`docker`. `docker/stage2-hook.sh` gains a bounded (300 s) foreground `hermes_cli.default_plugins ensure` pass before services start (skipped only with `HERMES_CONFIG_BACKEND=remote`, failures only warn); it installs the catalog's `default: true` plugins into each home and records them under `_default_plugins_installed` in config.yaml. `Dockerfile`, `pyproject.toml` and `plugins/dashboard_auth/` unchanged. Upstream email tests not re-run (baseline blob identical).
- 2026-11-30 (recheck): no email change upstream. v0.23.5 (published 2026-11-28, `Latest`) and main (`254349e445`, 2026-11-30) both carry adapter.py blob 141c903a3c (63089 B), identical to the patch header; the last upstream commits to `plugins/platforms/email/` are 2026-11-14 (ASCII-fold and single-mailbox sender fixes, already in the synced baseline) and `f8acc26834` (2026-11-16, outbound send move). Live (`ht@kikube-dgx`, ns `hermes`): all six Deployments run `xomoxcc/hermes-agent-tools:v0.23.5`; `ht`, `jst` and `mvt` run 1 replica (3/3, 0 restarts), `ch`, `ml`, `og` are scaled to 0 on purpose. At audit time PRs #28697 (4872631987), #28699 (1d9e4a889e) and #113192 (e064c73d5f) were open with heads unchanged since 2026-10-23, and #28702 had moved to `a1952347b5` (2026-11-12, Working -> Done now in `on_processing_complete`, the upstream-PR counterpart of `[PATCH-12]`) and was DIRTY. Later the same day #28702, #28697 and #113192 were rebased onto NousResearch main and force-pushed to the fork: #28702 `a1952347b5` -> `eaffdc1011` (4 conflict hunks in adapter.py, `pytest tests/gateway/test_email*.py` 151 passed), #28697 `4872631987` -> `04fe985f8b` (1 import hunk; the APPEND hooks upstream's new `_smtp_send` plus `_standalone_send`; 95 passed), #113192 `e064c73d5f` -> `0cb96777e9` (5 hunks; quote stays gated on `metadata["notify"]`; 148 passed, one Mattermost case not runnable without aiohttp, same on unmodified main); #28699 (`1d9e4a889e`) was untouched and still merges cleanly. GitHub shows all four MERGEABLE. The PR bodies of #28697 (config.yaml `sent_folder`, no env var; hook is `_smtp_send`), #28702 (test count) and #113192 (test counts) were corrected the same day. No live IMAP/SMTP run was done for the rebased branches. No maintainer comment or review since 2026-06-15 (teknium1); the only newer comment is an external "can this be merged" on #28699 (2026-11-10). No upstream commit implements folder moves, Sent APPEND, process_existing or quote_original.
- 2026-11-30 (recheck, addendum): #28699 was rebased onto NousResearch main as well and force-pushed to the fork, head 1d9e4a889e -> 53eff4184c (no conflicts, no adaptation, `pytest tests/gateway/test_email*.py` 86 passed, ruff clean, PR body still accurate). All four PRs now sit on current main and show MERGEABLE; no live IMAP run for any of them.
- 2026-12-03 (bump): `hermes.image_tag` → `v0.23.6` (published 2026-12-02; Docker Hub `nousresearch/hermes-agent:v0.23.6` on amd64 + arm64). `plugins/platforms/email/` is unchanged v0.23.5..v0.23.6 (adapter.py still blob 141c903a3c), so only the header tag line moved. Every symbol the patch imports still exists (`base.py`, `helpers.py`, `event.py`, `config.py`, `send_targets.py`, `outbound/send.py` re-export of `_error`, `session_ingress.QUEUE_FULL_REPLY`, `hermes_cli/gateway.py`, `version_info.py` changed but not in what the patch uses), and the signatures of every overridden or called `BasePlatformAdapter` method are identical. Upstream email tests (`tests/gateway/test_email*.py`, unchanged between the tags) with the patched adapter on v0.23.6: 73 passed, 6 failed, the same 6 as on v0.23.5. All 6 are intended divergences: with `working_folder`/`done_folder` empty and `process_existing: false` (upstream behaviour) only `test_unknown_mode_falls_back_to_secure_default` stays red, which asserts the `tls`-everywhere default that `[PATCH-10]` replaces. The other five: `test_only_a_missing_auth_results_header_warns_with_the_opt_out_hint` (the Done MOVE logs an error against the test fence), `test_poison_message_skipped_once_without_escalation` (its mocked `_parse_fetched_message` returns no `message_id` key, which `[PATCH-5]` reads; the real parser always sets it) and the three `TestReconnectSeenUidsRestore` cases (assume mark-all-seen on connect, `process_existing: true` skips that). Image side: `Dockerfile` now installs the new `matrix-e2ee` extra next to `matrix` (E2EE deps stay baked in); `plugins/dashboard_auth` adds a JWKS fetch backoff and validates the BasicAuth password hash at load (affects only the hashed-password form, we pass a plaintext password); `GATEWAY_HEALTH_URL`, `API_SERVER_KEY`, `/health/detailed`, `should_require_auth`, `_is_accepted_host`, `HERMES_ORIG_CWD` counts unchanged.
- 2026-12-08 (re-sync, tag pin not yet moved): patch re-synced to upstream `v1.0.0` (adapter.py blob b8f26ae456, 63204 B, was 141c903a3c at v0.23.6). The only upstream change in `plugins/platforms/email/` is a `# noqa: S323` trailing comment on `ssl._create_unverified_context()` (taken, black-wrapped); `gateway_env.py`, `plugin.yaml`, `__init__.py` unchanged. None of #28697/#28699/#28702/#113192 or `[PATCH-10]` is upstream, so no section dropped. Checked at v1.0.0: `absorb_reply_expected` still exists and is called by `absorb_turn_input`, `on_processing_start/complete`, `_gateway_accepted`, `session_ingress.QUEUE_FULL_REPLY`, and the `"notify"` stamp (`_mark_notify_metadata`, `session_ingress.py`) are intact. Upstream email tests at v1.0.0: unpatched 79/79, patched 73 passed + the same 6 expected divergences as on v0.23.6.
- 2026-12-11 (bump): `hermes.image_tag` → `v1.0.2` (published 2026-12-11; Docker Hub `nousresearch/hermes-agent:v1.0.2`). v1.0.1 rolls up ~311 PRs since v1.0.0, v1.0.2 adds the desktop builds. `plugins/platforms/email/` is unchanged v1.0.0..v1.0.2 (adapter.py still blob b8f26ae456), so only the header tag line moved. Of the modules the patch imports: `base.py` keys text batches by sender too (`TextBatchKey`, `shared_sender_suffix`; the patch overrides none of the batch methods) and rewrites `_wire_plugin_handlers` (still accepts `None` as native), `event.py` ANDs `allow_gateway_control` in `absorb_turn_input`/merge (`absorb_reply_expected` unchanged), `_shared.py` adds `check_bridged_env` to `yaml_env_setter` (raises only on NUL or `=` in a name); `get_scoped_secret`, `coerce_port`, `decode_json_list_literal`, `send_error`, `hash_for_log`, `session_ingress.QUEUE_FULL_REPLY`, `outbound/send._error` still exist. Upstream email tests (unchanged between the tags) on v1.0.2: unpatched 79/79, patched 73 passed + the same 6 expected divergences. Image side: `Dockerfile` drops `/opt/data/.local/bin` from `ENV PATH`; `main-wrapper.sh`, `s6-rc.d/dashboard/run` and `stage2-hook.sh` now run as root with a system-only PATH and re-insert `/opt/data/.local/bin` after the venv bin only after the drop to hermes, so pip-wrapper binaries still resolve in the dashboard and gateway processes (our appended `/opt/data/.micromamba/bin` is kept), but not in a root `kubectl exec` shell. `entrypoint-dispatch.sh` unchanged. `GATEWAY_HEALTH_URL`, `API_SERVER_KEY`, `/health/detailed`, `should_require_auth`, `_is_accepted_host`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `HERMES_ORIG_CWD`, `TERMINAL_CWD`, `HERMES_GATEWAY_LOCK_DIR` have identical counts; `api_server` now requires the API key bearer for `X-Hermes-Session-Key` (we send none); the session token is no longer injected into the SPA (`private_launch` only applies to unauthenticated binds, ours requires auth); `dashboard.sessions: legacy` is still honoured (`web_server_session_relay.sessions_mode`). Not verified by a boot.
- 2026-12-14 (bump): `hermes.image_tag` → `v1.0.4` (Docker Hub `nousresearch/hermes-agent:v1.0.4`). `plugins/platforms/email/` is unchanged v1.0.2..v1.0.4 (adapter.py still blob b8f26ae456, `__init__.py`/`plugin.yaml`/`gateway_env.py` identical), so only the header tag line moved. Gateway side: in-band follow-up turns now resolve their hook event through `_follow_up_turn_event` (optional adapter classmethod `claim_follow_up_event`, which the patch does not define, so a queued follow-up's hooks still see its own pending event); an event-less carry-over follow-up (late /steer, interrupt text) now fires `on_processing_start/complete` too, with a fresh `MessageEvent` without `message_id`, which [PATCH-12] skips (`not entries`). New `_rotate_durable_active_turn` may requeue a private-reply follow-up via `_requeue_at_depth_cap` without firing hooks (the sweep covers such mail). `event.py` only adds defaulted fields (`voice_*`, `_reply_private`, `_no_restart_resume`, `_admission_raw`) and `forget_pending_stt`, so `_EmailMessageEvent` is unaffected; `absorb_reply_expected`, `_peek_session_state`, `_is_session_running`, `queued_events`, `QUEUE_FULL_REPLY`, `_event_session_key`, `_run_processing_hook` still exist. `base.py` routes the ledgered final through `send_ledgered_final` (the `"notify"` stamp is untouched). Upstream email tests (unchanged between the tags) on v1.0.4: unpatched 79/79, patched 73 passed + the same 6 expected divergences. Image side: `docker/` and `Dockerfile` unchanged, `pyproject.toml` only bumps `av` to 18.1.1; `tools/file_tools.py` moved to `tools/builtin/files/tool.py`, `TERMINAL_CWD` is read through `agent/runtime_cwd.py`; `gateway/status.py` lock probe opens `r+` (no file creation), Windows-only init change; `web_server.py` drops the warm-pool `/api/pool/claim` route. Not verified by a boot.
- 2026-12-16 (bump): `hermes.image_tag` → `v1.0.5` (published 2026-12-16; Docker Hub `nousresearch/hermes-agent:v1.0.5`). `plugins/platforms/email/` is unchanged v1.0.4..v1.0.5 (adapter.py still blob b8f26ae456, the other files identical), so only the header tag line moved. `gateway/platforms/*.py` has no change at all; `utils/` only gains modules (`is_truthy_value` still exported). Upstream email tests (unchanged between the tags) on v1.0.5: unpatched 79/79, patched 73 passed + the same 6 expected divergences, identical test IDs on v1.0.4. Gateway side: a non-mapping `extra` is now tolerated on the legacy `gateway.json` side of the platform merge only (our config.yaml `extra` is a mapping), and `run_platform_reconcile.py` takes its config/.env baseline before the boot reads the config, so an edit landing during boot restarts the platform adapter. Image side: `Dockerfile`, `docker/`, `plugins/dashboard_auth` unchanged, `pyproject.toml` only adds the `hermes_secret_port` package; occurrence counts of `GATEWAY_HEALTH_URL`, `API_SERVER_KEY`, `/health/detailed`, `should_require_auth`, `_is_accepted_host`, `HERMES_DASHBOARD_BASIC_AUTH_*`, `HERMES_ORIG_CWD`, `TERMINAL_CWD`, `HERMES_GATEWAY_LOCK_DIR` and `sessions_mode` are identical. Rolled out 2026-12-16 from v1.0.2 (v1.0.4 was never deployed): gateways running, IMAP/SMTP connection tests passed for both email users, dashboard probe of the gateway `/health` 200; no mail round trip tested.
- 2026-12-19 (bump): `hermes.image_tag` → `v1.0.7` (published 2026-12-18; Docker Hub `nousresearch/hermes-agent:v1.0.7`; v1.0.6 in between was never deployed). The bump picks up Node 26.15.1 in the base image (v1.0.5 and v1.0.6 pin 26.12.1 in `pm/lock.json`; CVE-2026-143945). `plugins/platforms/email/` is unchanged v1.0.5..v1.0.7 (adapter.py still blob b8f26ae456, 63204 B; `__init__.py`, `plugin.yaml`, `gateway_env.py` identical, no commits in the path), so only the header tag line moved. Upstream email tests (`tests/gateway/test_email*.py`) on v1.0.7: unpatched 79/79, patched 73 passed + the same 6 expected divergences, identical test IDs on v1.0.5. Gateway side: `base.py` only changes MEDIA tag detection and Docker media staging (`stage_docker_media`, `staging_failed`), the `"notify"` stamp and `on_processing_start/complete` are untouched; `event.py` only adds fields with defaults (`_goal_round`, `_restored_native_input`, `_loop_session_id`); `helpers.py` unchanged; the base-class symbols the patch uses (`absorb_reply_expected`, `absorb_turn_input`, `_gateway_accepted`, `QUEUE_FULL_REPLY`, `ProcessingOutcome` and others) have identical or +1 occurrence counts. Image side: `docker/` unchanged; `Dockerfile` now builds with `pm.build_env --all-extras --record-selection` instead of the hand-picked extras list (only `kittentts` excluded) and installs `libportaudio2`; `plugins/dashboard_auth` adds `issuer_id` and an https/loopback check of the `revocation_endpoint` (OIDC only, we use BasicAuth); `pyproject.toml` sets `version` to 1.0.6. Occurrence counts of `should_require_auth`, `_is_accepted_host`, `HERMES_ORIG_CWD`, `HERMES_GATEWAY_LOCK_DIR` and `sessions_mode` are identical; `GATEWAY_HEALTH_URL`, `API_SERVER_KEY` and `/health/detailed` grow by +1/+1/+4 (tests only), `HERMES_DASHBOARD_BASIC_AUTH_*` drops by 3 (docs only), `TERMINAL_CWD` 603 → 609 (not checked in detail). `scripts/hermes/Dockerfile`: the micromamba 2.10.0-0 checksum pins moved because upstream regenerated the release assets on 2026-12-18 (mamba-org/micromamba-releases #114/#115/#116). Rolled out 2026-12-19 from v1.0.5: gateways running, IMAP/SMTP connection tests passed for both email users, gateway `/health` 200 in all three pods, `node --version` v26.15.1; no mail round trip tested.
