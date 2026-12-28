<!-- short: nousresearch/hermes-agent + OCR/PDF/document/mail CLI tools and rootless pip/micromamba. amd64+arm64 -->

# hermes-agent-tools

**[`nousresearch/hermes-agent`](https://hub.docker.com/r/nousresearch/hermes-agent) with the command-line tools
the agent keeps reaching for already installed**, plus a way to add more packages **without root**.

The upstream image runs the agent's `terminal` and `execute_code` tools as the unprivileged `hermes` user (no
`sudo`), and the root filesystem resets on every restart. When the agent needs `tesseract` to OCR a scanned PDF,
`apt-get install` fails on the dpkg lock, and it falls back to slow vision-model calls page by page. This image
bakes in the usual tools and gives the agent a rootless install path that survives restarts.

- **Source / build script**: [github.com/vroomfondel/dgxarley](https://github.com/vroomfondel/dgxarley)
  (see [`scripts/hermes/`](https://github.com/vroomfondel/dgxarley/tree/main/scripts/hermes) and
  [`repo_scripts/build-hermes-image.sh`](https://github.com/vroomfondel/dgxarley/blob/main/repo_scripts/build-hermes-image.sh))
- **Platforms**: `linux/amd64`, `linux/arm64` (multi-arch manifest)
- **License**: the upstream licenses of `nousresearch/hermes-agent`, the Debian packages, micromamba and himalaya

## What's inside

On top of the unchanged upstream image (same `ENTRYPOINT`, s6-overlay, UID remap via `HERMES_UID`/`HERMES_GID`):

- **OCR**: `tesseract-ocr` with `deu`, `eng`, `osd`; `ocrmypdf`, `unpaper`, `pngquant`
- **PDF**: `poppler-utils` (`pdftotext`, `pdftoppm`, `pdfimages`, ...), `qpdf`, `ghostscript`
- **Images / documents**: `imagemagick`, `pandoc`
- **Misc**: `jq`, `file`, `zip`/`unzip`, `p7zip-full` (`ffmpeg` already ships upstream)
- **Mail**: [`himalaya`](https://github.com/pimalaya/himalaya) **1.2.0** (pinned, sha256-checked) for the upstream
  bundled skill `email/himalaya`, plus `msmtp` as its sendmail backend
- **`micromamba`** (pinned release, sha256-checked) for further CLI tools from conda-forge
- **`pip`** for further Python packages, importable from the agent's own Python

## Installing more at runtime (no root)

Everything lands on the persistent `HERMES_HOME` volume (`/opt/data`), so it survives pod restarts and stays per
user.

```sh
micromamba install -y -c conda-forge exiftool   # CLI tools -> /opt/data/.micromamba, already on PATH
pip install some-package                        # Python   -> /opt/data/.local/pip/python3.X
```

- `pip` is a small wrapper around the `uv` that ships in the base image (`uv pip install --target`). A `.pth` hook
  appends the target to `sys.path` of the Hermes venv, so packages are importable in `execute_code` right away.
  Console scripts are linked into `/opt/data/.local/bin`, which is on `PATH`.
- Packages that Hermes itself ships keep their version: the install runs against a constraints file frozen at build
  time and fails with a resolver error on a conflict instead of shadowing Hermes' own dependencies. The target is
  appended **after** the venv's site-packages for the same reason.
- `pip list`, `freeze`, `show` and `uninstall` work; `--user`, `-y` and similar pip-only flags are ignored.
  `python -m pip` is not available, use `pip`.
- The target directory contains the Python minor version, so a base image with a newer Python starts with a clean
  one instead of loading incompatible wheels.
- `apt-get`/`apt install`, `update`, `remove` ... and `sudo` print a short hint (what is preinstalled, how to use
  micromamba/pip) and exit with 100, instead of failing on the dpkg lock. Root and read-only calls such as
  `apt list --installed` pass through unchanged.

## Mail CLI: himalaya

The upstream image bundles the skill `email/himalaya` but not the `himalaya` binary, so the skill cannot run. This
image adds it, pinned to **1.x**: the bundled skill is written for the 1.x CLI (`template send`, `folder list`,
`envelope list --folder`) and config schema (`backend.type = "imap"`). himalaya 2.x and 3.x no longer have
`template` or `folder`; 2.x also ignores the 1.x config keys silently (the account ends up without backends), 3.x
rejects them.

Point it at a config file outside the home directory (Hermes gives terminal subprocesses their own `HOME`), e.g. a
mounted secret:

```sh
HIMALAYA_CONFIG=/opt/himalaya/config.toml himalaya account list
```

himalaya's own SMTP client refuses servers that offer no `AUTH`. For a relay that authorizes by source address
(e.g. a node-local Postfix), use the sendmail backend with `msmtp`; himalaya runs the command through a shell, so
environment variables expand:

```toml
[accounts.example]
email = "owner@example.org"
default = true
message.send.backend.type = "sendmail"
message.send.backend.cmd = "msmtp --host=$NODE_IP --port=25 --tls=off --auth=off --from=owner@example.org --read-recipients"
message.send.save-copy = false
```

The image does not set `NODE_IP`; in Kubernetes, pass the node address through the downward API:

```yaml
env:
  - name: NODE_IP
    valueFrom:
      fieldRef:
        fieldPath: status.hostIP
```

himalaya 1.x silently ignores unknown config keys; check a config with `himalaya -c <file> account list`.

## How to use

Swap the image name and keep the tag:

```yaml
image: xomoxcc/hermes-agent-tools:v1.1.2   # instead of nousresearch/hermes-agent:v1.1.2
```

Use it for every container that runs agent sessions (dashboard, gateway). Nothing else changes: same environment
variables, same volumes, same arguments.

## Tags

| Tag       | Notes                                                                         |
|-----------|-------------------------------------------------------------------------------|
| `v1.1.1`  | On `nousresearch/hermes-agent:v1.1.1`, amd64 + arm64; with himalaya and msmtp |
| `v1.1.2`  | On `nousresearch/hermes-agent:v1.1.2`, amd64 + arm64; with himalaya and msmtp |
| `v1.0.8`  | On `nousresearch/hermes-agent:v1.0.8`, amd64 + arm64; with himalaya and msmtp |
| `v1.0.7`  | On `nousresearch/hermes-agent:v1.0.7`, amd64 + arm64; with himalaya and msmtp |
| `v1.0.5`  | On `nousresearch/hermes-agent:v1.0.5`, amd64 + arm64; with himalaya and msmtp |
| `v1.0.4`  | On `nousresearch/hermes-agent:v1.0.4`, amd64 + arm64; with himalaya and msmtp |
| `v1.0.2`  | On `nousresearch/hermes-agent:v1.0.2`, amd64 + arm64; with himalaya and msmtp |
| `v1.0.0`  | On `nousresearch/hermes-agent:v1.0.0`, amd64 + arm64                          |
| `v0.23.x` | `v0.23.1`, `v0.23.3` to `v0.23.6`, on the matching upstream tags              |
| `latest`  | Most recent build, same as the newest version tag                             |

The tag follows the upstream tag it layers on; each upstream release needs its own rebuild. Pin a version tag in
deployments rather than `latest`.

## Status / support

Built for and run on a private k3s cluster. Published in case it is useful to someone else. No commercial support;
tags may be retagged or removed without notice. Open an issue on the GitHub repo if something is broken.
