<!-- short: hermes-agent-tools plus XFCE over VNC, Chromium with CDP, LibreOffice and Hermes Desktop. amd64+arm64 -->

# hermes-desktop

**[`hermes-agent-tools`](https://hub.docker.com/r/xomoxcc/hermes-agent-tools) (on
[`nousresearch/hermes-agent`](https://hub.docker.com/r/nousresearch/hermes-agent)) plus a desktop** the agent and a
person share: the agent drives the same Chromium and LibreOffice the person sees over VNC.

- **Source, documentation, build script**: [github.com/vroomfondel/dgxarley](https://github.com/vroomfondel/dgxarley),
  see [`scripts/hermes-desktop/`](https://github.com/vroomfondel/dgxarley/tree/main/scripts/hermes-desktop)
- **Platforms**: `linux/amd64`, `linux/arm64` (multi-arch manifest)
- **License**: the upstream licenses of Hermes (MIT), VirtualGL (wxWindows Library Licence 3.1),
  nvidia-vaapi-driver (MIT, patched) and the Debian packages

## What's inside

- XFCE on TigerVNC (port 5901), SFTP (port 2222)
- Chromium with CDP on loopback (`hermes-chromium`)
- LibreOffice with a UNO socket (`hermes-soffice`) and headless conversion (`hermes-soffice-headless`)
- Hermes Desktop attached to the gateway of the same container
- Mesa for Intel/AMD render nodes; VirtualGL and a patched `nvidia-vaapi-driver` for NVIDIA GPUs

## How to use

```sh
docker run -d --shm-size=1g -e HERMES_DESKTOP_VNC_PASSWORD=<password> -v hermes-data:/opt/data \
  -p 127.0.0.1:5901:5901 xomoxcc/hermes-desktop:<tag> gateway run
```

Without `HERMES_DESKTOP_VNC_PASSWORD` no X server starts and the image behaves like its base. VNC is not encrypted: do
not expose it beyond loopback or a protected gateway. All runtime switches and the GPU paths are described in the
[documentation](https://github.com/vroomfondel/dgxarley/blob/main/scripts/hermes-desktop/README.md).

## Tags

The tag is the upstream `nousresearch/hermes-agent` tag the image is built on; `latest` is the most recent build.

## Status / support

Built for and run on a private k3s cluster. Published in case it is useful to someone else. No commercial support;
tags may be retagged or removed without notice. Open an issue on the GitHub repo if something is broken.
