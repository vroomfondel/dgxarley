# hermes-desktop image

`docker.io/xomoxcc/hermes-desktop:<tag>` is [`hermes-agent-tools:<tag>`](../hermes/Dockerfile) plus a desktop: XFCE on
TigerVNC, a visible Chromium the agent drives over CDP, LibreOffice and Hermes Desktop. Multi-arch (amd64, arm64),
about 2.3 GB compressed. `ENTRYPOINT`, `CMD`, `USER` and the s6-overlay layout of the base image are unchanged; the
desktop runs as additional s6 services.

## Build

```bash
repo_scripts/build-hermes-image.sh                   # tools image, then desktop image on top of it, both pushed
repo_scripts/build-hermes-image.sh --target desktop  # desktop image only, on the published tools image of that tag
repo_scripts/build-hermes-image.sh --help            # all targets, flags and variables
```

The tag is `hermes.image_tag` for both images, and it also selects Hermes Desktop: the script reads the release
(`rc.<n>-<tag>`) and the version from the Linux AppImage link of the GitHub release `<tag>` and stops if there is none.
`HERMES_DESKTOP_RELEASE` and `HERMES_DESKTOP_VERSION` override them; `--dry-run` prints the resolved values.

## Contents

- XFCE on TigerVNC (`Xvnc :1`), German locale and keyboard by default, `vncconfig` for the clipboard
- Chromium from Debian with `chromium-l10n`
- LibreOffice (Writer, Calc, Impress) with `python3-uno`, callable as `python3-uno`
- Hermes Desktop from the upstream AppImage, patched to use the Hermes of the image instead of a bundled payload and
  to leave updates to the image
- sshd for SFTP only, without forwarding
- Mesa (EGL, VA-API), on amd64 also the Intel VA drivers and the Mesa Vulkan drivers; `vainfo` and `mesa-utils`
- VirtualGL, the Vulkan loader, `vulkan-tools` and a patched `nvidia-vaapi-driver` for NVIDIA GPUs (no NVIDIA driver)

| Command                   | Does                                                                                          |
|---------------------------|-----------------------------------------------------------------------------------------------|
| `hermes-chromium`         | starts the visible Chromium with CDP on 127.0.0.1:9222 and waits up to 30 s; no-op if it runs |
| `hermes-soffice`          | LibreOffice on the desktop with a UNO socket on 127.0.0.1:2002                                |
| `hermes-soffice-headless` | headless conversion with its own profile, independent of the open window                      |
| `hermes-desktop-app`      | Hermes Desktop attached to the gateway of the same container                                  |
| `hermes-webapp`           | the Hermes web app (port 9119) in a browser window                                            |

The session starts `hermes-chromium`, places launchers on the desktop and installs two Hermes Desktop plugins into
`$HERMES_HOME/desktop-plugins/`: `hermes-desktop-no-voice` (hides the voice controls) and
`hermes-desktop-reasoning-collapsed` (collapses reasoning). Disable them in Hermes under Capabilities, Plugins.

## Runtime switches

| Variable                            | Effect                                                                                  |
|-------------------------------------|-----------------------------------------------------------------------------------------|
| `HERMES_DESKTOP_VNC_PASSWORD`       | VNC password (VNC uses the first 8 characters); empty or unset: no X server, no desktop |
| `HERMES_DESKTOP_SSH_AUTHORIZED_KEY` | public key for SFTP; unset: no sshd                                                     |
| `HERMES_DESKTOP_GEOMETRY`           | initial resolution, default `1600x900`; VNC clients can resize                          |
| `HERMES_DESKTOP_GPU`                | `auto` (default), `off`, `nvidia`, or a path `/dev/dri/renderD<n>` (forced)             |
| `HERMES_DESKTOP_NVIDIA_VIDEO`       | with `nvidia` only: `on` (default) or `off` (videos decoded in software)                |
| `HERMES_DESKTOP_CHROMIUM_GPU_FLAGS` | replaces the GPU flags of Chromium; empty = none                                        |
| `HERMES_DESKTOP_FRAME_CLOCK`        | `auto` (default): frame clock service runs when `Xvnc` uses a render node; `off`: never |

`HERMES_DESKTOP_GPU`, `HERMES_DESKTOP_NVIDIA_VIDEO` and `HERMES_DESKTOP_CHROMIUM_GPU_FLAGS` are recorded at container
start in `/tmp/hermes-desktop/gpu.env`, so they also apply to a Chromium started without them; a variable that is set
wins.

## Ports and data

| Port | Service           | Listens on     |
|------|-------------------|----------------|
| 5901 | VNC (`VncAuth`)   | all interfaces |
| 2222 | SFTP (public key) | all interfaces |
| 9222 | Chromium CDP      | loopback       |
| 2002 | LibreOffice UNO   | loopback       |

VNC is not encrypted: keep 5901 and 2222 reachable by the VNC/SFTP gateway only (for example Apache Guacamole with a
NetworkPolicy). The agent and the person using the desktop share one OS user and one session. The VNC clipboard is
Latin-1.

Everything persistent lives under `HERMES_HOME=/opt/data`, among it the Chromium profile
`/opt/data/.config/hermes-chromium` and the SSH host keys in `/opt/data/desktop/ssh`. SFTP starts in `/workspace`.
At container start a profile of this image's launcher under another name prefix (recognised by its `chrome.log`) is
moved to `hermes-chromium`, and unmodified plugin copies of those images are removed.

`hermes-chromium` reopens the windows and tabs of the last session (`--restore-last-session`), also after the pod was
stopped hard; `--hide-crash-restore-bubble` is what lets the restore run after an unclean exit. Tab changes of the last
few seconds can be missing. A page that crashes the browser comes back on every start: delete `Default/Sessions/` in
the profile.

Chromium needs `libpci3` to detect a GPU and more shared memory than the container default (`/dev/shm`, 1 GiB is
sufficient). Without unprivileged user namespaces it runs with `--no-sandbox`.

## GPU paths

With a readable and writable render node of a Mesa driver (`i915`, `xe`, `amdgpu`, `radeon`), `Xvnc` runs with DRI3
(`-rendernode`) and Chromium and Hermes Desktop use the GPU; otherwise everything renders in software. `cont-init` adds
`hermes` to the group of the render node, since `supplementalGroups` of a pod do not survive the user switch. No
privileged container is needed; in Kubernetes a device plugin provides the node (for example
`smarter-devices/dri_renderD128: 1`).

| GPU    | Chromium default                                                                             | Video decoding                                                | Verified                                                         |
|--------|----------------------------------------------------------------------------------------------|---------------------------------------------------------------|------------------------------------------------------------------|
| Intel  | ANGLE on Vulkan (`--use-angle=vulkan`, features `Vulkan,DefaultANGLEVulkan,VulkanFromANGLE`) | hardware (VA-API)                                             | UHD 630, H.264 and VP9 at 720p, 1080p, 2160p, in Kubernetes      |
| AMD    | ANGLE on GL (`--use-angle=gl`)                                                               | not verified                                                  | not verified                                                     |
| NVIDIA | ANGLE on Vulkan, only with `HERMES_DESKTOP_GPU=nvidia`                                       | 8 bit in hardware (patched driver), 10 and 12 bit in software | RTX 4090 and GB10 with podman and CDI; graphics on GB10 also k8s |

On Intel, hardware video decoding under X11 needs ANGLE on Vulkan (`mesa-vulkan-drivers`): with ANGLE on GL, Chromium
asks for a format conversion (VA-API `VideoProc`) that `intel-media-va-driver` lacks. A UHD 630 cannot decode AV1.
Chromium decodes videos below 360 lines in software on its own.

`Xvnc` advances X11 Present at 60 Hz only while a VNC client is connected, otherwise at 1 Hz. With a render node the s6
service `desktop-frameclock` therefore holds an authenticated loopback VNC connection that requests no frames, so
animations and videos run at full rate without a viewer (and then cost CPU). It reads the password file of `Xvnc`; the
connection from `127.0.0.1` shows up in the `Xvnc` log and in `ss`.

The GPU does compositing, rasterisation and WebGL in the container, not the encoding of the picture for VNC.

```bash
vainfo --display drm --device /dev/dri/renderD128
DISPLAY=:1 glxinfo -B          # chrome://gpu shows the renderer of Chromium
```

### NVIDIA

The image contains no NVIDIA driver; the NVIDIA Container Toolkit injects it (capabilities `graphics`, `display`,
`video`, `utility`, for video decoding also `compute`). `auto` leaves NVIDIA GPUs alone. `Xvnc` stays without DRI3.

| Application                    | Path                                                                      |
|--------------------------------|---------------------------------------------------------------------------|
| Chromium: compositing, WebGL   | ANGLE on Vulkan                                                           |
| Chromium: video decoding       | VA-API with the patched `nvidia-vaapi-driver`                             |
| OpenGL programs in the session | `vglrun <program>` (VirtualGL, EGL back end); without it they use the CPU |
| Hermes Desktop                 | software rendering                                                        |

#### Video decoding patch

The `Dockerfile` builds `nvidia-vaapi-driver` from a pinned upstream commit with
`patches/nvidia-vaapi-driver/0001-direct-optional-single-linear-export.patch` and replaces the Debian package; the
build fails if the patch does not apply. Chromium imports only one DMA-BUF object of an NV12 picture, and NVIDIA Vulkan
cannot map the whole block-linear single-object layout; the patch exports both planes linearly in one object. The
opt-in sets `NVD_LINEAR=1` (from the patch) and `NVD_WAIT_ON_END_PICTURE=1` (without it Chromium occasionally shows an
old picture after a seek), both of which count as set whatever their value, and adds the Chromium features
`VaapiOnNvidiaGPUs,VaapiIgnoreDriverChecks`.

Verified against software decoding with H.264, VP9 and AV1 (8 bit) from 360p to 2160p. Limits: HDR is not verified;
when the importer's picture is at least one 64 KiB step smaller than the surface (3840x2160 on 3840x2176), the last
chroma rows are missing, which Chromium 156 did not do in any test.

Do not raise Chromium beyond major version 156 without repeating the video check. After a change of Chromium, the
NVIDIA driver or the driver commit:

1. Build `patches/nvidia-vaapi-driver/probe.c` (`gcc probe.c -o probe -lva -lva-drm -lvulkan`) and run it in the
   container for several sizes (`NVD_LINEAR=1 LIBVA_DRIVER_NAME=nvidia ./probe 1920 1088 1920 1088`); both planes must
   report `OK`.
2. Play videos of several sizes in Chromium: `chrome://media-internals` shows `VaapiVideoDecoder`, the picture has no
   green areas and a seek shows the correct picture at once.

## Example: desktop user in `hermes_users`

An example only; secret names and limits are placeholders. It uses the generic per-user hooks of the Hermes role
(`ui: webapp`, so that the pod has a single Hermes container).

```yaml
  - username: example
    # ... the usual keys of a user
    image: docker.io/xomoxcc/hermes-desktop
    ui: webapp
    config_extra:
      browser:
        cdp_url: http://127.0.0.1:9222
    pod_extra:
      env:
        - name: HERMES_DESKTOP_VNC_PASSWORD
          valueFrom:
            secretKeyRef: {name: hermes-desktop-example, key: vnc-password}
      volumes:
        - name: dshm
          emptyDir: {medium: Memory, sizeLimit: 1Gi}
      volume_mounts:
        - {name: dshm, mountPath: /dev/shm}
      extended_resources:
        smarter-devices/dri_renderD128: 1
```

## Bumping Hermes

1. Set `hermes.image_tag` in `roles/k8s_infra/defaults/main/hermes.yml`.
2. Run `repo_scripts/build-hermes-image.sh` (builds and pushes both images).
3. Roll out the Hermes role.

The remaining pins of the desktop image:

| Pin                 | Where                                    |
|---------------------|------------------------------------------|
| base tag            | `hermes.image_tag`                       |
| Hermes Desktop      | derived from the tag by the build script |
| VirtualGL version   | `VIRTUALGL_VERSION` in the `Dockerfile`  |
| nvidia-vaapi-driver | `NVD_COMMIT` in the `Dockerfile`         |

A Hermes bump touches neither of the last two; `scripts/check_pin_drift.sh --only virtualgl` shows newer VirtualGL
releases. The build stops if the driver patch no longer applies, or if upstream changes the app's install stamp
(`install stamp patch no longer matches`).

## Third-party parts

| Part                                                                           | Licence                       | Licence text in the image                                                      |
|--------------------------------------------------------------------------------|-------------------------------|--------------------------------------------------------------------------------|
| [Hermes Desktop](https://github.com/NousResearch/hermes-agent)                 | MIT                           | `/opt/hermes/LICENSE`, Electron and Chromium notices in `/opt/hermes-desktop/` |
| [VirtualGL](https://github.com/VirtualGL/virtualgl)                            | wxWindows Library Licence 3.1 | `/usr/share/doc/virtualgl-<version>/`                                          |
| [nvidia-vaapi-driver](https://github.com/elFarto/nvidia-vaapi-driver), patched | MIT                           | `/usr/share/doc/nvidia-vaapi-driver-patched/`                                  |
| Debian packages                                                                | their own                     | `/usr/share/doc/<package>/copyright`                                           |
