#!/bin/sh
# Sourced: sets rendernode, nvidia and nvidia_video. HERMES_DESKTOP_GPU = auto (default) | off | nvidia | /dev/dri/renderD<n> (forced).
# Pod settings recorded at container start, for processes whose environment does not carry them.
[ ! -r /tmp/hermes-desktop/gpu.env ] || . /tmp/hermes-desktop/gpu.env
rendernode=
nvidia=
nvidia_video=
case "${HERMES_DESKTOP_GPU:-auto}" in
    off) ;;
    # Opt-in only: needs the driver libraries of the NVIDIA container toolkit; Xvnc itself stays in software.
    nvidia)
        nvidia=1
        export VGL_DISPLAY="${VGL_DISPLAY:-egl}" LIBVA_DRIVER_NAME="${LIBVA_DRIVER_NAME:-nvidia}"
        # NVD_LINEAR and NVD_WAIT_ON_END_PICTURE count as set whatever their value: unset them to disable.
        if [ "${HERMES_DESKTOP_NVIDIA_VIDEO:-on}" != off ]; then
            nvidia_video=1
            export NVD_LINEAR=1 NVD_WAIT_ON_END_PICTURE=1
        fi
        ;;
    /dev/*) rendernode=$HERMES_DESKTOP_GPU ;;
    *)
        for n in /dev/dri/renderD*; do
            [ -c "$n" ] && [ -r "$n" ] && [ -w "$n" ] || continue
            # Mesa drivers only: Xvnc DRI3 needs GBM.
            case "$(basename "$(readlink -f "/sys/class/drm/${n##*/}/device/driver")")" in
                i915 | xe | amdgpu | radeon) rendernode=$n; break ;;
            esac
        done
        ;;
esac
