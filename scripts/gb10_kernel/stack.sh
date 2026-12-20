#!/usr/bin/env bash
# GB10 (DGX Spark) kernel: pure upstream stable tag + the GB10 patch series from series.txt,
# plus the NVIDIA open GPU modules built against it. Installs nothing, loads nothing.
#
# Usage: stack.sh [fetch|apply|resume|export|genconfig|config|kernel|nvidia|all]   (default: all)
#   STABLE_TAG=v7.3.11 ./stack.sh apply     replays the series onto another upstream tag
# series.txt holds the source commits (Canonical linux-nvidia tree) in order; resolutions of
# conflicts are remembered in rr-cache/ (git rerere) and replayed automatically.
set -euo pipefail

WORK="${WORK:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
STABLE_URL="${STABLE_URL:-https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git}"
STABLE_TAG="${STABLE_TAG:-v7.3.10}"
NV_URL="${NV_URL:-https://git.launchpad.net/~canonical-kernel/ubuntu/+source/linux-nvidia/+git/resolute}"
NV_REF="${NV_REF:-Ubuntu-nvidia-7.3-7.3.0-1003.3_26.04.1}"
NV70_URL="${NV70_URL:-https://git.launchpad.net/~canonical-kernel/ubuntu/+source/linux-nvidia/+git/noble}"
NV70_REF="${NV70_REF:-Ubuntu-nvidia-7.0-7.0.0-1027.28_24.04.1}"
MAX_ORDER="${MAX_ORDER:-13}"
REF_CLONE="${REF_CLONE:-}"
NV_DRV_SRC="${NV_DRV_SRC:-$(ls -d /usr/src/nvidia-[0-9]* 2>/dev/null | sort -V | tail -1)}"
SERIES="${SERIES:-$WORK/series.txt}"
BASE_CONFIG="${BASE_CONFIG:-$WORK/config.gb10}"
LOCALVER="${LOCALVER:--gb10}"
JOBS="${JOBS:-8}"

SRC="$WORK/linux"
OUT="$WORK/build"
LOGS="$WORK/logs"
BRANCH="gb10-stack/${STABLE_TAG}"
GITID=(-c user.name=gb10-build -c user.email=gb10-build@localhost)
mkdir -p "$WORK" "$LOGS" "$WORK/rr-cache"

log() { printf '\n=== [%s] %s ===\n' "$(date +%H:%M:%S)" "$*"; }

stage_fetch() {
    if [[ ! -d "$SRC/.git" ]]; then
        if [[ -n "$REF_CLONE" && -d "$REF_CLONE/.git" ]]; then
            log "clone (shared objects) from $REF_CLONE"
            git clone --shared --no-checkout "$REF_CLONE" "$SRC"
            git -C "$SRC" remote rename origin refclone
        else
            log "clone upstream stable"
            git clone --no-checkout --origin stable "$STABLE_URL" "$SRC"
        fi
    fi
    cd "$SRC"
    git remote get-url stable >/dev/null 2>&1 || git remote add stable "$STABLE_URL"
    git remote get-url nvidia >/dev/null 2>&1 || git remote add nvidia "$NV_URL"
    git rev-parse -q --verify "refs/tags/$STABLE_TAG" >/dev/null ||
        git fetch stable "refs/tags/$STABLE_TAG:refs/tags/$STABLE_TAG"
    git rev-parse -q --verify "refs/tags/$NV_REF" >/dev/null ||
        git fetch nvidia "refs/tags/$NV_REF:refs/tags/$NV_REF"
    if ! git rev-parse -q --verify "refs/tags/$NV70_REF" >/dev/null; then
        git fetch refclone "refs/tags/$NV70_REF:refs/tags/$NV70_REF" 2>/dev/null ||
            git fetch "$NV70_URL" "refs/tags/$NV70_REF:refs/tags/$NV70_REF" ||
            git fetch nvidia "refs/tags/$NV70_REF:refs/tags/$NV70_REF"
    fi
    git config rerere.enabled true
    git config rerere.autoupdate true
    [[ -L .git/rr-cache ]] || { rm -rf .git/rr-cache; ln -s "$WORK/rr-cache" .git/rr-cache; }
    git log -1 --format='stable: %h %s' "$STABLE_TAG"
}

# Paths that exist only in the Canonical tree are dropped from picked commits.
drop_foreign_paths() {
    local p
    { git status --porcelain | awk '$1 ~ /^(DU|UD|AU|UA|A|D)$/ {print $2}' | grep -E '^debian[^/]*/' || true; } |
        while read -r p; do
            git rm -q -f --cached -- "$p" 2>/dev/null || true
            rm -f -- "$p"
        done
    { git diff --cached --name-only | grep -E '^debian[^/]*/' || true; } |
        while read -r p; do git rm -q -f -- "$p" 2>/dev/null || true; done
}

stage_apply() {
    cd "$SRC"
    git cherry-pick --abort >/dev/null 2>&1 || true
    log "checkout $STABLE_TAG as $BRANCH"
    git checkout -f -B "$BRANCH" "$STABLE_TAG"
    local n=0 sha grp subj
    : >"$LOGS/apply_skipped.txt"
    while IFS=$'\t' read -r sha grp subj; do
        [[ "$sha" =~ ^[0-9a-f]{12,40}$ ]] || continue
        n=$((n + 1))
        if git "${GITID[@]}" cherry-pick -x "$sha" >"$LOGS/pick.out" 2>&1; then
            drop_tracked_debian
            continue
        fi
        drop_foreign_paths
        git rerere >/dev/null 2>&1 || true
        if [[ -n "$(git diff --name-only --diff-filter=U)" ]]; then
            log "CONFLICT at #$n $sha [$grp] $subj"
            git diff --name-only --diff-filter=U | tee "$LOGS/conflicts.txt"
            echo "resolve in $SRC, 'git add' + 'git cherry-pick --continue', then: $0 resume" >&2
            exit 2
        fi
        if git diff --cached --quiet; then
            echo "$sha $grp $subj" >>"$LOGS/apply_skipped.txt"
            git cherry-pick --skip
        else
            git "${GITID[@]}" -c core.editor=true cherry-pick --continue >/dev/null
        fi
    done <"$SERIES"
    post_apply
}

# A cleanly picked commit may still have added files below debian*/.
drop_tracked_debian() {
    if git show --name-only --format= HEAD | grep -qE '^debian[^/]*/'; then
        { git show --name-only --format= HEAD | grep -E '^debian[^/]*/' || true; } | xargs -r git rm -q -f --
        git "${GITID[@]}" commit -q --amend --no-edit
    fi
}

# Continue after a manually resolved conflict: picks every series entry not yet on the branch.
stage_resume() {
    cd "$SRC"
    local sha grp subj n=0 done_list
    done_list=$(git log --format=%b "$STABLE_TAG..HEAD" | grep -oE 'cherry picked from commit [0-9a-f]{40}' | cut -d' ' -f5 || true)
    while IFS=$'\t' read -r sha grp subj; do
        [[ "$sha" =~ ^[0-9a-f]{12,40}$ ]] || continue
        n=$((n + 1))
        grep -qx "$sha" <<<"$done_list" && continue
        grep -q "^$sha " "$LOGS/apply_skipped.txt" 2>/dev/null && continue
        if git "${GITID[@]}" cherry-pick -x "$sha" >"$LOGS/pick.out" 2>&1; then
            drop_tracked_debian
            continue
        fi
        drop_foreign_paths
        git rerere >/dev/null 2>&1 || true
        if [[ -n "$(git diff --name-only --diff-filter=U)" ]]; then
            log "CONFLICT at #$n $sha [$grp] $subj"
            git diff --name-only --diff-filter=U | tee "$LOGS/conflicts.txt"
            exit 2
        fi
        if git diff --cached --quiet; then
            echo "$sha $grp $subj" >>"$LOGS/apply_skipped.txt"
            git cherry-pick --skip
        else
            git "${GITID[@]}" -c core.editor=true cherry-pick --continue >/dev/null
        fi
    done <"$SERIES"
    post_apply
}

post_apply() {
    if compgen -G "$WORK/fixups/*.patch" >/dev/null; then
        log "apply local fixups"
        git "${GITID[@]}" am "$WORK"/fixups/*.patch
    fi
    log "stack on $STABLE_TAG: $(git rev-list --count "$STABLE_TAG..HEAD") commits"
    git diff --stat "$STABLE_TAG..HEAD" | tail -1
    [[ -s "$LOGS/apply_skipped.txt" ]] && { echo "skipped (empty on this base):"; cat "$LOGS/apply_skipped.txt"; }
    return 0
}

stage_export() {
    cd "$SRC"
    rm -rf "$WORK/patches"
    git format-patch -q -o "$WORK/patches" "$STABLE_TAG..HEAD"
    echo "$STABLE_TAG" >"$WORK/patches/BASE"
    echo "exported $(ls "$WORK/patches"/*.patch | wc -l) patches on $STABLE_TAG"
}

# Regenerate config.gb10 from the Canonical annotations of $NV_REF (arm64, flavour nvidia).
stage_genconfig() {
    local tmp
    tmp=$(mktemp -d)
    git -C "$SRC" archive "$NV_REF" debian debian.master/config debian.nvidia/config debian.nvidia-7.3/config | tar -x -C "$tmp"
    (cd "$tmp" && python3 debian/scripts/misc/annotations --file debian.nvidia-7.3/config/annotations \
        --arch arm64 --flavour nvidia --export) >"$WORK/config.gb10"
    rm -rf "$tmp"
    echo "config.gb10: $(grep -cE '^CONFIG_' "$WORK/config.gb10") options"
}

stage_config() {
    cd "$SRC"
    mkdir -p "$OUT"
    cp "$BASE_CONFIG" "$OUT/.config"
    scripts/config --file "$OUT/.config" \
        --set-str SYSTEM_TRUSTED_KEYS "" --set-str SYSTEM_REVOCATION_KEYS "" \
        --set-str LOCALVERSION "$LOCALVER" --disable LOCALVERSION_AUTO
    # Annotations pin the page block order to 10; stock 7.0.0-1027-nvidia runs it at ARCH_FORCE_MAX_ORDER.
    scripts/config --file "$OUT/.config" --set-val PAGE_BLOCK_MAX_ORDER "$MAX_ORDER"
    make O="$OUT" LOCALVERSION= olddefconfig
    # ARCH_FORCE_MAX_ORDER has no prompt on arm64: 13 needs the page-order patch plus ARCH_THUNDER=y, mainline gives 10.
    for o in ARCH_FORCE_MAX_ORDER PAGE_BLOCK_MAX_ORDER; do
        grep -qx "CONFIG_$o=$MAX_ORDER" "$OUT/.config" || {
            echo "CONFIG_$o is not $MAX_ORDER: $(grep -E "^CONFIG_$o=" "$OUT/.config")" >&2
            exit 1
        }
    done
    # options the base config sets that this tree does not know (missing patch or left out on purpose)
    comm -23 <(grep -E '^CONFIG_[A-Z0-9_]+=' "$BASE_CONFIG" | cut -d= -f1 | sort -u) \
        <(grep -E '^CONFIG_[A-Z0-9_]+=' "$OUT/.config" | cut -d= -f1 | sort -u) >"$LOGS/config_dropped.txt"
    echo "options dropped by olddefconfig: $(wc -l <"$LOGS/config_dropped.txt") (see $LOGS/config_dropped.txt)"
    for o in MTK_PCIE_HOTPLUG NVIDIA_FFA_EC R8127 PINCTRL_MT8901 MTK_POWER_WRAP MTK_SSPM_CI USB_XHCI_MTK_V2 \
        I2C_MT65XX SPI_MT65XX ARM_SBSA_WATCHDOG ACPI_CPPC_CPUFREQ ARM_SMMU_V3 MLX5_CORE MLX5_EN_TLS TLS TLS_DEVICE \
        ARM64_4K_PAGES ARCH_THUNDER ARCH_FORCE_MAX_ORDER PAGE_BLOCK_MAX_ORDER DEBUG_INFO_BTF MODULE_SIG KEXEC_HANDOVER; do
        grep -E "^(# )?CONFIG_$o[= ]" "$OUT/.config" || echo "CONFIG_$o: not in tree"
    done | tee "$LOGS/config_check.txt"
    make -s O="$OUT" LOCALVERSION= kernelrelease | tee "$OUT/.kernelrelease"
}

stage_kernel() {
    cd "$SRC"
    log "build Image + modules with -j$JOBS"
    make O="$OUT" LOCALVERSION= -j"$JOBS" Image modules
    log "kernel done: $(cat "$OUT/include/config/kernel.release")"
    ls -la "$OUT/arch/arm64/boot/Image"
    echo "modules: $(find "$OUT" -name '*.ko' | wc -l)"
    for m in mtk-pcie-hotplug r8127 pinctrl-mt8901 nvidia-ffa-ec mlx5_core mlx5_ib tls nvme sbsa_gwdt cppc_cpufreq; do
        f=$(find "$OUT" -name "$m.ko" -o -name "${m//-/_}.ko" | head -1)
        if [[ -n "$f" ]]; then
            echo "$m: module ${f#"$OUT"/}"
        elif grep -qE "/(${m}|${m//-/_})\\.ko\$" "$OUT/modules.builtin"; then
            echo "$m: builtin"
        else
            echo "$m: MISSING"
        fi
    done
}

stage_nvidia() {
    local dst="$WORK/nvidia-src"
    [[ -d "$NV_DRV_SRC" ]] || { echo "NV_DRV_SRC not set and no /usr/src/nvidia-* found" >&2; exit 1; }
    log "build NVIDIA modules from $NV_DRV_SRC"
    rm -rf "$dst"
    cp -a "$NV_DRV_SRC" "$dst"
    make -C "$dst" -j"$JOBS" modules SYSSRC="$SRC" SYSOUT="$OUT"
    for k in "$dst"/*.ko; do
        echo "$(basename "$k"): $(modinfo -F vermagic "$k")"
    done
}

run() {
    local s="$1"
    "stage_$s" 2>&1 | tee "$LOGS/$s.log"
    echo "STAGE_OK $s" | tee -a "$LOGS/status"
}

case "${1:-all}" in
fetch | apply | resume | export | genconfig | config | kernel | nvidia) run "$1" ;;
all) for s in fetch apply export config kernel nvidia; do run "$s"; done ;;
*)
    echo "usage: $0 [fetch|apply|resume|export|genconfig|config|kernel|nvidia|all]" >&2
    exit 64
    ;;
esac
