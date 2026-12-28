#!/bin/bash
set -euo pipefail

# Build & push the Hermes images, multiarch:
#   tools    xomoxcc/hermes-agent-tools:<tag>  scripts/hermes/Dockerfile
#   desktop  xomoxcc/hermes-desktop:<tag>      scripts/hermes-desktop/Dockerfile, FROM the tools image of that tag
#
# build-container-multiarch.sh re-pointed at these images; the build and transfer functions follow it.
#
# Usage:
#   repo_scripts/build-hermes-image.sh [flags]            # build + push (amd64 + arm64)
#   repo_scripts/build-hermes-image.sh [flags] login      # docker/registry login only
#   repo_scripts/build-hermes-image.sh [flags] check      # validate remote arm64 connection
#   repo_scripts/build-hermes-image.sh [flags] onlylocal  # native-arch local build, no push
#
# Flags (variable in parentheses; a flag wins):
#   --target tools|desktop|both  (HERMES_TARGET, default both: tools first, then desktop)
#   --tag-suffix SUFFIX          (HERMES_TAG_SUFFIX) push as <tag>SUFFIX, e.g. -test; the release tag stays untouched.
#                                With target both, desktop builds on the suffixed tools image, else on <tag>.
#   --latest | --no-latest       (HERMES_LATEST=1|0) also move :latest; default on without a suffix, off with one
#   --dry-run                    (HERMES_DRY_RUN=1) print what would be built and pushed, then exit
#
# Tag = hermes.image_tag from roles/k8s_infra/defaults/main/hermes.yml (override: HERMES_TAG=v0.x.y), used as the
# nousresearch/hermes-agent base tag and as the derived tag. arm64 via REMOTE_ARM64_CONNECTION from include.local.sh,
# else the podman VM; HERMES_REMOTE_ARM64_CONNECTION (podman connection name or user@host) wins over the sourced value.
#
# Desktop image: the Hermes Desktop release and version are read from the Linux download link of the GitHub release
# <tag>. Overrides: HERMES_DESKTOP_RELEASE, HERMES_DESKTOP_VERSION; GITHUB_TOKEN/GH_TOKEN for the API.
#
# Other images: HERMES_IMAGE_REPO (full repo), HERMES_TAG, HERMES_DOCKERFILE, HERMES_BUILD_CONTEXT (default: the
# Dockerfile's directory), HERMES_BUILD_ARGS (space-separated KEY=VALUE, values without spaces). Relative paths count
# from the caller's directory. Any of the first, third or fourth selects that one image instead of the targets above.

#=============================================================================
# CONFIGURATION
#=============================================================================
readonly SCRIPT_DIR="$(dirname "$(realpath "$0")")"
readonly INCLUDE_SH="include.sh"
readonly PODMAN_VM_INIT_DISK_SIZE=100
HERMES_TAG="${HERMES_TAG:-$(sed -n 's/^  image_tag: "\([^"]*\)".*/\1/p' "${SCRIPT_DIR}/../roles/k8s_infra/defaults/main/hermes.yml" | head -1)}"
[[ -n "${HERMES_TAG}" ]] || { echo "ERROR: cannot read hermes.image_tag, set HERMES_TAG" >&2; exit 1; }
readonly HERMES_TAG
readonly TOOLS_REPO=docker.io/xomoxcc/hermes-agent-tools
readonly DESKTOP_REPO=docker.io/xomoxcc/hermes-desktop

readonly PLATFORMS=("linux/amd64" "linux/arm64")
CUSTOM_IMAGE=0
CUSTOM_DOCKERFILE=
CUSTOM_CONTEXT=
if [[ -n "${HERMES_IMAGE_REPO:-}${HERMES_DOCKERFILE:-}${HERMES_BUILD_CONTEXT:-}" ]]; then
  CUSTOM_IMAGE=1
fi
if [[ -n "${HERMES_DOCKERFILE:-}" ]]; then
  CUSTOM_DOCKERFILE="$(realpath -e "${HERMES_DOCKERFILE}")" || exit 1
fi
if [[ -n "${HERMES_BUILD_CONTEXT:-}" ]]; then
  CUSTOM_CONTEXT="$(realpath -e "${HERMES_BUILD_CONTEXT}")" || exit 1
fi
readonly CUSTOM_IMAGE CUSTOM_DOCKERFILE CUSTOM_CONTEXT
# set per image by configure_image
DOCKER_IMAGE=
DOCKER_IMAGE_LATEST=
DOCKER_BUILD_CONTEXT=
BUILD_BASE_ARGS=()
REMOTE_ARM64_CONNECTION="${REMOTE_ARM64_CONNECTION:-}"  # e.g. "user@rock5b"; made readonly after sourcing include.sh
# Podman's Go SSH client cannot use the SSH agent or encrypted keys.
# Use a dedicated unencrypted key (generate with: ssh-keygen -t ed25519 -f ~/.ssh/id_podman -N "")
REMOTE_ARM64_SSH_IDENTITY="${REMOTE_ARM64_SSH_IDENTITY:-}"
readonly BUILDER_NAME=mbuilder
readonly ENABLE_PARALLEL_BUILDS=1
readonly BUILDTIME="$(date +'%Y-%m-%d %H:%M:%S %Z')"


# podman machine ssh df -h
# podman --connection podman-machine-default system prune -a
# podman --connection podman-machine-default system df
# podman machine inspect podman-machine-default | grep -i disk


readonly BUILD_SCRIPT_VERSION="2026-06-12_11:11:11"

# Runtime state
PODMAN_VM_STARTED=0
DOCKER_IS_PODMAN=0
DOCKER_TOKEN_LOGIN=0
TOKEN_LOGIN_CONFIG_DIR=""

#=============================================================================
# HELPER FUNCTIONS
#=============================================================================
die() {
  echo "ERROR: $*" >&2
  exit 1
}

log() {
  echo "==> $*"
}

format_duration() {
  local seconds="$1"
  local mins=$(( seconds / 60 ))
  local secs=$(( seconds % 60 ))
  if (( mins > 0 )); then
    printf '%dm %ds' "${mins}" "${secs}"
  else
    printf '%ds' "${secs}"
  fi
}

is_podman() {
  # Note: Don't use grep -q with pipefail, causes SIGPIPE (exit 141)
  docker --version 2>&1 | grep -i podman >/dev/null
}

#=============================================================================
# SETUP FUNCTIONS
#=============================================================================
setup_environment() {
  cd "${SCRIPT_DIR}" || die "Could not change to script directory"

  if [ -e "${INCLUDE_SH}" ] ; then
    source "${INCLUDE_SH}"
  fi
  # include.sh / include.local.sh own the cred logic: after sourcing,
  # DOCKER_TOKEN / DOCKER_TOKENUSER hold whatever those files decided (they may
  # read ENV, hardcode, override — their choice). We just act on the result.

  # Docker config precedence:
  #   1. repo-local  docker-config/   (pre-baked auth) -> use as-is, no login
  #   2.            ../docker-config/  (pre-baked auth) -> use as-is, no login
  #   3. DOCKER_TOKEN + DOCKER_TOKENUSER set AND no local docker-config -> log in
  #      to a throwaway config dir (so a stale ~/.docker can't silently
  #      authenticate the push as the wrong user). Cleaned up on exit.
  #   4. ~/.docker fallback (existing behavior)
  DOCKER_TOKEN_LOGIN=0
  local local_cfg
  if local_cfg="$(realpath -e docker-config 2>/dev/null)" \
     || local_cfg="$(realpath -e ../docker-config 2>/dev/null)"; then
    DOCKER_CONFIG="${local_cfg}"
  elif [[ -n "${DOCKER_TOKEN:-}" && -n "${DOCKER_TOKENUSER:-}" ]]; then
    DOCKER_CONFIG="$(mktemp -d)"
    TOKEN_LOGIN_CONFIG_DIR="${DOCKER_CONFIG}"
    DOCKER_TOKEN_LOGIN=1
  else
    DOCKER_CONFIG="${HOME}/.docker"
  fi

  export DOCKER_CONFIG
  export REGISTRY_AUTH_FILE="${DOCKER_CONFIG}/config.json"

  if [[ -n "${HERMES_REMOTE_ARM64_CONNECTION+x}" ]]; then
    REMOTE_ARM64_CONNECTION="${HERMES_REMOTE_ARM64_CONNECTION}"
  fi

  # Lock REMOTE_ARM64_CONNECTION after include.sh (and include.local.sh) had a chance to set it
  readonly REMOTE_ARM64_CONNECTION

  if is_podman; then
    DOCKER_IS_PODMAN=1
  fi
}

ensure_docker_login() {
  if (( DOCKER_TOKEN_LOGIN == 1 )); then
    # Creds set (by include.*/ENV) and no local docker-config: log in explicitly
    # so that token (not a leftover ~/.docker) authenticates the push.
    log "Logging in to Docker registry as '${DOCKER_TOKENUSER}' (token login, isolated config)..."
    echo "${DOCKER_TOKEN}" | docker login --username "${DOCKER_TOKENUSER}" --password-stdin \
      || die "Docker login failed"
  elif [[ ! -e "${REGISTRY_AUTH_FILE}" ]]; then
    if [[ -n "${DOCKER_TOKEN:-}" && -n "${DOCKER_TOKENUSER:-}" ]]; then
      log "No docker config at ${REGISTRY_AUTH_FILE} — logging in as '${DOCKER_TOKENUSER}'..."
      echo "${DOCKER_TOKEN}" | docker login --username "${DOCKER_TOKENUSER}" --password-stdin \
        || die "Docker login failed"
    else
      die "No docker config at ${REGISTRY_AUTH_FILE} and no DOCKER_TOKEN/DOCKER_TOKENUSER set to log in with"
    fi
  else
    log "Using existing docker config: ${REGISTRY_AUTH_FILE}"
  fi
}

setup_docker_buildx() {
  if ! docker buildx inspect "${BUILDER_NAME}" --bootstrap >/dev/null 2>&1; then
    log "Setting up Docker buildx builder..."
    docker run --privileged --rm tonistiigi/binfmt --install all
    docker buildx create --name "${BUILDER_NAME}"
    docker buildx use "${BUILDER_NAME}"
  fi
}

#=============================================================================
# PODMAN VM FUNCTIONS
#=============================================================================
ensure_podman_vm_running() {
  if ! podman machine list | grep -q "podman-machine-default"; then
    log "Initializing podman machine..."
    podman machine init --disk-size ${PODMAN_VM_INIT_DISK_SIZE}
  fi

  if ! podman machine list --format "{{.Running}}" | grep -q "true"; then
    log "Starting podman machine..."
    podman machine start || die "Could not start podman machine (VM)"
    PODMAN_VM_STARTED=1
  fi
}

stop_podman_vm_if_started() {
  if (( PODMAN_VM_STARTED == 1 )); then
    log "Stopping podman machine..."
    podman machine stop
  fi
}

platform_needs_vm() {
  local platform="$1"
  ! podman run --rm --network none --platform "${platform}" alpine uname -m >/dev/null 2>&1
}

ensure_remote_arm64_connection() {
  local user_host="${REMOTE_ARM64_CONNECTION}"
  # Podman's Go SSH client cannot use the SSH agent or encrypted keys.
  # Use a dedicated unencrypted key (generate with: ssh-keygen -t ed25519 -f ~/.ssh/id_podman -N "")
  local ssh_identity="${REMOTE_ARM64_SSH_IDENTITY}"

  # Check if connection already registered
  if podman system connection list --format "{{.Name}}" | grep -qxF "${user_host}"; then
    log "Podman connection '${user_host}' already registered"
  else
    if [[ ! -f "${ssh_identity}" ]]; then
      die "SSH identity '${ssh_identity}' not found. Create it with: ssh-keygen -t ed25519 -f ${ssh_identity} -N \"\" && ssh-copy-id -i ${ssh_identity} ${user_host}"
    fi
    log "Registering podman connection '${user_host}'..."
    local remote_uid
    remote_uid="$(ssh "${user_host}" id -u)" \
      || die "SSH to '${user_host}' failed — check SSH key auth"
    local sock_path
    if [[ "${remote_uid}" == "0" ]]; then
      sock_path="/run/podman/podman.sock"
    else
      sock_path="/run/user/${remote_uid}/podman/podman.sock"
    fi

    podman system connection add "${user_host}" "ssh://${user_host}${sock_path}" \
      --identity "${ssh_identity}" \
      || die "Failed to register podman connection '${user_host}'"
  fi

  # Validate connection is viable
  log "Validating remote connection '${user_host}'..."
  local info_err
  if ! info_err=$(podman --connection "${user_host}" info 2>&1 >/dev/null); then
    printf '%s\n' "${info_err}" >&2
    die "Podman connection '${user_host}' is not responding (see error above; .local names need an IP or /etc/hosts entry, podman's Go resolver has no mDNS)"
  fi
}

copy_image_from_remote() {
  local connection="$1"
  local image="$2"
  log "Copying image from ${connection} to host: ${image}"

  # Transfer via `podman image save | podman image load` instead of
  # `podman image scp`. scp shells out to the podman binary over SSH on the
  # remote and is brittle (needs a matching remote podman in $PATH, no
  # progress, silent failures); a streamed save->load only needs the podman
  # socket connection we already validated.
  #
  # Drop any stale local copy first so the pipeline doesn't keep dangling
  # layers around. `podman load` normalizes a short-name RepoTag to
  # localhost/..., so clean all three possible forms.
  podman image rm "${image}" 2>/dev/null || true
  podman image rm "docker.io/${image}" 2>/dev/null || true
  podman image rm "localhost/${image}" 2>/dev/null || true

  # Image size (from the remote store) feeds pv's -s so it can show percent + ETA.
  local size
  size=$(podman --connection "${connection}" image inspect \
          --format '{{.Size}}' "${image}" 2>/dev/null || echo "")
  if [[ -n "${size}" ]] && command -v numfmt >/dev/null 2>&1; then
    echo "Transfer target: $(numfmt --to=iec --suffix=B "${size}") (${size} bytes)"
  elif [[ -n "${size}" ]]; then
    echo "Transfer target: ${size} bytes"
  fi

  if command -v pv >/dev/null 2>&1; then
    local -a pv_args=(-ptebar)
    [[ -n "${size}" ]] && pv_args+=(-s "${size}")
    set -o pipefail
    podman --connection "${connection}" image save --format oci-archive "${image}" \
      | pv "${pv_args[@]}" \
      | podman image load \
      || die "streamed image transfer of ${image} failed"
  else
    set -o pipefail
    podman --connection "${connection}" image save --format oci-archive "${image}" \
      | podman image load \
      || die "streamed image transfer of ${image} failed"
  fi

  # `podman load` strips the registry component and re-normalizes a short name
  # to localhost/...; retag so the reference the manifest step uses resolves.
  if podman image exists "localhost/${image}"; then
    podman tag "localhost/${image}" "${image}"
  fi

  podman image inspect "${image}" >/dev/null \
    || die "Image ${image} not present locally after transfer"
}

#=============================================================================
# BUILD FUNCTIONS
#=============================================================================
build_with_docker() {
  log "Building with Docker buildx (multi-arch)..."

  setup_docker_buildx

  printf -v platforms_csv '%s,' "${PLATFORMS[@]}"
  platforms_csv="${platforms_csv%,}"

  local -a build_args=("${BUILD_BASE_ARGS[@]}")
  if [[ -n "${DOCKER_IMAGE_LATEST}" && "${DOCKER_IMAGE}" != *:latest ]]; then
    build_args+=("-t" "${DOCKER_IMAGE_LATEST}")
  fi

  build_args+=("-t" "${DOCKER_IMAGE}")

  docker buildx build \
    "${build_args[@]}" \
    --platform "${platforms_csv}" \
    --push \
    "${DOCKER_BUILD_CONTEXT}"
}

build_with_podman() {
  log "Building with Podman manifest workflow..."

  # Remove existing manifest/image if it exists
  echo podman manifest rm "${DOCKER_IMAGE}"
  podman manifest rm "${DOCKER_IMAGE}" 2>/dev/null || true
  echo podman image rm "${DOCKER_IMAGE}"
  podman image rm "${DOCKER_IMAGE}" 2>/dev/null || true

  if [[ -n "${DOCKER_IMAGE_LATEST}" && "${DOCKER_IMAGE}" != *:latest ]]; then
    echo podman manifest rm "${DOCKER_IMAGE_LATEST}"
    podman manifest rm "${DOCKER_IMAGE_LATEST}" 2>/dev/null || true
    echo podman image rm "${DOCKER_IMAGE_LATEST}"
    podman image rm "${DOCKER_IMAGE_LATEST}" 2>/dev/null || true
  fi

  # Track platform-specific data
  local -a platform_tags=()
  local -A platform_connect_args=()
  local -a build_pids=()
  local -A build_durations=()
  local builds_start=$SECONDS
  local timing_dir
  timing_dir="$(mktemp -d)"

  # Ensure remote arm64 connection is set up and viable
  if [[ -n "${REMOTE_ARM64_CONNECTION}" ]]; then
    ensure_remote_arm64_connection
  fi

  # Add latest tag if not already latest
  local -a build_args=("${BUILD_BASE_ARGS[@]}")

  # Build for each platform (in parallel)
  for platform in "${PLATFORMS[@]}"; do
    local arch="${platform#*/}"
    local platform_tag="${DOCKER_IMAGE}-${arch}"
    local connect_arg=""

    # Check if platform needs remote builder or VM
    if [[ "${arch}" == "arm64" && -n "${REMOTE_ARM64_CONNECTION}" ]]; then
      log "Platform ${platform} delegated to remote: ${REMOTE_ARM64_CONNECTION}"
      connect_arg="--connection ${REMOTE_ARM64_CONNECTION}"
    elif platform_needs_vm "${platform}"; then
      log "Platform ${platform} needs VM for emulation"
      ensure_podman_vm_running
      connect_arg="--connection podman-machine-default"
    fi

    platform_tags+=("${platform_tag}")
    platform_connect_args["${platform}"]="${connect_arg}"

    local label="[${arch}]"
    if [[ -n "${connect_arg}" ]]; then
      label="[${arch}/remote]"
    fi

    log "Building for ${platform} -> ${platform_tag}..."
    log "ENABLE_PARALLEL_BUILDS: ${ENABLE_PARALLEL_BUILDS}"
    # shellcheck disable=SC2086
    if (( ${ENABLE_PARALLEL_BUILDS:-0} == 1 )) ; then
      log "PARALLEL_BUILDS ENABLED"

      echo "(podman ${connect_arg} build \"${build_args[@]}\" --platform \"${platform}\" -t \"${platform_tag}\" .) &"
      (
        set -o pipefail
        build_start=$SECONDS
        podman ${connect_arg} build \
          "${build_args[@]}" \
          --platform "${platform}" \
          -t "${platform_tag}" \
          "${DOCKER_BUILD_CONTEXT}" 2>&1 | sed "s|^|${label} |" || exit 1
        echo $(( SECONDS - build_start )) > "${timing_dir}/${arch}"
      ) &
      build_pids+=($!)
    else
      log "PARALLEL_BUILDS DISABLED"

      local build_start=$SECONDS
      echo podman ${connect_arg} build "${build_args[@]}" --platform "${platform}" -t "${platform_tag}" "${DOCKER_BUILD_CONTEXT}"
      podman ${connect_arg} build "${build_args[@]}" --platform "${platform}" -t "${platform_tag}" "${DOCKER_BUILD_CONTEXT}" | sed "s|^|${label} |" || exit 1
      build_durations["${platform}"]=$(( SECONDS - build_start ))
      log "Build ${platform} finished in $(format_duration ${build_durations["${platform}"]})"
    fi
  done


  # Wait for all builds to complete
  if (( ${#build_pids[@]} > 0 )); then
    log "Waiting for ${#build_pids[@]} parallel builds..."
    local failed=0
    for pid in "${build_pids[@]}"; do
      if ! wait "$pid"; then
        log "Build failed (PID $pid)"
        failed=1
      fi
    done
    (( failed == 1 )) && die "One or more builds failed"
    log "All parallel builds finished in $(format_duration $(( SECONDS - builds_start )))"
    # Collect per-platform durations from subshells
    for f in "${timing_dir}"/*; do
      [[ -f "${f}" ]] || continue
      local plat_arch
      plat_arch="$(basename "${f}")"
      build_durations["linux/${plat_arch}"]="$(< "${f}")"
    done
  fi
  rm -rf "${timing_dir}"

  # Copy images built on remote to host
  local copy_start=$SECONDS
  local copy_happened=0
  for platform in "${!platform_connect_args[@]}"; do
    if [[ -n "${platform_connect_args[$platform]}" ]]; then
      local arch="${platform#*/}"
      local platform_tag="${DOCKER_IMAGE}-${arch}"
      local conn="${platform_connect_args[$platform]}"
      # Extract connection name from "--connection <name>"
      conn="${conn##*--connection }"
      copy_image_from_remote "${conn}" "${platform_tag}"
      copy_happened=1
    fi
  done
  local copy_duration=$(( SECONDS - copy_start ))

  # Create manifest from all platform images.
  # No --replace: this podman's `manifest create` doesn't support it. Instead
  # remove any leftover list right before creating. A list tagged under BOTH
  # names must be removed in ONE `manifest rm` call (single-name rm fails on a
  # multi-tagged list); fall back to a forced image rm per name.
  local -a stale_names=("${DOCKER_IMAGE}")
  if [[ -n "${DOCKER_IMAGE_LATEST}" && "${DOCKER_IMAGE}" != *:latest ]]; then
    stale_names+=("${DOCKER_IMAGE_LATEST}")
  fi
  podman manifest rm "${stale_names[@]}" 2>/dev/null \
    || podman image rm -f "${stale_names[@]}" 2>/dev/null || true
  log "Creating manifest: ${DOCKER_IMAGE}"
  echo podman manifest create "${DOCKER_IMAGE}" "${platform_tags[@]}"
  podman manifest create "${DOCKER_IMAGE}" "${platform_tags[@]}"

  if [[ -n "${DOCKER_IMAGE_LATEST}" && "${DOCKER_IMAGE}" != *:latest ]]; then
    log "Tagging as latest: ${DOCKER_IMAGE_LATEST}"
    podman tag "${DOCKER_IMAGE}" "${DOCKER_IMAGE_LATEST}"
  fi

  # Push
  local push_start=$SECONDS
  # log "To push, run:"
  # echo "  podman manifest push ${DOCKER_IMAGE} docker://${DOCKER_IMAGE}"
  echo podman manifest push "${DOCKER_IMAGE}" "docker://${DOCKER_IMAGE}"
  podman manifest push "${DOCKER_IMAGE}" "docker://${DOCKER_IMAGE}"

  if [[ -n "${DOCKER_IMAGE_LATEST}" && "${DOCKER_IMAGE}" != *:latest ]]; then
    log "Pushing as latest: ${DOCKER_IMAGE_LATEST}"
    podman manifest push "${DOCKER_IMAGE}" "docker://${DOCKER_IMAGE_LATEST}"
  fi
  local push_duration=$(( SECONDS - push_start ))

  # Timing summary
  log "--- Timing summary ---"
  for platform in "${!build_durations[@]}"; do
    log "  Build ${platform}: $(format_duration ${build_durations["${platform}"]})"
  done
  if (( copy_happened )); then
    log "  Copy images: $(format_duration ${copy_duration})"
  fi
  log "  Push: $(format_duration ${push_duration})"
  log "  Total: $(format_duration $(( SECONDS - builds_start )))"
}

build_local_only() {
  log "Building local image only..."

  export BUILDKIT_PROGRESS=plain

  # Detect native platform
  local native_arch
  native_arch="$(uname -m)"
  case "${native_arch}" in
    x86_64)  native_arch="amd64" ;;
    aarch64) native_arch="arm64" ;;
  esac
  local native_platform="linux/${native_arch}"

  local -a build_args=("${BUILD_BASE_ARGS[@]}")
  build_args+=("--platform" "${native_platform}")
  if [[ -n "${DOCKER_IMAGE_LATEST}" && "${DOCKER_IMAGE}" != *:latest ]]; then
    build_args+=("-t" "${DOCKER_IMAGE_LATEST}")
  fi

  build_args+=("-t" "${DOCKER_IMAGE}")

  echo docker build \
    "${build_args[@]}" \
    "${DOCKER_BUILD_CONTEXT}"

  docker build \
    "${build_args[@]}" \
    "${DOCKER_BUILD_CONTEXT}"
}

#=============================================================================
# MAIN
#=============================================================================
resolve_desktop_release() {
  local release="${HERMES_DESKTOP_RELEASE:-}" version="${HERMES_DESKTOP_VERSION:-}"
  local assets=https://hermes-assets.nousresearch.com/releases/tag
  local api="https://api.github.com/repos/NousResearch/hermes-agent/releases/tags/${HERMES_TAG}"
  if [[ -z "${release}" && "${HERMES_TAG}" =~ ^rc\.[0-9]+-v([0-9.]+)$ ]]; then
    release="${HERMES_TAG}"
    version="${version:-${BASH_REMATCH[1]}}"
  fi
  if [[ -z "${release}" || -z "${version}" ]]; then
    local token="${GITHUB_TOKEN:-${GH_TOKEN:-}}" response status link
    local -a auth=()
    [[ -z "${token}" ]] || auth=(-H @<(printf 'Authorization: Bearer %s\n' "${token}"))
    response="$(curl -sS --retry 3 -m 60 "${auth[@]}" -w '\n%{http_code}' "${api}")" || die "cannot reach ${api}"
    status="${response##*$'\n'}"
    case "${status}" in
      200) ;;
      403|429) die "GitHub API rate limit (HTTP ${status}): set GITHUB_TOKEN, or HERMES_DESKTOP_RELEASE and HERMES_DESKTOP_VERSION" ;;
      404) die "no GitHub release '${HERMES_TAG}' in NousResearch/hermes-agent: cannot resolve the Hermes Desktop release" ;;
      *) die "GitHub API returned HTTP ${status} for ${api}" ;;
    esac
    link="$(grep -oE "${assets}/[A-Za-z0-9._-]+/HermesBundled-[0-9.]+-linux-x86_64\.AppImage" <<< "${response}" | sed -n 1p || true)"
    [[ -n "${link}" ]] || die "release '${HERMES_TAG}' links no Linux x86_64 Hermes Desktop AppImage: cannot resolve the release"
    link="${link#"${assets}/"}"
    release="${release:-${link%%/*}}"
    link="${link##*/HermesBundled-}"
    version="${version:-${link%-linux-x86_64.AppImage}}"
  fi
  DESKTOP_RELEASE="${release}"
  DESKTOP_VERSION="${version}"
  log "Hermes Desktop ${DESKTOP_VERSION} (release ${DESKTOP_RELEASE})"
}

# configure_image tools|desktop|custom
configure_image() {
  local image="$1" repo dockerfile context="" tag="${HERMES_TAG}${TAG_SUFFIX}"
  local -a args=()

  case "${image}" in
    tools)
      repo="${TOOLS_REPO}"
      dockerfile=../scripts/hermes/Dockerfile
      ;;
    desktop)
      repo="${DESKTOP_REPO}"
      dockerfile=../scripts/hermes-desktop/Dockerfile
      args+=(
        "--build-arg" "HERMES_DESKTOP_VERSION=${DESKTOP_VERSION}"
        "--build-arg" "HERMES_DESKTOP_RELEASE=${DESKTOP_RELEASE}"
      )
      if [[ "${TARGET}" == both ]]; then
        args+=("--build-arg" "TOOLS_TAG=${tag}")
      fi
      # The tools image must come from the registry, except when this run has just built it locally.
      if [[ "${MODE}" != onlylocal ]]; then
        if (( DOCKER_IS_PODMAN == 1 )); then args+=("--pull=always"); else args+=("--pull"); fi
      elif [[ "${TARGET}" == desktop ]]; then
        if (( DOCKER_IS_PODMAN == 1 )); then args+=("--pull=newer"); else args+=("--pull"); fi
      fi
      ;;
    custom)
      repo="${HERMES_IMAGE_REPO:-${TOOLS_REPO}}"
      dockerfile="${CUSTOM_DOCKERFILE:-../scripts/hermes/Dockerfile}"
      context="${CUSTOM_CONTEXT}"
      ;;
  esac

  DOCKER_IMAGE="${repo}:${tag}"
  DOCKER_IMAGE_LATEST=
  if (( LATEST == 1 )); then
    DOCKER_IMAGE_LATEST="${repo}:latest"
  fi
  DOCKER_BUILD_CONTEXT="${context:-$(cd "${SCRIPT_DIR}" && dirname "${dockerfile}")}"
  BUILD_BASE_ARGS=(
    "-f" "${dockerfile}"
    "--build-arg" "buildtime=${BUILDTIME}"
    "--build-arg" "BASE_TAG=${HERMES_TAG}"
    "${args[@]}"
  )
  local arg
  local -a extra=()
  read -ra extra <<< "${HERMES_BUILD_ARGS:-}"
  for arg in "${extra[@]}"; do
    BUILD_BASE_ARGS+=("--build-arg" "${arg}")
  done
}

usage() {
  sed -n '/^# Build & push/,/^#=====/p' "$0" | sed '/^#=====/d;s/^#$//;s/^# //'
}

parse_args() {
  TARGET="${HERMES_TARGET:-}"
  TAG_SUFFIX="${HERMES_TAG_SUFFIX:-}"
  LATEST="${HERMES_LATEST:-}"
  DRY_RUN="${HERMES_DRY_RUN:-0}"
  MODE=
  while (( $# > 0 )); do
    case "$1" in
      --target) [[ $# -ge 2 ]] || die "--target needs a value"; TARGET="$2"; shift ;;
      --target=*) TARGET="${1#*=}" ;;
      --tag-suffix) [[ $# -ge 2 ]] || die "--tag-suffix needs a value"; TAG_SUFFIX="$2"; shift ;;
      --tag-suffix=*) TAG_SUFFIX="${1#*=}" ;;
      --latest) LATEST=1 ;;
      --no-latest) LATEST=0 ;;
      --dry-run) DRY_RUN=1 ;;
      -h|--help) usage; exit 0 ;;
      login|check|onlylocal) [[ -z "${MODE}" ]] || die "more than one mode"; MODE="$1" ;;
      *) die "unknown argument '$1' (see --help)" ;;
    esac
    shift
  done

  if (( CUSTOM_IMAGE == 1 )); then
    [[ -z "${TARGET}" ]] || die "--target does not combine with HERMES_IMAGE_REPO/HERMES_DOCKERFILE/HERMES_BUILD_CONTEXT"
    TARGET=custom
  fi
  TARGET="${TARGET:-both}"
  case "${TARGET}" in
    tools|desktop|custom) IMAGES=("${TARGET}") ;;
    both) IMAGES=(tools desktop) ;;
    *) die "unknown target '${TARGET}' (tools, desktop, both)" ;;
  esac
  if [[ -z "${LATEST}" ]]; then
    if [[ -z "${TAG_SUFFIX}" ]]; then LATEST=1; else LATEST=0; fi
  fi
  [[ "${LATEST}" == 0 || "${LATEST}" == 1 ]] || die "HERMES_LATEST must be 0 or 1"
  readonly TARGET TAG_SUFFIX LATEST DRY_RUN MODE
}

print_plan() {
  local image
  echo "mode: ${MODE:-build and push}; platforms: ${PLATFORMS[*]}; remote arm64: ${REMOTE_ARM64_CONNECTION:-none}"
  for image in "${IMAGES[@]}"; do
    configure_image "${image}"
    echo "${image}: ${DOCKER_IMAGE}${DOCKER_IMAGE_LATEST:+ and ${DOCKER_IMAGE_LATEST}}"
    echo "  context ${DOCKER_BUILD_CONTEXT}; ${BUILD_BASE_ARGS[*]}"
  done
}

main() {
  local main_start=$SECONDS image
  parse_args "$@"
  setup_environment

  if [[ " ${IMAGES[*]} " == *" desktop "* && "${MODE}" != login && "${MODE}" != check ]]; then
    resolve_desktop_release
  fi

  if (( DRY_RUN == 1 )); then
    print_plan
    return
  fi

  case "${MODE}" in
    login)
      ensure_docker_login
      ;;
    check)
      if [[ -z "${REMOTE_ARM64_CONNECTION}" ]]; then
        die "REMOTE_ARM64_CONNECTION is not set"
      fi
      ensure_remote_arm64_connection
      log "Remote arm64 connection OK"
      exit 0
      ;;
    *)
      ensure_docker_login
      for image in "${IMAGES[@]}"; do
        configure_image "${image}"
        log "Image ${image}: ${DOCKER_IMAGE}"
        if [[ "${MODE}" == onlylocal ]]; then
          build_local_only
        elif (( DOCKER_IS_PODMAN == 1 )); then
          build_with_podman
        else
          build_with_docker
        fi
      done
      ;;
  esac

  log "Total time: $(format_duration $(( SECONDS - main_start )))"
}

# Run main and ensure cleanup
cleanup() {
  stop_podman_vm_if_started || true
  # Remove the throwaway docker config dir created for a token login (secrets).
  if [[ -n "${TOKEN_LOGIN_CONFIG_DIR:-}" && -d "${TOKEN_LOGIN_CONFIG_DIR}" ]]; then
    rm -rf "${TOKEN_LOGIN_CONFIG_DIR}"
  fi
}
trap cleanup EXIT
main "$@"
