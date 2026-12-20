# obs (linux-gb10)

`kernel_obs_sync.py` turns the GB10 patch stack (`../patches/`, `../config.gb10`, `../config.tweaks`) plus the pristine kernel.org tarball into the Debian source package `linux-gb10` for OBS. Python 3.12, stdlib only; needs `dpkg-dev`, `git`, `tar`, `make`, optionally `gpg`. The OBS write commands (`setup-project`, `upload`) refuse to run without `--yes-really-upload`.

## Commands

```bash
./kernel_obs_sync.py prepare --tarball <path>/linux-<ver>.tar.xz  # -> work.local/sources/linux-gb10/
./kernel_obs_sync.py verify        # tree == git HEAD of the stack, config == ../build/.config
./kernel_obs_sync.py status        # staged version vs newest v7.3.y on kernel.org (--exit-code for CI)
./kernel_obs_sync.py setup-project --project home:<user>:gb10 --yes-really-upload
./kernel_obs_sync.py upload        --project home:<user>:gb10 --yes-really-upload
```

`prepare` checks the tarball against kernel.org `sha256sums.asc` (and, best effort, the GPG signature of that file), checks that the stack branch is clean and has as many commits as patches, then runs `dpkg-source -b` and `dpkg-source -x`. Output: `linux-gb10_<ver>.orig.tar.xz` (byte-identical to kernel.org), `.debian.tar.xz`, `.dsc` (with `OBS-DCH-RELEASE: 1`) and `_constraints` (60 G disk, 16000 M memory, 8 jobs).

## Bump to a new v7.3.y

1. `export STABLE_TAG=v7.3.11`, then `../stack.sh fetch && ../stack.sh apply`. On a conflict: resolve, `git add`, `git cherry-pick --continue`, `../stack.sh resume`. Review the result as described in `../STACK_NOTES.md`, "What to check when upstream moves".
2. `../stack.sh export && ../stack.sh config`. `export` regenerates `../patches/` and `../patches/BASE`, `config` writes the `../build/.config` that `verify` compares against.
3. `./kernel_obs_sync.py prepare --tarball <linux-7.3.11.tar.xz>` (omit `--tarball` to download it). The version comes from `../patches/BASE`, the Debian revision starts again at `-1` and `debian/changelog` is generated; `--rev N` is only for a packaging-only rebuild of the same upstream version.
4. `./kernel_obs_sync.py verify`
5. Test build (below), install the packages on one host and boot it.
6. Bump the `STABLE_TAG` default in `../stack.sh` and the base in `../STACK_NOTES.md`, then commit `../patches/`, `../rr-cache/` and, if changed, `../series.txt`.
7. `upload`: it replaces every file of the OBS package with the staged ones (the `.orig.tar.xz` of the old version is removed) and commits with `osc`, which it looks for next to the Python interpreter first.

Hosts pick the new kernel up through the metapackage `linux-gb10`, which depends on the exact image and headers version. The `dgx_prepare` role installs it with `dgx_gb10_kernel_package_state: latest`, so every run of the `gb10_kernel` tasks upgrades an installed `linux-gb10`; `present` installs once and leaves upgrades to `apt install linux-gb10`. The new kernel is a new kernel release, so DKMS builds the NVIDIA modules for it at install time and the host boots it at the next reboot.

## OBS project

`setup-project` writes the project meta and prjconf: repositories `xUbuntu_24.04` and `xUbuntu_26.04`, `aarch64`, each with the paths `update`, `universe-update`, `standard`, `universe` in that order. The first path has the highest priority, so the build uses the compiler of the update pocket (gcc 13.3 on 24.04; the release pocket has 13.2, which turns `CONFIG_CC_HAS_ASM_GOTO_OUTPUT` off). An existing project keeps its paths until `setup-project` is run again.

## Package layout

- `debian/patches/`: the stack patches verbatim, `series` in order. dpkg-source applies them with GNU patch; the git renames, new-file modes and deletions needed no special handling (the exec bits of the r8127 files survive, verified).
- `debian/config.gb10` + `debian/config.tweaks` (the same file as `../config.tweaks`): `debian/rules gb10-config` copies the config, applies the tweaks, runs `olddefconfig` and fails unless `ARCH_FORCE_MAX_ORDER` and `PAGE_BLOCK_MAX_ORDER` are 13, `LOCALVERSION` is `-gb10` and `make kernelrelease` matches the package name.
- Binary packages: `linux-image-<ver>-gb10`, `linux-headers-<ver>-gb10`, `linux-tools-<ver>-gb10` (only `cpupower`, in `/usr/lib/linux-tools/<ver>-gb10/` for the `linux-tools-common` wrapper that `nv-cpu-governor.service` calls), metapackage `linux-gb10`. Build reuses the kernel's own `scripts/package/builddeb` (maintainer scripts run `run-parts` over `/etc/kernel/*.d`).
- Templates (`control.in`, `rules`, `copyright`) live in `debian-template/`.

## Deliberately left out

- `linux-libc-dev` (would shadow the distro package), the `-dbg` package, `make headers` (only needed for libc-dev).
- No config change beyond the stack.sh tweaks: module signing (throwaway key per build), BTF and debug info stay as in `config.gb10`.
- No signing of the `.dsc`, no epoch.

## Test build

```bash
dpkg-source --no-copy -x work.local/sources/linux-gb10/linux-gb10_<ver>-1.dsc work.local/build/linux-gb10-<ver>
cd work.local/build/linux-gb10-<ver> && DEB_BUILD_OPTIONS=parallel=8 dpkg-buildpackage -b -uc -us   # in tmux
```

Measured on v7.3.9 (DGX Spark, `parallel=8`):

- Wall time 1826 s (30.5 min, `parallel=8`, 20-core DGX Spark, gcc 13.3), plus about 2 min for the headers-only repack.
- Build dir `du`: 4.3 G after 4 min, 14 G after 15 min, 22 G after 21 min, 31 G after 28 min, 36 G at the end (35 G of it the source tree). The 60 G in `_constraints` leaves headroom.
- Packages: `linux-image-7.3.9-gb10` 139.6 MB (836 MB installed), `linux-headers-7.3.9-gb10` 11.0 MB (63 MB installed), `linux-gb10` 1.5 kB.
- Modules are shipped as plain `.ko` (stripped), `modules.dep*` is generated by `modules_install` at build time; `debian/rules` adds `depmod -a <ver>` to the image `postinst` ahead of the `run-parts` over `/etc/kernel/*.d`, because the shipped index does not know out-of-tree modules under `updates/` and `mkinitramfs` only runs `depmod` inside its staging directory.
- `debian/rules` creates the device tree directories of the image package before `builddeb`: the parallel `dtbs_install` runs `install -D` for many files of one directory at once, and the rust-coreutils `install` of Ubuntu 26.04 fails when two of them create the same directory.
- A rebuild with the same kernel release (a new Debian revision) keeps the DKMS modules of the old build in `updates/dkms/`. `nvidia-dkms` registers them under the dpkg architecture name (`arm64`), the DKMS kernel hook looks for `aarch64`, builds again and aborts on the installed files. The `dgx_prepare` role installs `/etc/kernel/postinst.d/00-dkms-arch-alias`, which unbuilds the `arm64` registration first.
- The headers package contains `.config`, `Module.symvers` and the arm64 `scripts/` binaries; NVIDIA 580.196.07 and 620.73.04 build against it alone (vermagic `7.3.9-gb10 SMP preempt mod_unload modversions aarch64`).
