# GB10 patch stack on upstream stable

Base: upstream `v7.3.10`. Source of the patches: Canonical `linux-nvidia` git, tag
`Ubuntu-nvidia-7.3-7.3.0-1003.3_26.04.1` (849 commits on top of `v7.3`), plus one commit from
`Ubuntu-nvidia-7.0-7.0.0-1027.28_24.04.1`. The stacks on `v7.3.9` and `v7.3.10` have each been
built, booted and used for single-node GPU inference on one DGX Spark; `v7.3.10` also runs a four-node
TP group over RoCE.
Compile success says nothing about boot or function.

## Files

| File                 | Purpose                                                                         |
|----------------------|---------------------------------------------------------------------------------|
| `stack.sh`           | stages `fetch`, `apply`, `resume`, `export`, `genconfig`, `config`, `kernel`, `nvidia` |
| `series.txt`         | ordered source shas (group, subject); `apply` cherry-picks them with `-x`       |
| `classify.py`        | produces `classification.tsv` and `series.txt` from `all_commits.tsv` + `cherry.txt` |
| `classification.tsv` | all 849 commits (+1 extra) with class and group                                 |
| `patches/`           | `git format-patch` of the final stack, `BASE` names the upstream tag            |
| `rr-cache/`          | recorded conflict resolutions (git rerere), replayed by `apply`                 |
| `config.gb10`        | arm64 `nvidia` flavour config exported from the Canonical annotations           |
| `logs/`              | one log per stage, `config_dropped.txt`, `apply_skipped.txt`                    |

Replay on a newer tag: `export STABLE_TAG=v7.3.11`, then `./stack.sh fetch`, `apply`, `export` and
`config` (full procedure: `obs/README.md`, "Bump to a new v7.3.y"). On a new conflict the script
stops; resolve, `git add`, `git cherry-pick --continue`, then `./stack.sh resume`. Do not edit
`stack.sh` while a stage is running.

## Stack: 99 commits

| Group              | Commits | Content                                                                                  | Why GB10 needs it                                                          |
|--------------------|--------:|------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|
| `r8127`            |      10 | Realtek RTL8127 10GbE driver, r8169 ID removal                                           | module `r8127` is loaded on the sparks                                     |
| `ffa-ec`           |      19 | `nvidia-ffa-ec`, FFH offset handler, early FF-A probe, ACPI dep handling, GICv3 SGI      | embedded controller services over FF-A (firmware 1.2 on a GB10)            |
| `mt8901-pinctrl`   |      10 | MT8901 pinctrl with ACPI, wake EINT, virtual GPIOs, gpiolib-acpi debounce                | GPIO and wake sources of the MediaTek southbridge                          |
| `mtk-xhci`         |       7 | xhci-plat/xhci-mtk-v2 ACPI PM, MT89xx quirks, UCSI vendor _DSM to disable USB4           | USB host; USB4 disable is for GB10 OEM boards                              |
| `mtk-power-wrap`   |      11 | SSPM control interface, `power_wrap`, PCI sleep hardening                                | `mtk_pwrap NVDA6210:00` probes on a GB10 and manages 59 devices            |
| `cx7-pcie-hotplug` |       1 | `mtk-pcie-hotplug` (ACPI `MTKP0001`)                                                     | module is loaded on the sparks, handles ConnectX-7 presence                |
| `mtk-i2c-spi`      |       3 | i2c-mt65xx ACPI/MT8901, suspend; spi-mt65xx ACPI                                         | I2C/SPI controllers are ACPI devices under power_wrap                      |
| `smmu-igpu`        |       4 | io-pgtable contiguous bit, DGX Spark iGPU default domain DMA, ID list, ID range          | iGPU IOMMU setup (`iommu.passthrough=0` on the cmdline)                    |
| `sbsa-gwdt`        |       4 | `early_enable`, stop/park around system sleep for the MediaTek implementation            | firmware-armed MediaTek SBSA watchdog                                      |
| `cppc-autosel`     |       1 | `cppc_cpufreq.auto_sel_mode` boot parameter                                              | `/etc/modprobe.d/cppc_cpufreq.conf` sets `auto_sel_mode=1` on the sparks   |
| `hierarchical-lpi` |      28 | ACPI `_LPI` hierarchy through genpd, pmdomain/cpuidle fixes                              | stock kernel logs "ACPI: hierarchical LPI coordination enabled" on a GB10  |
| `page-order`       |       1 | `ARCH_FORCE_MAX_ORDER` default 13 with `ARCH_THUNDER` + 4K pages (from the 7.0 tree)     | stock 7.0.0-1027-nvidia runs order 13; Canonical dropped the patch in 7.3  |

Provenance: 97 commits are vendor-only (NVIDIA/MediaTek SAUCE carried through the
`linux-nvidia-6.11/6.14/6.17/-bos` trees, never merged upstream), 1 is an Ubuntu SAUCE (`page-order`),
1 is an upstream commit from linux-next (`watchdog: sbsa_gwdt: add early_enable module parameter`,
not in v7.3.10). Three of the SAUCE commits are backports of mailing-list postings (CPPC autonomous
mode, sbsa_gwdt stop across sleep, GICv3 SGI). Nothing in the stack is already in `v7.3.10`; the only
required commit that is (`firmware: arm_ffa: Compare notify_id ...`) is dropped by patch-id.

## Dependencies pulled in

None beyond the groups above. `ACPI: battery: clear consumer dependencies` and the GICv3 SGI commit
are kept inside `ffa-ec` because they belong to the same Launchpad series, not because the build
needed them. The first build with 68 commits (without `hierarchical-lpi`, battery, USB4 and
`page-order`) was not run; the build of the 98-commit stack compiled without adding anything.

## Conflicts while applying onto v7.3.9

| File                           | Source commit                               | Stable side                                                         | Resolution                                                         | Confidence |
|--------------------------------|---------------------------------------------|---------------------------------------------------------------------|--------------------------------------------------------------------|------------|
| `drivers/usb/host/xhci-ring.c` | xhci-mtk-v2 ACPI PM                         | typo fix in the same comment                                        | NVIDIA comment text, comment only                                  | high       |
| `drivers/watchdog/sbsa_gwdt.c` | park the watchdog around system sleep       | `caf844d1fc04` moved version/heartbeat/WS0 block behind the IRQ setup | keep NVIDIA's early `sbsa_gwdt_get_version()`, use the moved block | high       |

New conflicts while applying onto v7.3.10 (the two above replayed from `rr-cache/`):

| File                                               | Source commit                         | Stable side                                            | Resolution                                                                                   | Confidence |
|----------------------------------------------------|---------------------------------------|--------------------------------------------------------|----------------------------------------------------------------------------------------------|------------|
| `drivers/pinctrl/mediatek/pinctrl-mtk-common-v2.c` | pinctrl: mediatek: add ACPI support   | `e21dfb788da1` checks the `of_iomap()` result for NULL | NVIDIA's `of_iomap()`/`ioremap()` selection with the stable NULL check                       | high       |
| `drivers/watchdog/sbsa_gwdt.c`                     | stop the watchdog across system sleep | `b321d0765a90` programs WOR in `sbsa_gwdt_resume()`    | NVIDIA side, the resume callback is gone; `sbsa_gwdt_hw_start()` programs WOR on every start | medium     |

The commit that adds `mtk-pcie-hotplug` also edits `debian.nvidia/config/annotations`; `stack.sh`
drops paths below `debian*/` from picked commits.

## Config

`config.gb10` is the annotations export (identical to the reference build). `stack.sh config` sets
`PAGE_BLOCK_MAX_ORDER=13`, empties the Canonical key options, sets `LOCALVERSION=-gb10` and fails if
`ARCH_FORCE_MAX_ORDER` or `PAGE_BLOCK_MAX_ORDER` is not 13.

Options of the NVIDIA config that are off in the stack build:

- Left out on purpose: `SND_SOC_MT8901*`, `SND_SOC_SOF_MT8901`, `SND_SOC_MTK_SDCA`, `SOUNDWIRE_MTK*`
  (audio), `NVGRACE_EGM`, `VFIO_CXL`, `CXL_RESET`, `RESCTRL_IOMMU`, `ARM_SMMU_V3_KEXEC`, `ARM_LFA`,
  `ARM_SMCCC_CACHE`, `ARM64_WORKAROUND_NC_TO_NGNRE`, `PREFERRED_CPU`, `STEAL_GOVERNOR` (datacenter
  platforms), `UBUNTU_HOST`, `VERSION_SIGNATURE`, `LOCK_DOWN_IN_SECURE_BOOT`,
  `SECURITY_PERF_EVENTS_RESTRICT`, `ANDROID_BINDER*` as module, `EC_LENOVO_YOGA_SLIM7X`,
  `PHY_QCOM_MIPI_CSI2` (generic Ubuntu SAUCE).
- Toolchain of the build host, not the tree: `RUST*`, `CC_HAS_*`, `ARM64_LSUI`, `AS_HAS_LSUI`,
  `OPENSSL_SUPPORTS_ML_DSA`, `TOOLS_SUPPORT_RELR` (the reference build loses the same ones).
- Not in mainline 7.3.10 for other reasons: `AMCC_QT2025_PHY`, `DRM_TYR`, `CPUFREQ_DT_RUST` (Rust),
  `INTEL_SSEI`, `PHY_GOOGLE_USB`, `SATA_INIC162X`.

No vendor option of the required groups was dropped.

## Deliberately left out

| Group                       | Commits | Reason                                                                                   |
|-----------------------------|--------:|------------------------------------------------------------------------------------------|
| `audio-mt8901`              |      35 | MT8901 SoundWire/ASoC/SOF, HDA ACPI S3 fixes; `snd_sof_mt8901` is loaded but unused here |
| `cppc-upstream-series`      |      34 | upstream CPPC rework that replaced the SAUCE in Canonical's tree; see below              |
| `gds-nvidia-fs`             |       4 | NVMe/NFS hooks for GPUDirect Storage; `nvidia_fs` has refcount 0 on the sparks           |
| `mpam-resctrl`              |      83 | Grace/Vera MPAM                                                                          |
| `grace-virt-egm-vfio`       |      49 | Grace GPU passthrough, EGM                                                               |
| `cxl`                       |      35 | CXL Type-2/3, reset                                                                      |
| `vera-lfa-tegra410`         |      32 | Tegra410/Vera/Rigel, LFA, BPMP, perf events                                              |
| `vera-sched-steal`          |      17 | preferred CPUs, steal governor, SMT packing                                              |
| `smmu-kdump`                |      16 | kdump stream table adoption                                                              |
| `generic-perf`              |       4 | veth queue count, `min_free_kbytes`, KIOXIA NVMe quirk (the quirk is in v7.3.9)          |
| `aspeed-bmc`, `datacenter-pci`, `n1x-laptop` | 5 | BMC, DPC, laptop keyboard                                                   |
| `ubuntu-sauce`, `ubuntu-backport` | 260 | AppArmor 5.1, lockdown, Qualcomm/Intel/AMD enablement, Ubuntu tooling               |
| `ubuntu-nvidia-packaging-config` | 175 | `debian*/`, annotations, release commits                                            |

CPPC choice: Canonical first carried the single SAUCE commit (`auto_sel_mode` boot parameter), then
reverted it and took a 34-commit upstream series that provides the same parameter plus `_CPC`
validation and hotplug/suspend fixes. Four commits of that series are already in v7.3.9. The stack
uses the single SAUCE commit. It applies cleanly on v7.3.9 and v7.3.10; whether it behaves the same as the
series there is untested. Once the base contains the upstream series, drop `cppc-autosel`.

## What to check when upstream moves

New `v7.3.y` (mechanics: `obs/README.md`, "Bump to a new v7.3.y"):

- `obs/kernel_obs_sync.py status` reports a newer `v7.3.y` on kernel.org.
- After `apply`, read `logs/apply_skipped.txt`: a commit lands there when its cherry-pick came out
  empty, i.e. the new base already contains the change. Remove it from `series.txt`.
- A commit that went upstream in a changed form does not come out empty. It conflicts or applies on
  top of the upstream version. `apply` cannot tell, so check the four candidates below by hand.
- A new conflict means the stable side touched the same code: record it in the conflict table above
  and keep the new `rr-cache/` entry.
- Never apply the exported `patches/` of the old base to the new tarball: GNU patch and `git am`
  accept hunks at an offset, and the `0034` hunk in `watchdog-parameters.rst` then lands in another
  driver's section. `apply` (cherry-pick) followed by `export` places it correctly.

Candidates for removal, each with the upstream posting to watch:

| Patch  | Group          | Subject                                         | Watch                                                                                                         | Drop when                                               |
|--------|----------------|-------------------------------------------------|---------------------------------------------------------------------------------------------------------------|---------------------------------------------------------|
| `0028` | `cppc-autosel` | cpufreq: CPPC: add autonomous mode boot param   | <https://lore.kernel.org/lkml/20260424201814.230071-1-sumitg@nvidia.com/>                                     | the base has the 34-commit CPPC series (4 are in 7.3.9) |
| `0034` | `sbsa-gwdt`    | watchdog: sbsa_gwdt: add early_enable parameter | linux-next `11f93e639d51`, <https://patch.msgid.link/20260817023838.6459-1-ot_zexin.wang@mediatek.com>        | the commit is in the base tag                           |
| `0035` | `sbsa-gwdt`    | watchdog: sbsa_gwdt: stop the watchdog (sleep)  | <https://lore.kernel.org/r/20260912182107.1156221-1-dcemin@nvidia.com>                                        | merged; then recheck `0089` and `0091` (same driver)    |
| `0029` | `ffa-ec`       | irqchip/gic-v3: Allow unused SGIs for drivers   | <https://patchwork.kernel.org/project/linux-arm-kernel/patch/20240813033925.925947-1-sdonthineni@nvidia.com/> | not expected, the posting was not taken upstream        |

```bash
cd linux && git fetch stable --tags
git log --oneline <old tag>..<new tag> -- drivers/watchdog/sbsa_gwdt.c drivers/cpufreq/cppc_cpufreq.c drivers/acpi/cppc_acpi.c drivers/irqchip/irq-gic-v3.c
git tag --contains 11f93e639d51 | grep -E '^v7\.'     # needs linux-next or mainline fetched
```

The other 95 commits are vendor-only with no upstream posting recorded in their messages; they stay
until NVIDIA or MediaTek upstream the drivers.

New Canonical tag (`NV_REF` in `stack.sh`, repo `linux-nvidia` `resolute`):

- Canonical adds, reverts and replaces SAUCE commits between uploads (the CPPC commit is an example).
  Compare the new tag against `series.txt` before a bump that is meant to pick up vendor fixes.
- `all_commits.tsv` and `cherry.txt` are inputs of `classify.py` and are not regenerated by
  `stack.sh`. They correspond to `git log --reverse --format='%H%x09%s' v7.3..$NV_REF` and
  `git cherry $STABLE_TAG $NV_REF v7.3`; rerun `classify.py` afterwards and review new commits that
  fall into a required group.
- The `page-order` commit comes from the 7.0 tree (`NV70_REF`) because Canonical dropped it in 7.3.

New series (`v7.4`):

- Canonical's tree for that series becomes the patch source: new `NV_REF`, regenerate the inputs
  above against the new `vX.Y`, rerun `classify.py`.
- `config.gb10` is the annotations export of the 7.3 tree and has to be exported again.
- `rr-cache/` resolutions are tied to the conflicting text and may not replay.
- `obs/kernel_obs_sync.py status` only looks at `v7.3.y` of the staged series.
- Recheck "Deliberately left out": the reasons are stated against 7.3.9.

## Open points and things to verify at first boot

- `hierarchical-lpi` (28 commits in pmdomain, cpuidle, ACPI processor idle) is the largest and most
  invasive group. It is in because the stock kernel enables it on this board. Without it mainline
  falls back to platform-coordinated LPI (inferred from the code, not tested).
- AppArmor: the stack has mainline AppArmor only. Ubuntu 24.04 userland expects the 5.1 SAUCE for
  userns restriction and fine-grained network mediation; profiles using those features load with
  reduced enforcement (inferred).
- Boot parameters must match the stock kernel: `initcall_blacklist=tegra234_cbb_init`,
  `pci=pcie_bus_safe`, `cma=128M`, `iommu.passthrough=0`. `power_wrap` is built in here as in the
  stock kernel; NVIDIA's display-reset workaround blacklists `power_wrap_init`.
- KHO: `KEXEC_HANDOVER=y`, `KEXEC_HANDOVER_ENABLE_DEFAULT` off, so no `kho=off` is needed.
- Out-of-tree modules of the stock kernel that this stack does not provide: `nvidia_fs`,
  `mstflint_access` (sources are not in the 7.3 tree as kernel commits), `snd_sof_mt8901`.
- Check after boot: `ACPI: hierarchical LPI coordination enabled`, `mtk_pwrap` probe, FF-A devices
  under `/sys/bus/arm_ffa/devices`, `r8127` link, ConnectX-7 netdevs and VFs, `cppc_cpufreq`
  `auto_sel_mode`, `/proc/buddyinfo` showing 14 orders, GPU clocks, watchdog not firing.
