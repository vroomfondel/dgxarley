# GB10 patch stack on upstream stable

Base: upstream `v7.3.9`. Source of the patches: Canonical `linux-nvidia` git, tag
`Ubuntu-nvidia-7.3-7.3.0-1003.3_26.04.1` (849 commits on top of `v7.3`), plus one commit from
`Ubuntu-nvidia-7.0-7.0.0-1027.28_24.04.1`. Nothing here has been booted. Compile success says
nothing about boot or function.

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

Replay on a newer tag: `STABLE_TAG=v7.3.10 ./stack.sh fetch && STABLE_TAG=v7.3.10 ./stack.sh apply`.
On a new conflict the script stops; resolve, `git add`, `git cherry-pick --continue`, then
`./stack.sh resume`. Do not edit `stack.sh` while a stage is running.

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
not in v7.3.9). Three of the SAUCE commits are backports of mailing-list postings (CPPC autonomous
mode, sbsa_gwdt stop across sleep, GICv3 SGI). Nothing in the stack is already in `v7.3.9`; the only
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
- Not in mainline 7.3.9 for other reasons: `AMCC_QT2025_PHY`, `DRM_TYR`, `CPUFREQ_DT_RUST` (Rust),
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
uses the single SAUCE commit. It applies cleanly on v7.3.9; whether it behaves the same as the
series there is untested. Once the base contains the upstream series, drop `cppc-autosel`.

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
