# SGLang Test Log: Qwen4-35B-A3B-NVFP4 (RadixArk), 1 Node standalone (DGX Spark), TP=1, v1.0.0-sm121, first run on the GB10 mainline kernel 7.4.0 with driver 620.73.04

First boot and first GPU inference on the GB10 patch stack rebased to upstream v7.4. The run closes the chain patch stack -> OBS build -> install through the `gb10_kernel` tasks of `dgx_prepare` -> DKMS build of the NVIDIA modules -> boot -> inference on one node. Same host, image, model and harness as the run on `7.3.10-gb10` one day earlier, which is the baseline here. Four-node run on 7.3.10: `../../sglang_nn4_tp4_ep4/qwen-4-35b-a3b-nvfp4/TESTLOG_nv620.73.04_k7.3.10-gb10_sglang-1.0.0-sm121_qwen-4-35b-a3b-nvfp4_4n.md`.

## Environment

| Component | Value                                                                                                                         |
|-----------|-------------------------------------------------------------------------------------------------------------------------------|
| Kernel    | `7.4.0-gb10` (GB10 patch stack on upstream v7.4, 98 patches, OBS package `7.4-1+1.1`), Secure Boot off; before: `7.3.10-gb10` |
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 620.73.04 from DKMS (`nvidia-dkms-620-open`), `NVreg_CoherentGPUMemoryMode=numa`  |
| Node      | 1x DGX Spark (standalone podman host, not a cluster node)                                                                     |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121`                                                                                        |
| Model     | `RadixArk/Qwen4-35B-A3B-NVFP4` (quant `modelopt_mixed`, Qwen4ExpForConditionalGeneration + Qwen4ExpForCausalLMMTP)            |
| Launcher  | `scripts/run_standalone.sh` `PRESET=qwen4_radixark`, `--decode-log-interval 10`                                               |
| KV        | `kv_cache_dtype: auto` -> `fp4_e4m3_block16`, `max_total_num_tokens` 2155840                                                  |
| Spec      | NEXTN on the built-in MTP layer, 3 steps / topk 1 / 4 draft tokens                                                            |
| Patches   | 70 `Patched` lines                                                                                                            |
| Date      | 2026-12-21, container start 16:17:32 UTC, ready 16:23:44 UTC, GSM8K 16:23:44-16:34:06 UTC                                     |

Verified from `uname`, `nvidia-smi`, `/proc/driver/nvidia/params`, `dkms status` and the server log.

## Install and boot

- The `gb10_kernel` tasks upgraded the metapackage `linux-gb10` from `7.3.10-1+1.1` to `7.4-1+1.1` (`dgx_gb10_kernel_package_state: latest`): 1 changed, 0 failed. DKMS built 620.73.04 for `7.4.0-gb10` without changes to the driver source (vermagic `7.4.0-gb10 SMP preempt mod_unload modversions aarch64`).
- The initramfs of the new kernel contains the NVIDIA modules, the GSP firmware, the EDID blob, `clevis-luks-unlock`, `r8127`, `mlx5_core` and the `NVreg_CoherentGPUMemoryMode` option.
- After the reboot: `ACPI: hierarchical LPI coordination enabled`, `mtk_pwrap` probed (59 devices), 20 FF-A devices, `r8127` link and all ConnectX-7 ports with their VFs up, LUKS unlocked through clevis, CmaTotal 131072 kB, 14 buddy orders, governor `performance`, `sbsa-gwdt` initialized with a 10 s timeout and not fired.
- Kernel log errors are the same as on 7.3.10: `EM: CPUs of ... must have the same capacity`, `mtk-spi ... pwrap probe failed` for three SPI controllers, `mtk_pwrap ... USB4: sspm_ci_set failed to release resources (-19)`, and the failing `swapfile.swap` unit. No Xid, no NVRM error, no Oops.
- Weights 262.2 s plus MTP layer 13.8 s with a cold page cache, server ready 372 s after the container start.

## Method

`gsm8k_chat.py` (`sglang-gsm8k`) on the server host against `127.0.0.1`, concurrency 32, two consecutive 5-minute steps, `max_tokens` 8192, `temperature 0`, thinking on. The JIT kernel cache of the container was warm from earlier runs in both steps; step 1 is the first load after boot. Engine figures are the `gen throughput (token/s)` lines of the server log inside each step window.

## GSM8K

| step | window (UTC)      | engine max tok/s | top-5 median | exact/n | wrong | truncated (8192) | avg completion tokens | latency p50 s | latency p95 s | latency max s |
|------|-------------------|-----------------:|-------------:|--------:|------:|-----------------:|----------------------:|--------------:|--------------:|--------------:|
| 1    | 16:23:44-16:28:55 |           727.46 |       713.92 | 556/563 |     7 |                0 |                   278 |          13.5 |          29.1 |         231.9 |
| 2    | 16:29:15-16:34:06 |           745.12 |       719.98 | 558/566 |     8 |                0 |                   280 |          13.3 |          28.9 |         243.1 |

No `Traceback` in the server log, no failed request, no truncated answer. GPU at 2450 MHz and 67 to 70 C after each step. Mean accept length over the run 3.37. The latency maximum of each step is one request with a long reasoning phase (3960 and 4710 completion tokens).

## Comparison with kernel 7.3.10

One run per kernel, so single measurements.

| figure             | 7.3.10, step 1 | 7.4.0, step 1 | 7.3.10, step 2 | 7.4.0, step 2 |
|--------------------|---------------:|--------------:|---------------:|--------------:|
| ready after s      |            391 |           372 |              - |             - |
| engine max tok/s   |         717.30 |        727.46 |         718.85 |        745.12 |
| top-5 median tok/s |         669.52 |        713.92 |         697.84 |        719.98 |
| exact/n            |        544/552 |       556/563 |        534/547 |       558/566 |
| latency p50 s      |           13.7 |          13.5 |           13.6 |          13.3 |
| latency p95 s      |           30.8 |          29.1 |           28.2 |          28.9 |
| latency max s      |           95.2 |         231.9 |          213.9 |         243.1 |

All throughput figures on 7.4.0 are inside the 700 to 753 tok/s range of the earlier runs on this host (kernels 7.0, 7.3.9, 7.3.10 with driver 620). No regression is visible; the data does not support a statement about an improvement.

## Not covered

- Multi-node operation over RoCE on 7.4.0.
- Suspend and resume, long-running load. The `sbsa_gwdt` and pmdomain governor conflicts of the rebase were resolved by hand and are only exercised here by a normal boot and 10 minutes of load.
- A cold JIT kernel cache.
