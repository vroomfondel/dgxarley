# SGLang Test Log: Qwen4-35B-A3B-NVFP4 (RadixArk), 4 Nodes, TP=4 EP=4 over RoCE, v1.0.0-sm121, first run on the GB10 mainline kernel 7.4.0 with driver 620.73.04

First multi-node run on the GB10 patch stack rebased to upstream v7.4. Same model, image, profile and harness as `TESTLOG_nv620.73.04_k7.3.10-gb10_sglang-1.0.0-sm121_qwen-4-35b-a3b-nvfp4_4n.md` (2026-12-20, kernel 7.3.10) and `TESTLOG_nv580.196.07_sglang-1.0.0-sm121_qwen-4-35b-a3b-nvfp4_4n.md` (2026-12-09, kernel 7.0, driver 580.196.07). Single-node run on the same kernel: `../../standalone_nn1_tp1/qwen-4-35b-a3b-nvfp4/TESTLOG_nv620.73.04_k7.4.0-gb10_sglang-1.0.0-sm121_qwen-4-35b-a3b-nvfp4_1n.md`.

## Environment

| Component | Value                                                                                                                                 |
|-----------|---------------------------------------------------------------------------------------------------------------------------------------|
| Kernel    | `7.4.0-gb10` (GB10 patch stack on upstream v7.4, 98 patches, OBS package `7.4-1+1.1`), Secure Boot off; before: `7.3.10-gb10`         |
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 620.73.04 from DKMS (`nvidia-dkms-620-open`), `NVreg_CoherentGPUMemoryMode=numa` |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                           |
| Network   | NCCL over RoCE: `NET/IB` on `rocep1s0f0v0` + `roceP2p1s0f0v0` (2 rails), `Using network IB`, no socket fallback                       |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121`                                                                                                |
| Model     | `RadixArk/Qwen4-35B-A3B-NVFP4` (quant `modelopt_mixed`, Qwen4ExpForConditionalGeneration + Qwen4ExpForCausalLMMTP)                    |
| KV        | `kv_cache_dtype: auto` -> `fp4_e4m3_block16`, `max_total_num_tokens` 10076928                                                         |
| Spec      | NEXTN on the built-in MTP layer, 3 steps / topk 1 / 4 draft tokens                                                                    |
| Patches   | 73 `Patched` lines                                                                                                                    |
| Date      | 2026-12-21, boot 17:01-17:04 UTC, GSM8K sweep 17:05:04-17:10:43 UTC                                                                   |

Verified from the head log, NCCL init lines, `uname`, `nvidia-smi` and the running pods. `sglang-embed-head` (spark2) was running, co-located with worker 1.

## Install and boot

- The `gb10_kernel` tasks of `dgx_prepare` upgraded `linux-gb10` from `7.3.10-1+1.1` to `7.4-1+1.1` on all four nodes with the SGLang deployments scaled to 0: 1 changed, 0 failed per node. DKMS built 620.73.04 for `7.4.0-gb10`.
- All four sparks were rebooted at the same time. After the boot: driver 620.73.04 loaded, `CoherentGPUMemoryMode: "numa"`, CmaTotal 131072 kB, QSFP ports and SR-IOV VFs up, JuiceFS and NFS mounted, no failed systemd units, no Xid, no NVRM error, watchdog not fired.
- Workers scaled up first, head and embed head 45 s later. `Init parallel` 15.9 s, NCCL `Using network IB`, 48 `via NET/IB` channel lines, none `via NET/Socket`.
- Weights 62.8 s on the head, MTP layer 8.7 s; first load after the reboot, so with a cold page cache. `fired up and ready to roll` at 17:04:33 UTC, about 3 min after the head was scaled up.
- `/health_generate` on the head returned 200, `/health` on the embed head returned 200.

## Method

Same as the 7.3.10 run: `gsm8k_chat.py` (`sglang-gsm8k`), levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192, model card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 20`), thinking on, client on the control node through `kubectl port-forward` to `svc/sglang`. Engine figures come from the head log.

## GSM8K sweep

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | eager batches |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|--------------:|
| n1    |         8 | 17:05:04-17:05:22 |            132.6 |        131.6 |                  1 |                0 |            3.31 |             0 |
| n4    |        32 | 17:05:42-17:06:11 |            412.8 |        383.1 |                  4 |                0 |            3.29 |             0 |
| n8    |        64 | 17:06:31-17:07:07 |            655.8 |        625.4 |                  8 |                0 |            3.27 |             0 |
| n16   |       128 | 17:07:27-17:08:31 |            956.9 |        808.6 |                 16 |                0 |            3.03 |             0 |
| n32   |       256 | 17:08:51-17:10:43 |           1304.6 |       1051.6 |                 32 |                0 |            2.95 |             0 |

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | latency p50 s | latency p95 s | latency max s | failing ids      |
|-------|--------:|------:|-----------------:|----------------------:|-----------|--------------:|--------------:|--------------:|------------------|
| n1    |     8/8 |     0 |                0 |                   272 | none      |           2.1 |           4.9 |           4.9 | -                |
| n4    |   31/32 |     1 |                0 |                   309 | none      |           2.7 |           8.5 |          10.6 | 12               |
| n8    |   63/64 |     1 |                0 |                   270 | none      |           3.4 |           7.5 |           9.4 | 12               |
| n16   | 127/128 |     1 |                0 |                   293 | none      |           4.7 |          13.1 |          27.8 | 16               |
| n32   | 252/256 |     4 |                0 |                   319 | none      |           7.4 |          23.6 |          85.0 | 12, 85, 241, 255 |

No eager batches, no char_runs, no failed requests, no queueing, no answer at the token limit. No `Traceback` and no `NCCL WARN` in the head log, no pod restart.

## Comparison with the earlier kernels

One sweep per kernel, so single measurements per level.

| level | engine max 580 / 7.0 | engine max 620 / 7.3.10 | engine max 620 / 7.4.0 | top-5 median 580 / 7.0 | top-5 median 620 / 7.3.10 | top-5 median 620 / 7.4.0 |
|-------|---------------------:|------------------------:|-----------------------:|-----------------------:|--------------------------:|-------------------------:|
| n1    |                132.6 |                   138.3 |                  132.6 |                  124.9 |                     133.8 |                    131.6 |
| n4    |                398.9 |                   411.1 |                  412.8 |                  381.0 |                     395.8 |                    383.1 |
| n8    |                576.0 |                   616.2 |                  655.8 |                  551.3 |                     577.6 |                    625.4 |
| n16   |                800.0 |                   909.3 |                  956.9 |                  762.2 |                     777.2 |                    808.6 |
| n32   |               1286.3 |                  1131.2 |                 1304.6 |                 1075.1 |                    1068.1 |                   1051.6 |

Client latencies in seconds (the 580 log has none):

| level | p50 7.3.10 | p50 7.4.0 | p95 7.3.10 | p95 7.4.0 | max 7.3.10 | max 7.4.0 |
|-------|-----------:|----------:|-----------:|----------:|-----------:|----------:|
| n1    |        1.9 |       2.1 |        3.8 |       4.9 |        3.8 |       4.9 |
| n4    |        2.4 |       2.7 |        8.1 |       8.5 |        8.2 |      10.6 |
| n8    |        3.4 |       3.4 |        8.3 |       7.5 |       15.5 |       9.4 |
| n16   |        4.8 |       4.7 |       12.4 |      13.1 |       85.7 |      27.8 |
| n32   |        7.4 |       7.4 |       19.6 |      23.6 |       69.3 |      85.0 |

- The engine maximum is a single log line per level and moves by more than 10 % between sweeps (n32: 1286, 1131, 1305). The top-5 median is within a few percent of the 7.3.10 run at every level except n8 (+8 %).
- No regression against 7.3.10 or 7.0 is visible. The data does not support a statement about an improvement.
- GSM8K n32 exact: 252/256 (7.3.10: 251/256, 7.0: 252/256).

## RoCE counters

Deltas of `/sys/class/infiniband/rocep1s0f0v0/ports/1/` over the sweep (`counters/port_*_data` in 4-byte units, `hw_counters/*`), read on each node directly before and after.

| node   | sent GiB | received GiB | `out_of_sequence` | `packet_seq_err` | `rnr_nak_retry_err` | `local_ack_timeout_err` | `duplicate_request` | `implied_nak_seq_err` |
|--------|---------:|-------------:|------------------:|-----------------:|--------------------:|------------------------:|--------------------:|----------------------:|
| spark1 |    143.5 |        143.5 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |
| spark2 |    143.5 |        143.5 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |
| spark3 |    143.5 |        143.5 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |
| spark4 |    143.5 |        143.5 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |

## Not covered

- MATH-500, long-running load, suspend and resume.
- Only the first RoCE rail (`rocep1s0f0v0`) was read.
