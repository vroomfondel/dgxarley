# SGLang Test Log: Qwen4-35B-A3B-NVFP4 (RadixArk), 4 Nodes, TP=4 EP=4 over RoCE, v1.0.0-sm121, first run on the GB10 mainline kernel 7.3.10 with driver 620.73.04

First multi-node run on the self-built GB10 kernel and the 620 driver branch. Same model, image and profile as `TESTLOG_nv580.196.07_sglang-1.0.0-sm121_qwen-4-35b-a3b-nvfp4_4n.md` (2026-12-09, kernel 7.0, driver 580.196.07), which is the baseline for every comparison here. Single-node runs on the same kernel and driver: `../../standalone_nn1_tp1/qwen-4-35b-a3b-nvfp4/`.

## Environment

| Component | Value                                                                                                                                                                      |
|-----------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Kernel    | `7.3.10-gb10` (GB10 patch stack on upstream v7.3.10, OBS package `7.3.10-1+1.1`), Secure Boot off; before: `7.0.0-1027-nvidia`                                             |
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 620.73.04 from DKMS (`nvidia-dkms-620-open`), `NVreg_CoherentGPUMemoryMode=numa`; before: 580.196.07 prebuilt         |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                                |
| Network   | NCCL over RoCE: `NET/IB` on `rocep1s0f0v0` + `roceP2p1s0f0v0` (2 rails, 4 channels), OOB `net1` 10.10.100.1-.4, `nccl-init-addr 10.10.100.1:50000`, no socket fallback     |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121`                                                                                                                                     |
| Model     | `RadixArk/Qwen4-35B-A3B-NVFP4` (quant `modelopt_mixed`, Qwen4ExpForConditionalGeneration + Qwen4ExpForCausalLMMTP)                                                         |
| Engine    | `attention_backend: flashinfer`, linear-attn prefill/decode `flashinfer`, MoE and FP4 GEMM `flashinfer_cutlass`, `mamba_ssm_dtype: bfloat16`, `chunked_prefill_size: 4096` |
| KV        | `kv_cache_dtype: auto` -> `fp4_e4m3_block16`, `max_total_num_tokens` 9885568, `context_length: 262144`                                                                     |
| Spec      | NEXTN on the built-in MTP layer, 3 steps / topk 1 / 4 draft tokens                                                                                                         |
| Memory    | `mem_fraction_static: 0.68`, `max_running_requests: 32`                                                                                                                    |
| Patches   | 73 `Patched` lines                                                                                                                                                         |
| Date      | 2026-12-20, boot 17:22-17:25 UTC, GSM8K sweep 17:35:17-17:41:34 UTC                                                                                                        |

Verified from the head log launch command, NCCL init lines, `uname`, `nvidia-smi` and the running pods. `sglang-embed-head` (spark2) was running, co-located with worker 1.

## Boot

- All four sparks were rebooted one after another into `7.3.10-gb10` (Secure Boot disabled in the firmware setup at that reboot). After each boot: driver 620.73.04 loaded, `CoherentGPUMemoryMode: "numa"`, CmaTotal 131072 kB, QSFP port and SR-IOV VFs up, no failed systemd units.
- Workers scaled up first, head and embed head 45 s later. `Init parallel` 14.2 s, NCCL `Using network IB`, all channels `via NET/IB`.
- Weights 70.4 s on the head (13.4 GB/rank), MTP layer 7.0 s (1.6 GB); first load after the reboot, so with a cold page cache. Baseline: 46.6 s. `fired up and ready to roll` at 17:25:09 UTC, about 3.5 min after the head was scaled up.
- `/health_generate` on the head returned 200, `/health` on the embed head returned 200.

## Method

Same harness and settings as the baseline: `gsm8k_chat.py` (`sglang-gsm8k`), levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192, model card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 20`), thinking on. Difference: the client ran on the control node through `kubectl port-forward` to `svc/sglang`, the baseline on the k3smaster against the ClusterIP. Engine figures come from the head log and do not depend on the client path; client latencies may.

## GSM8K sweep

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|--------------:|----------------------------:|
| n1    |         8 | 17:35:17-17:35:32 |            138.3 |        133.8 |                  1 |                0 |            3.33 |             0 |                       125.6 |
| n4    |        32 | 17:35:52-17:36:17 |            411.1 |        395.8 |                  4 |                0 |            3.38 |             0 |                       372.1 |
| n8    |        64 | 17:36:37-17:37:12 |            616.2 |        577.6 |                  8 |                0 |            3.25 |             0 |                       553.7 |
| n16   |       128 | 17:37:32-17:39:37 |            909.3 |        777.2 |                 16 |                0 |            2.82 |             0 |                       816.8 |
| n32   |       256 | 17:39:57-17:41:34 |           1131.2 |       1068.1 |                 32 |                0 |            3.15 |             0 |                      1127.3 |

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | latency p50 s | latency p95 s | latency max s | failing ids            |
|-------|--------:|------:|-----------------:|----------------------:|-----------|--------------:|--------------:|--------------:|------------------------|
| n1    |     8/8 |     0 |                0 |                   238 | none      |           1.9 |           3.8 |           3.8 | -                      |
| n4    |   31/32 |     1 |                0 |                   269 | none      |           2.4 |           8.1 |           8.2 | 12                     |
| n8    |   63/64 |     1 |                0 |                   281 | none      |           3.4 |           8.3 |          15.5 | 12                     |
| n16   | 126/128 |     1 |                1 |                   349 | none      |           4.8 |          12.4 |          85.7 | 12, 119                |
| n32   | 251/256 |     5 |                0 |                   297 | none      |           7.4 |          19.6 |          69.3 | 12, 119, 147, 182, 241 |

No eager batches, no char_runs, no failed requests, no queueing. One answer at n16 hit the 8192 token limit (the 85.7 s latency). No `Traceback` and no `NCCL WARN` in the head log, no pod restart.

## Comparison with kernel 7.0 / driver 580.196.07

One sweep each, so single measurements per level.

| level | engine max 580 / 7.0 | engine max 620 / 7.3.10 | top-5 median 580 / 7.0 | top-5 median 620 / 7.3.10 | client 10 s 580 / 7.0 | client 10 s 620 / 7.3.10 |
|-------|---------------------:|------------------------:|-----------------------:|--------------------------:|----------------------:|-------------------------:|
| n1    |                132.6 |                   138.3 |                  124.9 |                     133.8 |                 123.4 |                    125.6 |
| n4    |                398.9 |                   411.1 |                  381.0 |                     395.8 |                 359.3 |                    372.1 |
| n8    |                576.0 |                   616.2 |                  551.3 |                     577.6 |                 537.9 |                    553.7 |
| n16   |                800.0 |                   909.3 |                  762.2 |                     777.2 |                 809.0 |                    816.8 |
| n32   |               1286.3 |                  1131.2 |                 1075.1 |                    1068.1 |                1107.5 |                   1127.3 |

- n1 to n16: all three figures are at or slightly above the baseline.
- n32: the engine max is 12 % lower, but that figure is a single high log line in both runs; the top-5 median (1068 vs 1075) and the client figure (1127 vs 1107) are level. No regression is visible; repeated runs would be needed to state more.
- GSM8K n32 exact: 251/256 against 252/256.

## RoCE counters

Deltas of `/sys/class/infiniband/rocep1s0f0v0/ports/1/` over the sweep (`counters/port_*_data` in 4-byte units, `hw_counters/*`), read on each node directly before and after.

| node   | sent GiB | received GiB | `out_of_sequence` | `packet_seq_err` | `rnr_nak_retry_err` | `local_ack_timeout_err` | `duplicate_request` | `implied_nak_seq_err` |
|--------|---------:|-------------:|------------------:|-----------------:|--------------------:|------------------------:|--------------------:|----------------------:|
| spark1 |    148.9 |        148.9 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |
| spark2 |    148.9 |        148.9 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |
| spark3 |    148.9 |        148.9 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |
| spark4 |    148.9 |        148.9 |                 0 |                0 |                   0 |                       0 |                   0 |                     0 |

About 149 GiB per node in each direction and no error counter moved. Since boot each node shows single-digit to low two-digit `out_of_sequence` / `packet_seq_err` counts from before the sweep.

## Not covered

- MATH-500 and long-running load were not repeated.
- Only the first RoCE rail (`rocep1s0f0v0`) was read; `roceP2p1s0f0v0` was not.
- No latency baseline exists: the 580 log has no request latencies.
