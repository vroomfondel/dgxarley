# SGLang Test Log: Qwen4-35B-A3B-NVFP4 (RadixArk), 4 Nodes, TP=4 EP=4 over RoCE, v1.0.0-sm121 + Qwen4 day-0 backport, first contact on the cluster

Previous runs of this model were single-node only: `../../standalone_nn1_tp1/qwen-4-35b-a3b-nvfp4/TESTLOG_nv580.196.07_sglang-1.0.0-sm121_qwen-4-35b-a3b-nvfp4_1n.md` (spark5, TP1). Same-day comparison models: `../mimo-v2.6-flash-rl-nvfp4/` and `../qwen-3.8-flash-next-nvfp4/` (1.0.0-sm121 TESTLOGs).

## Environment

| Component | Value                                                                                                                                                                               |
|-----------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 580.196.07                                                                                                                     |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                                         |
| Network   | NCCL over RoCE: `NET/IB` on `rocep1s0f0v0` + `roceP2p1s0f0v0` (2 rails, GID index 3, 4 channels), OOB `net1` 10.10.100.1-.4, `nccl-init-addr 10.10.100.1:50000`, no socket fallback |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121`                                                                                                                                              |
| Model     | `RadixArk/Qwen4-35B-A3B-NVFP4` (quant `modelopt_mixed`, Qwen4ExpForConditionalGeneration + Qwen4ExpForCausalLMMTP)                                                                  |
| Engine    | `attention_backend: flashinfer`, linear-attn prefill/decode `flashinfer`, MoE and FP4 GEMM `flashinfer_cutlass`, `mamba_ssm_dtype: bfloat16`, `chunked_prefill_size: 4096`          |
| KV        | `kv_cache_dtype: auto` -> `fp4_e4m3_block16` (p71), `max_total_num_tokens` 9695488, `context_length: 262144`                                                                        |
| Spec      | NEXTN on the built-in MTP layer, 3 steps / topk 1 / 4 draft tokens                                                                                                                  |
| Memory    | `mem_fraction_static: 0.68` (overlay instance default; the profile's 0.82 is not applied), `max_running_requests: 32` (KDA 128-row limit per rank)                                  |
| Parsers   | `reasoning_parser: qwen4`, `tool_call_parser: qwen4`                                                                                                                                |
| Patches   | 73 `Patched` lines: p71 Qwen4 day-0 backport (#55182), p66 SM121 QSA TP4 (6, 1), p72 extended to (16, 2) / (8, 1) / (4, 1)                                                          |
| Date      | 2026-12-09, MATH-500 20:41:17-20:53:47 UTC, GSM8K sweep 20:56:44-21:03:14 UTC                                                                                                       |

Verified from the head log launch command, NCCL init lines and the running pods. `sglang-embed-head` (spark2) was running, co-located with worker 1.

## Boot

- 20:20 UTC, first deploy with the profile as committed (`nodes [1]`, TP1): the role resolved one node and removed the three worker Deployments; booted on spark1 alone (load 167 s, 45.2 GB, ready 20:26:20, KV 2060160 tokens). Not the intended layout, replaced at 20:29 before any complete benchmark (a MATH-500 run against it was cut off after 124 s).
- Changes for TP4: profile `nodes [1, 2, 3, 4]`, `tp_size 4`, `ep_size 4`, `chunked_prefill_size 4096` (and further keys aligned with the Qwen3.8 TP4 profile); p72 additionally admits the QSA head topology (4, 1) (16 q / 2 kv heads at TP4 gives 4 q and 1 replicated kv head per rank). The KDA kernel only uses `queries_per_kv` inside a BLOCK_M=16 tile with at most 2 kv heads, so no kernel change; `qwen4_exp.py` has no tp<=2 assumption.
- 20:28:49 UTC deploy (`--tags sglang`, rc 0), then `--tags litellm` (rc 0, no change). Start-up race: worker 1 came up before the new head and attached to the TCPStore of the terminating old head (10.10.100.1:50000, broken pipe); the new head waited at `Init parallel begin` for about 6 min until worker 1 was deleted at 20:36:07 UTC. Workers 2 and 3 have 1 restart each from the same race; 0 restarts after that.
- Weights 46.6 s on the head (14.0 GB/rank), 47-50 s on the workers; MTP layer 9.4 s (1.2 GB). CUDA graphs: target prefill 22.5 s, target verify 7.2 s, draft prefill 1.8 s, draft decode 9.4 s, draft extend 1.1 s (bs 1-32). `fired up and ready to roll` at 20:39:32.
- Smoke tests (direct and through LiteLLM with the model name and `hermes-default`): `17*23` = 391 with reasoning/content split, `get_weather({"city": "Berlin"})` tool call, a longer counting problem answered correctly (1080 tokens, no repetition, no "!" collapse). Image input at TP4 (21:15 UTC, 320x160 PNG as data URL, 72 image tokens): "A red circle is on the left, and a blue rectangle is on the right." (correct). Video input (3 s, 8 fps, 320x160 H.264 as data URL, a red square moving left to right, 294 video tokens): "A red square (block) slides horizontally from the left side of the frame to the right side." (correct); an all-white clip was described as blank. The checkpoint has image and video tokens (Qwen4VLProcessor, Qwen3VLVideoProcessor) and no audio path.

## Method

Same harnesses as the MiMo and Qwen3.8 runs, on the k3smaster in tmux against the `svc/sglang` ClusterIP. Sampling from the profile's `recommended_sampling` (model card): `temperature 1.0`, `top_p 0.95`, `top_k 20`, thinking on.

- MATH-500: `math500_chat.py`, 500 problems, concurrency 32, `max_tokens` 32768, last `\boxed{}` scored with Hendrycks normalization plus `math_verify`.
- GSM8K: `gsm8k_chat.py`, levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192.

## MATH-500

20:41:17-20:53:47 UTC (12.5 min).

| level | items | correct | wrong | truncated (32768) |
|-------|------:|--------:|------:|------------------:|
| 1     |    43 |      43 |     0 |                 0 |
| 2     |    90 |      87 |     3 |                 0 |
| 3     |   105 |     103 |     2 |                 0 |
| 4     |   128 |     127 |     1 |                 0 |
| 5     |   134 |     132 |     2 |                 0 |

All: 492/500 (98.4 %), 8 wrong, 0 truncated. Four of the 8 are box formatting with extra text, the value is right: 51 (`... \quad \text{(remainder } -2)`), 307 (`y \le 0, i.e. (-\infty, 0]`), 398 (`Navin (about $39.57 per day)`), 103 (`3<\lambda\le 4`, same as MiMo). Real errors: 20, 94, 326, 483.

Engine: 305 `Decode batch` lines, accept len mean 2.99 (3.19 with 30 or more running) of 4 draft tokens, engine max 1165 tok/s, median 1009 tok/s with 30 or more running, 0 eager batches. Client: aggregate 741 tok/s, sustained 10 s 1138 tok/s, average completion 1111 tokens.

## GSM8K sweep

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | POSTs | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|------:|--------------:|----------------------------:|
| n1    |         8 | 20:56:44-20:57:00 |            132.6 |        124.9 |                  1 |                0 |            3.47 |     8 |             0 |                       123.4 |
| n4    |        32 | 20:57:20-20:57:48 |            398.9 |        381.0 |                  4 |                0 |             3.3 |    32 |             0 |                       359.3 |
| n8    |        64 | 20:58:08-20:58:45 |            576.0 |        551.3 |                  8 |                0 |            3.35 |    64 |             0 |                       537.9 |
| n16   |       128 | 20:59:05-21:00:49 |            800.0 |        762.2 |                 16 |                0 |            2.93 |   128 |             0 |                       809.0 |
| n32   |       256 | 21:01:09-21:03:14 |           1286.3 |       1075.1 |                 32 |                0 |             2.9 |   256 |             0 |                      1107.5 |

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | failed requests | failing ids      |
|-------|--------:|------:|-----------------:|----------------------:|-----------|----------------:|------------------|
| n1    |     8/8 |     0 |                0 |                   243 | none      |               0 | -                |
| n4    |   30/32 |     2 |                0 |                   299 | none      |               0 | 12, 16           |
| n8    |   63/64 |     1 |                0 |                   278 | none      |               0 | 12               |
| n16   | 127/128 |     1 |                0 |                   323 | none      |               0 | 119              |
| n32   | 252/256 |     4 |                0 |                   298 | none      |               0 | 12, 16, 241, 252 |

n32: 252/256 exact. 0 eager batches, no char_runs, no failed requests, no queueing, no truncations. The n32 engine max (1286) is a single high line; the top-5 median (1075) is the steadier figure.

## TP4 (cluster) vs TP1 (spark5 standalone)

Engine max per level against the spark5 engine-log sweep (TP1, FP4 KV, MTP, same image and backport). Differences: spark5 ran greedy (`temperature 0`) with 2n questions per level, this sweep model card sampling with 8n; greedy raises MTP acceptance, so the factor below is conservative for TP4.

| level | spark5 TP1 engine max tok/s | cluster TP4 engine max tok/s |        factor | accept len TP1 / TP4 |
|-------|----------------------------:|-----------------------------:|--------------:|----------------------|
| n1    |                        72.8 |                        132.6 |         1.82x | 3.44 / 3.47          |
| n4    |                       223.8 |                        398.9 |         1.78x | 3.45 / 3.30          |
| n8    |                       322.9 |                        576.0 |         1.78x | 3.07 / 3.35          |
| n16   |                       503.5 |                        800.0 |         1.59x | 3.48 / 2.93          |
| n32   |                       722.9 | 1286.3 (top-5 median 1075.1) | 1.78x (1.49x) | 3.39 / 2.90          |

- TP4 over RoCE gives 1.6-1.8x the TP1 engine peak at every level, including single stream (133 vs 73 tok/s, so per-request latency drops too). On four sparks this is well below linear but a clear gain.
- Same-harness check on the cluster: the first 120 s of MATH-500 at concurrency 32 with model card sampling completed 87 problems / 44660 tokens at TP1 (sustained 10 s 566 tok/s) against 155 / 98459 at TP4 (1108 tok/s), about 2x.

## Against MiMo-V2.6-Flash and Qwen3.8-Flash-Next (same day, cluster, image, harness and sampling)

| benchmark (model card sampling)            | MiMo-V2.6-Flash TP4 (DFLASH) | Qwen3.8-Flash-Next TP4 (EAGLE) | Qwen4-35B-A3B TP4 (NEXTN) |
|--------------------------------------------|-----------------------------:|-------------------------------:|--------------------------:|
| MATH-500 correct                           |                 492 (98.4 %) |                   494 (98.8 %) |              492 (98.4 %) |
| MATH-500 truncated                         |                            6 |                              3 |                         0 |
| MATH-500 wall                              |                     89.3 min |                       50.4 min |                  12.5 min |
| MATH-500 avg completion tokens             |                         3544 |                           2406 |                      1111 |
| MATH-500 engine median tok/s (30+ running) |                          376 |                            473 |                      1009 |
| GSM8K n32 exact                            |                      250/256 |                        252/256 |                   252/256 |
| GSM8K n1 engine max tok/s                  |                         81.5 |                           86.1 |                     132.6 |
| GSM8K n32 engine max tok/s                 |                        574.4 |                          627.7 |                    1286.3 |
| GSM8K sweep wall                           |                     11.0 min |                       16.9 min |                   6.5 min |

- Quality is a tie across all three on both benchmarks (single sampled runs; MATH-500 standard error about 0.6 points).
- Qwen4-35B-A3B is by far the fastest: about half the reasoning length of Qwen3.8 on MATH-500 and twice its decode rate under load, so MATH-500 finishes in a quarter of Qwen3.8's time and a seventh of MiMo's; GSM8K n32 engine max is about 2x both.

## Open issues

- Worker start-up race on redeploy (a worker attaching to the terminating old head) needed a manual pod delete.
- `mem_fraction_static` 0.82 in the profile is overridden by the overlay instance default 0.68.
- The 4:1 QSA topology is validated only by these two benchmarks and the smoke tests, no long-context or soak run.
