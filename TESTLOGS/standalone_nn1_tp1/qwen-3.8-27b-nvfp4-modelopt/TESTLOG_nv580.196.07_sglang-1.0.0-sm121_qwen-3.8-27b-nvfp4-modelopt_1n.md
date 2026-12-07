# SGLang Test Log: Qwen3.8-27B-NVFP4-ModelOpt, 1 Node standalone (DGX Spark), TP=1, v1.0.0-sm121 (preset DSpark gamma 7, vs 0.5.21)

## Environment

| Component | Value                                                                                                   |
|-----------|---------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 580.196.07, kernel 7.0.0-1025-nvidia                        |
| Node      | 1x DGX Spark (spark5, standalone podman host, not a cluster node)                                       |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (local build on spark5, image ID `7fe3f2f2fd72`, not pushed)     |
| Model     | `vroomfondel/Qwen3.8-27B-NVFP4-ModelOpt` (snapshot `e76f894`, uniform W4A4 NVFP4, FP8 KV)               |
| Draft     | `RadixArk/Qwen3.8-27B-DSpark` (snapshot `b9a5dbd`, block 7)                                             |
| Launcher  | `scripts/run_standalone.sh` `PRESET=qwen38_27b`, `PATCHES_DIR` = working tree at `bff46c6`              |
| Parallel  | tp=1, pp=1, ep=1                                                                                        |
| HF cache  | local NVMe (`/root/.cache/huggingface`), no network filesystem                                          |
| Date      | 2026-12-07                                                                                              |

Predecessor: `TESTLOG_nv580.178.04_sglang-0.5.21-sm121_qwen-3.8-27b-nvfp4-modelopt_1n.md` (same host, same preset, section "Engine-log rerun", 2026-10-12).

Image: SGLang v1.0.0 + flashinfer 0.7.4 (with the `flashinfer-jit-cache-sm121a` provider), transformers 5.19.0, cutlass-dsl 4.8.0, torch 2.14.1 base `2.14.1-v2-cu132`. Recipe `scripts/patches/sglang-1.0.0-sm121.recipe`; the patch-set acceptance gate passed (0 ANCHOR-DRIFT in bare/glm/hy3).

Preset args: as in the 0.5.21 log's preset row (bfloat16 SSM, `--max-mamba-cache-size 160`, `--cuda-graph-max-bs-decode 32`, DSpark gamma 7, `--speculative-num-draft-tokens 8`), plus `--decode-log-interval 10`. The only launcher change vs 0.5.21 is the full flag name `--speculative-algorithm` (the old `--speculative-algo` only worked as an argparse prefix).

## Method

Identical to the 0.5.21 engine-log rerun: server in the foreground of a tmux session on spark5, harness `sglang-gsm8k` from the control node through an SSH tunnel to `127.0.0.1:30000`, levels n4/n8/n16/n32 with the first 8/16/32/64 questions, 20 s pause, max-tokens 8192, temperature 0. Each throughput cell is the highest `gen throughput` of the `Decode batch` lines in the level's window. Accept len = mean of `accept len` over the level's `Decode batch` lines.

## Engine-log sweep: 0.5.21 vs 1.0.0

| level | 0.5.21 engine max tok/s | 1.0.0 engine max tok/s |      Δ | 1.0.0 accept len | 1.0.0 running at peak | 1.0.0 GSM8K |
|-------|------------------------:|-----------------------:|-------:|-----------------:|----------------------:|-------------|
| n4    |                     188 |                    180 |   −4 % |             5.24 |                     4 | 8/8         |
| n8    |                     305 |                    273 |  −10 % |             4.00 |                     8 | 15/16 ¹     |
| n16   |                     424 |                    443 | +4.5 % |             4.27 |                    16 | 31/32       |
| n32   |                     553 |                    605 | +9.4 % |             4.33 |                    32 | 62/64       |

- Accept len over all 460 decode lines: 4.20 (0.5.21 preset: 4.36).
- No eager decode batches; every level reached its full concurrency.
- ¹ id 12 truncated at 8192 tokens. The misses are id 12 (n16, n32; gt 13, answered 12, the known model/question property from the 0.5.21 log) and id 45 (n32).
- Startup: load_weight 168 s, target-verify CUDA graphs 7.4 s, draft-decode graphs 2.4 s.

## Full GSM8K run (15 min, n=8)

Separate run before the sweep, default `--decode-log-interval` (40), `sglang-gsm8k run` defaults (15 min wall budget, concurrency 8):

| metric                         | value                             |
|--------------------------------|-----------------------------------|
| answered                       | 323                               |
| correct / wrong / truncated    | 315 / 4 / 4                       |
| accuracy (all / scored)        | 97.5 % / 98.75 %                  |
| aggregate / full-load tok/s    | 214 / 229 (full load for 744 s)   |
| latency p50 / p95 / max        | 7.9 s / 69.4 s / 337 s            |
| char runs / odd non-ASCII      | none / none                       |

All 4 truncations ran out of the 8192-token budget inside the reasoning. The profile header's 0.5.17 reference is 97.42 % on the full split.

## Notes

- **Two variables changed**, not one: the NVIDIA driver moved from 580.178.04 to 580.196.07 between the runs. The deltas cannot be attributed to SGLang 1.0.0 alone.
- One run per level. The n4 window has only 17 decode lines (22 s); the n8 −10 % coincides with the lowest accept len of the sweep (4.00). Treat ±10 % as within run-to-run noise until repeated. GPU clock under load was not recorded (idle afterwards 2392 of 3003 MHz).
- **FP8 KV scales still NOT picked up:** `Using FP8 KV cache but no scaling factors provided. Defaulting to scaling factors of 1.0.` appears twice (target + draft), same as on 0.5.21. The open item from the 0.5.21 log stands.
- First boots of the initial 1.0.0 build JIT-compiled flashinfer's `fused_moe_120` (96 objects at MAX_JOBS=2): flashinfer >= 0.7.3 ships `flashinfer-jit-cache` as a meta package and the Dockerfile's `--no-deps` install dropped the per-arch providers. Fixed by `scripts/patches/dockerfile-flashinfer-jit-cache-sm121a.patch`; this log ran on the rebuilt image. Images 0.5.23-sm121 and older (flashinfer 0.7.3) carry the same gap.

## Results and decision

- SGLang 1.0.0 serves this model on SM121 with the unchanged preset and the unchanged runtime patch set; quality matches 0.5.21 (identical GSM8K misses).
- Throughput: +4.5 % at n16 and +9.4 % at n32, −4 % / −10 % at n4 / n8 (single run, driver also changed). No regression large enough to block 1.0.0 for this model.
