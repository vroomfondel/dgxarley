# SGLang Test Log: Gemma-4-26B-A4B-NVFP4, 1 Node standalone (DGX Spark), TP=1, v1.0.0-sm121 (MTP, thinking off vs on)

## Environment

| Component | Value                                                                                                   |
|-----------|---------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 580.196.07, kernel 7.0.0-1025-nvidia                        |
| Node      | 1x DGX Spark (spark5, standalone podman host, not a cluster node)                                       |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (local build on spark5, image ID `7fe3f2f2fd72`, not pushed)     |
| Model     | `nvidia/Gemma-4-26B-A4B-NVFP4` (snapshot `a19cfe0`, modelopt NVFP4, FP8 KV)                             |
| Draft     | `google/gemma-4-26B-A4B-it-assistant` (snapshot `6e5aaaf`, unquant, auto-promoted to FROZEN_KV_MTP)     |
| Launcher  | `scripts/run_standalone.sh` `PRESET=custom`, `PATCHES_DIR` = working tree at `bff46c6`                  |
| Parallel  | tp=1, pp=1, ep=1                                                                                        |
| HF cache  | local NVMe (`/root/.cache/huggingface`), no network filesystem                                          |
| Date      | 2026-12-07                                                                                              |

Predecessor: none for 1 node. The TESTLOGS under `sglang_nn4_tp4_ep1/gemma-4-26b-a4b-it-nvfp4/` are TP=4 on 0.5.10 / 0.5.11 and not comparable.

Args (derived from `roles/k8s_dgx/model_profiles/nvidia-gemma-4-26b-a4b-nvfp4.yml`, TP 4 / EP 4 dropped for one node): `--trust-remote-code --quantization modelopt_fp4 --kv-cache-dtype fp8_e4m3 --attention-backend triton --moe-runner-backend flashinfer_cutlass --fp4-gemm-backend flashinfer_cutlass --cuda-graph-backend-prefill disabled --cuda-graph-max-bs-decode 32 --mem-fraction-static 0.85 --context-length 32768 --reasoning-parser gemma4 --tool-call-parser gemma4 --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant --speculative-draft-model-quantization unquant --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --decode-log-interval 10`. Thinking on adds `--default-chat-template-kwargs '{"enable_thinking": true}'` (passed as a run_standalone.sh command-line arg; MODEL_ARGS is whitespace-split and would break the JSON).

## Method

Same as the Qwen3.8-27B 1.0.0 log: server in the foreground of a tmux session on spark5, harness `sglang-gsm8k` from the control node through an SSH tunnel, levels n4/n8/n16/n32 with the first 8/16/32/64 questions, 20 s pause, then a full 15 min GSM8K run at concurrency 8. Engine max = highest `gen throughput` of the `Decode batch` lines in the level's window; accept len = mean over those lines (MTP ceiling 4). Every level reached its full concurrency at its peak line; no eager decode batches.

- Thinking off: temperature 0, max-tokens 8192 (harness defaults).
- Thinking on: temperature 1.0, max-tokens 16384 (see "Thinking and temperature" for why).

## Engine-log sweep

| level | off: engine max tok/s | off: accept len | off: GSM8K | on: engine max tok/s | on: accept len | on: GSM8K | on: reasoning median / max |
|-------|----------------------:|----------------:|------------|---------------------:|---------------:|-----------|---------------------------:|
| n4    |                   236 |            3.55 | 8/8        |                  224 |           3.40 | 8/8       |                 981 / 4786 |
| n8    |                   387 |            3.51 | 15/16      |                  382 |           3.21 | 14/16     |               1813 / 12159 |
| n16   |                   646 |            3.58 | 31/32      |                  589 |           3.21 | 31/32     |                 954 / 8697 |
| n32   |                   984 |            3.52 | 63/64      |                  876 |           3.22 | 63/64     |               1190 / 13534 |

No truncations in either sweep. Accept len over the whole server run: off 3.60, on 3.2-3.4; the draft head hits less often inside reasoning.

## Full GSM8K run (15 min, n=8)

| metric                         | thinking off (temp 0, 8192)     | thinking on (temp 1.0, 16384)   |
|--------------------------------|---------------------------------|---------------------------------|
| answered                       | 900                             | 101                             |
| correct / wrong / truncated    | 871 / 29 / 0                    | 99 / 2 / 0                      |
| accuracy                       | 96.8 %                          | 98.0 %                          |
| avg completion tokens          | 307                             | 2060                            |
| reasoning median / p95 / max   | -                               | 1068 / 5350 / 11981             |
| aggregate / full-load tok/s    | 338 / 340 (full load 811 s)     | 247 / 297 (full load 605 s)     |
| latency p50 / p95 / max        | 6.6 s / 11.4 s / 133 s          | 34.6 s / 166 s / 336 s          |
| char runs / odd non-ASCII      | none / none                     | none / none                     |

The thinking-on accuracy rests on 101 answers; the difference to thinking off is within that sample's noise.

## Thinking and temperature

- Gemma 4's chat template has only `enable_thinking` (true/false): it injects `<|think|>` at the top of the system turn, otherwise it prefills an empty thought channel. There is no effort or level knob ("medium"); SGLang logs `effort_kwarg=None`.
- **Thinking on at temperature 0 runs away.** First attempt with the harness defaults (temperature 0, max-tokens 8192), aborted after two levels: n4 4 correct + 4 truncated (avg 4555 reasoning tokens), n8 4 correct + 8 truncated (avg 5634, partial level). With temperature 1.0 the same questions need a median of ~1000 reasoning tokens and nothing truncates. Even the temperature-1.0 n4 maximum (4786) fits under 8192, so the temperature is the lever, not the budget.
- Benchmark Gemma 4 with thinking at temperature 1.0 (the model's `generation_config`: temperature 1.0, top_k 64, top_p 0.95; the harness only sends temperature, top_k/top_p come from the model defaults) and max-tokens >= 16384. Do not read temperature-0 truncations as an engine regression.
- Aborting the first attempt needed `POST /abort_request {"abort_all": true}`; killing the harness alone left requests decoding until they finished.

## Notes

- Startup: load_weight 113 s (thinking-off server) / 96 s (thinking-on server), target-verify CUDA graphs ~3.2 s, draft-decode graphs ~2.4 s. No flashinfer JIT compile at boot: the rebuilt image carries the `flashinfer-jit-cache-sm121a` provider. The first, unfixed 1.0.0 build JIT-compiled `fused_moe_120` (96 objects at MAX_JOBS=2, > 10 min) at the first boot.
- `Using FP8 KV cache but no scaling factors provided` appears twice (target + draft). Expected for this checkpoint: `kv_cache_quant_algo` is `FP8`, but its weight index carries no `k_scale` / `v_scale` tensors.
- Smoke before the sweeps (thinking off, temperature 0): German chat coherent, reasoning request with `enable_thinking` correct (460 km / 92 km/h, 733 reasoning tokens), tool call `get_weather {"city": "Hamburg"}` correct.
- No Traceback or ERROR in either server log.
