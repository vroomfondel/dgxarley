# SGLang Test Log: Qwen4-35B-A3B-NVFP4 (RadixArk), 1 Node standalone (DGX Spark), TP=1, v1.0.0-sm121 + Qwen4 day-0 backport

## Environment

| Component | Value                                                                                                 |
|-----------|-------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 580.196.07, kernel 7.0.0-1025-nvidia                      |
| Node      | 1x DGX Spark (spark5, standalone podman host, not a cluster node)                                     |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (image ID `44dd303effbd`)                                      |
| Model     | `RadixArk/Qwen4-35B-A3B-NVFP4` (snapshot `b5e5f10`, ModelOpt MIXED_PRECISION: experts NVFP4 W4A4)     |
| Launcher  | `scripts/run_standalone.sh` `PRESET=qwen4_radixark`, `PATCHES_DIR` = working tree                     |
| Patches   | p71 (backport of PR #55182 @ `87c7111d`), p72 (SM121 QSA topology 16Q/2KV), rest of the set unchanged |
| Parallel  | tp=1, pp=1, ep=1                                                                                      |
| HF cache  | local NVMe (`/root/.cache/huggingface`), no network filesystem                                        |
| Date      | 2026-12-07                                                                                            |

SGLang v1.0.0 has no `qwen4_moe`. Upstream day-0 support is the open PR #55182 (main); the slimmer #55220 (sglang-miles, for RL rollouts) only aliases Qwen4 onto the native `qwen4_exp` model. The first runs used a #55220 port, the final configuration the full #55182 port.

Preset args: `--quantization modelopt_mixed --kv-cache-dtype auto --attention-backend flashinfer --moe-runner-backend flashinfer_cutlass --fp4-gemm-backend flashinfer_cutlass --no-ple-offload-embedding --mem-fraction-static 0.65 --context-length 262144 --max-running-requests 32 --cuda-graph-max-bs-decode 32 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --reasoning-parser qwen4 --tool-call-parser qwen4`, NEXTN 3/1/4, `--decode-log-interval 10`.

## Boot history

| run | change                                          | result                                                                                  |
|-----|-------------------------------------------------|-----------------------------------------------------------------------------------------|
| 1   | cookbook cell, #55220 port                      | `--qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100 GPU` (arg resolution)          |
| 2   | QSA indexer back to auto (bf16)                 | warmup: `unsupported SM121 QSA call` (KDA kernel only admits 24Q/2KV, Qwen4 is 16Q/2KV) |
| 3   | + p72 (topology 16Q/2KV, 8Q/1KV)                | warmup: same error, debug patch shows q rows = 140 > 128 (35 requests x 4 verify)       |
| 4   | + max running / decode graph bs 32 (= 128 rows) | boots, serves                                                                           |
| 5   | full #55182 port (p71 replaced), qwen4 parsers  | boots, `fp4_e4m3_block16` KV chosen automatically                                       |

Startup (run 5): load_weight 235 s, MTP head 12 s, server ready after about 5.5 min. KV pool 1,741,440 tokens at FP4 (run 4 at bf16: 526,848).

## Functional checks

| check                                             | #55220 port, bf16 KV | #55182 port, FP4 KV                             |
|---------------------------------------------------|----------------------|-------------------------------------------------|
| reasoning split, `reasoning_effort` high/low/none | ok                   | ok                                              |
| tool call, flat args                              | ok (`qwen3_coder`)   | ok (`qwen4`)                                    |
| tool call, multiline code arg (plain / stream)    | not tested           | valid JSON / valid JSON                         |
| tool call, nested objects + arrays                | not tested           | valid JSON / valid JSON                         |
| image input (Qwen4VLProcessor)                    | not tested           | correct (red circle left, blue rectangle right) |
| "!" runs                                          | none                 | none                                            |

## Quality probe (16 requests, concurrency 8)

4 prompts (2 German, 2 English, ~150 words) x temperature {1.0, 0.0} x effort {low, none}. Flags: CJK characters, glued words, meta text, "!" runs. Recommended sampling (model card): thinking 1.0 / 0.95 / top_k 20 / presence 0.0, non-thinking 0.7 / 0.8 / top_k 20 / presence 1.5; temperature 0 overrides.

| config                                          | flagged | real findings                                                        |
|-------------------------------------------------|--------:|----------------------------------------------------------------------|
| #55220, bf16 KV, MTP, thinking sampling for all |    1/16 | CJK `相对` in German (T 1.0, effort none)                            |
| #55182, FP4 KV, MTP, recommended sampling       |    2/16 | CJK `重要` in German (T 0.0, effort low); `HafenCity` false positive |

At temperature 1.0 the German texts carry occasional invented words in both configurations (e.g. "Lagerandsitten", "Lastenseiler"); temperature 0 is fluent. No difference attributable to the FP4 KV cache.

## GSM8K, 15 min, concurrency 8, temperature 0, max-tokens 8192

| config                 | answered | correct | accuracy (scored) | truncated | full-load tok/s | engine max tok/s | accept len | p50 / p95 s |
|------------------------|---------:|--------:|------------------:|----------:|----------------:|-----------------:|-----------:|------------:|
| #55220, bf16 KV, MTP   |      756 |     744 |           98.41 % |         0 |           274.1 |            358.3 |       3.18 |  7.0 / 15.7 |
| #55182, FP4 KV, MTP    |      747 |     735 |           98.39 % |         0 |           271.4 |            339.8 |       3.40 |  7.0 / 15.8 |
| #55182, FP4 KV, no MTP |      511 |     503 |           98.63 % |         1 |           181.0 |            204.9 |          - | 10.8 / 23.9 |

Reference: cookbook BF16 GSM8K 5-shot at temperature 0 = 96.51 %; RadixArk NVFP4 card (200-question subset, thinking) 98.5 %.

## Engine-log sweep

Levels n1/n4/n8/n16/n32 with the first 2n questions, 20 s pause, max-tokens 8192, temperature 0. Each cell is the highest `gen throughput` of the `Decode batch` lines in the level's window; accept len is the mean over those lines. n32 is the ceiling (128-row KDA contract).

¹ one answer truncated at 8192 tokens inside the reasoning. The n1 window holds only 9 decode lines (2 short answers), treat its value as indicative.

| level | FP4 KV, MTP: engine max tok/s | running at peak | accept len | GSM8K   | FP4 KV, no MTP: engine max tok/s | running at peak | GSM8K |
|-------|------------------------------:|----------------:|-----------:|---------|---------------------------------:|----------------:|-------|
| n1    |                          72.8 |               1 |       3.44 | 2/2     |                             32.7 |               1 | 2/2   |
| n4    |                         223.8 |               4 |       3.45 | 8/8     |                            124.0 |               4 | 8/8   |
| n8    |                         322.9 |               8 |       3.07 | 14/16 ¹ |                            206.5 |               8 | 15/16 |
| n16   |                         503.5 |              16 |       3.48 | 31/32   |                            332.3 |              16 | 31/32 |
| n32   |                         722.9 |              32 |       3.39 | 61/64   |                            503.4 |              32 | 62/64 |

## Notes

- Container log timestamps are UTC, one hour behind the host clock.
- `max_running_requests` 32 is a kernel contract limit, not a memory limit (the mamba cache alone would allow 36).
- The FP4 KV decode on SM121 takes the gather + dequant-to-bf16 path, then the KDA kernel. The in-place pool decode of #55182 is gated to exactly SM120; widening it to SM121 is an open probe.

## Results and decision

- SGLang 1.0.0-sm121 serves RadixArk/Qwen4-35B-A3B-NVFP4 on one GB10 at TP=1 with two runtime patches: p71 (backport of the open day-0 PR #55182) and p72 (SM121 QSA KDA kernel admits 16Q/2KV). Plus the 32-request cap from the kernel's 128-row contract.
- Quality is flat across every configuration: GSM8K 98.39 to 98.63 % (bf16 vs FP4 KV, MTP on vs off), no "!" collapse, tool calls (incl. multiline code and nested args, streamed) and image input correct. Occasional CJK token in German output (1/16 in both KV configurations), consistent with the base model.
- FP4 KV (`fp4_e4m3_block16`, chosen automatically) costs nothing measurable and holds 3.3x the tokens (1.74M vs 527k with MTP, 2.23M without).
- MTP (NEXTN 3/1/4, accept len ~3.4) is the throughput lever: engine peak 2.2x at n1 (72.8 vs 32.7 tok/s), +80 % at n4, +56 % at n8, +52 % at n16, +44 % at n32; p50 latency at n8 7.0 s vs 10.8 s.
- Decision: deploy as in the committed profile (MTP on, KV auto -> FP4, bf16 QSA indexer, cap 32).

Open probes, not blocking:
- DFlash2 draft (`RadixArk/Qwen4-35B-A3B-Dflash2`): needs the hidden-state capture change (#45142 / #55468), drops the target to bf16 KV.
- `--qsa-indexer-dtype fp8_e4m3` on SM121 (TileLang fp8 GEMMs unvalidated).
- #55182's in-place FP4 pool decode, gated to exactly SM120 (one-line widening in `_sm120_fp4_sparse_decode`).
- Lifting the 32-request cap needs a KDA kernel qualified beyond 128 rows; above it the dispatcher falls back to FA4 CuTe.
