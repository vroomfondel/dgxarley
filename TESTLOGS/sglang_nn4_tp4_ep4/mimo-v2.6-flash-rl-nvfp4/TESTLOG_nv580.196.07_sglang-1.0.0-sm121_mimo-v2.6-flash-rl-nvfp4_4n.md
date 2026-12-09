# SGLang Test Log: MiMo-V2.6-Flash-RL-NVFP4 (NVIDIA export), 4 Nodes, TP=4 EP=4, v1.0.0-sm121, first contact, MTP and DFLASH, engine-log sweeps, MATH-500

## Summary

Engine max from the head log `Decode batch` lines; details in the sections below.

| sweep               | config                  | sampling   | n1 tok/s | n16 tok/s |            n32 tok/s | n32 GSM8K |
|---------------------|-------------------------|------------|---------:|----------:|---------------------:|-----------|
| 1                   | MTP off, cap 16         | greedy     |     59.1 |     202.5 | 206.1 (capped at 16) | 249/256   |
| 2                   | MTP EAGLE 3/1/4, cap 32 | greedy     |     73.2 |     361.9 |                482.8 | 251/256   |
| 3                   | DFLASH block 8, cap 32  | greedy     |     98.9 |     432.8 |                636.4 | 251/256   |
| 4 (current profile) | DFLASH block 8, cap 32  | model card |     81.5 |     397.4 |                574.4 | 250/256   |

MATH-500 (current profile, concurrency 32, `max_tokens` 32768): 492/500 (98.4 %) with model card sampling, 461/500 (92.2 %) greedy, see the MATH-500 section. Head-to-head against Qwen3.8-Flash-Next-NVFP4 (same harness, sampling and image): `../qwen-3.8-flash-next-nvfp4/TESTLOG_nv580.196.07_sglang-1.0.0-sm121_qwen-3.8-flash-next-nvfp4_4n.md` (MATH-500 494/500, GSM8K n32 252/256).

The current profile is the configuration of sweeps 3 and 4 (DFLASH; MTP EAGLE 3/1/4 kept commented out as the alternative); sweep 4 uses the sampling LiteLLM applies in production. It needs `attention_backend: triton` (flashinfer rejects the SWA attention sinks). Runtime patch p73 is only needed for the MTP draft load; with DFLASH the target skips the MTP weights.

## Environment

| Component | Value                                                                                                                                                      |
|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 580.196.07 (spark1 `nvidia-smi`)                                                                      |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (head and worker Deployments)                                                                                       |
| Versions  | sglang 1.0.0, torch 2.14.1, triton 3.8.0, flashinfer 0.7.4, transformers 5.19.0, tokenizers 0.23.3 (imported in the head container)                        |
| Model     | `nvidia/MiMo-V2.6-Flash-RL-NVFP4` (quant `modelopt_mixed`, 309B total / 15B active, 186 GB)                                                                |
| Engine    | `attention_backend: triton`, `mm_attention_backend: triton_attn`, `moe_runner_backend: flashinfer_cutlass`, `page_size: 64`, `swa_full_tokens_ratio: 0.03` |
| KV        | `kv_cache_dtype: fp8_e4m3` (no scaling factors, defaults 1.0), `max_total_num_tokens` 5636864 (sweep 1), 2852096 (sweep 3)                                 |
| Spec      | sweep 1: off; sweep 2: EAGLE 3/1/4 on the built-in MTP layers (multi-layer EAGLE); sweep 3: DFLASH, `dflash/` drafter (BF16), block 8, 8 draft tokens      |
| Memory    | `mem_fraction_static: 0.68` (overlay instance default, profile seed 0.60), `context_length: 131072`                                                        |
| Batch     | sweep 1: `max_running_requests: 16`, `cuda_graph_max_bs: 16`; sweeps 2 and 3: 32 / 32                                                                      |
| Patches   | sweeps 2 and 3 run with runtime patch `p73_mimo_v2_nextn_mtp_prefix.py` (MTP layer prefix, see sweep 2; required for MTP only)                             |
| Parsers   | `reasoning_parser: mimo`, `tool_call_parser: mimo`, `enable_thinking: true` as server default                                                              |
| Logging   | `decode_log_interval: 40`                                                                                                                                  |
| Date      | 2026-12-09, sweep 1 12:31:54-12:53:11 UTC, sweep 2 13:19:10-13:30:15 UTC, sweep 3 14:27:45-14:37:01 UTC                                                    |

Verified from the head log `server_args` and the running pods; library versions by import inside `sglang-head`. Sweep 1: head and workers started 11:57 UTC; sweep 2: 13:10 UTC; sweep 3: 14:19 UTC; 0 restarts during any sweep. `sglang-embed-head` (spark2) was running during all sweeps, co-located with worker 1.

## Boot (first contact)

| attempt       | attention_backend | result                                                                                                                                                                |
|---------------|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1 (11:45 UTC) | flashinfer        | weights loaded (124.6 s, 46.5 GB/rank), KV pool allocated, crash on first decode: `FlashInferAttnBackend.forward_decode() got an unexpected keyword argument 'sinks'` |
| 2 (11:57 UTC) | triton            | weights loaded (116.1 s, 45.1 GB/rank), memory pool end 41.1 GB free, `fired up and ready to roll` at 12:02:14, 0 restarts                                            |

- The SWA layers pass an attention-sink bias (`attention_sink_bias`) to the attention backend; `flashinfer` rejects the `sinks` argument in this image; `triton_backend.py` has a `sinks` parameter in `forward_decode` (also referenced in `trtllm_mha`, `flashattention`, `aiter` backends, not checked further). The profile now sets `attention_backend: triton`.
- Attempt 1, worker 3: one restart before loading with `AttributeError: ... configuration_mimo_v2 has no attribute 'MiMoV2Config'` (trust_remote_code dynamic module); the second start passed the same step. Suspected concurrent writes of the module cache by several ranks, not verified. Not seen on attempt 2.
- `torchcodec` is missing from the image, so audio decoding is disabled (warning at boot); text and tool calls are unaffected.
- Smoke test after attempt 2, direct and through LiteLLM (also as `hermes-default`): `17*23` answered 391 with `reasoning_content` and `content` split, tool call `get_weather({"city": "Berlin"})` parsed. Usage reports `reasoning_tokens: 0` although a reasoning trace is returned.

## Method

Harness `gsm8k_chat.py run` (same code as `sglang-gsm8k`) on the k3smaster in a tmux session, directly against the `svc/sglang` ClusterIP (no port-forward). Levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions (first N of GSM8K test), 20 s pause between levels, temperature 0, max_tokens 8192, thinking per server default (on). Throughput is the highest `gen throughput (token/s)` of the head log `Decode batch` lines inside each level's time window; client-side numbers are not used.

`decode_log_interval` is 40, so fewer `Decode batch` lines per window than in the logs with interval 10.

## Results (sweep 1: MTP off, cap 16)

Engine max and top-5 median from the head log `Decode batch` lines in the level window (interval 40, so 40-245 lines per level).

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#queue-req` | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-----------------:|--------------:|----------------------------:|
| n1    |         8 | 12:31:54-12:32:48 |             59.1 |         58.9 |                0 |             0 |                        29.1 |
| n4    |        32 | 12:33:08-12:34:43 |            100.3 |        100.1 |                0 |             0 |                        78.3 |
| n8    |        64 | 12:35:03-12:37:17 |            140.9 |        138.2 |                0 |             0 |                       119.8 |
| n16   |       128 | 12:37:37-12:44:49 |            202.5 |        195.1 |                2 |             0 |                       182.7 |
| n32   |       256 | 12:45:09-12:53:11 |            206.1 |        199.6 |               16 |             0 |                       199.0 |

## GSM8K / quality

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | failed requests | failing ids                                  |
|-------|--------:|------:|-----------------:|----------------------:|-----------|----------------:|----------------------------------------------|
| n1    |     8/8 |     0 |                0 |                   191 | none      |               0 | -                                            |
| n4    |   31/32 |     1 |                0 |                   216 | none      |               0 | 2                                            |
| n8    |   63/64 |     1 |                0 |                   194 | none      |               0 | 12                                           |
| n16   | 124/128 |     3 |                1 |                   268 | none      |               0 | 2, 12, 20 wrong; 119 truncated               |
| n32   | 249/256 |     5 |                1 |                   241 | none      |               0 | 159, 163, 182, 234, 255 wrong; 119 truncated |

n32: 250 scored correct, 249 exact. Thinking was on (server default), but traces stay short: 191-268 completion tokens on average.

## Observations

- `max_running_requests: 16` caps n32: `#running-req` never exceeds 16 and up to 16 requests queue, so n32 measures the same batch as n16 (206 vs 203 tok/s). A real n32 point needs `max_running_requests` (and the CUDA graph batch size) raised to 32.
- Single stream is slow: about 29 tok/s client-side at n1 and 30-36 tok/s on single-request `Decode batch` lines before the sweep. For comparison, Qwen3.8-Flash-Next-NVFP4 on 0.5.23 did 74-77 tok/s single stream with EAGLE on; this run has no speculative decoding and the Triton attention backend.
- Scaling from n1 to n16 is roughly 3.4x on engine max (59 -> 203 tok/s, or about 7x against the 29 tok/s client single stream). Qwen3.8 reached 554 at n16.
- Quality is in the usual range for this harness (n32 249/256 exact, Qwen3.8 on 0.5.23: 250/256). Question 119 truncates at 8192 tokens again and question 12 fails again, both recurring failures from the Qwen3.8 logs.
- 0 eager decode batches, no char_runs, no failed requests, no restarts during the sweep.
- MTP (EAGLE 3/1/4) and `max_running_requests` 32 were tested in sweep 2 below. Still open: an attention backend comparison once a sink-capable alternative to Triton runs on SM121.

## Sweep 2: MTP on, `max_running_requests` 32

### What changed

Profile: `speculative_enabled: true`, EAGLE 3/1/4 on the built-in MTP layers (multi-layer EAGLE, auto-set for MiMoV2), `max_running_requests: 32`, `cuda_graph_max_bs: 32`. Everything else as above (image, `attention_backend: triton`, `mem_fraction_static: 0.68`).

First MTP start (13:00 UTC) crashed while loading the draft: `KeyError: 'model.mtp_block.mlp.gate_up_proj.weight_scale_inv'` in `mimo_v2_nextn.py` `load_weights`. Cause: `MiMoV2ModelNextN` builds the MTP layer with prefix `model.decoder.*`, the checkpoint and `hf_quant_config.json` name it `model.mtp.layers.0.*`, so `ModelOptMixedPrecisionConfig._resolve_quant_algo` finds no entry and the linears are built unquantized (no block-FP8 scale parameters). Checked in the container against the real config: old prefix resolves to `None` for all four MTP linears, new prefix gives FP8_PB_WO for qkv_proj / gate_up_proj / down_proj and `o_proj` excluded. Fixed by runtime patch `p73_mimo_v2_nextn_mtp_prefix.py` (prefix `mtp.layers.0`, gated on `nvidia/MiMo-V2`).

### Verification

- `Patched mimo_v2_nextn.py: MiMo-V2 NextN MTP layer prefix for modelopt_mixed` on head and all three workers.
- Target load 118.2 s (46.2 GB/rank), three `MiMoV2MTP` loads (50.3 s / 10.4 s / 9.9 s; 0.00 / 0.91 / 0.69 GB reported).
- `SGLANG_ENABLE_SINGLE_CG_DRAFT is on but TritonAttnBackend cannot refresh its draft-extend metadata for a combined graph; falling back to per-step draft graphs.`
- Head and workers started 13:10 UTC, 0 restarts through the end of the sweep.
- Idle check: no `Decode batch`/`Prefill batch`/POST lines from 13:16:09 to 13:19:09 UTC apart from one manual single-stream request at about 13:16 (206 tokens, 50 tok/s, accept len 2.5-2.6 on free text).

### Results

Same method and harness as above. Values from sweep 1 (MTP off, cap 16) in parentheses.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | POSTs | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|------:|--------------:|----------------------------:|
| n1    |         8 | 13:19:10-13:19:35 |      73.2 (59.1) |         70.3 |                  1 |                0 |            3.46 |     8 |             0 |                 66.2 (29.1) |
| n4    |        32 | 13:19:55-13:20:43 |    155.5 (100.3) |        148.4 |                  4 |                0 |            3.48 |    32 |             0 |                147.7 (78.3) |
| n8    |        64 | 13:21:03-13:22:06 |    227.4 (140.9) |        222.9 |                  8 |                0 |            3.49 |    64 |             0 |               226.1 (119.8) |
| n16   |       128 | 13:22:26-13:25:57 |    361.9 (202.5) |        317.5 |                 16 |                0 |            3.45 |   128 |             0 |               346.8 (182.7) |
| n32   |       256 | 13:26:17-13:30:15 |    482.8 (206.1) |        478.3 |                 32 |                0 |            3.42 |   256 |             0 |               551.7 (199.0) |

POSTs equal the question counts and `#running-req` equals n at every level. n32 now really runs 32 requests (no queue).

### GSM8K / quality

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | failed requests | failing ids                        |
|-------|--------:|------:|-----------------:|----------------------:|-----------|----------------:|------------------------------------|
| n1    |     8/8 |     0 |                0 |                   192 | none      |               0 | -                                  |
| n4    |   31/32 |     1 |                0 |                   209 | none      |               0 | 12                                 |
| n8    |   63/64 |     1 |                0 |                   194 | none      |               0 | 12                                 |
| n16   | 125/128 |     2 |                1 |                   268 | none      |               0 | 2, 12 wrong; 119 truncated         |
| n32   | 251/256 |     3 |                1 |                   238 | none      |               0 | 163, 182, 234 wrong; 119 truncated |

n32: 252 scored correct, 251 exact.

### Observations

- MTP roughly doubles throughput: n1 engine max 73 tok/s (client 66 vs 29), n8 +61 %, n16 +79 %. Accept len 3.42-3.49 of a possible 4 on GSM8K; free text in the smoke test reached only about 2.5.
- n32 with the cap at 32: 483 tok/s engine max, 552 tok/s client sustained, against 206 when capped at 16 without MTP. Qwen3.8-Flash-Next on 0.5.23 (MTP on): 737 at n32, 554 at n16, so MiMo is at about 65 % of it.
- Quality unchanged or slightly better (n32 251/256 vs 249/256); 119 truncates and 12 fails again.
- No eager decode batches, no char_runs, no failed requests.

## Sweep 3: DFLASH, `max_running_requests` 32

### What changed

Profile (dgxarley 185b61b): `speculative_algo: DFLASH` with the drafter from the checkpoint's `dflash/` subfolder (`speculative_draft_model_subfolder: dflash`, `speculative_draft_model_quantization: unquant`), `speculative_num_steps: 1`, `speculative_eagle_topk: 1`, `speculative_dflash_block_size: 8`, `speculative_num_draft_tokens: 8`. Everything else as in sweep 2 (image, `attention_backend: triton`, `mem_fraction_static: 0.68`, cap 32, `cuda_graph_max_bs: 32`).

### Verification

- `Draft model subfolder resolved` to the cached target snapshot `.../dflash`; `DFlashDraftModel` loaded in 3.9 s (0.51 GB/rank), trained mask embedding merged into the target (`mask_token_id` 151675), draft runner on `triton`, `block_size=8`.
- Target load 80.9 s (46.3 GB/rank); the target skips the draft-only MTP weights (`Skipping draft-only MiMo-V2 MTP weights`). p73 is still applied (gated on the model) but has nothing to load here.
- Target verify and draft verify CUDA graphs captured for bs 1-32 (8.2 s / 15.1 s); `max_total_num_tokens` 2852096.
- Head and workers started 14:19 UTC, `fired up and ready to roll` at 14:23:02, 0 restarts through the end of the sweep.
- Idle check: no batches or POSTs between 14:23:02 and 14:27:41 UTC apart from one manual smoke request at 14:27:41 (`17*23` answered 391).

### Results

Same method and harness as above. Values from sweep 2 (MTP EAGLE 3/1/4, cap 32) in parentheses.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | POSTs | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|------:|--------------:|----------------------------:|
| n1    |         8 | 14:27:45-14:28:05 |      98.9 (73.2) |         80.6 |                  1 |                0 |            5.06 |     8 |             0 |                 82.0 (66.2) |
| n4    |        32 | 14:28:25-14:29:05 |    189.8 (155.5) |        176.9 |                  4 |                0 |            5.32 |    32 |             0 |               183.9 (147.7) |
| n8    |        64 | 14:29:25-14:30:19 |    287.5 (227.4) |        254.6 |                  8 |                0 |            5.25 |    64 |             0 |               273.9 (226.1) |
| n16   |       128 | 14:30:39-14:33:33 |    432.8 (361.9) |        406.8 |                 16 |                0 |            5.09 |   128 |             0 |               426.9 (346.8) |
| n32   |       256 | 14:33:54-14:37:00 |    636.4 (482.8) |        599.1 |                 32 |                3 |            5.41 |   256 |             0 |               697.9 (551.7) |

POSTs equal the question counts and `#running-req` equals n at every level. With `decode_log_interval` 40 and longer accepted runs, n1 to n8 have only 6-9 `Decode batch` lines each.

### GSM8K / quality

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | failed requests | failing ids                        |
|-------|--------:|------:|-----------------:|----------------------:|-----------|----------------:|------------------------------------|
| n1    |     8/8 |     0 |                0 |                   191 | none      |               0 | -                                  |
| n4    |   31/32 |     1 |                0 |                   207 | none      |               0 | 12                                 |
| n8    |   63/64 |     1 |                0 |                   199 | none      |               0 | 12                                 |
| n16   | 125/128 |     2 |                1 |                   277 | none      |               0 | 12, 85 wrong; 119 truncated        |
| n32   | 251/256 |     3 |                1 |                   248 | none      |               0 | 163, 234, 255 wrong; 119 truncated |

n32: 252 scored correct, 251 exact.

### Observations

- DFLASH beats MTP at every level on engine max: n1 +35 %, n4 +22 %, n8 +26 %, n16 +20 %, n32 +32 % (636 vs 483 tok/s). Client sustained at n32 698 vs 552 tok/s; the whole sweep took 9:16 min vs 11:05 with MTP.
- Accept len 5.06-5.41 of a possible 8 on GSM8K (MTP: 3.42-3.49 of 4).
- Against Qwen3.8-Flash-Next on 0.5.23 (MTP on: 554 at n16, 737 at n32), MiMo with DFLASH reaches about 78 % at n16 and 86 % at n32.
- n32: `#queue-req` reached 3 on one `Decode batch` line although the cap is 32 and `#running-req` stayed at 32; most likely finished requests being replaced in the same interval, not verified.
- Quality the same as sweep 2 (n32 251/256 exact). 12 and 119 fail again; 85 (n16) and 255 (n32) wrong this time, 182 correct.
- No eager decode batches, no char_runs, no failed requests.

## MATH-500 (sweep 3 configuration)

### Method

Harness `math500_chat.py` (thin layer on `gsm8k_chat.py`: same streaming transport and throughput windows) on the k3smaster in tmux session `math500`, directly against the `svc/sglang` ClusterIP. Dataset `HuggingFaceH4/MATH-500` (500 problems, levels 1-5). Prompt: problem plus `Please reason step by step, and put your final answer within \boxed{}.` Concurrency 32, `max_tokens` 32768, thinking per server default (on). Scoring: last `\boxed{...}` of the content against `answer`, first Hendrycks `strip_string` normalization plus numeric comparison, then `math_verify` (Hugging Face, in a venv on the k3smaster) for symbolic equivalence. Truncation (empty content or `finish_reason` length) is counted separately.

The first scorer version (normalization only) marked 28 answers wrong; 24 of those were format differences (`\dfrac` vs `\frac`, `1/3` vs `\frac{1}{3}` inside `pmatrix`, `East` vs `\text{east}`, reordered sums, `55°`, units in the box, `1 \pm \sqrt{19}` written as two roots). The run was rescored offline with `math_verify` (`math500_chat.py rescore`); the numbers below are the rescored ones.

### Run 1: greedy (`temperature 0`)

15:50:05-17:13:55 UTC (83.8 min), same pods as sweep 3, 0 restarts.

| level | items |      correct | wrong | truncated (32768) |
|-------|------:|-------------:|------:|------------------:|
| 1     |    43 |           42 |     0 |                 1 |
| 2     |    90 |           90 |     0 |                 0 |
| 3     |   105 |           99 |     0 |                 6 |
| 4     |   128 |          119 |     1 |                 8 |
| 5     |   134 |          111 |     3 |                20 |
| all   |   500 | 461 (92.2 %) |     4 |                35 |

- The 4 remaining wrong: 385 (23 vs 22) and 284 (four roots instead of `3 \pm 2\sqrt{2}`) are real errors; 103 (`3 < \lambda \le 4` vs `(3,4]`) and 419 (`(-7,16,5)` vs a column vector) are equivalent notations that `math_verify` does not match.
- 35 truncations (7 %), all inside the reasoning with no content, including one level 1 problem (18). Average completion of the non-truncated answers: 2507 tokens.
- Characters per completion token on the truncated answers: 1.14-5.28 (median of the non-truncated answers: 2.44). The low end and an accept len of 7.2 of 8 on the last six requests (all near 32768 tokens) point to greedy repetition loops on part of the truncations; the reasoning text was not stored in this run, so not verified.
- Engine: 484 `Decode batch` lines, accept len mean 5.17 (4.91 with 30 or more running, 5.48 with 8 or fewer), engine max 630 tok/s, median 506 tok/s with 30 or more running, 0 eager batches. Client: 2.31 M completion tokens, aggregate 460 tok/s, sustained 10 s 643 tok/s.
- Greedy decoding is not how the model runs in production: LiteLLM injects the profile's `recommended_sampling` (MiMo: `temperature 1.0`, `top_p 0.95`). Run 2 uses those values.

### Run 2: model card sampling (`temperature 1.0`, `top_p 0.95`)

17:14:26-18:43:42 UTC (89.3 min), same pods, 0 restarts. Values from `recommended_sampling` in the profile (MiMo `generation_config.json`), the same values LiteLLM injects in production. Rescored with `math_verify` like run 1 (31 format flips from the first scorer version, all to correct).

| level | items |      correct | wrong | truncated (32768) |
|-------|------:|-------------:|------:|------------------:|
| 1     |    43 |           43 |     0 |                 0 |
| 2     |    90 |           90 |     0 |                 0 |
| 3     |   105 |          105 |     0 |                 0 |
| 4     |   128 |          127 |     0 |                 1 |
| 5     |   134 |          127 |     2 |                 5 |
| all   |   500 | 492 (98.4 %) |     2 |                 6 |

- Wrong: 103 and 284, the same two as in run 1 (equivalent interval notation and four roots instead of two).
- 6 truncations (1.2 %), all level 4-5. This run stores the last 3000 characters of the reasoning: no character runs, unique-word ratio 0.34-0.49 in the tail, the text is still working on the problem (coordinate setups, polynomial reductions); 400 already has the right `\boxed{14/3}` in the reasoning and keeps re-checking. Characters per token 1.9-3.7.

### Greedy vs model card

| metric                                | run 1 greedy | run 2 model card |
|---------------------------------------|-------------:|-----------------:|
| correct                               | 461 (92.2 %) |     492 (98.4 %) |
| wrong                                 |            4 |                2 |
| truncated                             |           35 |                6 |
| level 5                               |      111/134 |          127/134 |
| avg completion tokens (not truncated) |         2507 |             3189 |
| wall                                  |     83.8 min |         89.3 min |
| accept len mean (30+ running)         |         4.91 |             3.55 |
| engine median tok/s (30+ running)     |          506 |              376 |
| engine max tok/s                      |          630 |              514 |
| client sustained 10 s tok/s           |          643 |              539 |

- Model card sampling is the better setting for quality: +6.2 points, mostly from 29 fewer truncations; the greedy truncations look like repetition loops (see run 1), the sampled ones like long but real reasoning.
- It costs speed: DFLASH accept len drops from about 5 to 3.5 at `temperature 1.0`, engine median under full load from 506 to 376 tok/s (-26 %). The GSM8K sweeps in this log ran greedy, so their tok/s overstate production throughput; a GSM8K sweep with model card sampling follows below.

## Sweep 4: GSM8K with model card sampling (sweep 3 configuration)

Same pods, profile and harness as sweep 3; only the request sampling changed to `temperature 1.0`, `top_p 0.95` (`run_suite.sh` with `SAMPLING`). Values from sweep 3 (greedy) in parentheses.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | POSTs | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|------:|--------------:|----------------------------:|
| n1    |         8 | 18:44:16-18:44:47 |      81.5 (98.9) |         77.8 |                  1 |                0 |     4.54 (5.06) |     8 |             0 |                 75.5 (82.0) |
| n4    |        32 | 18:45:08-18:45:49 |    183.2 (189.8) |        163.7 |                  4 |                0 |     4.99 (5.32) |    32 |             0 |               174.9 (183.9) |
| n8    |        64 | 18:46:09-18:47:14 |    262.9 (287.5) |        248.4 |                  8 |                0 |     4.64 (5.25) |    64 |             0 |               262.0 (273.9) |
| n16   |       128 | 18:47:34-18:51:03 |    397.4 (432.8) |        380.4 |                 16 |                0 |     4.11 (5.09) |   128 |             0 |               404.0 (426.9) |
| n32   |       256 | 18:51:23-18:55:17 |    574.4 (636.4) |        560.5 |                 31 |                3 |     4.09 (5.41) |   256 |             0 |               626.9 (697.9) |

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | failed requests | failing ids                           |
|-------|--------:|------:|-----------------:|----------------------:|-----------|----------------:|---------------------------------------|
| n1    |     8/8 |     0 |                0 |                   268 | none      |               0 | -                                     |
| n4    |   31/32 |     1 |                0 |                   209 | none      |               0 | 12                                    |
| n8    |   63/64 |     1 |                0 |                   205 | none      |               0 | 12                                    |
| n16   | 126/128 |     1 |                1 |                   271 | none      |               0 | 12 wrong; 119 truncated               |
| n32   | 250/256 |     4 |                1 |                   252 | none      |               0 | 12, 93, 163, 255 wrong; 119 truncated |

n32: 251 scored correct, 250 exact.

- Throughput 5-10 % below greedy at every level (n32 engine max 574 vs 636, client sustained 627 vs 698); accept len 4.1-5.0 instead of 5.1-5.4. The drop is smaller than on MATH-500 (-26 % median under full load), where the sampled reasoning is longer and less predictable.
- Quality on GSM8K unchanged (250/256 vs 251/256), within sampling noise. 12 and 119 fail as in every sweep.
- n32: `#running-req` peaked at 31 with up to 3 queued on single lines, as in sweep 3.
- Sweep 4 is the reference for production-like throughput; sweeps 1-3 measure greedy decoding.
