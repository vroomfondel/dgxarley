# SGLang Test Log: MiMo-V2.6-Flash-RL-NVFP4 (NVIDIA export), 4 Nodes, TP=4 EP=4, v1.0.0-sm121, first contact and MTP, engine-log sweeps

## Summary

Engine max from the head log `Decode batch` lines; details in the sections below.

| sweep               | config                  | n1 tok/s | n16 tok/s |            n32 tok/s | n32 GSM8K |
|---------------------|-------------------------|---------:|----------:|---------------------:|-----------|
| 1                   | MTP off, cap 16         |     59.1 |     202.5 | 206.1 (capped at 16) | 249/256   |
| 2 (current profile) | MTP EAGLE 3/1/4, cap 32 |     73.2 |     361.9 |                482.8 | 251/256   |

The current profile is the sweep 2 configuration. It needs `attention_backend: triton` (flashinfer rejects the SWA attention sinks) and runtime patch p73 (MTP draft load).

## Environment

| Component | Value                                                                                                                                                      |
|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 580.196.07 (spark1 `nvidia-smi`)                                                                      |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (head and worker Deployments)                                                                                       |
| Versions  | sglang 1.0.0, torch 2.14.1, triton 3.8.0, flashinfer 0.7.4, transformers 5.19.0, tokenizers 0.23.3 (imported in the head container)                        |
| Model     | `nvidia/MiMo-V2.6-Flash-RL-NVFP4` (quant `modelopt_mixed`, 309B total / 15B active, 186 GB)                                                                |
| Engine    | `attention_backend: triton`, `mm_attention_backend: triton_attn`, `moe_runner_backend: flashinfer_cutlass`, `page_size: 64`, `swa_full_tokens_ratio: 0.03` |
| KV        | `kv_cache_dtype: fp8_e4m3` (no scaling factors, defaults 1.0), `max_total_num_tokens` 5636864 (sweep 1)                                                    |
| Spec      | sweep 1: off; sweep 2: EAGLE 3/1/4 on the built-in MTP layers (multi-layer EAGLE)                                                                          |
| Memory    | `mem_fraction_static: 0.68` (overlay instance default, profile seed 0.60), `context_length: 131072`                                                        |
| Batch     | sweep 1: `max_running_requests: 16`, `cuda_graph_max_bs: 16`; sweep 2: 32 / 32                                                                             |
| Patches   | sweep 2 needs runtime patch `p73_mimo_v2_nextn_mtp_prefix.py` (MTP layer prefix, see below)                                                                |
| Parsers   | `reasoning_parser: mimo`, `tool_call_parser: mimo`, `enable_thinking: true` as server default                                                              |
| Logging   | `decode_log_interval: 40`                                                                                                                                  |
| Date      | 2026-12-09, sweep 1 12:31:54-12:53:11 UTC, sweep 2 13:19:10-13:30:15 UTC                                                                                   |

Verified from the head log `server_args` and the running pods; library versions by import inside `sglang-head`. Sweep 1: head and workers started 11:57 UTC; sweep 2: 13:10 UTC; 0 restarts during either sweep. `sglang-embed-head` (spark2) was running during both sweeps, co-located with worker 1.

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
