# SGLang Test Log: MiMo-V2.6-Flash-RL-NVFP4 (NVIDIA export), 4 Nodes, TP=4 EP=4, v1.0.0-sm121, first contact, engine-log sweep

## Environment

| Component | Value                                                                                                                                                      |
|-----------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 580.196.07 (spark1 `nvidia-smi`)                                                                      |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (head and worker Deployments)                                                                                       |
| Versions  | sglang 1.0.0, torch 2.14.1, triton 3.8.0, flashinfer 0.7.4, transformers 5.19.0, tokenizers 0.23.3 (imported in the head container)                        |
| Model     | `nvidia/MiMo-V2.6-Flash-RL-NVFP4` (quant `modelopt_mixed`, 309B total / 15B active, 186 GB)                                                                |
| Engine    | `attention_backend: triton`, `mm_attention_backend: triton_attn`, `moe_runner_backend: flashinfer_cutlass`, `page_size: 64`, `swa_full_tokens_ratio: 0.03` |
| KV        | `kv_cache_dtype: fp8_e4m3` (no scaling factors, defaults 1.0), `max_total_num_tokens` 5636864                                                              |
| Spec      | off (`speculative_algorithm: None`)                                                                                                                        |
| Memory    | `mem_fraction_static: 0.68` (overlay instance default, profile seed 0.60), `max_running_requests: 16`, `context_length: 131072`                            |
| Parsers   | `reasoning_parser: mimo`, `tool_call_parser: mimo`, `enable_thinking: true` as server default                                                              |
| Logging   | `decode_log_interval: 40`                                                                                                                                  |
| Date      | 2026-12-09, sweep from 12:31:54 UTC                                                                                                                        |

Verified from the head log `server_args` and the running pods; library versions by import inside `sglang-head`. Head and workers started 11:57 UTC, all with 0 restarts. `sglang-embed-head` (spark2) was running during the sweep, co-located with worker 1.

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

## Results

Engine max and top-5 median from the head log `Decode batch` lines in the level window (interval 40, so 40-245 lines per level).

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | POSTs | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|------:|--------------:|----------------------------:|
| n1    |         8 | 12:31:54-12:32:48 |             59.1 |         58.9 |                  2 |                0 |     8 |             0 |                        29.1 |
| n4    |        32 | 12:33:08-12:34:43 |            100.3 |        100.1 |                  5 |                0 |    32 |             0 |                        78.3 |
| n8    |        64 | 12:35:03-12:37:17 |            140.9 |        138.2 |                  9 |                0 |    67 |             0 |                       119.8 |
| n16   |       128 | 12:37:37-12:44:49 |            202.5 |        195.1 |                 16 |                2 |   130 |             0 |                       182.7 |
| n32   |       256 | 12:45:09-12:53:11 |            206.1 |        199.6 |                 16 |               16 |   256 |             0 |                       199.0 |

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
- Next candidates: MTP speculative decoding (EAGLE 3/1/4 from the built-in 3 MTP layers, block in the profile), `max_running_requests` 32, an attention backend comparison once a sink-capable alternative to Triton runs on SM121.

