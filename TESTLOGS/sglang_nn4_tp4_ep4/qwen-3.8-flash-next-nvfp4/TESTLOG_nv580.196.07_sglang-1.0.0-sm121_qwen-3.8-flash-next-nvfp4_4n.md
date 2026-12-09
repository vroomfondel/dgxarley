# SGLang Test Log: Qwen3.8-Flash-Next-NVFP4 (NVIDIA export), 4 Nodes, TP=4 EP=4, v1.0.0-sm121, MATH-500 and GSM8K with model card sampling

Comparison run against MiMo-V2.6-Flash-RL-NVFP4 on the same cluster and image, see `../mimo-v2.6-flash-rl-nvfp4/TESTLOG_nv580.196.07_sglang-1.0.0-sm121_mimo-v2.6-flash-rl-nvfp4_4n.md`.

## Environment

| Component | Value                                                                                                                                                                     |
|-----------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver 580.196.07                                                                                                           |
| Nodes     | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                               |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.0-sm121` (profile has no pinned image since dgxarley 1b521f0)                                                                               |
| Versions  | sglang 1.0.0, torch 2.14.1, triton 3.8.0, flashinfer 0.7.4, transformers 5.19.0, tokenizers 0.23.3 (imported in the head container)                                       |
| Model     | `nvidia/Qwen3.8-Flash-Next-NVFP4` (quant `modelopt_mixed`)                                                                                                                |
| Engine    | `attention_backend: flashinfer`, `moe_runner_backend: flashinfer_cutlass`, draft MoE `triton`, `mamba_ssm_dtype: bfloat16`, `page_size: 64`, `chunked_prefill_size: 4096` |
| KV        | `kv_cache_dtype: auto` (BF16), `max_total_num_tokens` 1375744, `context_length: 262144`                                                                                   |
| Spec      | EAGLE on the built-in MTP head, `speculative_adaptive` on (steps 2, topk 1, draft tokens 3 initial)                                                                       |
| Memory    | `mem_fraction_static: 0.68`, `max_running_requests: 32`                                                                                                                   |
| Parsers   | `reasoning_parser: qwen3`, `tool_call_parser: qwen3_coder`                                                                                                                |
| Patches   | 33 runtime patches applied, incl. `qwen3_5_mtp.py` (quantized MTP draft head) and the SM121 QSA TP4 widening (p66)                                                        |
| Date      | 2026-12-09, MATH-500 19:08:18-19:58:41 UTC, GSM8K sweep 19:58:59-20:15:55 UTC                                                                                             |

Verified from the head log launch command and the running pods; library versions by import inside `sglang-head`. `sglang-embed-head` (spark2) was running, co-located with worker 1.

## Boot

Deployed 2026-12-09 at about 19:00 UTC (`k8s_dgx.yml --tags sglang`, then `--tags litellm`), replacing MiMo-V2.6. Weights from the JuiceFS cache: target load 203.7 s (34.9 GB/rank), MTP draft 43.7 s (1.5 GB/rank). CUDA graphs: target prefill 48.7 s, target verify 11.5 s, draft prefill 14.0 s, draft decode 3.5 s, draft extend 2.3 s, all for bs 1-32. `fired up and ready to roll` at 19:07:54, 0 restarts through the end of both runs. Smoke test direct and through LiteLLM (model name and `hermes-default`): `17*23` answered 391 with reasoning and content split.

## Method

Same harnesses and settings as the MiMo runs, on the k3smaster in tmux, against the `svc/sglang` ClusterIP:

- MATH-500: `math500_chat.py`, `HuggingFaceH4/MATH-500` (500 problems), concurrency 32, `max_tokens` 32768, last `\boxed{}` scored with Hendrycks normalization plus `math_verify`; LaTeX row spacing (`\\[2pt]`) and newlines in the answer are stripped before `math_verify` (3 of Qwen's matrix answers needed it; the MiMo results do not change).
- GSM8K: `gsm8k_chat.py`, levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192.
- Sampling: model card values from `recommended_sampling` (Qwen3.8 `generation_config.json`): `temperature 1.0`, `top_p 0.95`, `top_k 20`, the values LiteLLM injects in production. Thinking per server default (on).

## MATH-500

19:08:18-19:58:41 UTC (50.4 min).

| level | items | correct | wrong | truncated (32768) |
|-------|------:|--------:|------:|------------------:|
| 1     |    43 |      43 |     0 |                 0 |
| 2     |    90 |      90 |     0 |                 0 |
| 3     |   105 |     104 |     0 |                 1 |
| 4     |   128 |     127 |     1 |                 0 |
| 5     |   134 |     130 |     2 |                 2 |

All: 494/500 (98.8 %), 3 wrong, 3 truncated.

- Wrong: 284 (four roots instead of `3 \pm 2\sqrt{2}`, the same miss as MiMo), 287 (2160 vs 36), 228 (box holds a set description plus `V=288\pi`; the value is right, the box is not a single answer).
- Truncated: 154, 396, 421. The stored reasoning tails (last 3000 characters) show ongoing work, no repetition (unique-word ratio 0.45-0.61, 3.1-3.4 characters per token). 154 is truncated for MiMo as well.
- Engine: 672 `Decode batch` lines, accept len mean 2.16 (2.20 with 30 or more running) of 3 draft tokens, engine max 665 tok/s, median 473 tok/s with 30 or more running, 0 eager batches. Client: aggregate 398 tok/s, sustained 10 s 635 tok/s.

### Against MiMo-V2.6-Flash (same harness, sampling and cluster)

| MATH-500, model card sampling         | MiMo-V2.6-Flash (DFLASH) | Qwen3.8-Flash-Next (EAGLE) |
|---------------------------------------|-------------------------:|---------------------------:|
| correct                               |             492 (98.4 %) |               494 (98.8 %) |
| wrong                                 |                        2 |                          3 |
| truncated (32768)                     |                        6 |                          3 |
| level 5                               |                  127/134 |                    130/134 |
| avg completion tokens (not truncated) |                     3189 |                       2223 |
| wall                                  |                 89.3 min |                   50.4 min |
| accept len mean (30+ running)         |                3.55 of 8 |                  2.20 of 3 |
| engine median tok/s (30+ running)     |                      376 |                        473 |
| engine max tok/s                      |                      514 |                        665 |
| client sustained 10 s tok/s           |                      539 |                        635 |

- Quality is a tie within noise (494 vs 492 of 500, one sampled run each; the standard error at 98 % is about 0.6 points). Both miss 284; Qwen truncates less.
- Qwen answers with shorter reasoning (2223 vs 3189 tokens on average) and decodes faster under load (473 vs 376 tok/s median), so it finishes MATH-500 in 56 % of MiMo's time.

## GSM8K sweep

19:58:59-20:15:55 UTC. Values from MiMo-V2.6-Flash sweep 4 (DFLASH, model card sampling, same day and harness) in parentheses.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | max `#running-req` | max `#queue-req` | accept len mean | POSTs | eager batches | client sustained 10 s tok/s |
|-------|----------:|-------------------|-----------------:|-------------:|-------------------:|-----------------:|----------------:|------:|--------------:|----------------------------:|
| n1    |         8 | 19:58:59-19:59:45 |      86.1 (81.5) |         81.3 |                  1 |                0 |            2.75 |     8 |             0 |                 72.3 (75.5) |
| n4    |        32 | 20:00:05-20:01:16 |    211.5 (183.2) |        198.4 |                  4 |                0 |            2.66 |    32 |             0 |               204.6 (174.9) |
| n8    |        64 | 20:01:36-20:03:43 |    300.3 (262.9) |        283.4 |                  8 |                0 |            2.45 |    64 |             0 |               279.1 (262.0) |
| n16   |       128 | 20:04:03-20:08:51 |    420.4 (397.4) |        405.2 |                 16 |                0 |            2.19 |   128 |             0 |               422.2 (404.0) |
| n32   |       256 | 20:09:11-20:15:55 |    627.7 (574.4) |        555.5 |                 32 |                0 |            2.12 |   256 |             0 |               607.6 (626.9) |

| level | exact/n | wrong | truncated (8192) | avg completion tokens | char_runs | failed requests | failing ids                      |
|-------|--------:|------:|-----------------:|----------------------:|-----------|----------------:|----------------------------------|
| n1    |     8/8 |     0 |                0 |                   376 | none      |               0 | -                                |
| n4    |   31/32 |     1 |                0 |                   384 | none      |               0 | 12                               |
| n8    |   63/64 |     1 |                0 |                   381 | none      |               0 | 12                               |
| n16   | 125/128 |     2 |                1 |                   491 | none      |               0 | 12, 119 wrong; 93 truncated      |
| n32   | 252/256 |     1 |                3 |                   504 | none      |               0 | 12 wrong; 85, 119, 255 truncated |

- Throughput: Qwen is ahead of MiMo on engine max at every level (n32 628 vs 574 tok/s), but on client sustained the two are within 10 % and MiMo is ahead at n1 and n32. The Qwen sweep took 16.9 min vs 11.0 min for MiMo because Qwen's GSM8K answers are longer here (376-504 vs 205-268 completion tokens on average), the opposite of MATH-500.
- Against the 0.5.23 greedy sweep (2026-11-11, n32 737 tok/s engine max, accept len 2.96): accept len drops to 2.1-2.8 with sampling, n32 engine max 628. Sampling and image differ, so this is not an image comparison.
- Quality: n32 252/256, MiMo 250/256; 12 fails for both, 119 for both (truncated or wrong).
- 0 eager batches, no char_runs, no failed requests, no queueing (max `#queue-req` 0 at every level), 0 restarts.

## Summary against MiMo-V2.6-Flash (both with model card sampling)

| benchmark                                  | MiMo-V2.6-Flash-RL-NVFP4 (DFLASH) | Qwen3.8-Flash-Next-NVFP4 (EAGLE) |
|--------------------------------------------|-----------------------------------|----------------------------------|
| MATH-500                                   | 492/500 (98.4 %), 89.3 min        | 494/500 (98.8 %), 50.4 min       |
| GSM8K n32                                  | 250/256, engine max 574 tok/s     | 252/256, engine max 628 tok/s    |
| MATH-500 engine median tok/s (30+ running) | 376                               | 473                              |
| GSM8K sweep wall                           | 11.0 min                          | 16.9 min                         |

Quality is a tie within noise on both benchmarks. Qwen3.8 is faster on long reasoning (MATH-500: shorter traces and higher decode rate under load); MiMo writes shorter GSM8K answers.
