# SGLang Test Log: NemoChonk-Nano-95B-A7B-Preview (mistralai), 1 Node standalone (DGX Spark), TP=1, v1.0.1-sm121 with runtime patch p81 and the built-in MTP head

First run of Mistral 5 NemoChonk on this image. SGLang v1.0.1 does not know the architecture; p81 adds it at container start (backport of sgl-project/sglang#59290 plus SM12x changes). Original checkpoint in Mistral's format, MXFP4 routed experts.

## Environment

| Component | Value                                                                                                                 |
|-----------|-----------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 620.73.04                                                                 |
| Kernel    | `7.4.0-gb10`                                                                                                          |
| Node      | 1x DGX Spark (standalone podman host, not a cluster node)                                                             |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121` (image ID `3b7cd718d6f6`), torch 2.15.0, flashinfer 0.7.7, transformers 5.19.0 |
| Model     | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (snapshot `001e8a3`)                                                       |
| Launcher  | `sglang_launch.sh` with all `sglang_patches/p*.py` in filename order, plain podman                                    |
| Patches   | 69 `Patched`/`Wrote` lines, no `ANCHOR-DRIFT`                                                                         |
| Parallel  | tp=1, pp=1, ep=1 (the cluster profile is TP=4/EP=4 on four nodes, **not covered here**)                               |
| Date      | 2026-12-23 and 2026-12-24                                                                                             |

Start command of the final runs as emitted by `sglang_launch.sh`:

```
--context-length 131072 --kv-cache-dtype auto --mem-fraction-static 0.70 --tp-size 1 --moe-runner-backend marlin
--attention-backend sparse_mqa --reasoning-parser mistral --tool-call-parser mistral --speculative-algorithm EAGLE
--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-moe-runner-backend marlin
--speculative-adaptive --speculative-adaptive-config /tmp/speculative_adaptive_config.json --max-mamba-cache-size 160
--max-running-requests 32 --max-total-tokens 200000 --cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill disabled
--weight-loader-drop-cache-after-load
```

Adaptive candidate steps: `[1, 2, 3]` for batches up to 7, `[1, 2]` from 8, `[1]` from 32.

## What runs how

| Part                         | Format and kernel                                                                         |
|------------------------------|-------------------------------------------------------------------------------------------|
| routed experts               | MXFP4 as shipped, Marlin MoE (W4A16), clamped squared ReLU in one Triton kernel           |
| modules with `qscale_weight` | MXFP8 as in Mistral's checkpoint, FlashInfer b12x (CUTLASS if K is not a multiple of 128) |
| GDP `in_proj` / `out_proj`   | MXFP8, quantized at load; **BF16 in Mistral's checkpoint**                                |
| LM head                      | MXFP8 copy for draft and verify; **BF16 in Mistral's checkpoint**                         |
| GDP decode and verify        | own Triton step kernel (FlashInfer has no GDP kernel for SM121)                           |
| GDP prefill                  | Triton FLA kernels                                                                        |
| sparse MQA attention         | Triton (no FlashMLA sparse-MQA kernel on SM121)                                           |
| CUDA graphs                  | decode (target verify and draft), no prefill graph                                        |

## Startup and memory

Weights from a cold page cache, warm Triton kernel cache.

| figure                                          |           value |
|-------------------------------------------------|----------------:|
| weights (target)                                |         388.5 s |
| weights (MTP draft)                             |          35.8 s |
| decode graphs, target verify / draft            |  14.6 s / 2.3 s |
| scheduler ready (`scheduler_e2e`)               |           450 s |
| GPU memory used by the target weights           |         56.7 GB |
| GPU memory used by the draft weights            |          3.1 GB |
| mamba cache, 160 slots (state + verify scratch) | 4.3 GB + 3.3 GB |
| adaptive runtime state per depth                |          0.6 GB |
| available GPU memory after graph capture        |         38.4 GB |
| host `MemAvailable` after the load runs         |           35 GB |

## GSM8K

`gsm8k_chat.py` on the server against `127.0.0.1`, GSM8K test split in order, `max_tokens` 16384, `temperature 1.0`, `top_p 1.0`,
reasoning at the server default, 8 parallel, 10 minutes. **Partial runs** of the 1319 questions, limited by time.

| configuration                     | correct/answered | accuracy | latency p50 s | latency p95 s | latency max s | aggregate tok/s | full load tok/s | avg completion tokens |
|-----------------------------------|-----------------:|---------:|--------------:|--------------:|--------------:|----------------:|----------------:|----------------------:|
| MXFP8 trunk, BF16 LM head and GDP |          235/239 |   98.3 % |          13.1 |          36.9 |         273.7 |           146.9 |           148.5 |                   324 |
| final (LM head and GDP in MXFP8)  |          289/292 |   99.0 % |          12.2 |          29.8 |         101.4 |           160.7 |           165.5 |                   308 |

## Throughput

Client side tok/s, `temperature 0`, reasoning effort `low`, `ignore_eos`. Single stream: 512 tokens. 8 and 32 parallel: 256
tokens per request. One run each; single stream values vary by about 10 % between runs, because the accept length depends on
the generated text.

| configuration                                | story | code | count | facts | 8 story | 8 mixed | 32 mixed |
|----------------------------------------------|------:|-----:|------:|------:|--------:|--------:|---------:|
| base: MXFP8 trunk, MXFP8 draft head          |  29.5 | 35.3 |  50.2 |  38.4 |   135.9 |   129.4 |    262.0 |
| + LM head MXFP8 in verify (up to 64 rows)    |  30.3 | 43.5 |  56.9 |  38.4 |   145.9 |   132.8 |    262.7 |
| + GDP projections MXFP8 (instead)            |  34.2 | 43.1 |  59.3 |  42.0 |   147.7 |   140.8 |    273.1 |
| both, LM head MXFP8 at any batch             |  37.1 | 50.5 |  65.4 |  44.0 |   155.5 |   143.1 |    266.5 |
| both, depth `[1,2]` from 8 and `[1]` from 32 |  37.0 | 50.4 |  65.5 |  44.0 |   154.2 |   146.0 |    296.0 |
| final: plus one-kernel clamp                 |  37.8 | 49.7 |  69.3 |  46.2 |   158.7 |   140.7 |    312.5 |

All rows: CUDA graphs, adaptive MTP, `max_running_requests` 32. Without a prefix in the label the depth candidates were
`[1, 2, 3]` for every batch size.

## Speculative decoding (built-in MTP head)

| case           | story | code | count | facts | 8 story | 8 mixed | 32 mixed |
|----------------|------:|-----:|------:|------:|--------:|--------:|---------:|
| no speculation |  35.6 | 35.5 |  35.5 |  35.6 |   161.0 |   141.3 |    306.3 |
| adaptive MTP   |  37.8 | 49.7 |  69.3 |  46.2 |   158.7 |   140.7 |    312.5 |

Same final patch, with and without the draft. The draft speeds up a single request (by nothing to nearly double, depending on
the text) and adds nothing to the aggregate at 8 and 32 parallel requests.

Mean accept length in the load runs: 2.3 for one request, 2.1 at 8 parallel, 1.7 at 32 parallel (depth 1). Adaptive chose
depth 2 or 3 below 8 parallel requests and almost never 1; its policy follows the accept length, not the time per token.
Without CUDA graphs speculation was slower than no speculation for some prompts, so graphs are required.

## Step time at 32 parallel requests

GPU kernel time per scheduler step, final configuration (8 steps traced, 140 ms per step, GPU busy):

| part                                              | ms/step | share |
|---------------------------------------------------|--------:|------:|
| routed experts (Marlin)                           |    78.0 |  56 % |
| MXFP8 linears (trunk, GDP, LM head above 64 rows) |    17.6 |  13 % |
| GDP step kernel                                   |    11.6 |   8 % |
| other                                             |    11.5 |   8 % |
| LM head (Triton)                                  |     9.7 |   7 % |
| state copies                                      |     7.7 |   6 % |
| GDP convolution                                   |     1.8 |   1 % |
| BF16 latent projections                           |     0.6 | < 1 % |
| sparse MQA attention and indexer                  |     0.4 | < 1 % |

The Marlin experts read their weights at 217 to 225 GB/s (measured alone, 4 to 128 rows), so they are bound by memory
bandwidth. A different kernel reading the same MXFP4 bytes was therefore not tried.

## Correctness

| check                                                                       | result                                  |
|-----------------------------------------------------------------------------|-----------------------------------------|
| chat German and English, code, arithmetic, counting to 120                  | correct                                 |
| needle prompts, 2.8k, 9.4k (two positions) and 39k prompt tokens            | 4/4 correct                             |
| tool call, tool round trip                                                  | parsed and answered, correct arguments  |
| reasoning split (`--reasoning-parser mistral`), efforts `low` and `high`    | `reasoning_content` separated           |
| image 896x448, three coloured shapes                                        | shapes, colours and order correct       |
| concurrent requests, 68 in staggered waves of up to 32, distinct code words | 0 foreign words                         |
| their outputs replayed alone, logprobs against those of the batched decode  | 0.7 % of tokens differ by more than 0.5 |
| the same replay with all requests sent one after another                    | 0.8 % of tokens differ by more than 0.5 |

## Fixed during the run

- Concurrent requests saw each other's state as soon as adaptive speculation lowered the depth: the GDP verify wrote its
  scratch rows narrower than the commit reads them. Single requests were not affected. 30 of 36 requests of the replay test
  diverged before the fix. The FlashInfer verify path of sgl-project/sglang#59290 has the same stride.
- The processor could not be loaded offline for a repository without `config.json`.

## TP=4 / EP=4 loading (CPU)

Every rank was built and loaded from the real checkpoint on the CPU (gloo, four processes) and compared parameter by
parameter with slices computed from the checkpoint: experts, attention and GDP heads, MXFP8 scales, MTP draft, the rank's LM
head copy and the MXFP8 GDP projections. The GPU quantizer and the scale interleave were replaced by CPU stand-ins. This
covers loading and the slice each rank quantizes, not the runtime. `scripts/verify_sglang_image.sh` passes all scenarios.

## Known limits

- `temperature 0` is not bit-reproducible (speculation, FP8).
- MXFP8 LM head and GDP projections differ from Mistral's checkpoint.
- `min_p` (recommended by the model card) is rejected by SGLang 1.0.1 with speculative decoding.
- No PD disaggregation and no hierarchical cache with `sparse_mqa`.

## Not covered

- TP=4/EP=4 at runtime, multi-node operation over RoCE, the deployment through the role and Kubernetes.
- The profile's `context_length` of 524288: all runs used 131072 and a KV pool of 200000 tokens.
- Prompts beyond 39k tokens, a mixed load with long prompts, long-running load.
- A full GSM8K pass.
