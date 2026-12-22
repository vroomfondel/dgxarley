# SGLang Test Log: Bienenelfe-1.1-NVFP4 (pdchristian), 1 Node standalone (DGX Spark), TP=1, v1.0.1-sm121 with the baked-in Bienenelfe port

First run of the image that carries the Bienenelfe port (model, reasoning parser, sparse-attention kernels). Neither SGLang v1.0.0 nor v1.0.1 has the model upstream. The runs on `1.0.0-sm121` from the same day, with the same port delivered at container start, are the baseline.

## Environment

| Component | Value                                                                                                           |
|-----------|-----------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 620.73.04                                                           |
| Kernel    | `7.4.0-gb10`                                                                                                    |
| Node      | 1x DGX Spark (spark5, standalone podman host, not a cluster node)                                               |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121` (image ID `2894efb3560c`), torch 2.15.0, CUDA 13.4                       |
| Model     | `pdchristian/Bienenelfe-1.1-NVFP4` (snapshot `c239e2f`, ModelOpt 0.48.0 NVFP4 W4A4), `Kolibri1_1ForCausalLM`    |
| Launcher  | `scripts/run_standalone.sh` `PRESET=bienenelfe_nvfp4`, `MAX_JOBS=8`, `PATCHES_DIR` = working tree               |
| Port      | baked into the image (`APPLY_BIENENELFE_PORT`), native sparse kernels on (`SGLANG_BIENENELFE_SPARSE_KERNELS=1`) |
| Parallel  | tp=1, pp=1, ep=1, no speculative decoding                                                                       |
| Baseline  | same host and day, `1.0.0-sm121`, port delivered as runtime patches                                             |
| Date      | 2026-12-22, container log 12:59 to 13:28 UTC (baseline 09:48 to 11:13 UTC)                                      |

Preset args: `--quantization modelopt_fp4 --kv-cache-dtype bfloat16 --attention-backend triton --moe-runner-backend flashinfer_cutlass --fp4-gemm-backend flashinfer_cutlass --mem-fraction-static 0.60 --context-length 131072 --max-running-requests 8 --cuda-graph-max-bs-decode 8 --cuda-graph-backend-decode breakable --cuda-graph-backend-prefill disabled --chunked-prefill-size 4096 --page-size 128 --reasoning-parser bienenelfe --tool-call-parser qwen`.

Figures come from the server logs, test logs and result files of the runs. Values marked ¹ are only in the run notes or the port protocol, not in a log that was re-read for this file.

## Startup

| figure                                   |       cold kernel cache |       warm kernel cache |
|------------------------------------------|------------------------:|------------------------:|
| weights                                  |       189.2 s, 41.65 GB |       195.0 s, 41.59 GB |
| KV allocation incl. kernel builds        |                  68.3 s |                  28.7 s |
| decode graphs (bs 1, 2, 4, 8, breakable) |                  1.48 s |                  1.13 s |
| scheduler ready (`scheduler_e2e`)        |                 362.3 s |                 237.2 s |
| start script to ready (wall, run notes)  |              6 min 21 s |              4 min 21 s |
| full KV pool (NVFP4 pages, uint8)        |  303744 tokens, 0.75 GB |  305152 tokens, 0.75 GB |
| sliding-window KV pool (BF16)            | 242944 tokens, 18.54 GB | 244096 tokens, 18.64 GB |
| available memory after graph capture     |                47.44 GB |                47.67 GB |

- All 222911 checkpoint tensors were loaded into 1911 of 1911 parameters, 0 parameters untouched.
- The cold start compiles two native extensions (29 s and 38 s ¹) plus the FlashInfer JIT kernels.
- The `summary_cache` extension was rebuilt on the warm start too (about 27 s ¹), because `TORCH_EXTENSIONS_DIR` was set after its first load. The fix is in the repo but was not part of this image and is not tested on the GPU.

## Functional checks

| check                                                                       | result                                   |
|-----------------------------------------------------------------------------|------------------------------------------|
| 3 facts in one prompt, 3079 / 6038 / 19826 / 29677 / 98622 / 115035 tokens  | all 3 correct at every length            |
| mixed batch, 8 requests at once, 328 to 29679 tokens                        | 8/8 with all 3 facts                     |
| abort after 40 / 60 / 80 chunks, then new requests (326, 5052 tokens)       | all correct                              |
| 6 parallel countings to 700 (2692 tokens each) on 65 to 19813 prompt tokens | 6/6 exact, `finish=stop`                 |
| stress: 6 countings plus 4 aborts, then facts at 4 lengths                  | all correct                              |
| chat German and English ¹                                                   | coherent                                 |
| reasoning none / default / high ¹                                           | none: empty, default and high: split off |
| tool call `get_weather` ¹                                                   | parsed                                   |
| server log                                                                  | no `Traceback`                           |

## Throughput

Highest `gen throughput (token/s)` in the engine log per case. The 1.0.0 cases up to 30k and at 8 streams ran with context length 32768, all others with 131072.

| case                 | 1.0.0 torch path | 1.0.0 kernels | 1.0.1 kernels |
|----------------------|-----------------:|--------------:|--------------:|
| 1 stream, ~50 tokens |            45.85 |         52.59 |         57.18 |
| 1 stream, ~6k        |            21.79 |         51.29 |         55.55 |
| 1 stream, ~19.8k     |             6.95 |         50.65 |         54.89 |
| 1 stream, ~29.7k     |             4.84 |         50.48 |         54.80 |
| 1 stream, ~98.6k     |                - |         50.24 |         54.56 |
| 1 stream, ~115k      |                - |         49.98 |         54.46 |
| 2 streams, ~49k each |                - |         97.87 |             - |
| 3 streams, ~40k each |                - |        130.16 |             - |
| 8 streams, short     |           155.07 |        319.87 |        317.28 |

- With the kernels, single-stream decode is almost flat over the context: 57.2 tok/s at 50 tokens, 54.5 tok/s at 115k. The torch path falls to 4.8 tok/s at 30k.
- 1.0.1 is 8 to 9 % faster than 1.0.0 in every single-stream case and level at 8 streams. One run per image; torch, CUDA and SGLang changed together, so the cause is not isolated.

## Prefill

Client time for a cold prompt including a few output tokens (4 on 1.0.0, 8 on 1.0.1).

| prompt       | 1.0.0 torch path | 1.0.0 kernels | 1.0.1 kernels |
|--------------|-----------------:|--------------:|--------------:|
| 5056 tokens  |           7.49 s |        1.14 s |             - |
| 19.8k tokens |          31.33 s |        4.24 s |       4.3 s ¹ |
| 98.6k tokens |                - |      21.9 s ² |        21.1 s |

² Time of the 98.6k fact prompt including its full answer.

Chunks of 4096 tokens after the first one run at about 4700 to 5000 tok/s (torch path about 480 to 690 tok/s). The first chunk of a request is logged far lower (120 to 594 tok/s on 1.0.1).

## GSM8K, 160 questions, concurrency 8

Temperature 1.0, top_p 0.99, top_k 128 (model card), max-tokens 12000.

| run                  | correct | wrong | truncated | p50 s | p95 s | max s | avg completion tokens | wall s |
|----------------------|--------:|------:|----------:|------:|------:|------:|----------------------:|-------:|
| 1.0.1 kernels        | 158/160 |     1 |         1 |   9.1 |  65.2 | 293.0 |                   552 |  500.7 |
| 1.0.0 kernels, run 1 | 157/160 |     2 |         1 |  11.0 |  82.8 | 370.9 |                   572 |  640.0 |
| 1.0.0 kernels, run 2 | 156/160 |     3 |         1 |   8.7 |  66.8 | 296.9 |                   553 |  535.4 |
| 1.0.0 torch path ¹   | 157/160 |     2 |         1 |     - |     - |     - |                     - |      - |

- The spread of 156 to 158 correct is within what sampling at temperature 1.0 can produce, so the runs show no quality difference between the paths or the images.
- Each run has exactly one answer that hits the 12000-token limit.
- Engine maximum under this load on 1.0.1 at 5 to 8 running requests: 275.6 tok/s ¹.

## Kernel path against torch path (1.0.0)

Teacher-forced comparison of the log probabilities over up to 96 greedy tokens of the torch run, absolute difference.

| context | positions | kernels vs torch: mean / max | top-1 equal | torch page 128 vs page 1: mean / max | top-1 equal |
|--------:|----------:|-----------------------------:|------------:|-------------------------------------:|------------:|
|       6 |        96 |              0.0527 / 0.3642 |       89/96 |                      0.0455 / 0.4932 |       89/96 |
|    3065 |        54 |              0.0215 / 0.3114 |       53/54 |                      0.0183 / 0.2453 |       53/54 |
|    6024 |        96 |              0.0441 / 1.8096 |       95/96 |                      0.0350 / 1.6728 |       93/96 |
|   19812 |        96 |              0.0283 / 0.3633 |       94/96 |                      0.0188 / 0.4560 |       95/96 |

- The kernel path is deterministic: a second run with context 131072 was identical at all positions.
- `--page-size 128` alone shifts the torch path by about the same amount, so the kernels are not the only source. Why the page size matters is not investigated. The kernels also store K/V of the indexed layers in NVFP4 instead of BF16.

## Difference to the cluster profile

The profile `pdchristian-bienenelfe-1.1-nvfp4.yml` goes beyond what was measured here.

| setting                | this run |                  cluster profile |
|------------------------|---------:|---------------------------------:|
| `context_length`       |   131072 |                           262144 |
| `max_running_requests` |        8 |                               32 |
| `cuda_graph_max_bs`    |        8 |                               32 |
| `mem_fraction_static`  |     0.60 |                             0.60 |
| topology               |   1 node | 2 replicas on 2 nodes, TP=1 each |

- The full KV pool holds about 304k tokens, so one request with the full 262144 window takes most of it.
- Memory use and graph capture at batch size 32 are not measured.

## Results

- `1.0.1-sm121` serves Bienenelfe-1.1-NVFP4 on one GB10 without runtime patches for the model: correct output up to 115k context, GSM8K 158/160, 57 tok/s single stream, 317 tok/s at 8 streams.
- The native kernels are what makes long contexts usable: about 10x the decode rate of the torch path at 30k and about 7x faster prefill at 20k, at the same GSM8K score.
- The port is inert for other models as far as tested: `nvidia/Gemma-4-26B-A4B-NVFP4` starts on the same image and answers coherently ¹.

## Not covered

- Context above 115k, more than 8 concurrent requests, long-running load.
- Operation in the cluster (k3s, LiteLLM, two replicas) and TP > 1.
- A logit comparison against the reference implementation of the model.
- The second stop token (127901) was only checked in the code.
