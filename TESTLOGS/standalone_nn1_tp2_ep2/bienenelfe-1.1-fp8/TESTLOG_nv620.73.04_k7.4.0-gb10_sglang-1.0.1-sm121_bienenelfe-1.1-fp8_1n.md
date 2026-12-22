# SGLang Test Log: Bienenelfe-1.1 FP8 (Aleph Alpha), 1 Node standalone (DGX Spark), TP=2 EP=2 with both ranks on one GPU, v1.0.1-sm121

First run of the original FP8 checkpoint and first run of the tensor-parallel path of the Bienenelfe port. The checkpoint (77.5 GB) does not fit one GB10 at tp=1 together with a KV cache, and a second GPU was not available on the test host, so both ranks of a 2-node layout share the one GPU. The run shows that the path works; its throughput says nothing about two physical nodes.

## Environment

| Component | Value                                                                                                                                   |
|-----------|-----------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 620.73.04                                                                                   |
| Kernel    | `7.4.0-gb10`                                                                                                                            |
| Node      | 1x DGX Spark (spark5, standalone podman host, not a cluster node)                                                                       |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121` (image ID `96dd6bd83a7b`, rebuild with the TP port), torch 2.15.0, CUDA 13.4                     |
| Model     | `Aleph-Alpha/Bienenelfe-1.1` (snapshot `240734a`, block FP8 128x128 on expert and MLP weights, BF16 attention), `Kolibri1_1ForCausalLM` |
| Topology  | 2 containers (head + worker) on the one GPU, `--nnodes 2`, tp=2, ep=2, pp=1, NCCL over sockets on a podman bridge, CUDA MPS             |
| Port      | baked into the image (`APPLY_BIENENELFE_PORT`), native sparse kernels on (`SGLANG_BIENENELFE_SPARSE_KERNELS=1`), 2 KV heads per rank    |
| Spec      | no speculative decoding                                                                                                                 |
| Date      | 2026-12-22, container log 15:43 to 16:13 UTC (first start), further starts until 16:30 UTC                                              |

SGLang args: `--tp 2 --nnodes 2 --expert-parallel-size 2 --attention-backend triton --moe-runner-backend triton --kv-cache-dtype bfloat16 --page-size 128 --chunked-prefill-size 4096 --cuda-graph-backend-decode breakable --cuda-graph-backend-prefill disabled --cuda-graph-max-bs-decode 8 --reasoning-parser bienenelfe --tool-call-parser qwen --mem-fraction-static 0.90 --max-total-tokens 65536 --context-length 32768 --max-running-requests 8 --weight-loader-drop-cache-after-load`, no `--quantization` (FP8 is detected from the checkpoint config). Environment: `SGLANG_BIENENELFE_SPARSE_KERNELS=1`, `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1`, `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR` and `TORCH_EXTENSIONS_DIR` in a per-rank kernel cache, `SGLANG_ENABLE_JIT_DEEPGEMM=false`, `NCCL_SOCKET_IFNAME=eth0`, `GLOO_SOCKET_IFNAME=eth0`.

Figures come from the server logs, test logs and result files of the run and from the run notes. The GSM8K scores and the absence of a `Traceback` were re-read from the result files and server logs for this file; the other figures are taken from the run notes.

## Two ranks on one GPU

- Each rank runs in its own container with its own hostname, IPC, PID and network namespace on a podman bridge. NCCL then sees two nodes (`rank 0 nRanks 2 nNodes 2 localRanks 1`) and uses the socket transport. No `NCCL_HOSTID` and no NCCL disable switches were needed.
- A CUDA MPS daemon on the host is required for usable speed. Measured with `nvidia/Gemma-4-26B-A4B-NVFP4` at tp=2 on the same host: 2.41 tok/s single stream without MPS, 25.21 with MPS (tp=1: 36.37).
- A shared `/dev/shm` (`--ipc=host`) makes both ranks hang after the NCCL init: SGLang treats the ranks as one node and the follower connects to its own loopback address.
- Both ranks budget the same unified memory independently, so `--max-total-tokens` is set explicitly and `--mem-fraction-static` is 0.90.

## Startup and memory

| figure                                                   | value                                                  |
|----------------------------------------------------------|-------------------------------------------------------:|
| checkpoint tensors loaded, per rank                      |         111473 into 983 of 983 parameters, 0 untouched |
| weights (cold page cache)                                |                                                  262 s |
| decode graphs (bs 1, 2, 4, 8, breakable)                 | 92 s rank 0, 101 s rank 1, including the kernel builds |
| ready after container start, cold kernel cache           |                                                  481 s |
| ready after container start, warm kernel cache           |                                                  323 s |
| ready after container start, kernels off                 |                                                  240 s |
| host memory available before load                        |                                              105.5 GiB |
| host memory available after load / KV / graph capture    |                                 30.7 / 26.4 / 24.8 GiB |
| lowest host memory available (cold start, graph capture) |                                                  9 GiB |
| host memory while serving                                |                         100 GiB used, 21 GiB available |
| GPU memory per rank (`nvidia-smi`)                       |                                              40957 MiB |
| full KV pool, 65536 tokens, per rank                     |                                                0.09 GB |
| sliding-window KV pool, 52352 tokens, per rank           |                                  1.00 GB K + 1.00 GB V |

MoE runner `triton` with 192 experts per rank; the log reports "Using default MoE kernel config, performance might be sub-optimal". No log line names the FP8 GEMM path of the dense layers 0 and 1.

## Correctness

| check                                    | result                                                                                           |
|------------------------------------------|--------------------------------------------------------------------------------------------------|
| chat, German and English                 | coherent (text read)                                                                             |
| `reasoning_effort` none / default / high | none: no reasoning; default and high: reasoning and content split                                |
| tool call                                | parsed, `get_weather {"city": "Berlin"}`                                                         |
| needle prompts, 3 facts each             | 3/3 at 3079, 19826 and 29677 prompt tokens                                                       |
| mixed batch                              | 8 of 8 correct, 326 to 29677 prompt tokens                                                       |
| aborts                                   | 3 aborts mid-stream, follow-up requests correct; 6 parallel counts exact with 4 aborts in flight |
| GSM8K, 160 questions, concurrency 8      | 158/160 (1 wrong, 1 truncated), wall 955.8 s                                                     |
| token selection on both ranks            | digests of the selected token indices identical on rank 0 and rank 1, 3126 log lines             |
| kernels on vs off, teacher-forced top-1  | 96/96, 54/54, 54/54, 34/35 tokens agree                                                          |
| kernels off                              | coherent, needles 3/3, mixed batch of 3 takes 55 s                                               |
| `Traceback` in head and worker log       | none                                                                                             |

Needle prompts above 2184 tokens exercise the sparse token selection, above 16384 tokens the pooled selection stage. No fix to the port was needed during the run. The digest check used a bind-mounted copy of the adapter with one extra log line; all other checks ran on the unmodified image.

## Throughput

| case                         | engine max tok/s |
|------------------------------|-----------------:|
| single stream, short context |            26.96 |
| single stream, 19.8k context |            26.50 |
| 8 concurrent, short context  |           142.08 |

Prefill of 19.8k tokens: 10.8 and 10.9 s (client side, two runs). GSM8K ran between 83 and 99 tok/s with 6 to 7 requests in flight.

## Comparison with the NVFP4 checkpoint at tp=1

Same host, day and image. Different checkpoint, quantization, MoE backend and context length, so the columns are not an A/B of tp=1 against tp=2.

| figure                                  | NVFP4, tp=1                    | FP8, tp=2 ep=2, one GPU        |
|-----------------------------------------|-------------------------------:|-------------------------------:|
| single stream, short, tok/s             |                          57.05 |                          26.96 |
| single stream, about 20k context, tok/s |                          54.94 |                          26.50 |
| 8 concurrent short, tok/s               |                         325.75 |                         142.08 |
| prefill 19.8k tokens                    |                          4.3 s |                 10.8 to 10.9 s |
| GSM8K 160, concurrency 8                | 156/160 (2 wrong, 2 truncated) | 158/160 (1 wrong, 1 truncated) |
| GSM8K wall time                         |                        523.9 s |                        955.8 s |

## Regression check of the rebuilt image (NVFP4, tp=1)

The rebuild adds the tensor-parallel attention, the routing projection, the 2-head sparse pool and a fix for the cache directory of the native extensions. `pdchristian/Bienenelfe-1.1-NVFP4` at tp=1 against the first build of the same day:

| figure                                  | first build    | rebuild        |
|-----------------------------------------|---------------:|---------------:|
| parameters filled                       |   1911 of 1911 |   1911 of 1911 |
| single stream, short, tok/s             |          57.18 |          57.05 |
| single stream, about 20k context, tok/s |          54.89 |          54.94 |
| 8 concurrent short, tok/s               |         317.28 |         325.75 |
| prefill 19.8k / 98.6k tokens            | 4.3 s / 21.2 s | 4.3 s / 20.4 s |
| GSM8K 160, concurrency 8                |        158/160 |        156/160 |
| warm start until ready                  |     4 min 21 s |     3 min 43 s |

German and English chat, the reasoning switch, the tool call and needle prompts at 6k, 30k and 98k tokens pass, no `Traceback`. Both native extensions are reused on the warm start. GSM8K runs at temperature 1.0, so 158 and 156 are single samples.

## Not covered

- Two physical nodes, RoCE, and any throughput figure for them.
- ep=1, context above 32768 tokens, more than 8 concurrent requests, a long soak.
- A tp=1 reference of the FP8 checkpoint (does not fit one GB10); the kernel on/off comparison is within tp=2.
- The values of the model profile (`mem_fraction_static`, `context_length`, `max_running_requests` 32): the run used 0.90, 32768 and 8.
- A concurrent disk read by another job and a swap file enabled during the run may have affected load times and throughput.
