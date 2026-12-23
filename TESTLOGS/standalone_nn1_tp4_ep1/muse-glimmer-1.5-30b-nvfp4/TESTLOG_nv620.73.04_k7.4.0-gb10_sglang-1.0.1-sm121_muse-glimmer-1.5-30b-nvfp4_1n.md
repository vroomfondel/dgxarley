# SGLang Test Log: Muse Glimmer 1.5 30B NVFP4 with DFlash-2, 1 Node standalone (DGX Spark), TP=4 with all four ranks on one GPU, v1.0.1-sm121

First run of the tensor-parallel path above the checkpoint's 2 KV heads (`p80_muse_glimmer.py`, sgl-project/sglang#60199). All four ranks share the one GPU of a single host. The run shows that the path loads and answers; its throughput says nothing about four physical nodes. It ended when the shared host ran out of memory.

## Environment

| Component | Value                                                                                                                                |
|-----------|--------------------------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 620.73.04                                                                                |
| Kernel    | `7.4.0-gb10`                                                                                                                         |
| Node      | 1x DGX Spark, standalone podman host                                                                                                 |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121`, runtime patches from `sglang_patches/`                                                       |
| Model     | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ModelOpt mixed NVFP4), draft `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (DFlash-2) |
| Topology  | 4 containers (head + 3 workers) on the one GPU, `--nnodes 4`, tp=4, ep=1, pp=1, NCCL over sockets on a podman bridge, CUDA MPS       |
| Spec      | `--speculative-algorithm DFLASH`, 8 draft tokens                                                                                     |
| Date      | 2026-12-23, container log 21:18 to 21:35 UTC                                                                                         |

SGLang args: `--tp-size 4 --nnodes 4 --context-length 524288 --kv-cache-dtype bf16 --mem-fraction-static 0.90 --max-total-tokens 262144 --max-running-requests 32 --cuda-graph-max-bs-decode 32 --schedule-policy lpm --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass --speculative-algorithm DFLASH --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 8 --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 --weight-loader-drop-cache-after-load --reasoning-parser muse --tool-call-parser muse`.

Deviations from the model profile, all forced by four ranks on one GPU: `--mem-fraction-static` 0.90, an explicit `--max-total-tokens` (every rank budgets the same unified memory), NCCL and Gloo on `eth0`, no RoCE variables, no `--ipc=host`. A CUDA MPS daemon ran on the host.

## Startup and memory

| figure                                                  |                      value |
|---------------------------------------------------------|---------------------------:|
| target weight tensors loaded, each of 4 ranks           |                       2778 |
| target weight load, per rank                            |             63.0 to 65.8 s |
| draft weight load, per rank                             |               4.9 to 6.4 s |
| `Traceback` in the four logs                            |                       none |
| CUDA graphs                                             | prefill, verify bs 1 to 32 |
| ready after container start                             |              about 8.5 min |
| KV pool per rank, 262144 tokens                         |      0.81 GB K + 0.81 GB V |
| GPU memory per rank (`nvidia-smi`, after graph capture) |                  19500 MiB |
| host memory available while serving                     |               14 to 17 GiB |
| host swap in use after startup                          |               13 to 14 GiB |

The draft verify graphs were the largest single item: each rank logged 10.7 to 11.7 GB for their capture (a change of device-wide free memory, so ranks capturing at the same time are included).

## Weights against the real checkpoint

Each rank of tp=1, 2 and 4 loaded the real target and draft weights on CPU (kernel preparation skipped) and the parameters were compared tensor by tensor.

| model  | tp=1 against the raw checkpoint |  tp=2 shards against tp=1 |  tp=4 shards against tp=1 |
|--------|--------------------------------:|--------------------------:|--------------------------:|
| target |       2270 parameters, 0 differ | 2270 parameters, 0 differ | 2270 parameters, 0 differ |
| draft  |        108 parameters, 0 differ |  118 parameters, 0 differ |  118 parameters, 0 differ |

No checkpoint tensor was left without a parameter. At tp=4 `k_proj` and `v_proj` of the target are identical on all ranks (256 rows); the draft has 8 KV heads and keeps 2 per rank.

A forward pass of a shrunken random model with the same module structure, 4 processes over Gloo, with the GPU kernels replaced by a dense reference computation, gave at tp=2 and tp=4 the logits of tp=1 within 1.3e-5 (largest logit 13.3) and the same draft candidate ids. Reading the wrong KV head at tp=4 moved the logits by 14.3.

## Functional checks at tp=4

| check                             | result                                                                   |
|-----------------------------------|--------------------------------------------------------------------------|
| chat, German and English          | correct                                                                  |
| code (`is_prime`)                 | printed primes correct, code block has a syntax error (see below)        |
| arithmetic                        | correct (135 km/h, 410)                                                  |
| counting 1 to 120                 | complete                                                                 |
| tool call                         | parsed, `get_weather {"city": "Hamburg", "unit": "c"}`                   |
| image, wide and tall              | all 3 shapes with colour and position                                    |
| needle prompt, 3 facts            | 3/3 at 3663 prompt tokens                                                |
| DFlash-2                          | active, mean accept length 4.69 over 11 log lines of these mixed prompts |
| decode throughput, single request | 10 to 25 tok/s                                                           |

The `is_prime` code block of the tp=4 run does not compile: the line `if n == 2:` is indented by 7 spaces instead of 4. The same prompt at temperature 0 compiled at tp=1 on the same host. It was seen in this one sample; the cause was not examined.

## End of the run: host out of memory

The second needle prompt (about 21k tokens) stalled after its first prefill chunk of 8192 tokens. The kernel log showed `NVRM ... Out of memory [NV_ERR_NO_MEMORY] ... _memdescAllocInternal` repeatedly, memory pressure was about 94 % (full), 14 GB of swap were in use and `nvidia-smi` stopped answering. Stopping the four containers freed the memory; no reboot was needed. This is a limit of four ranks on one 128 GB host with the settings above; on four nodes each rank has its own memory.

## Not covered

- Parallel requests at tp=4, including the 32-request CUDA graphs under load.
- GSM8K at tp=4.
- Prompts above 3663 tokens.
- Four physical nodes, RoCE, and any throughput figure for them.
