# SGLang Test Log: Muse-Glimmer-1.5-30B-NVFP4 (meta-models), 1 Node standalone (DGX Spark), TP=1, v1.0.1-sm121 with runtime patch p80 and DFlash2

First run of Muse Glimmer 1.5 on this image. SGLang v1.0.1 knows Muse Glimmer 1.0 only; the support for 1.5 is added at container start. The p80 used here is the TP=1 backport; later changes to p80 (TP=4) are **not covered** by any figure in this file.

## Environment

| Component | Value                                                                                                                 |
|-----------|-----------------------------------------------------------------------------------------------------------------------|
| GPU       | NVIDIA GB10 (SM121), 128 GB unified, driver 620.73.04                                                                 |
| Kernel    | `7.4.0-gb10`                                                                                                          |
| Node      | 1x DGX Spark (standalone podman host, not a cluster node)                                                             |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121` (image ID `3b7cd718d6f6`), torch 2.15.0, flashinfer 0.7.7, transformers 5.19.0 |
| Model     | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (snapshot `10be8b0`, ModelOpt 0.39.0 mixed NVFP4 / W4A16_NVFP4)              |
| Draft     | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (snapshot `29586ef`, DFlash2, W4A16_NVFP4)                         |
| Launcher  | `sglang_launch.sh` with all `sglang_patches/p*.py` in filename order, plain podman                                    |
| Patches   | 39 `Patched`/`Wrote` lines, no `ANCHOR-DRIFT`; Muse Glimmer 1.5 comes from p80 (backport of sgl-project/sglang#59492) |
| Parallel  | tp=1, pp=1, ep=1 (the cluster profile is TP=4 on four nodes, **not covered here**)                                    |
| Date      | 2026-12-23                                                                                                            |

Start command as emitted by `sglang_launch.sh`, environment rendered from the model profile and the role templates with `tp`/`pp`/`nnodes` overridden to 1:

```
--context-length 524288 --kv-cache-dtype bf16 --mem-fraction-static 0.70 --tp-size 1 --pp-size 1 --port 30080 --host 127.0.0.1
--trust-remote-code --reasoning-parser muse --tool-call-parser muse --speculative-algorithm DFLASH --speculative-num-steps 1
--speculative-eagle-topk 1 --speculative-num-draft-tokens 8 --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
--speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 --max-running-requests 32
--schedule-policy lpm --dist-timeout 900 --watchdog-timeout 3600 --attention-backend flashinfer
--fp4-gemm-backend flashinfer_cutlass --cuda-graph-max-bs-decode 32 --weight-loader-drop-cache-after-load
```

## Startup

Cold JIT kernel cache. A CPU-only job ran on the host at the same time.

| figure                                   |         value |
|------------------------------------------|--------------:|
| weights (target)                         |       150.7 s |
| weights (draft)                          |        15.3 s |
| KV allocation                            |        14.8 s |
| scheduler ready (`scheduler_e2e`)        |       386.2 s |
| KV pool (BF16), `max_total_num_tokens`   | 997985 tokens |
| available GPU memory after graph capture |      20.03 GB |
| host `MemAvailable` under load           |   22 to 23 GB |
| swap in use under load                   |          6 GB |

The server log has three tracebacks at startup, all from `post-warmup freeze_gc failed` (10 s read timeout); the server became ready afterwards. No `Traceback` during load.

## GSM8K

`gsm8k_chat.py` (`sglang-gsm8k`) on the server against `127.0.0.1`, GSM8K test split in order from the first question, `max_tokens` 16384, model card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 64`), reasoning at the server default. Both runs are **partial runs** of the 1319 questions, limited by time. The run with 32 was stopped early by hand.

The server of the run with 8 had `--max-running-requests 16`, `--cuda-graph-max-bs-decode 16` and no `lpm` scheduling; the run with 32 used the start command above.

| parallel | time limit                | correct/answered | accuracy | wrong | truncated | avg completion tokens | latency p50 s | latency p95 s | latency max s | aggregate tok/s | engine max tok/s | top-5 median | mean accept length |
|----------|---------------------------|-----------------:|---------:|------:|----------:|----------------------:|--------------:|--------------:|--------------:|----------------:|-----------------:|-------------:|-------------------:|
| 8        | 15 min, ran full          |          340/346 |   98.3 % |     6 |         0 |                   859 |          15.0 |          47.3 |         115.6 |           336.3 |            483.7 |        426.0 |               4.40 |
| 32       | 15 min, stopped at 11 min |          570/583 |   97.8 % |    13 |         0 |                   847 |          28.6 |          71.6 |         324.0 |           727.3 |            913.6 |        854.4 |               4.53 |

No empty answer, no answer cut off at the token limit, no long character runs, no odd non-ASCII output.

The 6 wrong answers of the run with 8 were read: all come from a different reading of an ambiguous question (for example counting the host as a pizza eater, or whole flagstones per truck), none from garbled output or from the answer extraction. The wrong answers of the run with 32 were not reviewed one by one.

## Throughput with and without DFlash2

Client-side aggregate tok/s. Server config: `context_length` 524288, `mem_fraction_static` 0.70, `max_running_requests` 16, CUDA graph max batch 16, launched through `sglang_launch.sh`.

| case                                    | no draft | DFlash2, 8 draft tokens | DFlash2, 16 draft tokens |
|-----------------------------------------|---------:|------------------------:|-------------------------:|
| 1 stream, story, 1024 tokens, temp 1.0  |     15.1 |                    25.6 |             25.5 to 26.3 |
| 8 streams, story, 1024 tokens, temp 1.0 |      117 |                     171 |               140 to 144 |
| 1 stream, factual/code task, temp 0     |     15.1 |                    71.6 |                    101.7 |
| 8 streams, factual/code tasks, temp 0   |     77.8 |                   205.3 |                    189.1 |

Without draft the single stream rate is the same for every prompt type. With the draft it depends on how predictable the text is: mean accept length about 2 on story writing, up to 7 on counting. 16 draft tokens are faster for a single predictable request, 8 are faster with 8 parallel requests.

## Functional checks

Through `sglang_launch.sh` with the patches, `temperature 0`.

| check                                                                 | result                                       |
|-----------------------------------------------------------------------|----------------------------------------------|
| chat German and English, code, arithmetic, counting to 120            | correct, with and without draft              |
| reasoning split (`--reasoning-parser muse`), effort `low` and default | `reasoning_content` separated                |
| tool call `get_weather` (`--tool-call-parser muse`)                   | parsed, correct arguments                    |
| image 896x448 and 448x896, three coloured shapes                      | all shapes, colours and positions correct    |
| video 640x360, 48 frames, one moving and one static shape             | both correct, with the direction of movement |
| reasoning efforts `medium`, `high`, `xhigh` set explicitly            | not tested                                   |

## Known limits

- `temperature 0` is not bit-reproducible, with and without draft. 8 prompts of 200 tokens each, `radix cache` flushed: 1 to 3 of 8 outputs identical on repetition, median logprob difference of the common prefix below 0.0005, 99th percentile 0.2 to 0.34.
- p80 carries no FP4 KV cache support; only BF16 KV was run.

## Not covered

- TP=4, multi-node operation over RoCE, the deployment through the role and Kubernetes.
- `scripts/verify_sglang_image.sh` with the Glimmer scenario.
- Long context near 524288 tokens, a mixed load with long prompts, long-running load.
- A full GSM8K pass.
