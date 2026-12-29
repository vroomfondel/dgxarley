# SGLang Test Log: DeepSeek-V4.1-Flash-1214-NVFP4 (canada-quant), 4 Nodes, TP=4 EP=4 over RoCE, v1.0.1-sm121 with the DSPARK draft head

First boot of this model on the cluster. GSM8K sweep only.

## Environment

| Component  | Value                                                                                                                                                      |
|------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Kernel     | `7.4.0-gb10`                                                                                                                                               |
| GPU        | NVIDIA GB10 (SM121), 128 GB unified per node, driver 620.73.04                                                                                             |
| Nodes      | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                                                                |
| Network    | NCCL 2.32.7 over RoCE: 48 `via NET/IB` channel lines on the head, none `via NET/Socket`                                                                    |
| Image      | `xomoxcc/dgx-spark-sglang:1.0.1-sm121`                                                                                                                     |
| Model      | `canada-quant/DeepSeek-V4.1-Flash-1214-NVFP4` (snapshot `40ec636`), 400 GiB in 48 shards, community modelopt mixed-precision repack                        |
| Patches    | 37 `Patched`/`Wrote` lines on the head, among them the Engram file backend (`engram.py`, `dgx_engram_file.py`) and the DSPARK draft MXFP4 MoE marlin patch |
| Spec       | DSPARK on the bundled draft head, 1 step / topk 1 / 6 draft tokens                                                                                         |
| Memory     | `max_total_num_tokens` 3331328, 15.93 GB GPU memory available on the head after graph capture                                                              |
| Engram     | file backend on node-local NVMe, two tables of 12.2 GiB per rank, RSS budget 8 GiB per table                                                               |
| Co-located | nothing; `sglang-embed` was removed in the same rollout                                                                                                    |
| Date       | 2026-12-29, boot 22:05-22:30 UTC, GSM8K sweep 22:37:00-22:48:48 UTC                                                                                        |

SGLang args: `--context-length 262144 --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.82 --tp-size 4 --expert-parallel-size 4 --trust-remote-code --moe-runner-backend flashinfer_cutlass --attention-backend dsv4 --fp8-gemm-backend cutlass --fp4-gemm-backend flashinfer_cutlass --engram-config {"placement": "cpu", "replication": "none", "lookup": "auto"} --reasoning-parser auto --tool-call-parser auto --speculative-algorithm DSPARK --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 --speculative-moe-runner-backend marlin --max-running-requests 32 --schedule-policy lpm --chunked-prefill-size 4096 --cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill disabled --weight-loader-drop-cache-after-load --enable-custom-logit-processor`.

## Functional checks

- One German chat request on the head and one through LiteLLM answered correctly; one request through the `hermes-default` alias produced 800 tokens in 35.1 s.
- The first four MATH-500 problems at concurrency 4 (`max_tokens` 32768, same sampling): 4 of 4 correct, 1433 completion tokens in 14.0 s.
- No image request was sent.

## GSM8K sweep

`gsm8k_chat.py`, levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192, model card sampling (`temperature 1.0`, `top_p 1.0`), reasoning at the server default, client on the control node through a port-forward to `svc/sglang`. Engine figures come from the head log; full load means at least 90 % of the level's running requests. Each level has only 8 to 17 `Decode batch` lines.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | full-load median | `Decode batch` lines | max `#running-req` | max `#queue-req` | accept len mean | accept rate mean |
|-------|----------:|-------------------|-----------------:|-------------:|-----------------:|---------------------:|-------------------:|-----------------:|----------------:|-----------------:|
| n1    |         8 | 22:37:00-22:37:34 |             42.9 |         39.6 |             37.8 |                    8 |                  1 |                0 |            3.84 |             0.57 |
| n4    |        32 | 22:37:54-22:39:21 |             83.5 |         78.0 |             69.5 |                   11 |                  4 |                0 |            4.00 |             0.60 |
| n8    |        64 | 22:39:41-22:41:22 |            135.9 |        126.6 |            121.3 |                    9 |                  8 |                0 |            4.15 |             0.63 |
| n16   |       128 | 22:41:43-22:44:39 |            190.7 |        177.7 |            174.8 |                   17 |                 16 |                0 |            3.75 |             0.55 |
| n32   |       256 | 22:44:59-22:48:48 |            263.3 |        233.5 |            226.1 |                   14 |                 31 |                2 |            3.90 |             0.58 |

| level | correct/answered | accuracy | truncated (8192) | avg completion tokens | aggregate tok/s | sustained 10 s tok/s | latency p50 s | latency p95 s | latency max s | failing ids             |
|-------|-----------------:|---------:|-----------------:|----------------------:|----------------:|---------------------:|--------------:|--------------:|--------------:|-------------------------|
| n1    |              8/8 |  100.0 % |                0 |                   158 |            37.4 |                 41.4 |           4.7 |           6.3 |           6.3 | -                       |
| n4    |            31/32 |   96.9 % |                0 |                   193 |            71.3 |                 87.5 |           7.8 |          25.6 |          56.9 | 12                      |
| n8    |            63/64 |   98.4 % |                0 |                   183 |           115.3 |                148.4 |          10.7 |          21.5 |          36.3 | 12                      |
| n16   |          127/128 |   99.2 % |                0 |                   190 |           138.6 |                203.7 |          15.6 |          40.7 |          58.6 | 119                     |
| n32   |          251/256 |   98.0 % |                0 |                   190 |           211.8 |                323.4 |          22.7 |          46.9 |         151.5 | 119, 161, 184, 231, 255 |

No failed request, no answer at the token limit, no repeated character runs. `reasoning_len` is 0 for every answer. Overall 480 of 488 correct (98.4 %).

No `Traceback` and no `NCCL WARN` in the head log, no pod restart during the sweep.

## Not covered

- A full MATH-500 pass, a full GSM8K pass, image input, tool calls, long prompts.
- RoCE counters (no baseline was taken), GPU clock, temperature and power under load, worker logs.
- DSPARK off, other `mem_fraction_static` values, an explicit `max_total_tokens`.
