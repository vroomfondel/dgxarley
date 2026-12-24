# SGLang Test Log: Muse Glimmer 1.5 30B NVFP4 with DFlash-2 (meta-models), 4 Nodes, TP=4 over RoCE, v1.0.1-sm121 with runtime patch p80

First run of this model on four physical nodes. Earlier runs: one node `../../standalone_nn1_tp1/muse-glimmer-1.5-30b-nvfp4/`, four ranks on one GPU `../../standalone_nn1_tp4_ep1/muse-glimmer-1.5-30b-nvfp4/`.

## Environment

| Component  | Value                                                                                                                    |
|------------|--------------------------------------------------------------------------------------------------------------------------|
| Kernel     | `7.4.0-gb10`                                                                                                             |
| GPU        | NVIDIA GB10 (SM121), 128 GB unified per node, driver 620.73.04                                                           |
| Nodes      | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP1                                                              |
| Network    | NCCL 2.32.7 over RoCE: `NET/IB` on 2 rails, 48 `via NET/IB` channel lines on the head, none `via NET/Socket`             |
| Image      | `xomoxcc/dgx-spark-sglang:1.0.1-sm121`                                                                                   |
| Model      | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (ModelOpt mixed NVFP4)                                                          |
| Draft      | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (DFlash-2), `modelopt_fp4`, 8 draft tokens                            |
| Patches    | 40 `Patched`/`Wrote` lines on the head, among them `p80_muse_glimmer.py` (KV-head replication, sgl-project/sglang#60199) |
| KV         | `bf16`, `max_total_num_tokens` 2250283, 31.4 GB GPU memory available on the head after graph capture                     |
| Co-located | `sglang-embed-head` on spark2 next to worker 1                                                                           |
| Date       | 2026-12-24, boot 03:13-03:18 UTC, GSM8K sweep 03:24:52-03:37:03 UTC, MATH-500 03:37:23-03:50:32 UTC                      |

SGLang args: `--context-length 524288 --kv-cache-dtype bf16 --mem-fraction-static 0.68 --tp-size 4 --trust-remote-code --reasoning-parser muse --tool-call-parser muse --speculative-algorithm DFLASH --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 8 --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 --max-running-requests 32 --attention-backend flashinfer --fp4-gemm-backend flashinfer_cutlass --cuda-graph-max-bs-decode 32 --weight-loader-drop-cache-after-load`.

## Boot

- `fired up and ready to roll` about 5 min after the pods were created, with the weights already in the JuiceFS cache of every node.
- Target weights 15.6 s (5.16 GB on the head), draft 5.8 s (1.39 GB). CUDA graphs: target prefill 5.3 s, target verify 4.0 s, draft 11.4 s.

## Functional checks

- 13 of 13 single requests correct: German, English, code, arithmetic, counting to 120, four needle prompts up to 39k tokens, tool call, tool round trip, reasoning split, image with three shapes. The code answer ran; the syntax error of the run with four ranks on one GPU did not appear.
- The first prompt with a full 8192-token prefill chunk took 54 s, the next one of the same length 3.5 s. The cause was not examined.
- 68 concurrent requests in staggered waves of up to 32 with distinct code words: 0 foreign words. Replayed alone, 3.7 % of the output tokens differ by more than 0.5 in logprob; with all requests sent one after another it is 3.9 %.
- Long needle prompts, one at a time, cold prefix cache: 106302 prompt tokens in 39.5 s (correct), 240319 prompt tokens in 89.9 s (correct), 387943 prompt tokens in 163.8 s (correct).

## Throughput

Client side tok/s, `temperature 0`, 512 tokens per single request, 256 per parallel request, one run each. NemoChonk Nano was measured the same night with the same script on the same nodes.

| case             | Glimmer TP4/EP1 | NemoChonk Nano TP4/EP4 |
|------------------|----------------:|-----------------------:|
| story, 1 request |            56.4 |                   60.6 |
| code, 1 request  |           120.4 |                   81.7 |
| count, 1 request |           186.0 |                  116.9 |
| facts, 1 request |            88.7 |                   77.5 |
| 8 story          |           317.3 |                  323.5 |
| 8 mixed          |           391.0 |                  311.5 |
| 32 mixed         |           818.4 |                  731.8 |

## GSM8K sweep

`gsm8k_chat.py`, levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192, model card sampling (`temperature 1.0`, `top_p 0.95`, `top_k 64`), reasoning at the server default, client on the control node against the `svc/sglang` ClusterIP. Engine figures come from the head log; full load means at least 90 % of the level's running requests.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | full-load median | max `#running-req` | max `#queue-req` | accept len mean | eager batches |
|-------|----------:|-------------------|-----------------:|-------------:|-----------------:|-------------------:|-----------------:|----------------:|--------------:|
| n1    |         8 | 03:24:52-03:25:38 |            185.3 |        167.6 |            123.2 |                  1 |                0 |            4.51 |             0 |
| n4    |        32 | 03:25:58-03:27:04 |            477.1 |        449.6 |            388.8 |                  4 |                0 |            4.68 |             0 |
| n8    |        64 | 03:27:24-03:28:50 |            725.9 |        696.7 |            632.4 |                  8 |                0 |            4.59 |             0 |
| n16   |       128 | 03:29:10-03:32:34 |            979.0 |        963.4 |            919.6 |                 16 |                0 |            3.80 |             0 |
| n32   |       256 | 03:32:55-03:37:03 |           1318.5 |       1288.9 |           1142.4 |                 32 |                3 |            3.93 |             0 |

| level | correct/answered | accuracy | truncated (8192) | avg completion tokens | latency p50 s | latency p95 s | latency max s | failing ids                 |
|-------|-----------------:|---------:|-----------------:|----------------------:|--------------:|--------------:|--------------:|-----------------------------|
| n1    |              8/8 |  100.0 % |                0 |                   727 |           4.4 |           9.4 |           9.4 | -                           |
| n4    |            31/32 |   96.9 % |                0 |                   803 |           6.3 |          17.3 |          29.7 | 12                          |
| n8    |            63/64 |   98.4 % |                0 |                   795 |           8.9 |          14.8 |          27.7 | 12                          |
| n16   |          127/128 |   99.2 % |                0 |                   970 |          12.2 |          41.3 |         107.8 | 12                          |
| n32   |          250/256 |   97.7 % |                0 |                   867 |          18.7 |          46.2 |         151.0 | 12, 119, 161, 184, 209, 255 |

No failed request, no answer at the token limit, no repeated character runs.

## MATH-500

`math500_chat.py`, one pass, concurrency 32, `max_tokens` 32768, same sampling, last `\boxed{}` scored with Hendrycks normalization plus `math_verify` (rescoring changed no status).

| figure                                 | value                                   |
|----------------------------------------|-----------------------------------------|
| correct/answered                       | 497/500 (99.4 %)                        |
| truncated (32768)                      | 0                                       |
| wall                                   | 788.6 s                                 |
| avg completion tokens                  | 1582                                    |
| latency p50 / max                      | 25.4 s / 445.2 s                        |
| aggregate tok/s                        | 1002.8                                  |
| full-load tok/s (client)               | 1127.9                                  |
| engine median at full load / max tok/s | 1132.3 / 1680.6                         |
| accept len mean                        | 4.33                                    |
| level 1 / 2 / 3 / 4 / 5                | 43/43, 90/90, 104/105, 127/128, 133/134 |

Wrong ids: 284, 298, 477. In 298 the box holds the reference vector written as a row; 284 also gives the two negated solutions; 477 is a wrong number.

## RoCE counters

| window                    | node   | sent GiB (rail 1 + 2) | `out_of_sequence` | `packet_seq_err` |
|---------------------------|--------|----------------------:|------------------:|-----------------:|
| throughput, replay, GSM8K | spark1 |                2590.7 |                12 |              954 |
| throughput, replay, GSM8K | spark2 |                2589.9 |               954 |               24 |
| throughput, replay, GSM8K | spark3 |                2590.3 |                24 |               12 |
| throughput, replay, GSM8K | spark4 |                2590.2 |                12 |               12 |
| MATH-500                  | spark1 |                3955.3 |                51 |             3393 |
| MATH-500                  | spark2 |                3953.7 |              3393 |              107 |
| MATH-500                  | spark3 |                3953.6 |               107 |               16 |
| MATH-500                  | spark4 |                3953.7 |                16 |               51 |

`rnr_nak_retry_err`, `local_ack_timeout_err`, `duplicate_request` and `implied_nak_seq_err` stayed at 0 on all nodes. Nearly all sequence errors are on the path from spark1 to spark2 (the receiver counts `out_of_sequence`, the sender `packet_seq_err`), equally on both rails; the NemoChonk run earlier the same night had at most 49 per node and window. The cause was not examined.

No `Traceback` and no `NCCL WARN` in the head log, no pod restart.

## Not covered

- Runs without the draft model at TP4.
- A second MATH-500 pass, a full GSM8K pass.
- GPU clock, temperature and power under load; worker logs.
