# SGLang Test Log: NemoChonk-Nano-95B-A7B-Preview (mistralai), 4 Nodes, TP=4 EP=4 over RoCE, v1.0.1-sm121 with runtime patch p81 and the built-in MTP head

First multi-node run of this model. Single-node run with the same patch: `../../standalone_nn1_tp1/nemochonk-nano-95b-a7b/TESTLOG_nv620.73.04_k7.4.0-gb10_sglang-1.0.1-sm121_nemochonk-nano-95b-a7b_1n.md`.

## Environment

| Component  | Value                                                                                                                    |
|------------|--------------------------------------------------------------------------------------------------------------------------|
| Kernel     | `7.4.0-gb10`                                                                                                             |
| GPU        | NVIDIA GB10 (SM121), 128 GB unified per node, driver 620.73.04                                                           |
| Nodes      | 4x DGX Spark (spark1 head/rank0, spark2-4 workers), TP4/EP4                                                              |
| Network    | NCCL 2.32.7 over RoCE: `NET/IB` on 2 rails, 48 `via NET/IB` channel lines on the head, none `via NET/Socket`             |
| Image      | `xomoxcc/dgx-spark-sglang:1.0.1-sm121`                                                                                   |
| Model      | `mistralai/NemoChonk-Nano-95B-A7B-Preview` (snapshot `001e8a3`), MXFP4 routed experts, original Mistral format           |
| Patches    | 70 `Patched`/`Wrote` lines on the head, among them `p81_mistral5_pr59290.py`                                             |
| Spec       | EAGLE on the built-in MTP head, 3 steps / topk 1 / 4 draft tokens, adaptive: `[1, 2, 3]`, `[1, 2]` from 8, `[1]` from 32 |
| Memory     | `max_total_num_tokens` 6448448, 160 mamba slots, 46.5 GB GPU memory available on the head after graph capture            |
| Co-located | `sglang-embed-head` on spark2 next to worker 1                                                                           |
| Date       | 2026-12-24, boot 01:51-02:34 UTC, GSM8K sweep 02:38:31-02:48:14 UTC, MATH-500 02:48:34-03:06:54 UTC                      |

SGLang args: `--context-length 524288 --kv-cache-dtype auto --mem-fraction-static 0.68 --tp-size 4 --expert-parallel-size 4 --moe-runner-backend marlin --attention-backend sparse_mqa --reasoning-parser mistral --tool-call-parser mistral --speculative-algorithm EAGLE --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --speculative-moe-runner-backend marlin --speculative-adaptive --max-mamba-cache-size 160 --max-running-requests 32 --cuda-graph-max-bs-decode 32 --cuda-graph-backend-prefill disabled --weight-loader-drop-cache-after-load`.

## Boot

- Weights 2380 s on the head, MTP head 14 s, `Init parallel` 17.2 s, target verify graphs 12.9 s for the first depth, `fired up and ready to roll` 43 min after the pods started.
- The weight time is a cold JuiceFS cache, not the model: the checkpoint sits in the shared `hub/blobs` store, `sglang_jfs_warmup.sh` only looked at the model directory (5 MiB) and passed, and all ranks then read the shards through mmap at a few MB/s. The files were read ahead by hand during the boot. The script has been changed to include the shared blobs; a boot with a warm cache was not measured.
- GPU memory used by the weights: 19.3 GB on the head, 20.1 GB on spark2.

## Functional checks

- 13 of 13 single requests correct: German, English, code, arithmetic, counting to 120, four needle prompts up to 39k tokens, tool call, tool round trip, reasoning split, image with three shapes.
- 68 concurrent requests in staggered waves of up to 32 with distinct code words: 0 foreign words. Replayed alone, 0.8 % of the output tokens differ by more than 0.5 in logprob, the same as for sequential requests on one node.
- Long needle prompts, one at a time, cold prefix cache: 106166 prompt tokens in 33.8 s (correct), 240183 prompt tokens in 89.1 s (correct), 387807 prompt tokens in 169.5 s (correct).

## Throughput against one node

Client side tok/s, `temperature 0`, 512 tokens per single request, 256 per parallel request, one run each.

| case             | 1 node TP1 | 4 nodes TP4/EP4 |
|------------------|-----------:|----------------:|
| story, 1 request |       37.8 |            60.6 |
| code, 1 request  |       49.7 |            81.7 |
| count, 1 request |       69.3 |           116.9 |
| facts, 1 request |       46.2 |            77.5 |
| 8 story          |      158.7 |           323.5 |
| 8 mixed          |      140.7 |           311.5 |
| 32 mixed         |      312.5 |           731.8 |

## GSM8K sweep

`gsm8k_chat.py`, levels n1/n4/n8/n16/n32 with 8/32/64/128/256 questions, `max_tokens` 8192, model card sampling (`temperature 1.0`, `top_p 1.0`), reasoning at the server default, client on the control node against the `svc/sglang` ClusterIP. Engine figures come from the head log; full load means at least 90 % of the level's running requests.

| level | questions | window (UTC)      | engine max tok/s | top-5 median | full-load median | max `#running-req` | max `#queue-req` | accept len mean | eager batches |
|-------|----------:|-------------------|-----------------:|-------------:|-----------------:|-------------------:|-----------------:|----------------:|--------------:|
| n1    |         8 | 02:38:31-02:39:00 |            111.4 |         94.8 |             83.0 |                  1 |                0 |            2.42 |             0 |
| n4    |        32 | 02:39:20-02:40:09 |            260.2 |        249.7 |            240.7 |                  4 |                0 |            2.52 |             0 |
| n8    |        64 | 02:40:30-02:41:42 |            408.8 |        397.6 |            358.0 |                  8 |                0 |            2.36 |             0 |
| n16   |       128 | 02:42:02-02:44:43 |            597.7 |        532.2 |            475.5 |                 16 |                0 |            2.23 |             0 |
| n32   |       256 | 02:45:03-02:48:14 |            813.9 |        728.4 |            614.7 |                 32 |                0 |            2.09 |             0 |

| level | correct/answered | accuracy | truncated (8192) | avg completion tokens | latency p50 s | latency p95 s | latency max s | failing ids       |
|-------|-----------------:|---------:|-----------------:|----------------------:|--------------:|--------------:|--------------:|-------------------|
| n1    |              8/8 |  100.0 % |                0 |                   285 |           2.9 |           7.6 |           7.6 | -                 |
| n4    |            31/32 |   96.9 % |                0 |                   345 |           4.3 |          13.2 |          30.2 | 12                |
| n8    |            63/64 |   98.4 % |                0 |                   328 |           5.6 |          15.2 |          29.9 | 12                |
| n16   |          127/128 |   99.2 % |                0 |                   357 |           8.3 |          24.6 |          92.1 | 12                |
| n32   |          252/256 |   98.4 % |                0 |                   353 |          13.1 |          35.8 |         143.5 | 12, 119, 163, 255 |

No failed request, no answer at the token limit, no repeated character runs.

## MATH-500

`math500_chat.py`, one pass, concurrency 32, `max_tokens` 32768, same sampling, last `\boxed{}` scored with Hendrycks normalization plus `math_verify` (rescoring changed no status).

| figure                                 | value                                   |
|----------------------------------------|-----------------------------------------|
| correct/answered                       | 496/500 (99.2 %)                        |
| truncated (32768)                      | 0                                       |
| wall                                   | 1098.9 s                                |
| avg completion tokens                  | 1210                                    |
| latency p50 / max                      | 22.2 s / 934.4 s                        |
| aggregate tok/s                        | 550.7                                   |
| full-load tok/s (client)               | 704.7                                   |
| engine median at full load / max tok/s | 705.8 / 796.2                           |
| accept len mean                        | 1.95                                    |
| level 1 / 2 / 3 / 4 / 5                | 43/43, 89/90, 104/105, 127/128, 133/134 |

Wrong ids: 99, 284, 296, 398. In 99, 296 and 398 the value in the box is the reference answer with extra text or a vector name in front; 284 also gives the two negated solutions.

## RoCE counters

| window                                  | node   | sent GiB (rail 1 + 2) | received GiB (rail 1 + 2) | `out_of_sequence` | `packet_seq_err` |
|-----------------------------------------|--------|----------------------:|--------------------------:|------------------:|-----------------:|
| functional checks (32 parallel) + GSM8K | spark1 |                 656.7 |                     656.7 |                42 |                0 |
| functional checks (32 parallel) + GSM8K | spark2 |                 657.1 |                     657.1 |                 0 |               16 |
| functional checks (32 parallel) + GSM8K | spark3 |                 656.8 |                     656.8 |                16 |               31 |
| functional checks (32 parallel) + GSM8K | spark4 |                 656.7 |                     656.7 |                31 |               42 |
| MATH-500                                | spark1 |                1852.4 |                    1852.4 |                36 |               22 |
| MATH-500                                | spark2 |                1852.4 |                    1852.4 |                22 |               24 |
| MATH-500                                | spark3 |                1852.5 |                    1852.5 |                24 |               49 |
| MATH-500                                | spark4 |                1852.4 |                    1852.4 |                49 |               36 |

`rnr_nak_retry_err`, `local_ack_timeout_err`, `duplicate_request` and `implied_nak_seq_err` stayed at 0 on all nodes. The Qwen4 runs on this kernel had 0 in all columns. The cause of the few sequence errors was not examined.

No `Traceback` and no `NCCL WARN` in the head log, no pod restart.

## Not covered

- MTP off at TP4, other adaptive candidate steps at TP4.
- A second MATH-500 pass, a full GSM8K pass.
- GPU clock, temperature and power under load; worker logs.
