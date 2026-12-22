# SGLang Test Log: Bienenelfe-1.1 FP8 (Aleph Alpha), 4 Nodes, 2 replicas of TP=2 EP=2 over RoCE, v1.0.1-sm121

First run of the tensor-parallel path of the Bienenelfe port on two physical nodes per copy, and first start with the full context length and 32 parallel requests. Both copies came up without a restart. GSM8K at 2 to 64 parallel requests in the cluster: 98.1 to 98.4 % correct from 16 parallel requests on, cluster peak 394.6 tok/s at 16, 651.1 at 32 and 991.7 at 64, no failed request. Needle prompts up to 200082 tokens correct on both copies.

The same checkpoint ran on the same day with both ranks on one GPU, see `../../standalone_nn1_tp2_ep2/bienenelfe-1.1-fp8/TESTLOG_nv620.73.04_k7.4.0-gb10_sglang-1.0.1-sm121_bienenelfe-1.1-fp8_1n.md`. That run used context 32768, 8 parallel requests, `max_total_tokens` 65536 and `mem_fraction_static` 0.90.

## Environment

| Component | Value                                                                                                                                                  |
|-----------|--------------------------------------------------------------------------------------------------------------------------------------------------------|
| Kernel    | `7.4.0-gb10` on spark1 to spark4                                                                                                                       |
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node                                                                                                           |
| Nodes     | 4x DGX Spark; copy 1: spark1 (head, rank 0) + spark2 (worker, rank 1); copy 2: spark3 (head, rank 0) + spark4 (worker, rank 1)                         |
| Network   | NCCL over RoCE on all four ranks: `NET/IB` on `rocep1s0f0v0` + `roceP2p1s0f0v0` (2 rails), `Using network IB`, no socket channel; NCCL 2.32.7+cuda13.4 |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121`, digest `sha256:88a99098...3ecd` on all four server containers, pulled fresh                                    |
| Model     | `Aleph-Alpha/Bienenelfe-1.1` (snapshot `240734a`, block FP8 128x128 on expert and MLP weights, BF16 attention), `Kolibri1_1ForCausalLM`                |
| Parallel  | 2 replicas, each tp=2, ep=2, pp=1, `--nnodes 2`; no speculative decoding                                                                               |
| Port      | baked into the image, native sparse kernels on (`SGLANG_BIENENELFE_SPARSE_KERNELS=1`), 2 KV heads per rank                                             |
| KV        | `kv_cache_dtype: bfloat16`, `page_size` 128, effective `--mem-fraction-static 0.68`, no `max_total_tokens`                                             |
| Limits    | `context_length` 262144, `max_running_requests` 32, `cuda_graph_max_bs` 32, `chunked_prefill_size` 4096                                                |
| Graphs    | decode `breakable`, prefill `disabled`                                                                                                                 |
| Co-tenant | `sglang-embed-head` on spark2, next to rank 1 of copy 1                                                                                                |
| Date      | 2026-12-22, pods created 17:38:43 to 17:38:52 UTC, copy 1 ready 18:00:01 UTC, copy 2 ready 18:01:27 UTC                                                |

Effective head args: `--context-length 262144 --kv-cache-dtype bfloat16 --mem-fraction-static 0.68 --tp-size 2 --pp-size 1 --nnodes 2 --expert-parallel-size 2 --moe-runner-backend triton --attention-backend triton --max-running-requests 32 --schedule-policy lpm --chunked-prefill-size 4096 --page-size 128 --cuda-graph-max-bs-decode 32 --cuda-graph-backend-decode breakable --cuda-graph-backend-prefill disabled --weight-loader-drop-cache-after-load --reasoning-parser bienenelfe --tool-call-parser qwen --dist-timeout 900 --watchdog-timeout 3600`.

The servers ran with `--mem-fraction-static 0.68`; the default in the model profile is `0.60`.

Figures come from the pod logs and pod status, collected read-only during the rollout. The pool sizes, memory lines and load times of copy 1 and the load lines of copy 2 were read a second time for this file; the rest is taken from the observation notes.

## Deployment timeline (UTC)

| step                    | copy 1 rank 0    | copy 1 rank 1    | copy 2 rank 0    | copy 2 rank 1    |
|-------------------------|------------------|------------------|------------------|------------------|
| pod created             | 17:38:43         | 17:38:45         | 17:38:52         | 17:38:51         |
| image pulled (duration) | 17:42:39 (3m53s) | 17:43:11 (4m23s) | 17:42:24 (3m29s) | 17:42:08 (3m15s) |
| JuiceFS warmup done     | 17:51:13         | 17:52:18         | 17:51:00         | 17:51:03         |
| server container start  | 17:52:22         | 17:52:20         | 17:51:11         | 17:51:05         |
| NCCL init complete      | 17:52:40         | 17:52:40         | 17:51:33         | 17:51:33         |
| load weight begin       | 17:52:45         | 17:52:45         | 17:51:37         | 17:51:37         |
| load weight end         | 17:54:21         | 17:57:21         | 17:53:15         | 17:58:47         |
| load elapsed            | 96.46 s          | 276.07 s         | 97.25 s          | 429.84 s         |
| first native extension  | 17:57:24         | 17:57:24         | 17:58:50         | 17:58:50         |
| KV pools allocated      | 17:58:27         | 17:58:30         | 17:59:52         | 17:59:53         |
| decode graph begin      | 17:58:30         | 17:58:31         | 17:59:56         | 17:59:56         |
| decode graph end        | 17:59:50         | 17:59:50         | 18:01:16         | 18:01:16         |
| ready line              | 18:00:01         | -                | 18:01:27         | -                |
| pod Ready               | 18:00:14         | -                | 18:01:52         | -                |

- The JuiceFS warmup of the 72 GiB snapshot was the longest init step, 8 to 9 minutes from 88 to 90 % cached.
- Server start to ready line: 7 min 39 s for copy 1, 10 min 16 s for copy 2.
- Workers have no readiness probe; the head waits for its worker inside SGLang.
- Engine startup timings: copy 1 `load_weight=96.46, kv_cache_allocation=63.19, decode=80.56, scheduler_e2e=431.23`; copy 2 `load_weight=97.25, kv_cache_allocation=62.84, decode=80.43, scheduler_e2e=587.57`.

## Startup facts

- All four ranks: `111473 checkpoint tensors loaded into 983 of 983 parameters, 0 parameters untouched`.
- NCCL: `rank 0 nRanks 2 nNodes 2 localRanks 1`, channels alternate between `NET/IB/0` and `NET/IB/1`, no `NET/Socket` line.
- Both native extensions load on every rank (`summary_cache` about 27 s, `attention` about 35 s). The log does not tell a compile from a cache hit.
- Decode graphs: `breakable`, `bs=[1, 2, 4, 8, 12, 16, 24, 32]`, about 80 s on every rank.
- No restart, no OOM, no `Traceback`, no `ERROR`, no `NCCL WARN` in the four server logs. The startup probe of both heads returned 503 while starting, as expected.
- MoE runner `triton` reports `Using default MoE kernel config. Performance might be sub-optimal!` for `E=192,N=512,dtype=fp8_w8a8,block_shape=[128, 128]` on every rank: no tuned Triton config exists for this shape.
- `multimem all-gather disabled` and `CustomAllreduce is disabled` on every rank: both fast paths need all ranks on one node.

### Memory

| figure                            | copy 1 rank 0 | copy 1 rank 1 | copy 2 rank 0 | copy 2 rank 1 |
|-----------------------------------|--------------:|--------------:|--------------:|--------------:|
| available at load begin, GB       |        108.63 |         96.69 |        108.76 |        109.93 |
| weights, GB                       |         37.59 |         36.95 |         37.81 |         37.17 |
| available after load, GB          |         71.05 |         59.74 |         70.96 |         72.76 |
| available after the pools, GB     |         47.93 |         36.08 |         41.49 |         42.48 |
| decode graph capture, GB          |          2.02 |          1.89 |          1.59 |          1.65 |
| available after graph capture, GB |         44.91 |         33.89 |         39.00 |         39.95 |

### KV pools

| pool                         | copy 1   | copy 2   |
|------------------------------|---------:|---------:|
| `max_total_num_tokens`       |   714496 |   919808 |
| sliding-window tokens        |   571520 |   735744 |
| sliding-window K and V, each | 10.90 GB | 14.04 GB |
| full KV pool (sparse, uint8) |  0.99 GB |  1.27 GB |
| `SWAKVPool mem usage`        | 22.80 GB | 29.35 GB |

Both copies report `max_running_requests=32`, `context_len=262144`, `max_prefill_tokens=16384`.

## Differences between the copies

- Copy 1 gets a 22 % smaller KV pool than copy 2. spark2 holds the embedding instance and had about 12 GB less memory available before the load; the pool of a copy follows its rank with the least memory (interpretation).
- The worker ranks load the weights three to four times slower than the heads (276 s and 430 s against 96 s and 97 s) although every node reported the snapshot as fully cached. A stack dump of the copy 2 worker during that time showed it inside the per-expert weight load (`FusedMoE._load_w13`, layer 46, expert ids advancing), so it was loading, not hanging. The cause of the slowdown is open. With both ranks on one GPU the two ranks finished together.
- A worker prints nothing between `Load weight begin` and the final count: the shard progress lines are logged on rank 0 only.

## Speculative decoding

Not available for this model, so the run has no draft and no MTP figures.

- The checkpoint has no MTP head: its weights hold only `model.embed_tokens`, the 50 layers, `model.norm` and `lm_head`, and `config.json` has no MTP, draft or speculative key.
- No draft model exists for Bienenelfe 1.1. Two community drafters (`josch15366/Kolibri-1-EAGLE3-drafter`, `josch15366/Kolibri-1-block-drafter`) target the predecessor Bienenelfe 1 (`kolibri1`) and another inference engine; they tap the hidden states of layers 44, 47 and 49 and were not tried against 1.1.
- `Aleph-Alpha/Bienenelfe-Mini` shares the tokenizer (same `tokenizer.json`), but at 0.65B active against 3.44B active parameters it is only about five times cheaper per token, and its architecture `bienenelfe1` is not in the port.
- The port does not serve speculative decoding: the sparse KV pool raises `NotImplementedError` for speculative KV moves.

## GSM8K

`sglang-gsm8k run` (`gsm8k_chat.py`, streaming) from the control node, GSM8K test split, `max_tokens` 12000, model card sampling (`temperature 1.0`, `top_p 0.99`, `top_k 128`), thinking at the model default (on), one run per level. Two harness processes run at the same time, one bound to each copy through its own `kubectl port-forward` to `svc/sglang` and `svc/sglang-r2`, with the same concurrency and question count: the load is split 50/50 by construction and does not pass LiteLLM. Copy 1 gets the 1st, 3rd, 5th question and so on, copy 2 the others. Every level starts at the first question.

Levels are named by the number of parallel requests in the whole cluster, as in the test logs without replicas; each copy serves half of them. The levels with 16 and 64 ran first (18:06 to 18:20 UTC), the others afterwards (18:25 to 18:40 UTC).

| parallel total | per copy | questions | start (UTC) | correct | wrong | truncated | failed | copy 1  | copy 2  |
|---------------:|---------:|----------:|-------------|--------:|------:|----------:|-------:|---------|---------|
|              2 |        1 |        16 | 18:25:37    |      15 |     1 |         0 |      0 | 7/8     | 8/8     |
|              4 |        2 |        32 | 18:27:28    |      31 |     1 |         0 |      0 | 15/16   | 16/16   |
|              8 |        4 |        64 | 18:29:25    |      63 |     1 |         0 |      0 | 31/32   | 32/32   |
|             16 |        8 |       160 | 18:06:36    |     157 |     2 |         1 |      0 | 79/80   | 78/80   |
|             32 |       16 |       256 | 18:32:05    |     251 |     4 |         1 |      0 | 126/128 | 125/128 |
|             64 |       32 |       256 | 18:14:23    |     252 |     4 |         0 |      0 | 125/128 | 127/128 |

| parallel total | per copy | engine max copy 1 | engine max copy 2 | cluster max | cluster top-5 median | sum of the two maxima | max `#running-req` per copy | max `#queue-req` |
|---------------:|---------:|------------------:|------------------:|------------:|---------------------:|----------------------:|----------------------------:|-----------------:|
|              2 |        1 |             41.30 |             39.91 |       79.02 |                78.88 |                 81.21 |                       1 / 1 |                0 |
|              4 |        2 |             70.66 |             70.03 |      140.58 |               138.37 |                140.69 |                       2 / 2 |                0 |
|              8 |        4 |            127.65 |            128.13 |      253.58 |               247.61 |                255.78 |                       4 / 4 |                0 |
|             16 |        8 |            206.21 |            201.12 |      394.55 |               390.23 |                407.33 |                       8 / 8 |                0 |
|             32 |       16 |            317.53 |            333.57 |      651.10 |               617.68 |                651.10 |                     16 / 16 |                0 |
|             64 |       32 |            506.78 |            522.67 |      991.73 |               892.35 |               1029.45 |                     32 / 32 |                0 |

| parallel total | per copy | latency p50 s | latency p95 s | latency max s | avg completion tokens | requests in the head logs |
|---------------:|---------:|--------------:|--------------:|--------------:|----------------------:|---------------------------|
|              2 |        1 |           6.9 |          22.9 |          22.9 |                 341.5 | 8 / 8                     |
|              4 |        2 |           6.8 |          17.6 |          66.2 |                 326.9 | 16 / 16                   |
|              8 |        4 |           7.9 |          24.6 |          59.3 |                 347.7 | 32 / 32                   |
|             16 |        8 |          10.4 |          73.8 |         350.7 |                 468.9 | 80 / 80                   |
|             32 |       16 |          12.7 |          64.2 |         404.3 |                 428.6 | 128 / 128                 |
|             64 |       32 |          18.0 |          62.1 |         309.8 |                 422.0 | 128 / 128                 |

- Throughput in tok/s from the `gen throughput` field of the `Decode batch` lines in the two head logs. "cluster max" is the highest sum of both copies inside the same 3 s window (last value of each copy per window), the figure comparable to earlier single-instance runs; the top-5 median is taken over those window sums. The sum of the two per-copy maxima is an upper bound, the maxima need not coincide. With 2 s windows the cluster maxima are 80.0, 140.6, 247.9, 396.5, 651.1 and 1029.5: the level with 64 depends on the window, its peak falls into the first seconds of the level.
- The level with 2 in total is one request per copy: its per-copy maximum (41.30 and 39.91, medians 39.74 and 38.68) is the single-stream throughput of one copy. The other copy served a request for part of that time only.
- The request counts in the head logs equal the requests of the harness on every level, so no foreign request fell into a measured level. A first attempt at the levels with 2 and 4 was aborted and discarded: two requests from the LiteLLM pod had reached copy 1 during it.
- No failed request, 0 `Traceback` or `ERROR` lines in the head logs of the levels, no restart. The worker logs were not checked.
- The latency maxima are single requests with a long reasoning phase. The truncated answer of the levels with 16 and 32 is the same question both times: all 12000 tokens went into reasoning, no answer text. At 64 the model answered that question, wrongly.
- Answer text of the level with 32 read for 3 random correct rows, the 4 wrong ones and the truncated one: coherent, no repetition. One "wrong" is the fraction `400/11`, which the harness parsed as 400. The repetition and odd-character checks of the harness are empty on all levels.
- Later levels repeat the questions of earlier ones, so prefix cache hits are possible.
- Accuracy runs at temperature 1.0, each level is a single sample; the small levels have 16 and 32 questions only.

## Long-context needle prompts

Three facts hidden in filler text at one third, two thirds and the end of the prompt, then asked for. Thinking off (`reasoning_effort: none`), temperature 0, `max_tokens` 200, streaming, one request at a time per copy, both copies in parallel, direct to `svc/sglang` and `svc/sglang-r2`. Every request carries a unique leading tag, so no prefix cache reuse is expected. 18:46:40 to 18:49:02 UTC.

| prompt tokens | copy 1 first token s | copy 1 total s | copy 2 first token s | copy 2 total s | hits copy 1 | hits copy 2 |
|--------------:|---------------------:|---------------:|---------------------:|---------------:|-------------|-------------|
|          1585 |                 0.55 |           1.24 |                 0.35 |           1.26 | 3/3         | 3/3         |
|          3090 |                 0.79 |           1.48 |                 0.63 |           1.54 | 3/3         | 3/3         |
|          6049 |                 1.34 |           2.01 |                 1.14 |           2.04 | 3/3         | 3/3         |
|         12028 |                 2.45 |           3.12 |                 2.28 |           3.18 | 3/3         | 3/3         |
|         20035 |                 3.85 |           4.52 |                 3.71 |           4.67 | 3/3         | 3/3         |
|         29952 |                 5.77 |           6.43 |                 5.69 |           6.61 | 3/3         | 3/3         |
|         59894 |                11.18 |          11.87 |                11.17 |          12.06 | 3/3         | 3/3         |
|         97976 |                18.22 |          18.91 |                18.34 |          19.26 | 3/3         | 3/3         |
|        115048 |                21.49 |          22.18 |                21.70 |          22.62 | 3/3         | 3/3         |
|        149868 |                28.03 |          28.71 |                28.30 |          29.21 | 3/3         | 3/3         |
|        200082 |                37.57 |          38.28 |                38.05 |          38.98 | 3/3         | 3/3         |

- All three facts correct at every size on both copies, 36 completion tokens and `finish` `stop` each time. The largest prompt that passed is 200082 tokens. The sizes from 3090 tokens on exercise the sparse token selection, from 20035 on the pooled selection stage, in both cases across the two ranks on two nodes.
- Times are client side. Prefill from the head logs (recovered from Loki): 163 full 4096-token chunks per copy, median `input throughput` 5445 tok/s on copy 1 and 5348 on copy 2, and the median stays between 5310 and 5493 over the whole run, so the chunk rate does not drop with the prompt length. The first chunk of a request is slower (1705 to 2190 tok/s).
- Head logs for the window: 11 `POST /v1/chat/completions` per copy, equal to the 11 own requests, so no foreign request; no cached prefill tokens; highest `full token usage` 0.28 on copy 1 and 0.22 on copy 2; no `Traceback`, `ERROR` or `WARNING` in the head and worker logs up to the shutdown.
- The run ended early: the deployment was replaced by another model at 18:48:41 UTC, during the 250k request, which failed with a closed connection after 0.01 s and says nothing about that size. Not run for the same reason: thinking on, needles at other positions, the prefix cache repeat, parallel long-context requests, long single-stream decodes. The last prompt that completed (200082 tokens) finished while the pods were already being terminated.
- No decode throughput for long contexts: every answer has 36 tokens, too short for a meaningful `gen throughput` line.

## Not covered

- Reasoning switch and tool call on two nodes, and a read of chat output beyond the GSM8K answers.
- Prompts between 200082 and 262144 tokens, long prompts with thinking on, parallel long-context requests, decode throughput at long context, a long soak.
- Why the worker ranks load slower.
- Whether the pulled image digest equals the build of the same day.
