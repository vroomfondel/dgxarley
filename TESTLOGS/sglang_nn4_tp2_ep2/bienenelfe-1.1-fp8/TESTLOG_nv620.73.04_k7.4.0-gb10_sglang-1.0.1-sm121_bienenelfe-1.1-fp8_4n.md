# SGLang Test Log: Bienenelfe-1.1 FP8 (Aleph Alpha), 4 Nodes, 2 replicas of TP=2 EP=2 over RoCE, v1.0.1-sm121

First run of the tensor-parallel path of the Bienenelfe port on two physical nodes per copy, and first start with the full context length and 32 parallel requests. Both copies came up without a restart. GSM8K at 16 and 64 parallel requests in total: 157/160 and 252/256 correct, cluster peak 402.1 and 1029.4 tok/s, no failed request.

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

The servers ran with `--mem-fraction-static 0.68`; the model profile carries `0.60`. The source of the override was not identified.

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

PARTIAL: the levels with 4, 8, 32 parallel requests in total are still running and are added when they are done.

`sglang-gsm8k run` (`gsm8k_chat.py`, streaming) from the control node, GSM8K test split, `max_tokens` 12000, model card sampling (`temperature 1.0`, `top_p 0.99`, `top_k 128`), thinking at the model default (on), one run per level. Two harness processes run at the same time, one bound to each copy through its own `kubectl port-forward` to `svc/sglang` and `svc/sglang-r2`, with the same concurrency and question count: the load is split 50/50 by construction and does not pass LiteLLM. Copy 1 gets the 1st, 3rd, 5th question and so on, copy 2 the others. Every level starts at the first question.

Levels are named by the number of parallel requests in the whole cluster, as in the test logs without replicas; each copy serves half of them. The levels with 16 and 64 ran first (18:06 to 18:20 UTC), the others afterwards.

| parallel total | per copy | questions | start (UTC) | correct | wrong | truncated | failed | copy 1  | copy 2  |
|---------------:|---------:|----------:|-------------|--------:|------:|----------:|-------:|---------|---------|
|              2 |        1 |        16 | 18:25:37    |      15 |     1 |         0 |      0 | 7/8     | 8/8     |
|             16 |        8 |       160 | 18:06:36    |     157 |     2 |         1 |      0 | 79/80   | 78/80   |
|             64 |       32 |       256 | 18:14:23    |     252 |     4 |         0 |      0 | 125/128 | 127/128 |

| parallel total | per copy | engine max copy 1 | engine max copy 2 | cluster max | cluster top-5 median | max `#running-req` per copy | max `#queue-req` |
|---------------:|---------:|------------------:|------------------:|------------:|---------------------:|----------------------------:|-----------------:|
|              2 |        1 |             41.30 |             39.91 |       80.33 |                80.10 |                       1 / 1 |                0 |
|             16 |        8 |            206.21 |            201.12 |      402.15 |               397.93 |                       8 / 8 |                0 |
|             64 |       32 |            506.78 |            522.67 |     1029.45 |               892.35 |                     32 / 32 |                0 |

| parallel total | per copy | latency p50 s | latency p95 s | latency max s | avg completion tokens | requests in the head logs |
|---------------:|---------:|--------------:|--------------:|--------------:|----------------------:|---------------------------|
|              2 |        1 |           6.9 |          22.9 |          22.9 |                 341.5 | 8 / 8                     |
|             16 |        8 |          10.4 |          73.8 |         350.7 |                 468.9 | 80 / 80                   |
|             64 |       32 |          18.0 |          62.1 |         309.8 |                 422.0 | 128 / 128                 |

- Throughput in tok/s from the `gen throughput` field of the `Decode batch` lines in the two head logs. "cluster max" is the highest sum of both copies inside the same 3 s window, the figure comparable to earlier single-instance runs; the top-5 median is taken over those window sums.
- The level with 2 in total is one request per copy: its per-copy maximum is the single-stream throughput of one copy, measured while the other copy served one request as well.
- The request counts in the head logs equal the requests of the harness on every level, so no foreign request fell into a measured level. A first attempt at the levels with 2 and 4 was aborted and discarded after a foreign request.
- No failed request, 0 `Traceback` or `ERROR` lines in the head logs of the levels, no restart. The worker logs were not checked.
- The latency maxima are single requests with a long reasoning phase.
- Later levels repeat the questions of earlier ones, so prefix cache hits are possible.
- Accuracy runs at temperature 1.0, each level is a single sample; the small levels have 16 and 32 questions only.

## Not covered

- Chat, reasoning switch, tool call and needle prompts on two nodes; the identical token selection on both ranks is only covered indirectly by the GSM8K accuracy (prompts far below 2184 tokens do not exercise the sparse selection).
- Requests near the 262144 token context, long contexts in general, a long soak.
- Where `--mem-fraction-static 0.68` comes from.
- Why the worker ranks load slower.
- Whether the pulled image digest equals the build of the same day.
