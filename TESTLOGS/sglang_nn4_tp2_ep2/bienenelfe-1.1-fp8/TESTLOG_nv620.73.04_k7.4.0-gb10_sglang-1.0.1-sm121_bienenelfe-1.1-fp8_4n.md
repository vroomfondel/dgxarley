# SGLang Test Log: Bienenelfe-1.1 FP8 (Aleph Alpha), 4 Nodes, 2 replicas of TP=2 EP=2 over RoCE, v1.0.1-sm121

DRAFT, deployment in progress. Entries marked PENDING are filled from the pod logs once the deployment has settled.

First run of the tensor-parallel path of the Bienenelfe port on two physical nodes per copy. The same checkpoint ran on the same day with both ranks on one GPU, see `../../standalone_nn1_tp2_ep2/bienenelfe-1.1-fp8/TESTLOG_nv620.73.04_k7.4.0-gb10_sglang-1.0.1-sm121_bienenelfe-1.1-fp8_1n.md`. That run used context 32768, 8 parallel requests, `max_total_tokens` 65536 and `mem_fraction_static` 0.90; the values of this run are untested before it.

## Environment

| Component | Value                                                                                                                      |
|-----------|----------------------------------------------------------------------------------------------------------------------------|
| Kernel    | `7.4.0-gb10` on spark1 to spark4                                                                                           |
| GPU       | NVIDIA GB10 (SM121), 128 GB unified per node, driver PENDING                                                               |
| Nodes     | 4x DGX Spark; copy 1: spark1 (head, rank 0) + spark2 (worker, rank 1); copy 2: spark3 (head, rank 0) + spark4 (worker)     |
| Network   | NCCL transport PENDING (profile: `nccl_transport: roce`)                                                                   |
| Image     | `xomoxcc/dgx-spark-sglang:1.0.1-sm121`, image ID per pod PENDING                                                           |
| Model     | `Aleph-Alpha/Bienenelfe-1.1` (block FP8 128x128 on expert and MLP weights, BF16 attention), `Kolibri1_1ForCausalLM`        |
| Parallel  | 2 replicas, each tp=2, ep=2, pp=1; no speculative decoding                                                                 |
| Port      | baked into the image, native sparse kernels on (`bienenelfe_sparse_kernels: "1"`), 2 KV heads per rank                     |
| KV        | `kv_cache_dtype: bfloat16`, `page_size` 128, `mem_fraction_static` 0.60, no `max_total_tokens`; chosen pool sizes PENDING  |
| Limits    | `context_length` 262144, `max_running_requests` 32, `cuda_graph_max_bs` 32                                                 |
| Graphs    | decode `breakable`, prefill `disabled`                                                                                     |
| Co-tenant | `sglang-embed-head` on spark2                                                                                              |
| Date      | 2026-12-22, deployment started about PENDING UTC                                                                           |

## Deployment timeline

PENDING: per copy and rank, UTC times for pod created, init containers done, server start, weights loaded, NCCL up, kernels built, KV pools allocated, graphs captured, ready line, pod Ready.

## Startup facts

PENDING: load counts per rank (reference: 111473 checkpoint tensors into 983 of 983 parameters, 0 untouched), weight load time, NCCL lines, sparse pool and sliding-window pool sizes, `max_total_num_tokens`, memory lines, decode graph batch sizes and capture time, restarts, warnings and errors.

## Differences between the copies

PENDING.

## Correctness and throughput

Not run yet.

## Not covered

PENDING.
