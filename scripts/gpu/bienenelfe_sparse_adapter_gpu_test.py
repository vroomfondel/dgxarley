# mypy: ignore-errors
"""GPU test of the p79 Bienenelfe sparse-kernel adapter against the plain-torch reference of p76 (`_p76_ops.py`).

Runs inside the SGLang image in a throwaway container, without a server: p79 is applied to the image's dist-packages first,
then the real `BienenelfeSparseKVPool` and `SparseAdapter` are driven directly. Not collected by pytest (scripts/ is outside
`testpaths`). Usage (see --help): python bienenelfe_sparse_adapter_gpu_test.py --patches DIR [--contexts ...] [--bench]
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

import torch


def load_ref(patches: str):
    spec = importlib.util.spec_from_file_location("ref_ops", os.path.join(patches, "_p76_ops.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref


def apply_patch(patches: str) -> None:
    env = dict(os.environ, SGLANG_BIENENELFE_SPARSE_KERNELS="1")
    done = subprocess.run(
        [sys.executable, os.path.join(patches, "p79_bienenelfe_sparse_kernels.py")],
        env=env,
        capture_output=True,
        text=True,
    )
    print(done.stdout, done.stderr)
    assert done.returncode == 0 and "ANCHOR-DRIFT" not in done.stdout, "p79 did not apply cleanly"


class World:
    """One pool plus requests whose pages are shuffled across it."""

    def __init__(self, lengths, producers=(0, 3), decode_rows=8, prefill_rows=4096, context_limit=131072, seed=0):
        from sglang.srt.layers.attention.bienenelfe_sparse_layout import PAGE, SparseGeometry
        from sglang.srt.mem_cache.bienenelfe_sparse_pool import BienenelfeSparseKVPool

        self.PAGE = PAGE
        self.geometry = SparseGeometry()
        self.device = torch.device("cuda")
        pages_per = [-(-n // PAGE) for n in lengths]
        total_pages = sum(pages_per) + 2
        g = torch.Generator(device="cpu").manual_seed(seed)
        order = (torch.randperm(total_pages - 1, generator=g) + 1).tolist()
        self.pool = BienenelfeSparseKVPool(
            size=(total_pages - 1) * PAGE,
            page_size=PAGE,
            dtype=torch.bfloat16,
            layer_num=len(producers),
            device="cuda",
            enable_memory_saver=False,
            head_num=4,
            head_dim=128,
            producer_indices=producers,
            geometry=self.geometry,
            max_decode_rows=decode_rows,
            max_prefill_rows=prefill_rows,
            context_limit=context_limit,
        )
        self.lengths = list(lengths)
        width = (max(pages_per) + 1) * PAGE
        self.req_to_token = torch.zeros(len(lengths), width, dtype=torch.int32, device=self.device)
        cursor = 0
        for r, (n, p) in enumerate(zip(lengths, pages_per)):
            ids = torch.tensor(order[cursor : cursor + p], dtype=torch.long)
            cursor += p
            slots = (ids.repeat_interleave(PAGE) * PAGE + torch.arange(PAGE).repeat(p))[:n]
            self.req_to_token[r, :n] = slots.to(torch.int32).to(self.device)

    def slots(self, request, start, stop):
        return self.req_to_token[request, start:stop].long()

    def table(self, requests, max_len):
        from sglang.srt.layers.attention.bienenelfe_sparse_layout import block_table, num_pages

        return block_table(self.req_to_token, torch.tensor(requests, device=self.device), num_pages(max_len))


def random_kv(n, generator, scale=1.0):
    k = (torch.randn(n, 4, 128, device="cuda", generator=generator) * scale).to(torch.bfloat16)
    v = torch.randn(n, 4, 128, device="cuda", generator=generator).to(torch.bfloat16)
    return k, v


def fill(world, request, layer_index, k, v, chunk=4096):
    n = k.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        world.pool.write(layer_index, k[s:e].contiguous(), v[s:e].contiguous(), world.slots(request, s, e))


def ref_selection(ref, spec, q, k_raw, first_position, is_source, pool_in):
    """Selected token indices (-1 padded) and pool mask of the torch reference, per row."""
    num_q = q.shape[0]
    if k_raw.shape[0] <= spec.budget:
        idx = torch.arange(k_raw.shape[0], device=q.device)
        out = torch.full((num_q, spec.budget), -1, device=q.device, dtype=torch.long)
        for r in range(num_q):
            out[r, : min(first_position + r + 1, k_raw.shape[0])] = idx[: min(first_position + r + 1, k_raw.shape[0])]
        return out, None
    sel = ref.prepare_selection(q, k_raw, spec, is_source, pool_in)
    rows = []
    for s in range(0, num_q, ref.QUERY_BLOCK):
        e = min(s + ref.QUERY_BLOCK, num_q)
        rows.append(ref.select_block(sel, s, e, first_position, spec))
    return torch.cat(rows), sel.pool_out


def metrics(a_idx, a_used, b_idx, total):
    """Overlap of kernel route (a) with reference selection (b); returns per-row overlap fractions."""
    rows = a_idx.shape[0]
    ma = torch.zeros(rows, total + 1, dtype=torch.bool, device=a_idx.device)
    mb = torch.zeros_like(ma)
    cols = torch.arange(a_idx.shape[1], device=a_idx.device)[None, :]
    ma.scatter_(1, torch.where(cols < a_used[:, None], a_idx.long(), total), True)
    mb.scatter_(1, torch.where(b_idx >= 0, b_idx, total), True)
    ma[:, total] = False
    mb[:, total] = False
    inter = (ma & mb).sum(1).float()
    return inter / mb.sum(1).clamp(min=1).float(), ma.sum(1), mb.sum(1)


def compare_out(x, y):
    x, y = x.float(), y.float()
    cos = torch.nn.functional.cosine_similarity(x, y, dim=-1)
    rel = (x - y).norm(dim=-1) / y.norm(dim=-1).clamp(min=1e-9)
    return {
        "cos_min": cos.min().item(),
        "cos_mean": cos.mean().item(),
        "max_abs": (x - y).abs().max().item(),
        "rel_l2_max": rel.max().item(),
        "rel_l2_mean": rel.mean().item(),
    }


def run_layers(ref, world, adapter, scenario, rows_per_req, ends, decode, seed):
    """Layers [L4 producer+indexer, L9 reindexer consumer, L14 indexer consumer, L19 producer+indexer, L24 producer reindexer]."""
    from sglang.srt.layers.attention.bienenelfe_sparse_attn import SparseStep

    g = torch.Generator(device="cuda").manual_seed(seed)
    spec = ref.SparseSpec(2048, 16384, 16, 128, 8, 12, 128)
    requests = list(range(len(ends)))
    total_rows = sum(rows_per_req)
    cu = torch.tensor([0, *torch.tensor(rows_per_req).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    starts = tuple(cu.tolist())
    ends_t = torch.tensor(ends, device="cuda", dtype=torch.int32)
    table = world.table(requests, max(ends))
    step = SparseStep()
    # (name, kv cache index, is_source, ref pool carried)
    plan = [
        ("L4 indexer+producer", 0, True),
        ("L9 reindexer consumer", 0, False),
        ("L14 indexer consumer", 0, True),
        ("L19 indexer+producer", 1, True),
        ("L24 reindexer+producer", 1, False),
    ]
    caches = {0: scenario["kv"][0], 1: scenario["kv"][1]}
    ref_pool = [None] * len(requests)
    results = []
    for name, cidx, is_source in plan:
        q = (torch.randn(total_rows, 6144, device="cuda", generator=g) * 2.5).to(torch.bfloat16)
        out = torch.zeros_like(q)
        adapter.attend(
            step,
            world.pool.cache(world.pool.producer_indices[cidx]),
            q,
            table,
            cu,
            ends_t,
            out,
            decode=decode,
            is_pool_source=is_source,
            query_starts=starts,
            min_context=min(e - r + 1 for e, r in zip(ends, rows_per_req)),
            max_seq_len=max(ends),
        )
        torch.cuda.synchronize()
        runtime = next(reversed(adapter.runtimes[decode].values()))
        entry = {"layer": name}
        overlaps, covs, outs_e2e, outs_cond, negatives = [], [], [], [], []
        off = 0
        ref_pool_new = list(ref_pool)
        for r, (rows, end) in enumerate(zip(rows_per_req, ends)):
            k_raw, v_raw = caches[cidx][0][r][:end], caches[cidx][1][r][:end]
            qr = q[off : off + rows].view(rows, 48, 128)
            first = end - rows
            res, pool_out = ref.indexed_attention(
                qr, k_raw, v_raw, first, spec, 128**-0.5, is_source, None if is_source else ref_pool[r]
            )
            idx, _ = ref_selection(ref, spec, qr, k_raw, first, is_source, None if is_source else ref_pool[r])
            ref_pool_new[r] = pool_out if is_source else ref_pool[r]
            route = runtime.route[off : off + rows]
            used = runtime.used[off : off + rows]
            ov, na, nb = metrics(route, used, idx, end)
            if rows > 1 and end > spec.budget:
                negatives.append(metrics(route, used, idx.roll(1, 0), end)[0].mean())
            overlaps.append(ov)
            covs.append((na == nb).float())
            outs_e2e.append(compare_out(out[off : off + rows], res))
            kr, vr = ref.nvfp4_fake_quantize(k_raw), ref.nvfp4_fake_quantize(v_raw)
            cond = ref.gathered_attention(
                qr,
                kr,
                vr,
                torch.where(torch.arange(route.shape[1], device="cuda")[None, :] < used[:, None], route.long(), -1),
                128**-0.5,
            )
            outs_cond.append(compare_out(out[off : off + rows], cond))
            off += rows
        ref_pool = ref_pool_new
        ov = torch.cat(overlaps)
        entry.update(
            {
                "overlap_mean": ov.mean().item(),
                "overlap_min": ov.min().item(),
                "same_count_frac": torch.cat(covs).mean().item(),
                "neg_control_overlap": torch.stack(negatives).mean().item() if negatives else None,
                "e2e": {
                    k: max(o[k] for o in outs_e2e)
                    if k in ("max_abs", "rel_l2_max")
                    else (
                        min(o[k] for o in outs_e2e) if k == "cos_min" else sum(o[k] for o in outs_e2e) / len(outs_e2e)
                    )
                    for k in outs_e2e[0]
                },
                "cond": {
                    k: max(o[k] for o in outs_cond)
                    if k in ("max_abs", "rel_l2_max")
                    else (
                        min(o[k] for o in outs_cond)
                        if k == "cos_min"
                        else sum(o[k] for o in outs_cond) / len(outs_cond)
                    )
                    for k in outs_cond[0]
                },
            }
        )
        results.append(entry)
    return results


def correctness(ref, contexts, log):
    from sglang.srt.layers.attention.bienenelfe_sparse_attn import SparseStep  # noqa: F401

    all_results = {}
    for L in contexts:
        for mode in ("prefill", "decode"):
            lengths = [L + (1 if mode == "decode" else 0)]
            world = World(lengths)
            adapter = world.pool.adapter()
            g = torch.Generator(device="cuda").manual_seed(100 + L)
            kv = {}
            for cidx in (0, 1):
                k, v = random_kv(lengths[0], g)
                kv[cidx] = ([k], [v])
                fill(world, 0, world.pool.producer_indices[cidx], k, v)
            rows = [min(L, 1024)] if mode == "prefill" else [1]
            t0 = time.time()
            res = run_layers(ref, world, adapter, {"kv": kv}, rows, lengths, mode == "decode", seed=L)
            all_results[f"L{L}_{mode}"] = res
            log(f"== context {L} {mode} (first run incl. compile: {time.time() - t0:.1f}s)")
            for e in res:
                log(
                    f"  {e['layer']:<24} (neg control {e['neg_control_overlap']}) overlap mean {e['overlap_mean']:.5f} min {e['overlap_min']:.4f} | e2e cos min {e['e2e']['cos_min']:.5f} "
                    f"relL2 max {e['e2e']['rel_l2_max']:.4f} max|d| {e['e2e']['max_abs']:.4f} | route-cond cos min {e['cond']['cos_min']:.5f} relL2 max {e['cond']['rel_l2_max']:.4f}"
                )
    return all_results


def multi_request(ref, log):
    out = {}
    for mode, lengths, rows in (
        ("prefill", [6144, 3000, 700], [300, 100, 700]),
        ("decode", [6145, 5000, 3000, 1500, 40000, 129, 128, 2200], [1] * 8),
    ):
        world = World(lengths)
        adapter = world.pool.adapter()
        g = torch.Generator(device="cuda").manual_seed(7)
        kv = {}
        for cidx in (0, 1):
            ks, vs = [], []
            for r, n in enumerate(lengths):
                k, v = random_kv(n, g)
                fill(world, r, world.pool.producer_indices[cidx], k, v)
                ks.append(k)
                vs.append(v)
            kv[cidx] = (ks, vs)
        res = run_layers(ref, world, adapter, {"kv": kv}, rows, lengths, mode == "decode", seed=9)
        out[mode] = res
        log(f"== multi-request {mode} lengths {lengths}")
        for e in res:
            log(
                f"  {e['layer']:<24} overlap mean {e['overlap_mean']:.5f} min {e['overlap_min']:.4f} | e2e cos min {e['e2e']['cos_min']:.5f} relL2 max {e['e2e']['rel_l2_max']:.4f} | route-cond cos min {e['cond']['cos_min']:.5f}"
            )
    return out


def graph_check(ref, log):
    """Decode capture: replay equals the eager call (same metadata buffers, arena views)."""
    from sglang.srt.layers.attention.bienenelfe_sparse_attn import SparseStep

    lengths = [20000, 9000, 5000, 33000]
    world = World(lengths)
    adapter = world.pool.adapter()
    g = torch.Generator(device="cuda").manual_seed(3)
    for r, n in enumerate(lengths):
        k, v = random_kv(n, g)
        fill(world, r, world.pool.producer_indices[0], k, v)
    rows = len(lengths)
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    ends = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    table = world.table(list(range(rows)), max(lengths))
    q = (torch.randn(rows, 6144, device="cuda", generator=g) * 2.5).to(torch.bfloat16)
    out = torch.zeros_like(q)
    cache = world.pool.cache(world.pool.producer_indices[0])

    def body():
        step = SparseStep()
        adapter.attend(step, cache, q, table, cu, ends, out, decode=True, is_pool_source=True, max_seq_len=max(lengths))
        adapter.attend(
            step, cache, q, table, cu, ends, out, decode=True, is_pool_source=False, max_seq_len=max(lengths)
        )

    body()
    torch.cuda.synchronize()
    eager = out.clone()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        body()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=stream):
        body()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    same = torch.equal(out, eager)
    log(
        f"== CUDA graph decode (batch {rows}, source+reindex): replay == eager: {same}, max|d| {(out.float() - eager.float()).abs().max().item():.3e}"
    )
    q.copy_((torch.randn(rows, 6144, device="cuda", generator=g) * 2.5).to(torch.bfloat16))
    graph.replay()
    torch.cuda.synchronize()
    fresh = out.clone()
    body()
    torch.cuda.synchronize()
    log(f"   after refilling the static q buffer: replay == eager on new q: {torch.equal(fresh, out)}")
    return {"replay_equals_eager": same, "refill_equals_eager": torch.equal(fresh, out)}


def bench(log, contexts=(32768, 131072), batches=(1, 8), iters=30):
    from sglang.srt.layers.attention.bienenelfe_sparse_attn import SparseStep

    results = {}
    for L in contexts:
        for B in batches:
            lengths = [L] * B
            avail = subprocess.run(["free", "-g"], capture_output=True, text=True).stdout.splitlines()[1].split()[-1]
            if L * B >= 1_000_000 and int(avail) < 30:
                log(f"== bench ctx {L} batch {B} SKIPPED: only {avail} GB available")
                continue
            world = World(lengths, producers=(0,), context_limit=max(L, 131072))
            adapter = world.pool.adapter()
            g = torch.Generator(device="cuda").manual_seed(5)
            for r in range(B):
                for s in range(0, L, 8192):
                    k, v = random_kv(min(8192, L - s), g)
                    world.pool.write(0, k, v, world.slots(r, s, min(s + 8192, L)))
            cu = torch.arange(B + 1, device="cuda", dtype=torch.int32)
            ends = torch.tensor(lengths, device="cuda", dtype=torch.int32)
            table = world.table(list(range(B)), L)
            q = (torch.randn(B, 6144, device="cuda", generator=g) * 2.5).to(torch.bfloat16)
            out = torch.zeros_like(q)
            cache = world.pool.cache(0)
            step = SparseStep()
            runtime = adapter.runtime(cache, table, B, L, True)

            def ev(fn):
                for _ in range(5):
                    fn()
                torch.cuda.synchronize()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(iters):
                    fn()
                b.record()
                torch.cuda.synchronize()
                return a.elapsed_time(b) / iters * 1000

            def full(source):
                s = SparseStep()
                s.pool = step.pool
                adapter.attend(s, cache, q, table, cu, ends, out, decode=True, is_pool_source=source, max_seq_len=L)
                if source:
                    step.pool = s.pool

            full(True)
            q4 = q.view(B, 1, 48, 128)
            bounds = []
            runtime.select(q4, cu, ends, role="source", bounds=bounds)
            pool = runtime.pool
            t_sel_src = ev(lambda: runtime.select(q4, cu, ends, role="source", bounds=bounds))
            t_sel_re = ev(lambda: runtime.select(q4, cu, ends, role="reindex", bounds=bounds, pool=pool))
            t_att = ev(
                lambda: runtime.attention(
                    q4,
                    runtime.table,
                    runtime.route,
                    runtime.used,
                    runtime.requests,
                    out=out.view(B, 1, 48, 128),
                    workspace=adapter._attention_workspace(),
                )
            )
            t_src = ev(lambda: full(True))
            t_re = ev(lambda: full(False))
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                full(True)
                full(False)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph, stream=stream):
                full(True)
                full(False)
            t_graph = ev(graph.replay)
            row = {
                "select_source_us": t_sel_src,
                "select_reindex_us": t_sel_re,
                "sparse_decode_us": t_att,
                "layer_source_us": t_src,
                "layer_reindex_us": t_re,
                "graph_source_plus_reindex_us": t_graph,
            }
            results[f"ctx{L}_b{B}"] = row
            log(f"== bench ctx {L} batch {B}: " + ", ".join(f"{k} {v:.0f}" for k, v in row.items()))
            del world, adapter
            torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", required=True, help="directory with p79_*.py, _p79_*.py and _p76_ops.py")
    ap.add_argument("--contexts", default="1024,6144,20480,40960")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--skip-correctness", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    apply_patch(args.patches)
    ref = load_ref(args.patches)
    results = {}
    if not args.skip_correctness:
        results["correctness"] = correctness(ref, [int(c) for c in args.contexts.split(",")], log)
        results["multi"] = multi_request(ref, log)
        results["graph"] = graph_check(ref, log)
    if args.bench:
        results["bench"] = bench(log)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
