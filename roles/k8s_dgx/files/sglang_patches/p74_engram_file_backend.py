"""[dgxarley] Engram host tables on a file-backed mmap instead of anonymous pinned RAM (SGLang v1.0.0, v1.0.1).

`--engram-config placement=cpu` backs each rank's table shard with an anonymous mmap that is pre-faulted
and cudaHostRegister-pinned, so 2 x 12.2 GiB per rank at TP4 stay resident. On GB10 (unified memory, GPU reads
pageable host memory through the host page tables) that frees nothing. With SGLANG_ENGRAM_FILE_DIR set,
`_HostTable` instead maps one file per rank (`<dir>/<table>_r<rank>_<bytes>B.bin`, MAP_SHARED, MADV_RANDOM):
no pre-fault, no huge pages, no pinning. The PLE module of the image supplies the WILLNEED prefetcher
(gathers >= 2048 rows) and the RSS trimmer (MADV_DONTNEED in 1 GiB slices over the mapping).

Population: the weight loader writes through the mapping; a `.ok` marker is written after msync. On a later
start with a valid marker `_load_rows` compares sampled rows of the checkpoint tensor with the file and
skips the copy when they match (the checkpoint is still read by the loader; only the 12.2 GiB write per table is saved).

Env: SGLANG_ENGRAM_FILE_DIR (gate, off when empty), SGLANG_ENGRAM_FILE_RSS_BUDGET_GB (default 8 per table,
0 = no trim), SGLANG_ENGRAM_FILE_RSS_INTERVAL_S (default 5), SGLANG_ENGRAM_FILE_PREFETCH (default 1),
SGLANG_ENGRAM_FILE_PREFETCH_MIN_ROWS (default 2048).
Falls back to the stock path (warning) for replication != none, HIP, or a device without pageable access.
Not covered: the per_node shared layout and the scheduler-staged path. Delete when upstream grows a file
placement for engram tables.
"""

import os

from _patchlib import DIST_PACKAGES, AnchorDrift, Patch, target_contains, write_source

ENGRAM = "sglang/srt/layers/engram.py"
HELPER = "sglang/srt/layers/dgx_engram_file.py"
GATE = bool(os.environ.get("SGLANG_ENGRAM_FILE_DIR")) and target_contains(ENGRAM, "class _HostTable")

HELPER_SRC = '''"""[dgxarley] file-backed engram host table (patch p74)."""

import json
import logging
import mmap
import os
import threading

import torch

logger = logging.getLogger(__name__)

_SAMPLE_ROWS = 1024
_PAGE_SHIFT = 12
_MIN_ROWS = int(os.environ.get("SGLANG_ENGRAM_FILE_PREFETCH_MIN_ROWS", "2048"))


class _FileState:
    def __init__(self, path, fd, complete):
        self.path = path
        self.marker = path + ".ok"
        self.fd = fd
        self.complete = complete
        self.prefetcher = None
        self.trimmer = None
        self.lock = threading.Lock()


def _meta(name, rank, nbytes):
    return {"name": name, "rank": rank, "nbytes": nbytes}


def init_host_table(ht, replication, nbytes, name, group):
    directory = os.environ.get("SGLANG_ENGRAM_FILE_DIR", "")
    if not directory:
        return False
    try:
        if replication != "none" or torch.version.hip:
            logger.warning("engram file backend: replication=%s / HIP not supported, stock host table", replication)
            return False
        try:
            from sglang.srt.layers.ple_host_table import (
                PleFilePrefetcher,
                PleFileRssTrimmer,
                device_reads_pageable_memory,
            )
        except ImportError:  # v1.0.0 module path
            from sglang.srt.models.qwen4_exp_ple_table import (
                PleFilePrefetcher,
                PleFileRssTrimmer,
                device_reads_pageable_memory,
            )

        if device_reads_pageable_memory(torch.cuda.current_device()) is not True:
            logger.warning("engram file backend: device does not read pageable host memory, stock host table")
            return False
        os.makedirs(directory, exist_ok=True)
        rank = int(group.rank_in_group)
        path = os.path.join(directory, f"{name}_r{rank}_{nbytes}B.bin")
        meta = _meta(name, rank, nbytes)
        complete = False
        try:
            with open(path + ".ok") as fh:
                complete = json.load(fh) == meta
        except (OSError, ValueError):
            pass
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        if os.fstat(fd).st_size != nbytes:
            complete = False
            os.ftruncate(fd, nbytes)
        if not complete:
            try:
                os.unlink(path + ".ok")
            except OSError:
                pass
        mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm.madvise(mmap.MADV_RANDOM)
    except Exception as exc:  # noqa: BLE001
        logger.warning("engram file backend unavailable (%s: %s), stock host table", type(exc).__name__, exc)
        return False
    ht.fd = None
    ht.mm = mm
    ht.bytes = torch.frombuffer(mm, dtype=torch.uint8)
    ht.device_ptr = ht.bytes.data_ptr()
    state = _FileState(path, fd, complete)
    state.meta = meta
    ht.dgx = state
    budget = float(os.environ.get("SGLANG_ENGRAM_FILE_RSS_BUDGET_GB") or "8")
    if budget > 0:
        state.trimmer = PleFileRssTrimmer(
            ht.device_ptr, nbytes, int(budget * 2**30), float(os.environ.get("SGLANG_ENGRAM_FILE_RSS_INTERVAL_S", "5"))
        )
        state.trimmer.start()
    if os.environ.get("SGLANG_ENGRAM_FILE_PREFETCH", "1") != "0":
        state.prefetcher = PleFilePrefetcher(path, 1)
    logger.info(
        "engram file backend: %s (%.1f GiB, %s, RSS budget %.1f GiB)",
        path,
        nbytes / 2**30,
        "reusing existing table" if complete else "populating",
        budget,
    )
    return True


def skip_copy(emb, dst, src):
    ht = emb.host_table
    state = getattr(ht, "dgx", None)
    if state is None:
        return False
    with state.lock:
        if state.complete:
            n = dst.shape[0]
            if n == 0:
                return True
            gen = torch.Generator().manual_seed(0)
            idx = torch.randint(0, n, (min(_SAMPLE_ROWS, n),), generator=gen)
            same = dst[idx].contiguous().view(torch.uint8).equal(src[idx.to(src.device)].cpu().contiguous().view(torch.uint8))
            if same:
                logger.info("engram file backend: sampled rows match the checkpoint, copy skipped")
                return True
            state.complete = False
        try:
            os.unlink(state.marker)
        except OSError:
            pass
        ht.dirty = True
    return False


def finish_load(ht, label):
    state = ht.dgx
    if ht.dirty:
        ht.dirty = False
        ht.mm.flush()
        with open(state.marker, "w") as fh:
            json.dump(state.meta, fh)
        state.complete = True
        logger.info("engram file backend %s: table written and flushed", label)
    else:
        logger.info("engram file backend %s: table reused", label)


@torch.compiler.disable
def hint(emb, indices):
    state = getattr(emb.host_table, "dgx", None)
    pf = state.prefetcher if state is not None else None
    if pf is None or indices.numel() < _MIN_ROWS:
        return
    if indices.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    local = indices.detach().reshape(-1).cpu().to(torch.int64) - emb.row_start
    local = local[(local >= 0) & (local < emb.rows)]
    if local.numel() == 0:
        return
    w_bytes = emb.rows * emb.row_bytes
    s_row = emb.scale.shape[-1]
    parts = []
    for base, size in ((0, emb.row_bytes), (w_bytes, s_row)):
        start = base + local * size
        parts += [start >> _PAGE_SHIFT, (start + size - 1) >> _PAGE_SHIFT]
    pages = torch.cat(parts).unique(sorted=True).tolist()
    pf._pool.submit(pf._advise, pages)
'''


patch = Patch(name="engram file-backed host table", target=ENGRAM, when=GATE)

IMPORT = "from sglang.srt.layers import dgx_engram_file"

INIT_OLD = """        self.dirty = False
        per_node = replication == EngramReplication.PER_NODE
        if per_node:
            self.fd = self._open_shared_fd(nbytes, name)"""
INIT_NEW = f"""        self.dirty = False
        {IMPORT}

        if dgx_engram_file.init_host_table(self, replication, nbytes, name, group):
            return
        per_node = replication == EngramReplication.PER_NODE
        if per_node:
            self.fd = self._open_shared_fd(nbytes, name)"""

FINISH_OLD = """    def finish_load(self, label: str):
        if not self.dirty:
            return
        self.dirty = False
        per_node"""
FINISH_NEW = f"""    def finish_load(self, label: str):
        if getattr(self, "dgx", None) is not None:
            {IMPORT}

            return dgx_engram_file.finish_load(self, label)
        if not self.dirty:
            return
        self.dirty = False
        per_node"""

LOAD_OLD = """        dst.copy_(src)
        if self.host_table is not None:
            self.host_table.dirty = True"""
LOAD_NEW = f"""        {IMPORT}

        if dgx_engram_file.skip_copy(self, dst, src):
            return
        dst.copy_(src)
        if self.host_table is not None:
            self.host_table.dirty = True"""

LOAD_OLD_V101 = """        if self.host_table is None or not _in_checkpoint_mapping(src):
            dst.copy_(src)"""
LOAD_NEW_V101 = f"""        {IMPORT}

        if dgx_engram_file.skip_copy(self, dst, src):
            return
        if self.host_table is None or not _in_checkpoint_mapping(src):
            dst.copy_(src)"""

GATHER_OLD = """        out = self.new_rows(indices)
        engram_gather(
            *self._table_ptrs(),
            indices.reshape(-1),
            out.view(-1, self.dim),
            self.dim,
            FP8_BLOCK_SIZE,
            row_lo=self.row_start,"""
GATHER_NEW = (
    f"""        {IMPORT}

        dgx_engram_file.hint(self, indices)
"""
    + GATHER_OLD
)


@patch.run
def apply(p: Patch) -> None:
    if not write_source(os.path.join(DIST_PACKAGES, HELPER), HELPER_SRC, "engram file backend helper"):
        raise AnchorDrift("helper module not written")
    p.replace(INIT_OLD, INIT_NEW, marker="dgx_engram_file.init_host_table(")
    p.replace(FINISH_OLD, FINISH_NEW, marker="dgx_engram_file.finish_load(")
    p.replace_any(
        [(LOAD_OLD, LOAD_NEW), (LOAD_OLD_V101, LOAD_NEW_V101)],
        marker="dgx_engram_file.skip_copy(",
        what="engram _load_rows skip_copy hook",
    )
    p.replace(GATHER_OLD, GATHER_NEW, marker="dgx_engram_file.hint(")
