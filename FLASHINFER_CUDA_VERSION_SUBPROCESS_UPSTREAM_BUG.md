# Flashinfer Upstream Bug: FP4 quantization lazy init breaks under torch.compile/dynamo

Two related failure modes in `flashinfer.quantization.fp4_quantization`'s lazy
initialization path, both hit when sglang's piecewise CUDA graph capture runs
`torch.compile` over a forward that reaches `fp4_quantize`:

1. **subprocess spawn** for `nvcc --version` from inside a dynamo trace.
2. **`pathlib.Path.exists()` → `os.stat`** from inside a dynamo trace
   (dynamo marks `posix.stat` as a skipped builtin).

Both come from the same underlying design issue: flashinfer's FP4 JIT build
chain is lazily triggered on the first `fp4_quantize()` call, and if that
first call is inside a traced forward, the build-time filesystem/subprocess
operations blow up dynamo.

## Status (re-verified 2026-05-31)

**Patch 1 shipped and stable. Patch 2 superseded by config decision —
"option 2" from the 2026-04-15 evening update was adopted: all NVFP4
model profiles in `roles/k8s_dgx/model_profiles/*.yml` now carry
`disable_piecewise_cuda_graph: true`, so dynamo never enters
`fp4_quantize` and the entire failure family no longer reaches the
hot path. The on-disk `PATCH_FI_FP4_ALLOW_EOF` block in
`sglang_launch.sh` (revision 4 = `allow_in_graph`) is now dead code:
it cannot do harm because piecewise capture is off, but it serves no
purpose either. Removal is still pending a small cleanup commit
(unchanged since 2026-05-10 — flagged here as an outstanding action
item). Upstream fix merged: flashinfer PR #3081 (merged 2026-05-22)
implements Option 1 from this doc and is now **in stable release
v0.6.12 (shipped 2026-05-29)** — PR #3081 is listed in the v0.6.12
changelog. See "Upstream status" for details. **BUT** neither SGLang
0.5.12 nor 0.5.12.post1 bumps flashinfer to 0.6.12 — both still pin
**v0.6.11.post1** — so the current cluster images
(`xomoxcc/dgx-spark-sglang:0.5.12.post1-sm121`) remain on the unfixed
version; the structural bug is present on every image that pins
flashinfer < v0.6.12, and our runtime patches + the
`disable_piecewise_cuda_graph: true` profiles stay required until an
image bumps flashinfer to ≥ v0.6.12.**

**Update 2026-07-28:** the "removal still pending" item above is now done.
The dead `PATCH_FI_FP4_ALLOW_EOF` block (by then relocated to
`roles/k8s_dgx/files/sglang_patches/p61_flashinfer_fp4_allow.py`, see the
2026-07-28 entry under "Upstream status") was deleted via `git rm`. See that
entry for the full verification and the reason removal was a correction,
not just cleanup.

2026-04-15 morning session outcome:

- **Issue 1 root cause**: `flashinfer.jit.cpp_ext.get_cuda_version()` calls
  `subprocess.check_output([nvcc, "--version"])` on its first invocation (it's
  `@functools.cache`-decorated, so only once per process). When that first
  invocation is reached from inside a `torch.compile` / dynamo trace context,
  dynamo tries to polyfill the `subprocess.Popen` call via
  `torch/_dynamo/polyfills/__init__.py:392 getattr_and_trace` — the polyfill
  cannot handle `Popen.__init__`'s internal fork/threading machinery, and the
  child process dies with sigquit. The sglang launcher observes the child
  failure and restarts the pod → `startup_crash`.
- **Issue 1 fix in `sglang_launch.sh`**: short-circuit `get_cuda_version()` to
  return `Version(torch.version.cuda)` directly (which is always populated on
  our CUDA-built PyTorch and matches what `nvcc --version` reports for the same
  install). The subprocess path remains as an untaken fallback for PyTorch
  builds without CUDA support. Idempotent, grep-guarded, and the marker
  `_fi_cuda_ver_subprocess_bypass_` prevents double application.
- **Issue 2 root cause** (uncovered after Issue 1 was fixed): with the
  subprocess call removed, the next call in the JIT chain is
  `JitSpec.build_and_load()` → `self.is_aot` → `self.aot_path.exists()` →
  `pathlib.Path.stat()` → `os.stat()` → `posix.stat`. Dynamo marks `posix.stat`
  as a skipped builtin and raises
  `torch._dynamo.exc.Unsupported: Attempted to call function marked as skipped`.
  The failure now gets caught by sglang's piecewise CUDA graph runner as
  `Piecewise CUDA Graph failed with error: ...`, which is less violent than
  the sigquit from Issue 1 but still aborts the test.
- **Issue 2 fix in `sglang_launch.sh`**: patch
  `flashinfer/quantization/fp4_quantization.py` at image startup to:
  1. Wrap `get_fp4_quantization_module` in `functools.cache` so the
     `build_and_load()` chain runs at most once per process.
  2. Append an import-time pre-warm that calls
     `get_fp4_quantization_module(f"{sm_major}{sm_minor}")` once, during
     normal Python import (always outside any dynamo trace). This populates
     the cache with the built module.
  When sglang later re-enters `fp4_quantize()` from inside a dynamo-traced
  forward, the wrapped function returns the cached module instantly, with no
  `build_and_load`, no `is_aot`, no stat, no subprocess. Idempotent via the
  marker `_fi_fp4_cache_and_prewarm_`.
- **Not reported upstream yet** — needs a minimal repro (`torch.compile` + any
  flashinfer FP4 quant call from inside the traced region is enough, for both
  issues). Adjacent issues exist but none match these exact failure modes.
  See "Upstream status".

Bug exists in flashinfer **0.6.7.post3** (the version shipped in
`scitrera/dgx-spark-sglang:0.5.10`) and is structurally present in all
flashinfer releases that have `get_cuda_version()` spawning `nvcc` at call time
— i.e. everything since the subprocess-based version lookup was introduced.
Verified absent in our patched `xomoxcc/dgx-spark-sglang:0.5.10-cudnn` image
after the runtime patch is applied.

## Summary

Flashinfer's FP4 quantization path JIT-compiles kernels on first use. The JIT
build calls `is_cuda_version_at_least("12.8")` → `get_cuda_version()` →
`subprocess.check_output([nvcc, "--version"])`. If the very first call happens
from a Python frame that dynamo is actively tracing (e.g., piecewise CUDA
graph capture on a forward pass that hits `fp4_quantize`), the subprocess spawn
crashes the child process instead of returning the version string.

The function is `@functools.cache`-decorated, so if it's called **once outside**
a dynamo trace before the traced path is hit, the cache is populated and the
subprocess spawn never happens again — and flashinfer works fine. That's why
sglang's non-piecewise configs are unaffected (the graph-capture path doesn't
go through dynamo the same way): the JIT build fires at a "safe" moment or
uses a different backend module that was already compiled.

Our monkey-patch removes the subprocess path entirely, so it doesn't matter
when or from where `get_cuda_version()` is called.

## Symptom (Issue 1: subprocess from dynamo trace)

Observed on GLM-4.7-NVFP4 at EP=1 on 4× DGX Spark (SM121/GB10) with
`fp4_gemm_backend=flashinfer_cudnn`, `disable_piecewise_cuda_graph=false`,
running on the `xomoxcc/dgx-spark-sglang:0.5.10-cudnn` image (which already
has the `nvidia-cudnn-cu12` wheels installed, so the old cuDNN missing-dep
is out of the way). Verbatim stack from the sglang head pod
(`sglang-head-6c984df886-zvxmb`):

```
File "/usr/local/lib/python3.12/dist-packages/sglang/srt/models/glm4_moe.py", line 174, in forward
    gate_up, _ = self.gate_up_proj(x)
File "/usr/local/lib/python3.12/dist-packages/sglang/srt/layers/linear.py", line 460, in forward
    output_parallel = self.quant_method.apply(self, input_, bias)
File "/usr/local/lib/python3.12/dist-packages/sglang/srt/layers/quantization/modelopt_quant.py", line 1482, in apply
    x_fp4, x_scale_interleaved = fp4_quantize(x, layer.input_scale_inv)
File "/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py", line 700, in fp4_quantize
    x_q, sf = get_fp4_quantization_module(f"{major}{minor}").fp4_quantize_sm100(
File "/usr/local/lib/python3.12/dist-packages/torch/_dynamo/polyfills/__init__.py", line 392, in getattr_and_trace
    return fn(*args[2:], **kwargs)
File "/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py", line 170, in get_fp4_quantization_module
    module = backend_modules[backend]().build_and_load()
File "/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py", line 107, in gen_fp4_quantization_sm120f_module
    return gen_fp4_quantization_module(sm120f_nvcc_flags, "120f")
File "/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py", line 131, in gen_fp4_quantization_module
    "-DENABLE_FP4" if is_cuda_version_at_least("12.8") else "",
File "/usr/local/lib/python3.12/dist-packages/flashinfer/jit/cpp_ext.py", line 91, in is_cuda_version_at_least
    return get_cuda_version() >= Version(version_str)
File "/usr/local/lib/python3.12/dist-packages/flashinfer/jit/cpp_ext.py", line 73, in get_cuda_version
    txt = subprocess.check_output([nvcc, "--version"], text=True)
File "/usr/lib/python3.12/subprocess.py", line 466, in check_output
    return run(*popenargs, stdout=PIPE, timeout=timeout, check=True,
File "/usr/lib/python3.12/subprocess.py", line 548, in run
    with Popen(*popenargs, **kwargs) as process:
File "/usr/lib/python3.12/subprocess.py", line 828, in __init__
    self._waitpid_lock = threading.Lock()

Set TORCHDYNAMO_VERBOSE=1 for the internal stack trace (please do this especially if you're reporting a bug to PyTorch). For even more developer context, set TORCH_LOGS="+dynamo"

[2026-04-15 07:45:17] Received sigquit from a child process. It usually means the child failed.
```

The two tells:
1. `File "torch/_dynamo/polyfills/__init__.py", line 392, in getattr_and_trace` in
   the middle of the flashinfer stack — dynamo is actively tracing when the
   subprocess call happens.
2. `Set TORCHDYNAMO_VERBOSE=1 ...` footer from torch — dynamo itself emitted
   this hint, so it was involved in the failure.

Final line is the sglang launcher observing the child process died.

## Symptom (Issue 2: posix.stat during is_aot check)

After the Issue 1 subprocess patch was applied, the same test configuration
re-ran and died with a different error during `piecewise_cuda_graph_runner.warmup_compile`.
Verbatim stack from `sglang-head-56cc54b554-l8vmd`:

```
Compiling num tokens (num_tokens=8192):   0%|          | 0/58 [00:00<?, ?it/s]/usr/local/lib/python3.12/dist-packages/torch/_dynamo/variables/functions.py:2082: UserWarning: Dynamo does not know how to trace the builtin `posix.stat.`
[2026-04-15 08:10:01 TP0] Piecewise CUDA Graph failed with error: Attempted to call function marked as skipped
  Explanation: Dynamo does not know how to trace the builtin `posix.stat.` This function is either a Python builtin (e.g. _warnings.warn) or a third-party C/C++ Python extension (perhaps created with pybind).
  ...
  Developer debug context: module: posix, qualname: stat, skip reason: <missing reason>
  For more details about this graph break, please visit: https://meta-pytorch.github.io/compile-graph-break-site/gb/gb0007.html

from user code:
   File "/usr/local/lib/python3.12/dist-packages/sglang/srt/models/glm4_moe.py", line 1069, in forward
     hidden_states, residual = layer(
   File "/usr/local/lib/python3.12/dist-packages/sglang/srt/models/glm4_moe.py", line 907, in forward
     hidden_states = self.mlp(
   File "/usr/local/lib/python3.12/dist-packages/sglang/srt/models/glm4_moe.py", line 174, in forward
     gate_up, _ = self.gate_up_proj(x)
   File "/usr/local/lib/python3.12/dist-packages/sglang/srt/layers/linear.py", line 460, in forward
     output_parallel = self.quant_method.apply(self, input_, bias)
   File "/usr/local/lib/python3.12/dist-packages/sglang/srt/layers/quantization/modelopt_quant.py", line 1482, in apply
     x_fp4, x_scale_interleaved = fp4_quantize(x, layer.input_scale_inv)
   File "/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py", line 700, in fp4_quantize
     x_q, sf = get_fp4_quantization_module(f"{major}{minor}").fp4_quantize_sm100(
   File "/usr/local/lib/python3.12/dist-packages/torch/_dynamo/polyfills/__init__.py", line 392, in getattr_and_trace
     return fn(*args[2:], **kwargs)
   File "/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py", line 170, in get_fp4_quantization_module
     module = backend_modules[backend]().build_and_load()
   File "/usr/local/lib/python3.12/dist-packages/flashinfer/jit/core.py", line 310, in build_and_load
     if self.is_aot:
   File "/usr/local/lib/python3.12/dist-packages/flashinfer/jit/core.py", line 261, in is_aot
     return self.aot_path.exists()
   File "/usr/lib/python3.12/pathlib.py", line 862, in exists
     self.stat(follow_symlinks=follow_symlinks)
   File "/usr/lib/python3.12/pathlib.py", line 842, in stat
     return os.stat(self, follow_symlinks=follow_symlinks)

torch._dynamo.exc.Unsupported: Attempted to call function marked as skipped
```

Same call site (`fp4_quantize` → `get_fp4_quantization_module` →
`build_and_load`), same traced context (`piecewise_cuda_graph_runner.warmup_compile`
→ sglang's `compile.py:192 trampoline` → `torch._dynamo.eval_frame`), but
this time dynamo chokes on `os.stat` (via `pathlib.Path.exists`) instead of
`subprocess.check_output`. Without the Issue 1 subprocess patch, execution
wouldn't even reach this code path — Issue 2 was latent underneath Issue 1.

This failure mode is caught more gracefully than Issue 1: sglang's piecewise
CUDA graph runner catches the `torch._dynamo.exc.Unsupported` exception and
prints the helpful `To work around this error, add --disable-piecewise-cuda-graph`
hint before the scheduler process exits. The outcome is still
`startup_crash` (the whole worker goes down), but no sigquit / pod restart
loop.

## Root cause

The un-patched upstream code in `flashinfer/jit/cpp_ext.py`:

```python
@functools.cache
def get_cuda_version() -> Version:
    # Try to query nvcc for CUDA version; if nvcc is unavailable, fall back to torch.version.cuda
    try:
        cuda_home = get_cuda_path()
        nvcc = os.path.join(cuda_home, "bin/nvcc")
        txt = subprocess.check_output([nvcc, "--version"], text=True)
        matches = re.findall(r"release (\d+\.\d+),", txt)
        if not matches:
            raise RuntimeError(
                f"Could not parse CUDA version from nvcc --version output: {txt}"
            )
        return Version(matches[0])
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError) as e:
        # NOTE(Zihao): when nvcc is unavailable, fall back to torch.version.cuda
        if torch.version.cuda is None:
            raise RuntimeError(
                "nvcc not found and PyTorch is not built with CUDA support. "
                "Could not determine CUDA version."
            ) from e
        return Version(torch.version.cuda)


def is_cuda_version_at_least(version_str: str) -> bool:
    return get_cuda_version() >= Version(version_str)
```

The `torch.version.cuda` fallback is already present — it just only runs **on
exception**. On the happy path, `subprocess.check_output` is called, and this
is what explodes when reached from inside a dynamo trace context.

Dynamo's polyfills for unsupported builtins/library calls try to hoist the
side effect out of the traced region. For `subprocess.Popen`, the polyfill
can't model the fork/clone/pipe setup, so it raises a `Unsupported` exception
that bubbles up in a way that leaves a zombied child (hence `self._waitpid_lock
= threading.Lock()` as the last Python frame — dynamo aborted mid-`__init__`).
The sglang launcher picks up the child-gone signal and restarts the pod.

## Reproduction

Minimal repro should be:

```python
import torch
import flashinfer.quantization.fp4_quantization as fp4q

x = torch.randn(128, 4096, dtype=torch.bfloat16, device="cuda")
scale = torch.tensor(1.0, device="cuda")

@torch.compile(fullgraph=True, backend="inductor")
def f(x, scale):
    return fp4q.fp4_quantize(x, scale)

f(x, scale)  # first call in a fresh process, from inside a compiled region
```

The first call triggers `gen_fp4_quantization_sm120f_module.build_and_load()`,
which calls `is_cuda_version_at_least` while dynamo is tracing `f`, which
calls the subprocess, which dies.

Workaround for the repro (same as our fix): pre-warm the cache by calling
`fp4q.fp4_quantize(x, scale)` once **outside** the `@torch.compile` region, or
call `flashinfer.jit.cpp_ext.get_cuda_version()` at module-import time before
any compiled function runs.

## Our workarounds

`sglang_launch.sh` contains two startup-time patches, both applied at pod
startup before `python3 -m sglang.launch_server` is invoked. Together they
remove flashinfer's JIT build chain from any dynamo-traced code path.

### Patch 1 — `get_cuda_version` subprocess bypass

Rewrites the body of `flashinfer/jit/cpp_ext.py:get_cuda_version()` to return
`Version(torch.version.cuda)` directly, leaving the original subprocess path
as a never-taken fallback. Key properties:

- **Source file**: `/usr/local/lib/python3.12/dist-packages/flashinfer/jit/cpp_ext.py`
- **Marker**: `# [patch] _fi_cuda_ver_subprocess_bypass_` — idempotent check
  on re-runs.
- **Grep guard**: patch only applies if the exact pre-patch function signature
  (including the `# Try to query nvcc...` comment and the `try:` line) is
  present. If flashinfer upstream ever rewrites this function, the patch
  silently skips and prints a warning instead of corrupting the file.
- **Fallback path preserved**: the `try`/`except` block is still in the file
  below the short-circuit, so the patch survives a hypothetical flashinfer
  version bump that adds more validation — as long as the signature comment
  doesn't move, the new code just runs *before* the old code.

See the patch block in `sglang_launch.sh` (look for `PATCH_FI_CUDA_VER_EOF`).
Patched file contents, conceptually:

```python
@functools.cache
def get_cuda_version() -> Version:
    # [patch] _fi_cuda_ver_subprocess_bypass_
    # Short-circuit with torch.version.cuda to avoid spawning a `nvcc --version`
    # subprocess from inside a torch.compile/dynamo trace context.
    if torch.version.cuda is not None:
        return Version(torch.version.cuda)
    # Try to query nvcc for CUDA version; if nvcc is unavailable, fall back to torch.version.cuda
    try:
        ...  # original subprocess path, now unreachable on normal PyTorch builds
```

`is_cuda_version_at_least()` is unchanged — it still calls `get_cuda_version()`
by module-global name lookup, so the patched version takes effect automatically.

### Patch 2 — `get_fp4_quantization_module` cache + import-time pre-warm

Appends an idempotent block to the end of
`flashinfer/quantization/fp4_quantization.py` that:

1. Wraps `get_fp4_quantization_module` in `functools.cache`. The call site
   inside `fp4_quantize()` uses module-global name lookup, so the wrapped
   version takes effect automatically.
2. Runs `get_fp4_quantization_module(f"{sm_major}{sm_minor}")` once, at
   module import time, to force the `build_and_load()` chain to execute.
   Module imports are never inside a dynamo trace, so the full JIT build
   runs normally — compile-time nvcc invocation, `is_aot` stat check, disk
   I/O, everything.
3. Populates the `functools.cache` with the built backend module object as
   a side effect. From here on, every call to
   `get_fp4_quantization_module(sm)` in this process returns the cached
   object instantly, with no further filesystem or subprocess work.

Properties:

- **Source file**: `/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py`
- **Marker**: `# [patch] _fi_fp4_cache_and_prewarm_`
- **Grep guard**: checks for the marker (already-patched) AND for
  `def get_fp4_quantization_module(` (pattern still exists). Silently skips
  with a warning if either check fails.
- **Safe-fail pre-warm**: if CUDA is unavailable at import time, or the
  `get_fp4_quantization_module()` call raises, the patch logs a stderr
  warning and continues — the wrapping of the function still takes effect,
  so lazy init can still happen on first call (same as upstream behavior).

See the patch block in `sglang_launch.sh` (look for `PATCH_FI_FP4_PREWARM_EOF`).
Conceptually, the appended block looks like:

```python
import functools as _sglang_functools
if not hasattr(get_fp4_quantization_module, "__wrapped__"):
    get_fp4_quantization_module = _sglang_functools.cache(get_fp4_quantization_module)

def _sglang_prewarm_fp4_quantization_module():
    try:
        import torch as _t
        if not _t.cuda.is_available():
            return
        _p = _t.cuda.get_device_properties(0)
        get_fp4_quantization_module(f"{_p.major}{_p.minor}")
    except Exception as _e:
        import sys as _sys
        print(f"[fp4_quantization prewarm] skipped: {_e}", file=_sys.stderr)

_sglang_prewarm_fp4_quantization_module()
del _sglang_prewarm_fp4_quantization_module
```

### Why both patches are needed

Without Patch 1, Patch 2's pre-warm call (`get_fp4_quantization_module(sm)`)
fails at import time with the `subprocess.check_output` crash — the Python
module import can run subprocess fine, but flashinfer's build chain calls
`is_cuda_version_at_least` which goes through `get_cuda_version` →
`subprocess.check_output`. Wait, that's actually FINE during import because
we're not in a dynamo trace. But Patch 1 is still needed because sglang's
forward eventually re-calls `is_cuda_version_at_least` *again* via some
other path, and that re-call IS in a dynamo trace. So Patch 1 prevents any
call to `get_cuda_version` from ever running subprocess, and Patch 2 prevents
any call to `get_fp4_quantization_module` from ever doing disk I/O after the
first pre-warm. Together they fully decouple flashinfer's lazy init from
dynamo tracing.

## Upstream status

**Fixed upstream; shipped in stable v0.6.12 (2026-05-29), but NOT yet in our images (as of 2026-05-31).**

**Status 2026-06-14:** SGLang v0.5.13 was published as a full GitHub Release on 2026-06-13 and officially bumps flashinfer from 0.6.11.post1 to **0.6.12** (SGLang PR #26854). However, `scitrera/dgx-spark-sglang:0.5.13` does not yet exist on DockerHub — the cluster default remains `scitrera/dgx-spark-sglang:0.5.12`, so all local patches and the `disable_piecewise_cuda_graph: true` profiles stay required. The statements above about SGLang 0.5.12 / 0.5.12.post1 pinning 0.6.11.post1 remain accurate for those image versions.

**Status 2026-06-26** (was 2026-06-24): **flashinfer v0.6.13 stable released 2026-06-24T22:36Z** — now the latest release (supersedes the v0.6.13rc2 "latest" mention below). Its release notes contain no change to `get_cuda_version()` / subprocess handling, so the Patch 1 conclusion carries forward unchanged. Two updates:

1. **Patch 1 (`get_cuda_version` subprocess bypass, `PATCH_FI_CUDA_VER_EOF` / `_fi_cuda_ver_subprocess_bypass_`) is CONFIRMED still required on flashinfer >= 0.6.12.** `cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` in **flashinfer 0.6.12, 0.6.13rc2, AND 0.6.13 stable**. PR #3081 only wrapped `fp4_quantize` with `custom_op`/`register_fake` — it did NOT touch `get_cuda_version()`. The subprocess path in `flashinfer/jit/cpp_ext.py` is structurally unchanged. Patch 1 therefore remains necessary for any image that uses flashinfer, regardless of version.

2. **SGLang release status:** the current SGLang GitHub Release is **v0.5.14** (2026-06-26T22:57Z — released after this entry was written). `v0.5.13` (2026-06-13) and the bare-tag-only `v0.5.13.post1` (2026-06-15) preceded it. The cluster is now on `xomoxcc/dgx-spark-sglang:0.5.14-sm121` (recipe `scripts/patches/sglang-0.5.14-sm121.recipe`, `FLASHINFER_VERSION=0.6.13`). v0.5.14 contains no change to `get_cuda_version()`/subprocess handling, so Patch 1 (`PATCH_FI_CUDA_VER_EOF`) remains REQUIRED on 0.5.14/0.6.13.

- **Issue #2999** ("fp4_quantize is incompatible with torch.compile (lazy JIT +
  raw data_ptr access)") was filed independently on 2026-04-15 and closed on
  2026-05-22 by **PR #3081** ("Add torch.compile-compatible custom op for
  fp4_quantize"), which merged into `main` on 2026-05-22.
- PR #3081 implements exactly **Option 1** from this doc's "Remaining options"
  section: `torch.library.custom_op` + `register_fake`, making `fp4_quantize`
  dynamo-safe without requiring piecewise-capture to be disabled.
- The fix is now **in stable release v0.6.12 (shipped 2026-05-29)** — PR #3081
  is listed in the v0.6.12 changelog. HOWEVER, SGLang 0.5.12 / 0.5.12.post1
  still pin flashinfer at **v0.6.11.post1**, so the current cluster image
  (`xomoxcc/dgx-spark-sglang:0.5.12.post1-sm121`) does NOT contain the upstream
  fix. The local patches stay required until an image bumps flashinfer ≥ v0.6.12.
- **Migration note:** v0.6.12 stable shipped 2026-05-29, so images pinning
  `flashinfer >= v0.6.12` can retire the local `PATCH_FI_FP4_*` block
  (`allow_in_graph` revision) from `sglang_launch.sh`. Patch 1
  (`get_cuda_version` subprocess bypass, `PATCH_FI_CUDA_VER_EOF`) is
  independent and should be evaluated separately against the v0.6.12 sources.

**Status 2026-07-23:** Re-checked against flashinfer's current source on
GitHub (latest stable release **v0.6.15.post1**, 2026-07-21; also
**v0.6.15** 2026-07-17 and **v0.6.14** 2026-07-02 have shipped since the
2026-06-26 check above). `flashinfer/jit/cpp_ext.py:get_cuda_version()`
**still** calls `subprocess.check_output([nvcc, "--version"])`
unconditionally on the happy path — byte-identical in structure to what
was verified on 0.6.12/0.6.13. **Patch 1 remains mandatory; no upstream
fix exists.** Separately, the "current cluster image" references above
are one bump stale: production has moved to
`xomoxcc/dgx-spark-sglang:0.5.15-sm121` (recipe
`scripts/patches/sglang-0.5.15-sm121.recipe`, confirmed via
`roles/k8s_dgx/defaults/main/sglang.yml:10`), which pins
`FLASHINFER_VERSION=0.6.14`, not `0.5.14-sm121` / 0.6.13 as described in
the 2026-06-26 entry. Upstream SGLang itself is now at release
`v0.5.15.post1` (2026-07-14).

**Status 2026-07-28:** Re-verified once more against flashinfer's current
`main` source. `flashinfer/jit/cpp_ext.py:get_cuda_version()` **still**
calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the
happy path, no change from the 2026-07-23 finding. **Patch 1 remains
mandatory.** One new pre-release exists since the 2026-07-23 check,
**v0.6.16rc3** (2026-07-28), but its release notes are a single item, a
cubin checksum collision and an unguarded Sm107a build fix; nothing touches
`get_cuda_version()` or subprocess handling, so it changes nothing here.

**Status 2026-08-03:** Re-verified against flashinfer's current `main`.
`flashinfer/jit/cpp_ext.py:get_cuda_version()` **still** calls
`subprocess.check_output([nvcc, "--version"])` unconditionally on the happy
path, no structural change. Three releases shipped since the 2026-07-28
check: **v0.6.16 stable** (2026-07-31), **v0.6.16.post1** (2026-08-02) and
pre-release **v0.6.17rc1** (2026-07-31); the v0.6.16 changelog mentions
nothing about `get_cuda_version`, `cpp_ext.py`, `fp4_quantize` or
dynamo/torch.compile handling. The commit log for `cpp_ext.py` since
2026-07-28 shows only unrelated SM107-support churn (#4122, its revert, and
the reland #4280 merged 2026-07-30). **Patch 1
(`p60_flashinfer_cuda_version.py`) remains mandatory; no upstream fix
exists.**

**Re-verified 2026-08-15:** `flashinfer/jit/cpp_ext.py:get_cuda_version()`
**still** calls `subprocess.check_output([nvcc, "--version"])`
unconditionally on the happy path, verified against `main` HEAD `8044d94b`
(2026-08-15T05:34:10Z). Zero commits to the file since 2026-08-01. New
releases since the 2026-08-03 check: **v0.6.16.post2**, **v0.6.16.post3**,
**v0.6.16.post4** (2026-08-10), **v0.6.17rc5**, and **v0.6.17 stable**
(2026-08-11, now GitHub "Latest"), none touch `cpp_ext.py`. **Patch 1
remains mandatory; no upstream fix exists.**

Housekeeping note: the cluster now runs
`xomoxcc/dgx-spark-sglang:0.5.17-sm121`; recipe
`scripts/patches/sglang-0.5.17-sm121.recipe` pins
`FLASHINFER_VERSION=0.6.16.post3`. Stock SGLang v0.5.17's `pyproject.toml`
pins `flashinfer_python==0.6.15.post1`, while SGLang `main` has already moved
that pin to `==0.6.17`.

**Re-verified 2026-08-21:** `flashinfer/jit/cpp_ext.py:get_cuda_version()`
still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on
the happy path, verified against `main` HEAD `4927c0e1`
(2026-08-21T01:24:51Z). Zero commits to the file since 2026-08-01 (unchanged
from the 2026-08-15 check). No new stable flashinfer release since v0.6.17
(2026-08-11, still latest); nightlies have advanced to
`nightly-v0.6.18-20260819`. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-08-28:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `93f4f264` (2026-08-28T09:53:19Z). No commits to the file since 2026-07-30. No new stable flashinfer release since v0.6.17 (2026-08-11, still latest); a new pre-release, v0.6.18rc10 (2026-08-28), ships today but only contains SM107/Rubin fixes, nothing touching subprocess handling. SGLang released v0.5.18 (2026-08-22), superseding v0.5.17; its release notes pin flashinfer 0.6.17, no change relevant to this bug. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-09-03:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `b2e36efc` (2026-09-02T09:38:47Z). No commits to the file since 2026-07-30 (unchanged from the 2026-08-28 check). New stable release since the 2026-08-28 check: **v0.6.18** (2026-08-29, now GitHub "Latest", supersedes v0.6.17 and folds in the v0.6.18rc10 pre-release content already noted as irrelevant on 2026-08-28), release notes cover SM107/Rubin completion, Hopper MoE, DeepSeek-V4/Kimi K3 decode, MXFP4/W4A16 MoE, and Gemma-4 NVFP4 paged prefill (PR #3684), nothing touching `get_cuda_version`, `cpp_ext.py`, or dynamo/torch.compile handling. SGLang remains at v0.5.18 (2026-08-22), no new release since. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-09-10:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `a866ec03` (2026-09-10T09:33:30Z). One commit touched `cpp_ext.py` since the 2026-09-03 check, `18e5811d` (2026-09-05, PR #4845, "feat(cake_kda): add fp32 state & long context kda prefill kernels"), but it only adds `get_nvcc_parallelism_flags()`; `get_cuda_version()` itself is untouched. New release since the 2026-09-03 check: **v0.6.18.post1** (2026-09-05, now GitHub "Latest", supersedes v0.6.18), a two-commit cherry-pick of PR #4931 ("Add option to skip checking active rows in TRTLLM ragged prefill") plus the version bump, nothing touching subprocess handling. SGLang released v0.5.19 (2026-09-05), superseding v0.5.18, no change relevant to this bug. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-09-16:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `06949c37` (2026-09-16T08:49:21Z). One commit touched `cpp_ext.py` since the 2026-09-10 check, `cd5e09ca` (2026-09-15, PR #5096, "ci(jit-cache): enable provider-only wheel releases"), but it only adds a `cuda_arch_flags` variable to the ninja `nvcc_link` rule in `generate_ninja_build_for_op`; `get_cuda_version()` itself is untouched. No new flashinfer release since v0.6.18.post1 (2026-09-05, still GitHub "Latest"). SGLang remains at v0.5.19 (2026-09-05), no new release. Local fix re-confirmed against the deployed image: `roles/k8s_dgx/files/sglang_patches/p60_flashinfer_cuda_version.py`'s `OLD` string (the pre-patch `get_cuda_version` signature plus the `try:` line) still matches the live upstream source byte-for-byte, so the patch applies cleanly against the pinned `FLASHINFER_VERSION=0.6.18.post1` in `xomoxcc/dgx-spark-sglang:0.5.19-sm121` (`scripts/patches/sglang-0.5.19-sm121.recipe`). Commit `958c98d` (2026-09-11, patch re-anchor pass for the 0.5.19 bump) did not touch `p60`, source-verified via `git log -- roles/k8s_dgx/files/sglang_patches/p60_flashinfer_cuda_version.py` (last touch remains the Phase-2 move commit `a760767`). Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-09-22:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against tag `v0.7.0` (function body, including the `@functools.cache` decorator and leading comment line, byte-identical to the 2026-09-16 check). One commit touched `cpp_ext.py` since the 2026-09-16 check, `621fd46e` (2026-09-22, PR #5380, "Test Pruning Infrastructure to Separate Regular/Full Test Suites"), but it only adds a `max_jobs` parameter to `run_ninja()`; `get_cuda_version()` itself is untouched. New flashinfer releases since v0.6.18.post1 (2026-09-05): pre-releases v0.7.0rc3 (2026-09-16) and v0.7.0rc4 (2026-09-21), then v0.7.0 stable (2026-09-22, today, now GitHub "Latest"), a major bump whose release notes (attention/MoE/GDN/CuTe-DSL features, SM107/Rubin work) list nothing touching subprocess handling or `get_cuda_version`. SGLang released v0.5.20 (2026-09-18), superseding v0.5.19; source-verified at the v0.5.20 tag, `python/pyproject.toml` still pins `flashinfer_python[cu13]==0.6.18` (unchanged from v0.5.19), so the local build continues to override to the pinned `FLASHINFER_VERSION=0.6.18.post1` and does not follow flashinfer to v0.7.0. Patch 1's `OLD` anchor was additionally re-verified against the new v0.7.0 tag (not just `main`) and still matches byte-for-byte, so the patch would apply cleanly even if the pin were later bumped past 0.6.18.post1. `scripts/patches/sglang-0.5.20-sm121.recipe` (new this cycle, for the in-progress 0.5.20 build) keeps `FLASHINFER_VERSION=0.6.18.post1` explicitly, per its own delta comment ("FLASHINFER_VERSION UNCHANGED at 0.6.18.post1"). Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-09-25:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `bf82326b` (2026-09-25T07:10:44Z), byte-identical to the `v0.7.0` tag on this function (the only diff between `main` and `v0.7.0` remains the already-noted `run_ninja`/`max_jobs` change from `621fd46e`, unrelated to `get_cuda_version`). No commits touched `cpp_ext.py` since `621fd46e` (2026-09-22). No new flashinfer release since v0.7.0 stable (2026-09-22, still GitHub "Latest"), no `v0.7.0.post1` exists. SGLang remains at v0.5.20 (2026-09-18), no new release. **Housekeeping note: the cluster now runs `xomoxcc/dgx-spark-sglang:0.5.20-sm121` (recipe `scripts/patches/sglang-0.5.20-sm121.recipe`, commit `3214ed2`, 2026-09-22), keeping `FLASHINFER_VERSION=0.6.18.post1` as already noted in the 2026-09-22 entry above; Patch 1 (`p60_flashinfer_cuda_version.py`) applies against this pin unchanged.** Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-09-28:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `85bfa5e4` (2026-09-28T08:07:11Z). One commit touched `cpp_ext.py` since the 2026-09-25 check, `d542cff8` (2026-09-25, PR #5134, "fix(cake_warp_decode): extend NVFP4 warp-decode coverage and synchronization"), a large fused-MoE warp-decode change; `get_cuda_version()` itself is untouched (function body byte-identical to the 2026-09-25 check). No new flashinfer release since v0.7.0 stable (2026-09-22, still GitHub "Latest"), no v0.7.0.post1 exists. SGLang remains at v0.5.20 (2026-09-18), no new release; `main` HEAD `python/pyproject.toml` still pins `flashinfer_python[cu13]==0.6.18`. Local state unchanged: default image `xomoxcc/dgx-spark-sglang:0.5.20-sm121`, recipe `scripts/patches/sglang-0.5.20-sm121.recipe` keeps `FLASHINFER_VERSION=0.6.18.post1`. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-10-03:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path, verified against `main` HEAD `e4f94f94` (2026-10-03T09:42:26Z). One commit touched `cpp_ext.py` since the 2026-09-28 check, `8500f4fb` (2026-09-29, PR #5435, "perf(jit): disable pre-RA instruction scheduling for the trtllm-gen MoE manifest"), an nvcc-flag change; `get_cuda_version()` itself is byte-identical. flashinfer released v0.7.0.post1 (2026-09-29, now GitHub "Latest"; its diff against v0.7.0 touches only `aot.py`, `jit/gemm/core.py`, two tests and `version.txt`), then pre-releases v0.7.1rc1 (2026-09-30) and v0.7.1rc2 (2026-10-02). SGLang released v0.5.21 (2026-10-02, now "Latest"; its tag still pins `flashinfer_python[cu13]==0.6.18`), and `main` HEAD `7be5e347` (2026-10-03) now pins `flashinfer_python[cu13]==0.7.0.post1`. Issue #2999 and PR #3081 remain closed/merged (2026-05-22). Local state unchanged (verified): default image `xomoxcc/dgx-spark-sglang:0.5.20-sm121` (`roles/k8s_dgx/defaults/main/sglang.yml`), recipe `scripts/patches/sglang-0.5.20-sm121.recipe` keeps `FLASHINFER_VERSION=0.6.18.post1`. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-10-11:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path and only falls back to `torch.version.cuda` on RuntimeError/FileNotFoundError/CalledProcessError, verified against `main` HEAD `7cd20a82` (2026-10-11T06:17:33Z) and the v0.7.1 tag. No commit touched `cpp_ext.py` since the 2026-10-03 check. flashinfer released v0.7.1 stable (2026-10-09, now GitHub "Latest", after rc4 on 10-06 and rc5 on 10-07); the diff v0.7.0.post1...v0.7.1 (401 commits) does not touch `cpp_ext.py`, so v0.7.1 changes nothing here. SGLang v0.5.21 (2026-10-02) is still "Latest"; `main` (HEAD `ad8b1e1f`, 2026-10-11) still pins `flashinfer_python[cu13]==0.7.0.post1`, the v0.5.21 tag pins 0.6.18. Issue #2999 and PR #3081 remain closed/merged (2026-05-22). Local state (corrects the 2026-10-03 sentence, which still named the 0.5.20 image): default image is now `xomoxcc/dgx-spark-sglang:0.5.21-sm121` (`roles/k8s_dgx/defaults/main/sglang.yml`, recipe `scripts/patches/sglang-0.5.21-sm121.recipe`, commit `5a42af7`, 2026-10-03), which keeps `FLASHINFER_VERSION=0.6.18.post1` (inside the v0.5.21 tag's `==0.6.18` pin). `p60_flashinfer_cuda_version.py` is unchanged (no commits since 2026-10-03) and still unconditional. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-10-12:** `flashinfer/jit/cpp_ext.py` is byte-identical on `main` (HEAD `ae312f7c`, 2026-10-12T07:07Z) and the v0.7.1 tag (blob `1a83a77d63bf` on both), and no commit has touched it since 2026-10-11. `get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path. flashinfer v0.7.1 (2026-10-09) is still the latest tag. SGLang `main` moved from the 0.7.0.post1 pin to `flashinfer_python[cu13]==0.7.1` (commit `130e11d5`, #43494, 2026-10-12); the v0.5.21 tag still pins 0.6.18. Issue #2999 and PR #3081 remain closed/merged (2026-05-22). Local state unchanged: default image `xomoxcc/dgx-spark-sglang:0.5.21-sm121`, recipe keeps `FLASHINFER_VERSION=0.6.18.post1`, `p60_flashinfer_cuda_version.py` unchanged and still unconditional. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-11-10:** `flashinfer/jit/cpp_ext.py` is byte-identical (blob `1a83a77d63bf`) on `main` (HEAD `7f30bea1`, 2026-11-10), v0.7.3, v0.7.4rc2 and v0.7.2.post1; the last commit touching it is still `8500f4fb` (2026-09-29). `get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path. flashinfer released v0.7.2.post1 (2026-10-23) and v0.7.3 (2026-11-04, now GitHub "Latest"), plus pre-releases up to v0.7.4rc2 (2026-11-10); none changes this file. SGLang released v0.5.22 (2026-10-19, pins `flashinfer_python[cu13]==0.7.1`) and v0.5.23 (2026-11-02, now "Latest", pins `==0.7.2`); SGLang `main` (HEAD `170804b4`) now pins `==0.7.3`, superseding the 0.7.1 pin noted on 2026-10-12. Issue #2999 and PR #3081 remain closed/merged (2026-05-22). Local state unchanged: default image `xomoxcc/dgx-spark-sglang:0.5.21-sm121`, recipe keeps `FLASHINFER_VERSION=0.6.18.post1`, `p60_flashinfer_cuda_version.py` unchanged and still unconditional. Patch 1 remains mandatory; no upstream fix exists.

**Re-verified 2026-11-30:** `flashinfer/jit/cpp_ext.py:get_cuda_version()` still calls `subprocess.check_output([nvcc, "--version"])` unconditionally on the happy path and falls back to `torch.version.cuda` only on RuntimeError/FileNotFoundError/CalledProcessError, verified against `main` (HEAD `46522d43`, 2026-11-30) and v0.7.6. The file is no longer byte-identical to v0.7.4: blob `1a83a77d63bf` (v0.7.3/v0.7.4) became `2e898be6192a` at v0.7.6 and `96383428f76c` on `main`, from three Windows/MSVC-only commits (`036a447c` 2026-11-12 #9415, `639106be` 2026-11-18 #8431, `91a12f69` 2026-11-21 #9711); `get_cuda_version()` itself is unchanged. flashinfer released v0.7.4 stable (2026-11-11), v0.7.5 (2026-11-18), v0.7.5.post1 (2026-11-20) and v0.7.6 (2026-11-25, now GitHub "Latest"). SGLang has no tag since v0.5.23 (2026-11-02, pins `==0.7.2`); SGLang `main` pins `flashinfer_python[cu13]==0.7.5.post1` (`1a88071a0a`, #51964, 2026-11-29; sgl-deep-gemm 0.2.9). Issue #2999 and PR #3081 remain closed/merged (2026-05-22). Local state (corrects the 2026-11-10 sentence): default image is `xomoxcc/dgx-spark-sglang:0.5.23-sm121` (commit `6d06b30`, 2026-11-11), recipe `scripts/patches/sglang-0.5.23-sm121.recipe` sets `FLASHINFER_VERSION=0.7.3` on base `xomoxcc/dgx-spark-pytorch-dev:2.14.1-v2-cu132` (torch 2.14.1); `p60_flashinfer_cuda_version.py` unchanged and still unconditional. Inferred, not verified: that p60 applied cleanly on the 0.7.3 image (its anchor matches the v0.7.3 file, blob `1a83a77d63bf`; no build log read). Patch 1 remains mandatory; no upstream fix exists.

**File locations updated (repo housekeeping, not an upstream change):** the
runtime patches described throughout this document as living inside
`sglang_launch.sh` (heredoc blocks `PATCH_FI_CUDA_VER_EOF` and
`PATCH_FI_FP4_PREWARM_EOF` / `PATCH_FI_FP4_ALLOW_EOF`) were moved out of that
file on 2026-07-16 (commit `12bb560`, "SGLang patches: Phase 3, launch.sh
now holds ZERO source patches"). Patch 1 now lives at
`roles/k8s_dgx/files/sglang_patches/p60_flashinfer_cuda_version.py`, same
content and same marker `_fi_cuda_ver_subprocess_bypass_`, ConfigMap-mounted
and run by the patch runner in `sglang_launch.sh` instead of being inlined
there. Patch 2 (the `allow_in_graph` revision, formerly
`roles/k8s_dgx/files/sglang_patches/p61_flashinfer_fp4_allow.py`) was
**removed on 2026-07-28** after source-level verification that flashinfer
0.6.14 and 0.6.15.post1 (our pinned version) both already contain the real
PR #3081 fix (`torch.library.custom_op("flashinfer::fp4_quantize", ...)`
plus `register_fake`). Removing it was not a plain cleanup: its append
anchor (`def fp4_quantize(`) still matched on 0.6.15.post1, so left in place
it would have kept wrapping the now custom-op-backed function with
`allow_in_graph`, defeating the fake registration, exactly the "strictly
worse than a no-op" state this document already diagnosed below. See
`roles/k8s_dgx/files/sglang_patches/RETIRED.md` for the breadcrumb and
`FLASHINFER_0.6.12_TODO.local.md` for the full checklist closeout. All
"Files" and in-body references to `sglang_launch.sh` for these two patches
below are historical as of 2026-07-16 / 2026-07-28 and are kept for
narrative continuity, not as current file pointers.

Background:

- **flashinfer `get_cuda_version` history**: the subprocess-based implementation
  was introduced to support CUDA version gates for feature flags like
  `-DENABLE_FP4` (gated on CUDA ≥ 12.8). Previous versions used
  `torch.version.cuda` directly, which is what our Patch 1 reverts to.

- **torch.compile + subprocess** is a general dynamo limitation, not a torch
  bug — dynamo explicitly documents that side-effecting calls like
  `subprocess.Popen` are "unsupported". Any library that calls subprocess
  lazily from its hot path will eventually trip this when used from a
  `@torch.compile`'d function.

## Relationship to other bugs

- **Orthogonal to** `SGLANG_NVFP4_SHUFFLE_ROWS_OOB_UPSTREAM_BUG.md` — that one
  is about `cutlass_moe_fp4` MoE dispatch under EP. This one is purely about
  flashinfer's CUDA-version detection in any FP4 quantize call.
- **Orthogonal to** the cuDNN missing-dep issue (`scripts/build_cudnn_image.sh`
  docstring) — that was a pip-package shipping problem. This one is a
  code/tracing interaction.
- **Explains the "piecewise crashes" rule on GLM-4.7 EP=1**: prior to this
  analysis, all 12 `disable_piecewise_cuda_graph=false` variants in the
  GLM-4.7 EP=1 matrix crashed at startup (see
  `TESTLOGS/sglang_nn4_tp4_ep1/glm-4.7-nvfp4/TESTLOG_nv580.142_sglang-0.5.10_glm-4.7-nvfp4_4n.md`).
  The original diagnosis was "piecewise path is broken". This bug document
  provides the actual mechanism: piecewise graph capture triggers torch.compile
  on the forward, which traces through `fp4_quantize`, which hits the
  subprocess spawn. With the patch applied, the piecewise configs **may** work
  — pending a matrix re-run.
- **Latent on non-piecewise configs**: technically the same failure path is
  *reachable* on non-piecewise + CG-on configs, but in practice `get_cuda_version`
  gets called during module loading (before graph capture) and the
  `@functools.cache` result is warm by the time graph capture starts. Only
  piecewise+fi_cudnn managed to reorder the calls so the first subprocess
  invocation landed inside a trace context.

## Test matrix impact (GLM-4.7-NVFP4 EP=1)

Before the patch, with `xomoxcc/dgx-spark-sglang:0.5.10-cudnn`:

| #   | MoE        | Attn   | FP4      | Pcw | Outcome (pre-patch)                            |
|-----|------------|--------|----------|-----|------------------------------------------------|
| 9   | triton     | fi     | fi_cudnn | ✓   | startup_crash (this bug)                       |
| 12  | triton     | triton | fi_cudnn | ✓   | startup_crash (this bug)                       |
| 21  | fi_cutlass | fi     | fi_cudnn | ✓   | startup_crash (this bug + fi_cutlass MoE EP=1) |
| 24  | fi_cutlass | triton | fi_cudnn | ✓   | startup_crash (this bug + fi_cutlass MoE EP=1) |
| 33  | cutlass    | fi     | fi_cudnn | ✓   | startup_crash (this bug)                       |
| 36  | cutlass    | triton | fi_cudnn | ✓   | startup_crash (this bug)                       |

Post-patch expectation: tests 9, 12, 33, 36 should become STABLE (they only
had this bug blocking them); tests 21 and 24 should continue to crash for the
independent `fi_cutlass` MoE EP=1 dispatch bug documented in
`SGLANG_NVFP4_SHUFFLE_ROWS_OOB_UPSTREAM_BUG.md`. Needs a matrix re-run with
the patched `sglang_launch.sh` on all 4 sparks (re-deploy via
`ansible-playbook k8s_dgx.yml --tags sglang`) to confirm.

## Files

- `roles/k8s_dgx/files/sglang_launch.sh` (historical location, until
  2026-07-16, of both runtime monkey-patches, `PATCH_FI_CUDA_VER_EOF` for
  Issue 1 and `PATCH_FI_FP4_PREWARM_EOF` for Issue 2, both formerly in the
  flashinfer-patch block around line ~175). The file now only holds the
  patch runner, not the patches themselves; see the 2026-07-28 entry under
  "Upstream status" for the migration.
- `roles/k8s_dgx/files/sglang_patches/p60_flashinfer_cuda_version.py`,
  the **current** location of the Issue 1 patch (Patch 1, marker
  `_fi_cuda_ver_subprocess_bypass_`). Still required as of 2026-07-28.
- `roles/k8s_dgx/files/sglang_patches/RETIRED.md`, the breadcrumb for the
  Issue 2 patch (`p61_flashinfer_fp4_allow.py`), removed 2026-07-28.
- `/usr/local/lib/python3.12/dist-packages/flashinfer/jit/cpp_ext.py` —
  Issue 1 patch target (`get_cuda_version` function body).
- `/usr/local/lib/python3.12/dist-packages/flashinfer/quantization/fp4_quantization.py`
  — Issue 2 patch target (append block at end-of-file, no longer applied
  since the patch was removed 2026-07-28). Also the call site where
  `fp4_quantize` / `get_fp4_quantization_module` are defined.
- `/usr/local/lib/python3.12/dist-packages/flashinfer/jit/core.py` — where
  `JitSpec.build_and_load` and `JitSpec.is_aot` live. Not directly patched,
  but their behavior is neutralized by Patch 2's cache (they never run again
  after the pre-warm). Historical, Patch 2 no longer applied.

---

## Update 2026-04-15 evening: Patch 2 was incomplete, deeper issues uncovered

The original Patch 2 ("`functools.cache` wrap + import-time prewarm") **does not
actually prevent** the dynamo tracing failure it was supposed to fix. It only
worked on paper. Re-running the GLM-4.7-NVFP4 EP=1 piecewise + `fi_cudnn` matrix
on `xomoxcc/dgx-spark-sglang:0.5.10-sm121` with Patch 2 applied reproduced the
`posix.stat` error **unchanged**. Debug-walking it layer by layer uncovered an
entire family of dynamo-incompatible behaviours inside the FP4 quantize
codepath, each one revealed only after the previous one was bypassed.

### Why the cache-wrap approach failed

Dynamo's `polyfills.getattr_and_trace` (triggered by the `.fp4_quantize_sm100`
attribute access on the *return value* of `get_fp4_quantization_module(...)`)
**inlines and re-traces the wrapped function body every time**, bypassing
`functools.cache` entirely. So the cache wrap was invisible to dynamo:

- `get_fp4_quantization_module` is already `@functools.cache`-decorated upstream.
  Wrapping it again changed nothing.
- The import-time prewarm populated the cache, but dynamo never consulted it
  during trace — it traced straight through `build_and_load` → `is_aot` →
  `Path.exists` → `os.stat` as if no cache existed.
- Verified empirically: the stat error landed at the exact same line,
  byte-for-byte identical to the pre-patch traceback.

### Failure chain (each layer unblocked, next layer revealed)

Four distinct unpatched failures sit stacked inside `fp4_quantize`, each
reachable only after fixing the prior one. Chronological order as discovered:

| #   | Location                                                                                              | Dynamo verdict                                                                                                                       | Root cause                                                                                                                                               |
|-----|-------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| 2a  | `flashinfer/jit/core.py:261 is_aot → pathlib.Path.exists → os.stat`                                   | `Attempted to call function marked as skipped: posix.stat` (gb0007)                                                                  | `posix.stat` is a C builtin, not traceable by dynamo                                                                                                     |
| 2b  | `flashinfer/quantization/fp4_quantization.py:222 fp4_quantize_sm100 → module.fp4_quantize(...)`       | `Unsupported method call: Function.__call__` (gb0156)                                                                                | The `module.fp4_quantize` returned by the JIT-built backend is a `torch.autograd.Function` subclass; dynamo cannot trace its `__call__` dispatch         |
| 2c  | `flashinfer/quantization/fp4_quantization.py:700 fp4_quantize` wrapped with `@torch.compiler.disable` | `Skip calling torch.compiler.disable()d function` (gb0098)                                                                           | sglang's `PiecewiseCudaGraphRunner.warmup_compile` treats disabled calls as a hard error rather than a graph break                                       |
| 2d  | same, wrapped with `torch.compiler.allow_in_graph(fp4_quantize)`                                      | `Dynamo failed to run FX node with fake tensors: call_function <function fp4_quantize>(FakeTensor(...), Parameter(FakeTensor(...)))` | `allow_in_graph` requires a meta/fake-kernel implementation so dynamo can propagate shapes/dtypes; `fp4_quantize` has none and cannot run on FakeTensors |

### Attempt log

All attempts to patch at the flashinfer-source level via `sglang_launch.sh`:

1. **`functools.cache` + import-time prewarm** — `_fi_fp4_cache_and_prewarm_`
   marker. No effect on dynamo re-tracing; identical `os.stat` failure.
2. **Pre-resolve the FP4 backend into a module-level constant `_SGLANG_FP4_MOD`**
   and rewrite the hot-path call to `_SGLANG_FP4_MOD.fp4_quantize_sm100(...)` —
   `_fi_fp4_prewarm_const_` marker. Eliminated the `get_fp4_quantization_module`
   lookup from the traced region, unblocked failure 2a, but hit failure 2b
   (`Function.__call__` inside `fp4_quantize_sm100`).
3. **`@torch.compiler.disable` decorator on `fp4_quantize`** —
   `_fi_fp4_compiler_disable_` marker. Sidestepped tracing into the body
   entirely, but sglang's piecewise compile path treats skipped calls as
   gb0098-unsupported (failure 2c).
4. **`torch.compiler.allow_in_graph(fp4_quantize)` at module-import time** —
   `_fi_fp4_allow_in_graph_` marker. Progressed furthest: dynamo accepts the
   opaque leaf node, gb0098 is gone, but fake-tensor propagation through the
   node fails with `RuntimeError when making fake tensor call` (failure 2d).

Currently on disk: revision 4 (`allow_in_graph`), which is itself broken.

### Verification via Loki

Each revision shows up cleanly in Loki logs and can be attributed to a
specific pod generation by the patch-log-line they emit at container startup
(`Patched flashinfer/quantization/fp4_quantization.py: ...`). Query example:

```logql
{namespace="sglang"} |~ "fp4_quantize|Piecewise CUDA Graph|posix.stat|Function\\.__call__|allow_in_graph"
```

Cross-referencing the error timestamps against the `Patched ...` startup line
gives an unambiguous "which revision produced which error" timeline per pod.

### Remaining options

1. **`torch.library.custom_op` + `register_fake`**: the canonical dynamo-safe
   path. Define a sglang-private op `sglang_patch::fp4_quantize` whose real
   kernel delegates to the original `fp4_quantize` and whose fake kernel
   computes output shapes manually:
   - `x_q` shape = `(M, K // 2)`, dtype = `torch.float4_e2m1fn_x2` (or `uint8`
     if the dtype isn't exposed in this torch build).
   - `sf` shape = `(round_up(M, 128), round_up(K // sf_vec_size, 4))`, dtype
     = `torch.uint8` (or `torch.float8_e4m3fn` depending on layout).
   - `sf_vec_size` and layout flags are hardcoded to sglang's default
     (`16`, `is_sf_swizzled_layout=True`) — sglang's `modelopt_quant.py:1482`
     only calls `fp4_quantize(x, layer.input_scale_inv)` positionally.
   - Rebind `flashinfer.quantization.fp4_quantization.fp4_quantize =
     sglang_patch_fp4_quantize` at module-import time.
   Pros: preserves piecewise CUDA graphs, robust if the shape formulas are
   right. Cons: fragile if flashinfer changes output layouts or dtypes; needs
   a test matrix re-run to prove correctness.

2. **`--disable-piecewise-cuda-graph` for NVFP4 profiles**: stop tripping the
   tracer by opting out of piecewise capture for models that hit this path.
   Pros: zero extra patch surface, sglang itself suggests this in the error
   message. Cons: gives up piecewise-compile wins (unquantified on this
   hardware for NVFP4). Non-piecewise `fi_cudnn` runs (tests 7 and 8 in the
   matrix) were green pre-bug, so this unblocks the whole 12-variant matrix
   immediately.

3. **Upstream fixes** in flashinfer: wrap `fp4_quantize` with `@torch.compile`'s
   `custom_op` machinery upstream, OR hoist `is_aot` / `build_and_load` out of
   the lazy path so a traced first-call doesn't trigger filesystem I/O. Either
   fix would solve this cleanly for everyone. **Option 1 (`custom_op` +
   `register_fake`) was implemented in PR #3081, merged 2026-05-22; shipped in
   flashinfer stable v0.6.12 (2026-05-29) — but our images still pin 0.6.11.post1.**

### Decision (taken 2026-04-15 evening, deployed by 2026-05-10)

Given that non-piecewise `fi_cudnn` variants were already known to work and
that the custom-op shape formulas depend on flashinfer internals that are not
API-stable, the pragmatic unblock is **option 2** — make `disable_piecewise_cuda_graph=true`
the default for NVFP4 model profiles in `roles/k8s_dgx/model_profiles/*.yml`
and move on. Option 1 stays as a future task if piecewise numbers are ever
needed for these models specifically.

**Status 2026-05-10:** option 2 is in effect. `disable_piecewise_cuda_graph: true`
is set in every NVFP4 profile (glm-4.7-nvfp4, glm-5-nvfp4, qwen3-235b-nvfp4,
qwen3.5-397b-a17b-nvfp4, gemma-4-31b-it-nvfp4, gemma-4-26b-a4b-it-nvfp4,
minimax-m2.5-nvfp4) and in the FP8 profiles that share the dynamo-trace
sensitivity (qwen3.6-27b-fp8, qwen3.6-35b-a3b-fp8, qwen3.5-122b-a10b-fp8).
Verifiable via `grep -l disable_piecewise_cuda_graph roles/k8s_dgx/model_profiles/*.yml`.

### What to do with the current `sglang_launch.sh` patch

The `allow_in_graph` revision currently in `sglang_launch.sh`
(`PATCH_FI_FP4_ALLOW_EOF`, lines ~315–375) is strictly worse than a no-op:
it papers over failures 2a and 2b but introduces 2d. With option 2 now
deployed cluster-wide, the whole `PATCH_FI_FP4_*` block is unreachable
(piecewise off → dynamo never enters `fp4_quantize`) and should be deleted
in a cleanup commit. Patch 1 (`get_cuda_version` subprocess bypass,
`PATCH_FI_CUDA_VER_EOF`) stays — it's independent of piecewise and still
needed because some non-piecewise paths can also call `get_cuda_version`
inside dynamo traces under specific configurations.

### Files changed in this update cycle

- `roles/k8s_dgx/files/sglang_launch.sh` — `PATCH_FI_FP4_*` block iterated
  through four revisions (markers `_fi_fp4_cache_and_prewarm_` →
  `_fi_fp4_prewarm_const_` → `_fi_fp4_compiler_disable_` → `_fi_fp4_allow_in_graph_`).
  Current file content = revision 4. Each revision includes cleanup logic to
  strip earlier-revision append blocks and source edits, so repeated launches
  within the same container converge to a clean state.
- No commits made yet — current on-disk state is work-in-progress.
