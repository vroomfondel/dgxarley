"""[dgxarley] Breakable decode graph: accept dataclass outputs (LogitsProcessorOutput) in the shared output buffer.

SGLang v1.0.0 and v1.0.1 `BreakableCudaGraphBackend` allocates, copies and slices its shared decode output buffer for tensors,
tuples, lists and PPProxyTensors only, so `--cuda-graph-backend-decode breakable` dies at the first capture with
"Unsupported BCG output type: LogitsProcessorOutput" for any model whose forward ends in the logits processor.
Adds a dataclass branch to `_alloc_full_buffer`, `_slice_output` and `_copy_output_to_buffer`: tensor fields (and
tuples/lists of tensors) are handled, every other field is carried over from the warm-up output unchanged.

Baked in for every model; it only adds a branch in front of the former TypeError, so it acts solely under
`--cuda-graph-backend-decode breakable` with a dataclass output. Idempotent. Delete when upstream handles it.
"""

from _patchlib import Patch

TARGET = "sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"

HELPER_ANCHOR = "class BreakableCudaGraphBackend("
HELPER_NEW = """def _bcg_is_tensor_container(value):  # dgxarley p78
    return torch.is_tensor(value) or (
        isinstance(value, (tuple, list)) and bool(value) and all(torch.is_tensor(v) for v in value)
    )


def _bcg_is_dataclass(value):  # dgxarley p78
    import dataclasses

    return dataclasses.is_dataclass(value) and not isinstance(value, type)


def _bcg_map_dataclass(output, fn):  # dgxarley p78
    import dataclasses

    changes = {}
    for field in dataclasses.fields(output):
        value = getattr(output, field.name)
        if field.init and (_bcg_is_tensor_container(value) or _bcg_is_dataclass(value)):
            changes[field.name] = fn(value)
    return dataclasses.replace(output, **changes)


"""

ALLOC_OLD = """            return [self._alloc_full_buffer(o, size) for o in output]
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""
ALLOC_NEW = """            return [self._alloc_full_buffer(o, size) for o in output]
        if _bcg_is_dataclass(output):  # dgxarley p78
            return _bcg_map_dataclass(output, lambda v: self._alloc_full_buffer(v, size))
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""

SLICE_OLD = """            return [self._slice_output(item, num_tokens) for item in output]
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""
SLICE_NEW = """            return [self._slice_output(item, num_tokens) for item in output]
        if _bcg_is_dataclass(output):  # dgxarley p78
            return _bcg_map_dataclass(output, lambda v: self._slice_output(v, num_tokens))
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""

SLICE_OLD_V101 = """            return type(output)(
                self._slice_output(item, rows) for item, rows in zip(output, num_tokens)
            )
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""
SLICE_NEW_V101 = SLICE_OLD_V101.replace(
    "        raise TypeError",
    """        if _bcg_is_dataclass(output):  # dgxarley p78
            return _bcg_map_dataclass(output, lambda v: self._slice_output(v, num_tokens))
        raise TypeError""",
)

COPY_OLD = """        raise TypeError(
            "Unsupported BCG output buffer pair: \""""
COPY_NEW = (
    """        if _bcg_is_dataclass(output) and type(output) is type(output_buffer):  # dgxarley p78
            import dataclasses

            for field in dataclasses.fields(output):
                value = getattr(output, field.name)
                if field.init and (_bcg_is_tensor_container(value) or _bcg_is_dataclass(value)):
                    self._copy_output_to_buffer(value, getattr(output_buffer, field.name), num_tokens)
            return
"""
    + COPY_OLD
)

patch = Patch(name="BCG decode dataclass output", target=TARGET)


@patch.run
def _apply(p: Patch) -> None:
    p.replace(HELPER_ANCHOR, HELPER_NEW + HELPER_ANCHOR, marker="def _bcg_map_dataclass(")
    p.replace(ALLOC_OLD, ALLOC_NEW, marker="lambda v: self._alloc_full_buffer(v, size)")
    p.replace_any(
        [(SLICE_OLD, SLICE_NEW), (SLICE_OLD_V101, SLICE_NEW_V101)],
        marker="lambda v: self._slice_output(v, num_tokens)",
        what="slice",
    )
    p.replace(COPY_OLD, COPY_NEW, marker="_bcg_is_dataclass(output) and type(output) is type(output_buffer)")
