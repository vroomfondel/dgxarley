"""[dgxarley] loader.py: ShardedStateLoader per-file progress logging.

Patch ShardedStateLoader to log progress per shard file (no progress bar by
default).

This patch used to be applied with two `sed -i` calls (not a python heredoc):
first substituting the `for` line to add a shard-index counter, then an `a\\`
(append-after) insert of a logger.info() line right below it. The bash guard
combined an outer `grep -q 'for path in filepaths:'` existence pre-check with
a separate `elif grep -q 'for _shard_i, path in enumerate(filepaths'` already-
applied check and a final ANCHOR-DRIFT fallback. Per the conversion contract,
the pre-check is dropped (handled by _patchlib's target-file-missing check)
and the already-applied grep becomes the `marker=` argument below. The two
sed calls become one `replace()` (for-loop shard counter) followed by one
`insert_after()` (the appended logger.info line), preserving the exact
16-space indentation the original `a\\` command hardcoded.
"""

import re

from _patchlib import AnchorDrift, Patch

patch = Patch(
    name="ShardedStateLoader per-file progress logging",
    target="sglang/srt/model_loader/loader.py",
)

OLD_FOR = "for path in filepaths:"
NEW_FOR = "for _shard_i, path in enumerate(filepaths, 1):"
APPEND_MARKER = 'logger.info(f"Loading shard {_shard_i}/{len(filepaths)}: {os.path.basename(path)}")'


@patch.run
def apply(p: Patch) -> None:
    if APPEND_MARKER in p.code:
        return
    match = re.search(rf"^( *){re.escape(OLD_FOR)}", p.code, re.M)
    if match is None:
        raise AnchorDrift("ShardedStateLoader for-loop shard counter anchor missing")
    body_indent = match.group(1) + "    "
    p.code = (
        p.code[: match.start()] + match.group(1) + NEW_FOR + "\n" + body_indent + APPEND_MARKER + p.code[match.end() :]
    )
