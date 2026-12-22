"""MATH-500 accuracy/throughput harness on top of gsm8k_chat (same transport and throughput windows).

Prompt asks for the final answer in \\boxed{}; scoring takes the last \\boxed{...} of the content, applies the
Hendrycks MATH normalization (strip_string), compares numerically when both sides parse as numbers and, with the
optional `math-verify` package (extra `math500`), symbolically. Truncation (empty content or finish_reason
length) is counted separately, never as wrong.

Usage:
  sglang-math500 fetch --data /tmp/math500/test.jsonl
  sglang-math500 run --data /tmp/math500/test.jsonl --out /tmp/math500/run1.jsonl \\
      --url http://127.0.0.1:38080/v1/chat/completions --model <model> --concurrency 32
  sglang-math500 rescore /tmp/math500/run1.jsonl
  sglang-math500 analyze /tmp/math500/run1.jsonl [/tmp/math500/run2.jsonl]
"""

import argparse
import asyncio
import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dgxarley.integration import gsm8k_chat as g

mv_parse: Callable[..., Any] | None = None
mv_verify: Callable[..., Any] | None = None
try:
    import math_verify

    mv_parse, mv_verify = math_verify.parse, math_verify.verify
except ImportError:
    pass

MATH500_TEST_URL = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def fetch(args: argparse.Namespace) -> None:
    target = Path(args.data)
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(args.url, timeout=120) as resp:
        target.write_bytes(resp.read())
    print(f"wrote {target} ({sum(1 for _ in target.open())} problems)")


def last_boxed(text: str) -> str | None:
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def _fix_fracs(s: str) -> str:
    subs = s.split("\\frac")
    out = subs[0]
    for sub in subs[1:]:
        out += "\\frac"
        if sub and sub[0] == "{":
            out += sub
        elif len(sub) >= 2:
            a, b, rest = sub[0], sub[1], sub[2:]
            out += "{" + a + "}" + (b + rest if b == "{" else "{" + b + "}" + rest)
        else:
            out += sub
    return out


def _fix_a_slash_b(s: str) -> str:
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)


def strip_string(s: str) -> str:
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")[0]) <= 2:
        s = s.split("=")[-1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    s = s.rstrip(".")
    return s


def to_float(s: str) -> float | None:
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(\d+(?:\.\d+)?)\}", s)
    if m:
        den = float(m.group(3))
        return (-1 if m.group(1) else 1) * float(m.group(2)) / den if den else None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def is_equiv(pred: str | None, gt: str) -> bool:
    if pred is None:
        return False
    pred = re.sub(r"\\\\\[[^\]]*\]", r"\\\\", pred).replace("\n", " ")
    a, b = strip_string(pred), strip_string(gt)
    if a == b:
        return True
    fa, fb = to_float(a), to_float(b)
    if fa is not None and fb is not None and abs(fa - fb) <= 1e-6 * max(1.0, abs(fb)):
        return True
    if mv_verify is None or mv_parse is None:
        return False
    try:
        return bool(mv_verify(mv_parse("$" + gt + "$"), mv_parse("$" + pred + "$")))
    except Exception:  # noqa: BLE001
        return False


def rescore(args: argparse.Namespace) -> None:
    if mv_verify is None:
        sys.exit("math_verify not importable, install the extra `math500`")
    rows = [json.loads(line) for line in Path(args.file).open() if line.strip()]
    flips = []
    for r in rows:
        if r["status"] in ("correct", "wrong"):
            new = "correct" if is_equiv(r.get("pred"), r["gt"]) else "wrong"
            if new != r["status"]:
                flips.append({"id": r["id"], "from": r["status"], "to": new, "gt": r["gt"], "pred": r.get("pred")})
                r["status_v1"] = r["status"]
                r["status"] = new
    out = args.out or args.file.replace(".jsonl", ".rescored.jsonl")
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({"out": out, "flips": flips}, indent=1, ensure_ascii=False))


async def run(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in Path(args.data).open() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    t0 = time.time()
    dispatch_stop = t0 + args.minutes * 60 * args.dispatch_stop_frac
    hard_stop = t0 + args.minutes * 60
    out = Path(args.out).open("w")
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(len(rows)):
        queue.put_nowait(i)

    async def worker() -> None:
        while time.time() < dispatch_stop:
            try:
                i = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            row = rows[i]
            rec: dict[str, Any] = {
                "id": i,
                "uid": row.get("unique_id"),
                "level": row.get("level"),
                "subject": row.get("subject"),
                "gt": row["answer"],
                "start": time.time() - t0,
            }
            try:
                data, timeline = await asyncio.to_thread(
                    g.chat_call,
                    args.url,
                    args.model,
                    row["problem"],
                    args.max_tokens,
                    args.temperature,
                    args.timeout,
                    t0,
                    True,
                    args.top_p,
                    args.top_k,
                    PROMPT_SUFFIX,
                )
                if timeline:
                    rec["tl"] = timeline
                    rec["tl_unit"] = data.get("timeline_unit", "chars")
                choice = data["choices"][0]
                msg = choice["message"]
                content = msg.get("content") or ""
                usage = data.get("usage") or {}
                rec.update(
                    content=content,
                    reasoning_len=len(msg.get("reasoning_content") or ""),
                    finish=choice["finish_reason"],
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                )
                if not content.strip() or choice["finish_reason"] == "length":
                    rec["status"] = "truncated"
                    rec["reasoning_tail"] = (msg.get("reasoning_content") or "")[-3000:]
                else:
                    pred = last_boxed(content)
                    rec["pred"] = pred
                    rec["status"] = (
                        "correct" if is_equiv(pred, row["answer"]) else ("wrong" if pred is not None else "no_box")
                    )
            except Exception as exc:  # noqa: BLE001
                rec.update(status="error", err=repr(exc))
            rec["end"] = time.time() - t0
            rec["latency"] = rec["end"] - rec["start"]
            out.write(json.dumps(rec) + "\n")
            out.flush()

    asyncio.get_running_loop().set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency + 2, thread_name_prefix="math500")
    )
    workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    _done, pending = await asyncio.wait(workers, timeout=hard_stop - time.time())
    for task in pending:
        task.cancel()
    out.close()
    print(json.dumps({"wall": round(time.time() - t0, 1), "unfinished_workers": len(pending), "out": args.out}))


def summarize(path: str) -> dict[str, Any]:
    rows = [json.loads(line) for line in Path(path).open() if line.strip()]
    status: dict[str, int] = {}
    by_level: dict[str, list[int]] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
        lv = by_level.setdefault(str(r.get("level")), [0, 0])
        lv[0] += r["status"] == "correct"
        lv[1] += 1
    lat = sorted(r["latency"] for r in rows)
    ctoks = sum(r.get("completion_tokens") or 0 for r in rows)
    wall = max((r["end"] for r in rows), default=0.0)
    return {
        "file": path,
        "n": len(rows),
        "status": status,
        "accuracy": round(status.get("correct", 0) / len(rows), 4) if rows else None,
        "by_level": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_level.items())},
        "latency_p50": round(lat[len(lat) // 2], 1) if lat else 0.0,
        "latency_max": round(lat[-1], 1) if lat else 0.0,
        "completion_tokens": ctoks,
        "avg_completion_tokens": round(ctoks / len(rows), 1) if rows else 0.0,
        "wall": round(wall, 1),
        "aggregate_tok_s": round(ctoks / wall, 1) if wall else 0.0,
        **g.windowed_throughput(rows),
        "failures": [
            {"id": r["id"], "status": r["status"], "gt": r["gt"], "pred": r.get("pred"), "finish": r.get("finish")}
            for r in rows
            if r["status"] != "correct"
        ],
    }


def analyze(args: argparse.Namespace) -> None:
    reports = [summarize(p) for p in args.files]
    for rep in reports:
        print(json.dumps(rep, indent=1, ensure_ascii=False))
    if len(reports) == 2:
        a = {json.loads(line)["id"]: json.loads(line) for line in Path(args.files[0]).open() if line.strip()}
        b = {json.loads(line)["id"]: json.loads(line) for line in Path(args.files[1]).open() if line.strip()}
        shared = sorted(set(a) & set(b))
        print(
            json.dumps(
                {
                    "shared_ids": len(shared),
                    "correct_a": sum(a[i]["status"] == "correct" for i in shared),
                    "correct_b": sum(b[i]["status"] == "correct" for i in shared),
                    "only_a_correct": [i for i in shared if a[i]["status"] == "correct" != b[i]["status"]],
                    "only_b_correct": [i for i in shared if b[i]["status"] == "correct" != a[i]["status"]],
                }
            )
        )


def cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--data", required=True)
    p_fetch.add_argument("--url", default=MATH500_TEST_URL)
    p_fetch.set_defaults(func=fetch)
    p_run = sub.add_parser("run")
    p_run.add_argument("--data", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--url", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--minutes", type=float, default=120.0)
    p_run.add_argument("--dispatch-stop-frac", type=float, default=0.9)
    p_run.add_argument("--concurrency", type=int, default=32)
    p_run.add_argument("--max-tokens", type=int, default=32768)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--top-p", type=float, default=None)
    p_run.add_argument("--top-k", type=int, default=None)
    p_run.add_argument("--timeout", type=int, default=3600)
    p_run.add_argument("--limit", type=int, default=0)
    p_run.set_defaults(func=lambda a: asyncio.run(run(a)))
    p_rs = sub.add_parser("rescore")
    p_rs.add_argument("file")
    p_rs.add_argument("--out", default=None)
    p_rs.set_defaults(func=rescore)
    p_an = sub.add_parser("analyze")
    p_an.add_argument("files", nargs="+")
    p_an.set_defaults(func=analyze)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


def main() -> None:
    sys.exit(cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
