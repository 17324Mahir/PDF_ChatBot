"""Benchmark the browser's HTTP path on a fresh, instrumented application process.

From the optimized checkout, run this module twice with the same model configuration:
  python -m tests.performance --app-dir /path/to/baseline --mode buffered --output before.json
  python -m tests.performance --app-dir . --mode stream --output after.json
The target checkout needs its ready build/ index, dependencies and local model settings.
"""
import argparse
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import socket
import statistics
import sys
from threading import Thread
import time
from unittest.mock import patch

import httpx
import uvicorn

current = ContextVar("benchmark_clock", default=None)


def milliseconds(start):
    return (time.perf_counter() - start) * 1000


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment(target):
    """Capture the source identity even when timing a working tree before commit."""
    digest = hashlib.sha256()
    for name in sorted((target / "app").glob("*.py")):
        digest.update(name.name.encode() + b"\0" + name.read_bytes() + b"\0")
    return {"application_sha256": digest.hexdigest(),
            "book_sha256": hashlib.sha256((target / "data/Machine_Learning_Essentials.pdf").read_bytes()).hexdigest(),
            "cpu_arch": platform.machine(), "python": platform.python_version()}


def tier(case):
    if case.group == "absent":
        return "outside_book"
    if case.group == "calculation" or case.id in {"figure-01", "figure-02"}:
        return "calculation_or_tree"
    return "factual"


def distribution(numbers):
    if not numbers:
        return None
    values = sorted(numbers)
    return {"n": len(values), "mean": round(statistics.mean(values), 3),
            "median": round(statistics.median(values), 3),
            "p95": round(values[math.ceil(.95 * len(values)) - 1], 3)}


def summarize(rows):
    metrics = ("total_ms", "first_visible_ms", "retrieval_ms", "generation_ms",
               "model_decode_ms", "provider_first_content_ms", "provider_request_ms")
    return {"passed": sum(r["passed"] for r in rows), "total": len(rows),
            "provider_calls": sum(r["provider_calls"] for r in rows),
            "prompt_characters": sum(r["prompt_characters"] for r in rows),
            "provider_requests_with_early_visible_answer":
                sum(bool(r["provider_calls"] and r["early_delta"]) for r in rows),
            "metrics": {k: distribution([r[k] for r in rows if r.get(k) is not None]) for k in metrics},
            "tiers": {t: distribution([r["total_ms"] for r in rows if r["tier"] == t])
                      for t in sorted({r["tier"] for r in rows})},
            "within_targets": {
                "first_visible_under_1500ms": sum(r["first_visible_ms"] is not None and r["first_visible_ms"] < 1500 for r in rows),
                "retrieval_under_500ms": sum(r["retrieval_ms"] < 500 for r in rows),
                "factual_within_4000ms": sum(r["tier"] == "factual" and r["total_ms"] <= 4000 for r in rows),
                "calculation_or_tree_within_8000ms": sum(r["tier"] == "calculation_or_tree" and r["total_ms"] <= 8000 for r in rows)}}


def provider_metadata(clock, message):
    if message.get("timings"):
        # llama.cpp reports decode separately from prompt processing.
        clock["model_decode_ms"] = (clock["model_decode_ms"] or 0) + message["timings"].get("predicted_ms", 0)


class ObservedStream(httpx.AsyncByteStream):
    def __init__(self, inner, clock, start):
        self.inner, self.clock, self.start = inner, clock, start

    async def __aiter__(self):
        pending = b""
        async for data in self.inner:
            pending += data
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                if line.startswith(b"data:"):
                    try:
                        item = json.loads(line[5:])
                    except ValueError:
                        continue
                    provider_metadata(self.clock, item)
                    for choice in item.get("choices", []):
                        if choice.get("delta", {}).get("content") and self.clock["provider_first_content_ms"] is None:
                            self.clock["provider_first_content_ms"] = milliseconds(self.start)
            yield data

    async def aclose(self):
        self.clock["provider_request_ms"] += milliseconds(self.start)
        await self.inner.aclose()


@contextmanager
def instrument(main, live):
    """Only the benchmark server is instrumented. Do not change any request or model output."""
    find, send = main.Search.find, httpx.AsyncClient.send
    answer = getattr(main, "answer_question", None)  # Buffered baseline has this entry point.

    @wraps(find)
    def timed_find(*args, **kwargs):
        start = time.perf_counter()
        try:
            return find(*args, **kwargs)
        finally:
            if clock := current.get():
                clock["retrieval_ms"] += milliseconds(start)

    async def timed_answer(*args, **kwargs):
        start = time.perf_counter()
        try:
            return await answer(*args, **kwargs)
        finally:
            if clock := current.get():
                clock["generation_ms"] += milliseconds(start)

    @wraps(send)
    async def timed_send(client, request, *args, **kwargs):
        req = request
        clock = current.get()
        if clock is None or not req.url.path.endswith("/chat/completions"):
            return await send(client, req, *args, **kwargs)
        payload = json.loads(req.content)
        clock["provider_calls"] += 1
        clock["prompt_characters"] += sum(len(m.get("content", "")) for m in payload.get("messages", []))
        start = time.perf_counter()
        response = await send(client, req, *args, **kwargs)
        if kwargs.get("stream") and not response.is_stream_consumed:
            response.stream = ObservedStream(response.stream, clock, start)
        else:
            clock["provider_request_ms"] += milliseconds(start)
            if response.is_success:
                provider_metadata(clock, response.json())
        return response

    async def observed_app(scope, receive, respond):
        trace = dict(scope.get("headers", [])).get(b"x-benchmark-id", b"").decode()
        token = current.set(live.get(trace))
        try:
            return await main.app(scope, receive, respond)
        finally:
            current.reset(token)

    with ExitStack() as mocks:
        mocks.enter_context(patch.object(main.Search, "find", timed_find))
        if answer is not None:
            mocks.enter_context(patch.object(main, "answer_question", timed_answer))
        mocks.enter_context(patch.object(httpx.AsyncClient, "send", timed_send))
        yield observed_app


@contextmanager
def service(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 45
            while not server.started:
                if time.monotonic() >= deadline or not thread.is_alive():
                    raise RuntimeError("Benchmark server failed to start")
                time.sleep(.025)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(10)


def request_case(client, mode, case, trace, clock):
    params = {"json": {"question": case.question}, "headers": {"X-Benchmark-Id": trace}}
    start = time.perf_counter()
    first = None
    deltas = []
    body = None
    error = None
    path = "/ask/stream" if mode == "stream" else "/ask"
    with client.stream("POST", path, **params) as response:
        if response.status_code != 200:
            error = f"HTTP {response.status_code}: {response.read().decode()}"
        elif mode == "buffered":
            body = json.loads(response.read())
            first = milliseconds(start)
        else:
            for line in response.iter_lines():
                if not line:
                    continue
                item = json.loads(line)
                if item["event"] == "delta" and item.get("text"):
                    deltas.append(item["text"])
                    if first is None and item["text"].strip():
                        first = milliseconds(start)
                elif item["event"] == "done":
                    if first is None:
                        first = milliseconds(start)
                    body = {"answer": item["answer"], "sources": item["sources"]}
                    trace_data = item.get("timing", {})
                    if "generation_ms" in trace_data:
                        clock["generation_ms"] = trace_data["generation_ms"]
                    clock["cached"] = trace_data.get("cached")
                elif item["event"] == "error":
                    error = str(item)
    total = milliseconds(start)
    stream_mismatch = bool(deltas and (body is None or "".join(deltas) != body["answer"]))
    return body, error, total, first, deltas, stream_mismatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, default=Path.cwd())
    parser.add_argument("--mode", required=True, choices=("buffered", "stream"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", help="Optional label for the source revision")
    args = parser.parse_args()
    args.output = args.output.resolve()
    target = args.app_dir.resolve()
    sys.path.insert(0, str(target))
    os.chdir(target)
    from app import main as target_app
    from tests.evaluate import grade, write_result
    from tests.questions import CASES

    live = {}
    run = {"started_utc": stamp(), "revision": args.revision, "mode": args.mode,
           "model": os.getenv("LLM_MODEL", "qwen2.5:3b"),
           "questions_sha256": hashlib.sha256((target/"tests/questions.py").read_bytes()).hexdigest(),
           "grader_sha256": hashlib.sha256((target/"tests/evaluate.py").read_bytes()).hexdigest(),
           "method": "Fresh app and query caches; prebuilt book index and already-loaded local model. "
                     "Two sequential sweeps in frozen order. Single persistent HTTP client; no competing benchmark calls. "
                     "Visible latency ends at first nonblank answer delta or complete validated buffered answer. "
                     "Retrieval and answer-stage totals include fast Python work. Provider metrics include only calls sent. "
                     "Missing provider TTFT means the provider response was buffered or no model was called. "
                     "p95 uses nearest rank. Factual means text/table/plot lookups; complex means calculations and loan-tree decisions.",
           "environment": environment(target), "status": "running", "passes": {}}
    with instrument(target_app, live) as observed, service(observed) as base, httpx.Client(base_url=base, timeout=150) as client:
        health = client.get("/health")
        health.raise_for_status()
        run["chunks"] = health.json()["chunks"]
        for phase in ("first", "repeat"):
            rows = []
            run["passes"][phase] = {"cases": rows}
            for case in CASES:
                trace = phase + ":" + case.id
                clock = {"retrieval_ms": 0., "generation_ms": 0., "provider_calls": 0, "prompt_characters": 0,
                         "provider_request_ms": 0., "provider_first_content_ms": None, "model_decode_ms": None,
                         "cached": None}
                live[trace] = clock
                body, error, total, first, deltas, mismatch = request_case(client, args.mode, case, trace, clock)
                issues = grade(case, body)
                if error:
                    issues.append(error)
                if mismatch:
                    issues.append("Streamed text disagreed with final answer")
                rows.append({"id": case.id, "group": case.group, "tier": tier(case), "passed": not issues,
                             "issues": issues, "response": body, "total_ms": round(total, 3),
                             "first_visible_ms": None if first is None else round(first, 3),
                             "delta_events": len(deltas), "early_delta": bool(deltas and body and
                                 len(deltas[0]) < len(body["answer"]) and first is not None and total-first > 1),
                             **{k: round(v, 3) if isinstance(v, float) else v for k, v in clock.items()}})
                if not clock["provider_calls"]:
                    rows[-1]["provider_request_ms"] = None
                del live[trace]
                run["passes"][phase]["summary"] = summarize(rows)
                write_result(args.output, run)
                print(phase, case.id, "PASS" if not issues else "FAIL", round(total), "ms", flush=True)
    run.update(status="completed", finished_utc=stamp())
    write_result(args.output, run)


if __name__ == "__main__":
    main()
