"""Run the fixed book QA set through an already-running POST /ask service."""

import argparse
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, request

from .questions import CASES, Case, Source

# Printed labels in PDF order for the supplied edition. Page one of the file is the unnumbered title.
PRINTED_PAGES = (None, "ii", "iii", "iv", *range(1, 45))


def load_book50() -> tuple[Case, ...]:
    """Load the frozen independent test set without importing application code."""
    records = json.loads(Path(__file__).with_name("book50.json").read_text(encoding="utf-8"))
    return tuple(Case(id=r["id"], group=r["group"], question=r["question"], expected=r["expected"],
                      sources=tuple(Source(**source) for source in r["sources"]),
                      checks=tuple(r["checks"]), forbidden=tuple(r["forbidden"]),
                      review=r["review"]) for r in records)


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    value = value.translate(str.maketrans({"’": "'", "−": "-", "–": "-", "‑": "-", "—": "-"}))
    # Discard quotation marks around terms, preserving apostrophes within words.
    value = re.sub(r'["“”]', " ", value)
    value = re.sub(r"(?<!\w)[‘']([^'‘’]+)'(?!\w)", r"\1", value)
    return " ".join(value.split())


def source_is_valid(source: object) -> bool:
    if not isinstance(source, dict):
        return False
    pdf_page = source.get("pdf_page")
    kind = source.get("type")
    label = source.get("label")
    if not isinstance(source.get("section"), str) or not source["section"].strip():
        return False
    if type(pdf_page) is not int or not 1 <= pdf_page <= len(PRINTED_PAGES) or "page" not in source:
        return False
    printed = PRINTED_PAGES[pdf_page - 1]
    if type(source["page"]) is not type(printed) or source["page"] != printed:
        return False
    if kind == "table" or kind == "figure":
        return isinstance(label, str) and bool(
            re.fullmatch(rf"{kind} (?:[A-Z]|\d+)\.\d+\.\d+", label, flags=re.IGNORECASE)
        )
    return kind in ("formula", "text") and label == ""


def source_matches(candidate: dict, expected: Source) -> bool:
    return (
        candidate["page"] == expected.page
        and candidate["type"] == expected.type
        and normalize(candidate["section"]) == normalize(expected.section)
        and normalize(candidate["label"]) == normalize(expected.label)
    )


def grade(case: Case, response: object) -> list[str]:
    issues = []
    if not isinstance(response, dict):
        return ["response body must be a JSON object"]
    answer = response.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        issues.append("answer is missing or empty")
    else:
        text = normalize(answer)
        for pattern in case.checks:
            if not re.search(pattern, text):
                issues.append(f"missing answer criterion: {pattern}")
        for pattern in case.forbidden:
            if re.search(pattern, text):
                issues.append(f"contradictory answer criterion: {pattern}")
    sources = response.get("sources")
    if not isinstance(sources, list):
        issues.append("sources must be a list")
    elif not all(source_is_valid(source) for source in sources):
        issues.append("invalid source section, printed page, PDF page, type or label")
    elif case.sources:
        if not any(source_matches(s, gold) for s in sources for gold in case.sources):
            issues.append("missing expected primary citation")
    elif sources:
        issues.append("unanswerable question requires an empty sources list")
    return issues


def query(endpoint: str, case: Case, timeout: float) -> tuple[int | None, object, list[str]]:
    data = json.dumps({"question": case.question}, ensure_ascii=False).encode("utf-8")
    req = request.Request(endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as http:
            status, raw = http.status, http.read()
    except error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (error.URLError, TimeoutError, OSError) as exc:
        return None, None, [f"HTTP request failed: {exc}"]
    text = raw.decode("utf-8", errors="replace")
    try:
        body = json.loads(text)
    except ValueError:
        return status, text, [f"HTTP {status}: response is not valid JSON"]
    if status != 200:
        return status, body, [f"expected HTTP 200, got {status}"]
    return status, body, grade(case, body)


def summarize(rows: list[dict]) -> dict:
    totals = Counter(row["group"] for row in rows)
    passed = Counter(row["group"] for row in rows if row["passed"])
    latency = [row["latency_ms"] for row in rows]
    return {
        "passed": sum(passed.values()),
        "total": len(rows),
        "groups": {g: {"passed": passed[g], "total": totals[g]} for g in sorted(totals)},
        "median_latency_ms": round(statistics.median(latency), 2) if latency else None,
        "max_latency_ms": max(latency, default=None),
    }


def write_result(path: Path, run: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp_path.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp_path.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL of the running FastAPI service.")
    parser.add_argument("--output", type=Path, default=Path("eval-run.json"), help="Path for JSON results.")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds per question.")
    parser.add_argument("--suite", choices=("original25", "book50"), default="original25",
                        help="Choose the original 25 questions (default) or the frozen 50-question audit.")
    parser.add_argument("--group", help="Evaluate a single group in the selected suite.")
    parser.add_argument("--case", help="Evaluate a single question by ID in the selected suite.")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    suite = CASES if args.suite == "original25" else load_book50()
    cases = [c for c in suite if (not args.group or c.group == args.group) and (not args.case or c.id == args.case)]
    if not cases:
        parser.error("no case matches the chosen group and ID")

    endpoint = args.base_url.rstrip("/") + "/ask"
    rows = []
    run = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "suite": args.suite,
        "cases_selected": len(cases),
        "status": "running",
        "scoring": (
            "Automated answer and citation checks. Each required regex must match, all source objects must "
            "be valid, and at least one must match an accepted reference. Absent answers require refusal and "
            "an empty list. Wording can cause false negatives; contradictions, extra claims and irrelevant "
            "additional citations require human review. Latency is end-to-end and includes failures."
        ),
        "cases": rows,
    }
    for case in cases:
        start = time.perf_counter()
        status, body, issues = query(endpoint, case, args.timeout)
        elapsed = round(1000 * (time.perf_counter() - start), 2)
        rows.append({
            "id": case.id, "group": case.group, "question": case.question, "expected": case.expected,
            "accepted_sources": [asdict(s) for s in case.sources], "status_code": status,
            "response": body, "latency_ms": elapsed, "passed": not issues,
            "issues": issues, "review_note": case.review,
        })
        run["summary"] = summarize(rows)
        if len(rows) == len(cases):
            run.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
        write_result(args.output, run)
        print(f"{case.id:10s} {'FAIL' if issues else 'PASS'}  {elapsed:9.2f} ms", flush=True)
    print(json.dumps(run["summary"], ensure_ascii=False, indent=2))
    print(f"Saved {args.output}")
    return int(any(not row["passed"] for row in rows))


if __name__ == "__main__":
    sys.exit(main())
