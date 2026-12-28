"""Run the evaluation: ask the agent every question and score the answers.

    uv run python -m evals.run                # run what is not done yet, then report
    uv run python -m evals.run --report-only  # rebuild the report from saved results
    uv run python -m evals.run --only total_revenue gross_margin

This calls the real model, so it needs credentials and costs money. Each
question gets a fresh agent, so one answer cannot leak into the next. Results
are appended to a JSONL file as they finish; a rerun skips questions that
already have a result, so an interrupted run can be resumed. A question is
asked again only if its last attempt failed to reach the API, never because the
agent got it wrong or gave up.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from analyst.agent import AnalystAgent, DoneEvent, ToolCallEvent
from analyst.datasource import DuckDBSource

from .cases import CASES, Case
from .grader import first_mentioned, number_in_text

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "sample"
RESULTS = ROOT / "evals" / "results" / "results.jsonl"
REPORT = ROOT / "evals" / "RESULTS.md"

# US dollars per million tokens: input, output, cache read, cache write.
# Cache writes are assumed at 1.25x the input price. Costs are estimates.
PRICES = {"claude-opus-5-5": (4.00, 20.00, 0.20, 5.00)}


def sample_source() -> DuckDBSource:
    return DuckDBSource.from_files({p.stem: p for p in sorted(SAMPLE_DIR.glob("*.csv"))}, label="Sample data")


def expected_for(case: Case, source: DuckDBSource) -> Any:
    """The right answer, from the case's reference query: a number, or names ranked best first."""
    df = source.run_sql(case.sql).df
    if case.kind == "number":
        return float(df.iloc[0, 0])
    return [str(value) for value in df.iloc[:, 0]]


def grade(case: Case, expected: Any, answer: str) -> bool:
    if case.kind == "number":
        return number_in_text(answer, expected, exact=case.exact)
    return first_mentioned(answer, expected) == expected[0]


def run_case(case: Case, client: Any = None, **agent_options: Any) -> dict[str, Any]:
    """Ask one question with a fresh agent and return the graded record."""
    source = sample_source()
    agent = AnalystAgent(source, client=client, **agent_options)
    started = time.monotonic()
    tools: list[str] = []
    done = DoneEvent("", "error", 0, {}, "The agent produced no result.")
    try:
        expected = expected_for(case, source)
        for event in agent.ask(case.question):
            if isinstance(event, ToolCallEvent):
                tools.append(event.name)
            elif isinstance(event, DoneEvent):
                done = event
        return {
            "id": case.id,
            "kind": case.kind,
            "correct": done.error is None and grade(case, expected, done.answer),
            "expected": expected if case.kind == "number" else expected[0],
            "answer": done.answer,
            "steps": done.steps,
            "tools": tools,
            "usage": done.usage,
            "seconds": round(time.monotonic() - started, 1),
            "stop_reason": done.stop_reason,
            "error": done.error,
            "model": agent.model,
            "effort": agent.effort,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    finally:
        agent.close()
        source.close()


def load_results(path: Path) -> dict[str, dict[str, Any]]:
    """Saved records by case id. A later line for the same id replaces an earlier one."""
    records: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record
    return records


def pending(cases: list[Case], done: dict[str, dict[str, Any]]) -> list[Case]:
    """Cases still to run: those with no result, or whose last attempt never reached the model.

    Only API failures (no connection, rate limit, bad credentials) are asked
    again. A step limit, a refusal or a truncated answer is the agent failing
    the question, and repeating those until one passes would inflate the score.
    """
    return [c for c in cases if c.id not in done or done[c.id]["stop_reason"] == "api_error"]


def cost_usd(record: dict[str, Any]) -> float | None:
    prices = PRICES.get(record.get("model", ""))
    if prices is None:
        return None
    usage = record.get("usage", {})
    tokens = (
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        usage.get("cache_read_input_tokens", 0),
        usage.get("cache_creation_input_tokens", 0),
    )
    return sum(count * price for count, price in zip(tokens, prices, strict=True)) / 1e6


def count_attempts(path: Path) -> int:
    """How many runs the results file holds, counting repeated attempts at the same question."""
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def build_report(records: list[dict[str, Any]], attempts: int | None = None) -> str:
    """Markdown summary and per-question table for the saved records."""
    if not records:
        return "# Evaluation results\n\nNo results yet. Run `uv run python -m evals.run`.\n"
    total, correct = len(records), sum(r["correct"] for r in records)
    errors = sum(r["error"] is not None for r in records)
    costs = [cost_usd(r) for r in records]
    known_costs = [c for c in costs if c is not None]
    tokens_in = sum(
        r["usage"].get(k, 0)
        for r in records
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    )
    tokens_out = sum(r["usage"].get("output_tokens", 0) for r in records)
    first = records[0]
    days = sorted({r["finished_at"][:10] for r in records})
    lines = [
        "# Evaluation results",
        "",
        f"Model `{first['model']}` at `{first['effort']}` effort, run on {' and '.join(days)}. "
        "One run per question, graded by `evals/grader.py`. Generated by `python -m evals.run`.",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Questions answered correctly | {correct} of {total} ({100 * correct / total:.0f}%) |",
        f"| Runs that ended in an error | {errors} |",
        f"| Model calls per question (average) | {sum(r['steps'] for r in records) / total:.1f} |",
        f"| Tool calls per question (average) | {sum(len(r['tools']) for r in records) / total:.1f} |",
        f"| Time per question (average) | {sum(r['seconds'] for r in records) / total:.0f} s |",
        f"| Tokens, all questions | {tokens_in:,} input, {tokens_out:,} output |",
    ]
    if known_costs:
        total_cost = sum(known_costs)
        lines.append(f"| Estimated cost | ${total_cost:.2f} total, ${total_cost / len(known_costs):.3f} per question |")
    lines += [
        "",
        "| Question | Kind | Result | Model calls | Tools used | Time | Est. cost |",
        "|---|---|---|---|---|---|---|",
    ]
    for record, cost in zip(records, costs, strict=True):
        result = "error" if record["error"] else ("correct" if record["correct"] else "wrong")
        tools = ", ".join(f"{name} x{record['tools'].count(name)}" for name in dict.fromkeys(record["tools"])) or "none"
        price = f"${cost:.3f}" if cost is not None else "n/a"
        lines.append(
            f"| `{record['id']}` | {record['kind']} | {result} | {record['steps']} | {tools} "
            f"| {record['seconds']:.0f} s | {price} |"
        )
    retried = (attempts or total) - total
    if retried > 0:
        lines += [
            "",
            f"{retried} earlier attempts ended in an error, such as a dropped connection, and were asked "
            "again with the question unchanged. The table shows the latest attempt at each question; "
            "every attempt is kept in `evals/results/results.jsonl`.",
        ]
    lines += [
        "",
        "Time includes this machine's own overhead for starting the Python tool, so it says "
        "more about the machine than about the model. Cost uses list prices and counts cache "
        "writes at 1.25x the input price.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the analyst agent on questions with known answers.")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these case ids")
    parser.add_argument("--workers", type=int, default=3, help="questions to run at the same time")
    parser.add_argument("--results", type=Path, default=RESULTS, help="JSONL file to append results to")
    parser.add_argument("--report", type=Path, default=REPORT, help="Markdown report to write")
    parser.add_argument("--report-only", action="store_true", help="do not call the model; rebuild the report")
    parser.add_argument("--model", help="model ID (default: the agent's default)")
    parser.add_argument("--effort", help="effort level (default: the agent's default)")
    args = parser.parse_args()
    load_dotenv()

    cases = [c for c in CASES if not args.only or c.id in args.only]
    done = load_results(args.results)
    todo = pending(cases, done)

    if todo and not args.report_only:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        lock = threading.Lock()
        options = {k: v for k, v in (("model", args.model), ("effort", args.effort)) if v}

        def work(case: Case) -> None:
            try:
                record = run_case(case, **options)
            except Exception as exc:  # keep the other questions going
                print(f"{case.id}: crashed: {type(exc).__name__}: {exc}", flush=True)
                return
            with lock:
                with open(args.results, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                status = "error" if record["error"] else ("correct" if record["correct"] else "WRONG")
                print(f"{case.id}: {status} ({record['steps']} model calls, {record['seconds']:.0f} s)", flush=True)

        print(f"Running {len(todo)} of {len(cases)} questions ({len(cases) - len(todo)} already done)", flush=True)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            list(pool.map(work, todo))

    saved = load_results(args.results)
    records = [saved[c.id] for c in CASES if c.id in saved]
    args.report.write_text(build_report(records, count_attempts(args.results)), encoding="utf-8")
    correct = sum(r["correct"] for r in records)
    print(f"{correct} of {len(records)} correct. Report: {args.report}", flush=True)


if __name__ == "__main__":
    main()
