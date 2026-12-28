"""The evaluation harness itself: the grader, the reference queries and the runner.

None of this calls the model. The live evaluation is run by hand with
`python -m evals.run` and is not part of CI.
"""

import pytest
from test_agent import FakeClient, response, text, tool_use

from evals.cases import CASES
from evals.grader import extract_numbers, first_mentioned, number_in_text
from evals.run import (
    build_report,
    cost_usd,
    count_attempts,
    expected_for,
    grade,
    load_results,
    pending,
    run_case,
    sample_source,
)


@pytest.fixture(scope="module")
def sample():
    source = sample_source()
    yield source
    source.close()


def test_numbers_are_read_in_the_forms_people_write():
    assert extract_numbers("Revenue was $1,341,230.50, up 16.8% on 2024.") == [1341230.50, 16.8, 2024]
    assert extract_numbers("about $1.34M, or 2.3 million units and 45K orders") == [1.34e6, 2.3e6, 45e3]
    # Handles and labels are not numbers; a unit that merely starts with m or k is not a scale.
    assert extract_numbers("df_1 shows Q4 took 5 minutes and 3 kg") == [5, 3]


def test_number_match_accepts_rounding_but_not_a_different_value():
    assert number_in_text("Apparel's return rate is 16.8%.", 16.77)
    assert number_in_text("Total revenue is about $1.34M.", 1_341_230.5)
    assert not number_in_text("Total revenue is about $1.4M.", 1_341_230.5)
    assert not number_in_text("The return rate is 19%.", 16.77)


def test_counts_must_match_exactly():
    assert number_in_text("There are 6,164 completed orders.", 6164, exact=True)
    assert not number_in_text("There are about 6,200 completed orders.", 6164, exact=True)
    assert not number_in_text("There are 6,165 completed orders.", 6164, exact=True)


def test_ranking_is_decided_by_the_first_candidate_named():
    categories = ["Electronics", "Home & Kitchen", "Apparel", "Books"]
    answer = "**Home and Kitchen** leads with $410K, ahead of Electronics and Apparel."
    assert first_mentioned(answer, categories) == "Home & Kitchen"
    assert first_mentioned("None of them stand out.", categories) is None
    # A name inside a longer word does not count.
    assert first_mentioned("Bookstores aside, Apparel wins.", categories) == "Apparel"


def test_case_ids_are_unique_and_kinds_are_known():
    ids = [case.id for case in CASES]
    assert len(ids) == len(set(ids)) and len(ids) >= 20
    assert {case.kind for case in CASES} == {"number", "rank"}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_reference_query_gives_a_usable_answer(case, sample):
    expected = expected_for(case, sample)
    if case.kind == "number":
        assert expected == expected and expected > 0  # a real, positive number
        if case.exact:
            assert expected == int(expected)
    else:
        assert len(expected) >= 2 and len(set(expected)) == len(expected)
        # The winner's own name passes; naming the runner-up first does not.
        assert grade(case, expected, f"{expected[0]} is the answer, ahead of {expected[1]}.")
        assert not grade(case, expected, f"{expected[1]} is the answer, ahead of {expected[0]}.")


def test_run_case_scores_a_scripted_agent():
    case = next(c for c in CASES if c.id == "completed_orders")
    source = sample_source()
    try:
        truth = int(expected_for(case, source))
    finally:
        source.close()

    def scripted(answer):
        return FakeClient(
            response(tool_use("t1", "run_sql", sql=case.sql, purpose="count"), stop_reason="tool_use"),
            response(text(answer)),
        )

    right = run_case(case, client=scripted(f"There are {truth:,} completed orders."))
    assert right["correct"] and right["tools"] == ["run_sql"] and right["steps"] == 2 and right["error"] is None
    assert right["usage"]["input_tokens"] == 20 and right["model"] == "claude-opus-5-5"
    wrong = run_case(case, client=scripted(f"There are {truth + 1:,} completed orders."))
    assert not wrong["correct"]


def test_only_api_failures_are_asked_again():
    cases = CASES[:4]
    done = {
        cases[0].id: {"stop_reason": "end_turn", "error": None},
        cases[1].id: {"stop_reason": "api_error", "error": "Could not reach the Anthropic API."},
        # The agent giving up is a real failure: it stays in the score and is not re-rolled.
        cases[2].id: {"stop_reason": "step_limit", "error": "Stopped after 15 steps without a final answer."},
    }
    assert [c.id for c in pending(cases, done)] == [cases[1].id, cases[3].id]


def test_results_file_keeps_the_latest_record_and_reports_it(tmp_path):
    def record(correct, error=None):
        return {
            "id": "completed_orders", "kind": "number", "correct": correct, "expected": 1.0, "answer": "",
            "steps": 2, "tools": ["run_sql", "run_sql", "create_chart"], "seconds": 12.3, "stop_reason": "end_turn",
            "error": error, "model": "claude-opus-5-5", "effort": "medium", "finished_at": "2026-01-05T10:00:00+00:00",
            "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0},
        }  # fmt: skip

    import json

    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(record(False, "boom")) + "\n" + json.dumps(record(True)) + "\n", encoding="utf-8")
    saved = load_results(path)
    assert list(saved) == ["completed_orders"] and saved["completed_orders"]["correct"]
    assert cost_usd(saved["completed_orders"]) == pytest.approx(4.00 + 2.00)
    assert cost_usd({"model": "something-else", "usage": {}}) is None

    report = build_report(list(saved.values()))
    assert "1 of 1 (100%)" in report and "run_sql x2, create_chart x1" in report and "$6.00 total" in report
    assert "earlier attempts" not in report
    # The file held two attempts at one question: the report says one was repeated.
    assert count_attempts(path) == 2
    assert "1 earlier attempts ended in an error" in build_report(list(saved.values()), count_attempts(path))
    assert "No results yet" in build_report([])
