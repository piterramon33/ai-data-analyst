"""The public-demo lockdown: no code execution, fixed settings, usage caps."""

from datetime import date
from pathlib import Path

import pytest
from test_agent import FakeClient, response, text, tool_use

from analyst.agent import AnalystAgent, ToolResultEvent
from analyst.demo import DailyBudget, DemoSettings, demo_enabled
from analyst.prompts import build_system
from analyst.store import ResultStore
from analyst.tools import ToolExecutor, tool_definitions

APP = str(Path(__file__).parent.parent / "app.py")


def test_public_host_is_locked_unless_told_otherwise(monkeypatch):
    hosted = "/mount/src/ai-data-analyst/app.py"
    monkeypatch.delenv("ANALYST_DEMO", raising=False)
    assert demo_enabled(hosted)  # a deployment that forgot the setting is locked
    assert not demo_enabled("/home/me/ai-data-analyst/app.py")
    assert not demo_enabled(r"C:\code\ai-data-analyst\app.py")
    assert not demo_enabled()
    monkeypatch.setenv("ANALYST_DEMO", "0")
    assert not demo_enabled(hosted)
    assert not DemoSettings.from_env(hosted).enabled
    monkeypatch.setenv("ANALYST_DEMO", "1")
    assert demo_enabled("/home/me/ai-data-analyst/app.py")


def test_python_tool_is_not_offered_without_python():
    names = [t["name"] for t in tool_definitions(allow_python=False)]
    assert names == ["run_sql", "create_chart"]
    assert all("run_python" not in t["description"] for t in tool_definitions(allow_python=False))
    assert len(tool_definitions()) == 3  # the default is unchanged


def test_prompt_does_not_mention_python_without_python():
    locked = build_system("schema", allow_python=False)[0]["text"]
    assert "run_python" not in locked and "Python" not in locked
    assert "run_python" in build_system("schema")[0]["text"]


def test_executor_refuses_python_even_if_asked(source):
    store = ResultStore()
    try:
        executor = ToolExecutor(source, store, allow_python=False)
        outcome = executor.execute("run_python", {"code": "print(1)", "purpose": "x"})
        assert outcome.is_error and "not available" in outcome.content
        assert not executor.execute("run_sql", {"sql": "SELECT 1 AS x", "purpose": "x"}).is_error
    finally:
        store.close()


def test_agent_without_python_never_runs_code(source):
    client = FakeClient(
        response(tool_use("t1", "run_python", code="open('x','w')", purpose="x"), stop_reason="tool_use"),
        response(text("done")),
    )
    agent = AnalystAgent(source, client=client, allow_python=False)
    try:
        events = list(agent.ask("q"))
    finally:
        agent.close()
    assert {t["name"] for t in client.requests[0]["tools"]} == {"run_sql", "create_chart"}
    assert "run_python" not in client.requests[0]["system"][0]["text"]
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert result.outcome.is_error


def test_daily_budget_stops_at_the_limit_and_resets_next_day():
    budget = DailyBudget(2)
    monday, tuesday = date(2026, 1, 5), date(2026, 1, 6)
    assert budget.try_spend(monday) and budget.try_spend(monday)
    assert not budget.try_spend(monday)
    assert budget.remaining(monday) == 0
    assert budget.remaining(tuesday) == 2 and budget.try_spend(tuesday)


def test_demo_settings_default_to_off(monkeypatch):
    monkeypatch.delenv("ANALYST_DEMO", raising=False)
    assert not DemoSettings.from_env().enabled
    monkeypatch.setenv("ANALYST_DEMO", "1")
    monkeypatch.setenv("ANALYST_DEMO_DAILY_LIMIT", "7")
    monkeypatch.setenv("ANALYST_DEMO_SESSION_LIMIT", "not a number")
    settings = DemoSettings.from_env()
    assert settings.enabled and settings.daily_limit == 7 and settings.session_limit == 5


@pytest.fixture
def demo_app(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ANALYST_DEMO", "1")
    monkeypatch.setenv("ANALYST_DEMO_MAX_QUESTION_CHARS", "40")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception
    return app


def test_demo_app_hides_everything_a_visitor_could_abuse(demo_app):
    app = demo_app
    # Sample data is loaded without a click; nothing lets a visitor pick another source.
    assert app.session_state.source is not None
    assert len(app.sidebar.radio) == 0
    assert len(app.sidebar.text_input) == 0  # no model box, no database path or URL
    assert len(app.sidebar.select_slider) == 0  # no effort slider
    assert len(app.text_area) == 0  # no free-form SQL console


def test_demo_app_refuses_overlong_questions_before_calling_the_model(demo_app):
    app = demo_app
    app.chat_input[0].set_value("x" * 41).run()
    assert not app.exception
    assert any("limited to 40 characters" in w.value for w in app.warning)
    assert app.session_state.turns == [] and app.session_state.asked == 0
