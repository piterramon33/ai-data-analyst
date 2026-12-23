import json

import pytest

from analyst.sandbox import run_python
from analyst.store import ResultStore
from analyst.tools import TOOLS, ToolExecutor


@pytest.fixture
def executor(source):
    store = ResultStore()
    # Generous on purpose: a busy CI runner can take a while on the first plotly call.
    yield ToolExecutor(source, store, python_timeout=300)
    store.close()


def test_tool_schemas_are_strict():
    for tool in TOOLS:
        schema = tool["input_schema"]
        assert tool["strict"] is True
        assert schema["additionalProperties"] is False
        assert sorted(schema["required"]) == sorted(schema["properties"])


def test_run_sql_stores_handle_and_previews(executor):
    out = executor.execute("run_sql", {"sql": "SELECT * FROM sales ORDER BY amount", "purpose": "look"})
    assert not out.is_error
    assert out.artifacts["handle"] == "df_1"
    assert len(out.artifacts["df"]) == 5
    assert "Stored as df_1: 5 rows x 3 columns" in out.content
    assert "South,80" in out.content


def test_long_text_cells_are_clipped_in_the_model_preview(executor):
    out = executor.execute("run_sql", {"sql": "SELECT repeat('x', 500) AS note, 1 AS n", "purpose": "x"})
    assert len(out.artifacts["df"]["note"][0]) == 500  # the user still gets the full value
    assert "x" * 80 + "..." in out.content
    assert "x" * 81 not in out.content


def test_run_sql_error_goes_back_to_the_model(executor):
    out = executor.execute("run_sql", {"sql": "SELECT nope FROM sales", "purpose": "x"})
    assert out.is_error
    assert "nope" in out.content
    assert out.artifacts["sql"] == "SELECT nope FROM sales"


def test_run_python_sees_handles_and_returns_result_and_figure(executor):
    executor.execute("run_sql", {"sql": "SELECT region, amount FROM sales", "purpose": "x"})
    code = (
        "result = df_1.groupby('region', as_index=False)['amount'].sum()\n"
        "print('total', int(df_1['amount'].sum()))\n"
        "fig = px.bar(result, x='region', y='amount')\n"
    )
    out = executor.execute("run_python", {"code": code, "purpose": "aggregate"})
    assert not out.is_error, out.content
    assert "total 650" in out.content
    assert out.artifacts["handle"] == "df_2"
    assert set(out.artifacts["df"]["region"]) == {"North", "South", "East"}
    assert json.loads(out.artifacts["figure"])["data"][0]["type"] == "bar"


def test_run_python_reports_traceback(executor):
    out = executor.execute("run_python", {"code": "x = 1 / 0", "purpose": "x"})
    assert out.is_error
    assert "ZeroDivisionError" in out.content


def test_run_python_times_out(tmp_path):
    run = run_python("while True: pass", tmp_path, timeout=3)
    assert not run.ok
    assert "Timed out" in run.stderr


def test_run_python_does_not_see_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/db")
    run = run_python(
        "import os\nprint(os.environ.get('ANTHROPIC_API_KEY'), os.environ.get('DATABASE_URL'))", tmp_path, timeout=60
    )
    assert run.ok, run.stderr
    assert run.stdout == "None None"


def test_create_chart(executor):
    executor.execute("run_sql", {"sql": "SELECT region, sum(amount) AS total FROM sales GROUP BY 1", "purpose": "x"})
    args = {"data": "df_1", "chart_type": "bar", "x": "region", "y": "total", "color": "", "title": "Sales"}
    out = executor.execute("create_chart", args)
    assert not out.is_error, out.content
    assert json.loads(out.artifacts["figure"])["layout"]["title"]["text"] == "Sales"


@pytest.mark.parametrize(
    "override, expected",
    [({"data": "df_9"}, "Unknown data handle"), ({"y": "missing"}, "Columns not in df_1"), ({"y": ""}, "needs a y")],
)
def test_create_chart_errors(executor, override, expected):
    executor.execute("run_sql", {"sql": "SELECT region, amount FROM sales", "purpose": "x"})
    args = {"data": "df_1", "chart_type": "bar", "x": "region", "y": "amount", "color": "", "title": "t"}
    out = executor.execute("create_chart", {**args, **override})
    assert out.is_error
    assert expected in out.content


def test_unknown_tool_and_bad_arguments(executor):
    assert executor.execute("drop_database", {}).is_error
    assert executor.execute("run_sql", {"query": "SELECT 1"}).is_error
