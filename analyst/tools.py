"""The tools the model can call, and the code that runs them.

Each tool returns two things:

* ``content``   - short text for the model (never the full data).
* ``artifacts`` - the full outputs for the UI: SQL, code, DataFrame, chart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import plotly.express as px

from .datasource import DataSource, QueryError
from .sandbox import run_python
from .store import ResultStore, describe_frame

CHART_TYPES = ["bar", "line", "area", "scatter", "histogram", "box", "pie"]

# `strict: true` makes the API guarantee inputs match the schema exactly, so the
# executor does not have to defend against missing or misspelled fields.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQL SELECT against the connected data and store the result as a "
            "table handle (df_1, df_2, ...). Returns the handle, shape, column types and the first "
            "rows; the full result stays on the server for later tool calls. Do filtering, joins "
            "and aggregation here rather than pulling raw rows into Python."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A single SELECT statement in the connected dialect."},
                "purpose": {"type": "string", "description": "One short sentence: what this query finds out."},
            },
            "required": ["sql", "purpose"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_python",
        "description": (
            "Run Python for analysis SQL is awkward at: statistics, correlations, forecasting, "
            "reshaping, custom charts. Every stored handle is preloaded as a pandas DataFrame of the "
            "same name (df_1, ...), along with pd, np, px (plotly.express) and go "
            "(plotly.graph_objects). print() what you need to read. Assign a DataFrame to `result` to "
            "store it as a new handle. Assign a Plotly figure to `fig` to show a chart. Each call is a "
            "fresh process: variables do not carry over, only handles do. No network or file access is "
            "needed; matplotlib is not installed."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source to execute."},
                "purpose": {"type": "string", "description": "One short sentence: what this code works out."},
            },
            "required": ["code", "purpose"],
            "additionalProperties": False,
        },
    },
    {
        "name": "create_chart",
        "description": (
            "Draw a standard chart from a stored table handle. Use this for ordinary bar/line/scatter "
            "charts; use run_python with `fig` when you need something custom. The data should already "
            "be aggregated to what you want plotted."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "data": {"type": "string", "description": "Table handle to plot, for example df_2."},
                "chart_type": {"type": "string", "enum": CHART_TYPES},
                "x": {"type": "string", "description": "Column for the x axis (or the slice labels of a pie)."},
                "y": {
                    "type": "string",
                    "description": "Column for the y axis (or pie values). Empty string for a histogram of x.",
                },
                "color": {"type": "string", "description": "Column to split series by, or empty string for none."},
                "title": {"type": "string", "description": "Chart title stating the takeaway."},
            },
            "required": ["data", "chart_type", "x", "y", "color", "title"],
            "additionalProperties": False,
        },
    },
]


def tool_definitions(allow_python: bool = True) -> list[dict[str, Any]]:
    """The tools to offer the model. Without Python, the chart tool stops pointing at it."""
    if allow_python:
        return TOOLS
    tools = []
    for tool in TOOLS:
        if tool["name"] == "run_python":
            continue
        if tool["name"] == "create_chart":
            tool = {
                **tool,
                "description": (
                    "Draw a standard chart from a stored table handle. The data should already be "
                    "aggregated to what you want plotted."
                ),
            }
        tools.append(tool)
    return tools


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    artifacts: dict[str, Any] = field(default_factory=dict)


class ToolExecutor:
    def __init__(
        self, source: DataSource, store: ResultStore, python_timeout: int = 30, allow_python: bool = True
    ) -> None:
        self.source = source
        self.store = store
        self.python_timeout = python_timeout
        self.allow_python = allow_python

    def execute(self, name: str, args: dict[str, Any]) -> ToolOutcome:
        if name == "run_python" and not self.allow_python:
            # Not offered to the model in this mode; refuse even if it asks anyway.
            return ToolOutcome("run_python is not available here. Use run_sql and create_chart.", is_error=True)
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            return ToolOutcome(f"Unknown tool: {name}", is_error=True)
        if not isinstance(args, dict):
            return ToolOutcome("Tool input must be a JSON object.", is_error=True)
        try:
            return handler(**args)
        except TypeError as exc:  # wrong or missing arguments
            return ToolOutcome(f"Invalid arguments for {name}: {exc}", is_error=True)
        except Exception as exc:  # a tool must never crash the agent loop
            return ToolOutcome(f"{type(exc).__name__}: {exc}", is_error=True)

    # -- tools ---------------------------------------------------------------

    def _run_sql(self, sql: str, purpose: str = "") -> ToolOutcome:
        artifacts: dict[str, Any] = {"sql": sql, "purpose": purpose}
        try:
            result = self.source.run_sql(sql)
        except QueryError as exc:
            return ToolOutcome(f"SQL error: {exc}", is_error=True, artifacts=artifacts)
        handle = self.store.put(result.df)
        artifacts.update(handle=handle, df=result.df, truncated=result.truncated)
        return ToolOutcome(describe_frame(result.df, handle, result.truncated), artifacts=artifacts)

    def _run_python(self, code: str, purpose: str = "") -> ToolOutcome:
        artifacts: dict[str, Any] = {"code": code, "purpose": purpose}
        run = run_python(code, self.store.dir, timeout=self.python_timeout)
        artifacts.update(stdout=run.stdout, stderr=run.stderr)
        if not run.ok:
            return ToolOutcome(f"Python error:\n{run.stderr or run.stdout}", is_error=True, artifacts=artifacts)

        parts = [f"stdout:\n{run.stdout}" if run.stdout else "(no printed output)"]
        if run.result is not None:
            handle = self.store.put(run.result)
            artifacts.update(handle=handle, df=run.result)
            parts.append(describe_frame(run.result, handle))
        if run.figure_json:
            artifacts["figure"] = run.figure_json
            parts.append("Chart from `fig` is displayed to the user.")
        return ToolOutcome("\n\n".join(parts), artifacts=artifacts)

    def _create_chart(
        self, data: str, chart_type: str, x: str, y: str = "", color: str = "", title: str = ""
    ) -> ToolOutcome:
        try:
            df = self.store.get(data)
        except KeyError as exc:
            return ToolOutcome(str(exc.args[0]), is_error=True)
        if chart_type not in CHART_TYPES:
            return ToolOutcome(f"chart_type must be one of {CHART_TYPES}.", is_error=True)
        missing = [c for c in (x, y, color) if c and c not in df.columns]
        if missing:
            return ToolOutcome(f"Columns not in {data}: {missing}. Available: {list(df.columns)}.", is_error=True)
        if chart_type != "histogram" and not y:
            return ToolOutcome(f"A {chart_type} chart needs a y column.", is_error=True)

        fig = _build_figure(df, chart_type, x, y or None, color or None, title)
        return ToolOutcome(
            f"{chart_type} chart of {data} displayed to the user ({len(df):,} rows plotted).",
            artifacts={"figure": fig.to_json(), "purpose": title},
        )


def _build_figure(df: pd.DataFrame, chart_type: str, x: str, y: str | None, color: str | None, title: str):
    if chart_type == "pie":
        fig = px.pie(df, names=x, values=y, title=title)
    elif chart_type == "histogram":
        fig = px.histogram(df, x=x, y=y, color=color, title=title)
    else:
        fig = getattr(px, chart_type)(df, x=x, y=y, color=color, title=title)
    fig.update_layout(margin={"l": 40, "r": 20, "t": 60, "b": 40})
    return fig
