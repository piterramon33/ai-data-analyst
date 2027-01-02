"""Streamlit UI for the AI data analyst.

    uv run streamlit run app.py
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import plotly.io as pio
import streamlit as st
from dotenv import load_dotenv

from analyst.agent import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    EFFORT_LEVELS,
    AnalystAgent,
    DoneEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from analyst.datasource import DuckDBSource, QueryError, SQLAlchemySource, safe_identifier
from analyst.demo import DailyBudget, DemoSettings

load_dotenv()


def secrets_to_env() -> None:
    """Copy hosted secrets (Streamlit's secrets store) into the environment.

    The Anthropic client and the settings below read environment variables. A
    host that keeps secrets in st.secrets would otherwise leave them unseen.
    """
    try:
        items = {k: v for k, v in st.secrets.items() if k == "ANTHROPIC_API_KEY" or k.startswith("ANALYST_")}
    except Exception:  # no secrets file: the normal case on a developer machine
        return
    for key, value in items.items():
        os.environ.setdefault(key, str(value))


secrets_to_env()
# Public-demo lockdown: ANALYST_DEMO decides; unset, it is on only on Streamlit Community Cloud.
# The default is set in the environment before the settings are read, so it holds
# whichever version of analyst.demo the server still has in memory after a deploy.
if Path(__file__).resolve().as_posix().startswith("/mount/src/"):
    os.environ.setdefault("ANALYST_DEMO", "1")
DEMO = DemoSettings.from_env()

SAMPLE_DIR = Path(__file__).parent / "data" / "sample"
EXAMPLES = [
    "How has monthly revenue changed over time?",
    "Which product category has the highest return rate?",
    "Do Gold tier customers spend more per order than Bronze?",
    "Which sales channel is growing fastest?",
]
TOOL_LABELS = {"run_sql": "SQL", "run_python": "Python", "create_chart": "Chart"}

st.set_page_config(page_title="AI Data Analyst", page_icon=":bar_chart:", layout="wide")
state = st.session_state
state.setdefault("source", None)
state.setdefault("agent", None)
state.setdefault("turns", [])
state.setdefault("model", DEFAULT_MODEL)
state.setdefault("effort", DEFAULT_EFFORT)
state.setdefault("asked", 0)  # questions this browser session has asked (demo limit)


@st.cache_resource
def daily_budget() -> DailyBudget:
    """One counter shared by every visitor of this server process."""
    return DailyBudget(DEMO.daily_limit)


def load_sample() -> None:
    files = {p.stem: p for p in sorted(SAMPLE_DIR.glob("*.csv"))}
    set_source(DuckDBSource.from_files(files, label="Sample e-commerce data"))


def demo_refusal(question: str) -> str | None:
    """Why the public demo will not run this question, or None if it may run."""
    if len(question) > DEMO.max_question_chars:
        return f"Questions in this demo are limited to {DEMO.max_question_chars} characters."
    if state.asked >= DEMO.session_limit:
        return (
            f"This demo allows {DEMO.session_limit} questions per visit. "
            "Clone the repository to run it with your own key and data."
        )
    if not daily_budget().try_spend():
        return "The demo has used up today's question budget. Please come back tomorrow."
    state.asked += 1
    return None


# -- data source handling ----------------------------------------------------- #


def set_source(source) -> None:
    """Switch data source and start a fresh conversation."""
    reset_conversation()
    if state.source is not None:
        state.source.close()
    state.source = source


def reset_conversation() -> None:
    if state.agent is not None:
        state.agent.close()
    state.agent = None
    state.turns = []


def load_uploads(uploads) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="analyst_upload_"))
    try:
        files = {}
        for upload in uploads:
            path = tmp / Path(upload.name).name
            path.write_bytes(upload.getbuffer())
            files[safe_identifier(upload.name)] = path
        set_source(DuckDBSource.from_files(files, label=", ".join(u.name for u in uploads)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # data now lives in DuckDB memory


def sidebar() -> None:
    with st.sidebar:
        st.title("AI Data Analyst")
        st.caption("Ask questions about your data in plain English.")

        st.subheader("Data")
        if DEMO.enabled:
            # No uploads or database connections on a public server.
            kind = "Sample data"
            st.info("Public demo: sample data only. Clone the repository to use your own files or database.")
        else:
            kind = st.radio("Source", ["Sample data", "Upload files", "Database"], label_visibility="collapsed")
        try:
            if kind == "Sample data":
                st.caption("A synthetic online shop: customers, products, orders and order items.")
                if DEMO.enabled:
                    if state.source is None:
                        load_sample()
                elif st.button("Load sample data"):
                    load_sample()
            elif kind == "Upload files":
                uploads = st.file_uploader("CSV or Parquet", type=["csv", "parquet"], accept_multiple_files=True)
                if uploads and st.button("Load files"):
                    load_uploads(uploads)
            else:
                db_kind = st.selectbox("Type", ["SQLite file", "Connection URL"])
                if db_kind == "SQLite file":
                    target = st.text_input("Path to .db / .sqlite file")
                else:
                    target = st.text_input(
                        "SQLAlchemy URL",
                        type="password",
                        placeholder="postgresql+psycopg://user:pass@host/db",
                        help="Use a read-only database user. The driver for your database must be installed.",
                    )
                if target and st.button("Connect"):
                    connect = SQLAlchemySource.from_sqlite if db_kind == "SQLite file" else SQLAlchemySource.from_url
                    set_source(connect(target.strip()))
        except QueryError as exc:
            st.error(str(exc))

        if state.source is not None:
            st.success(f"Connected: {state.source.label}")
            for table in state.source.tables():
                rows = f"{table.row_count:,} rows" if table.row_count is not None else "rows unknown"
                with st.expander(f"{table.name} ({rows})"):
                    st.dataframe(
                        {"column": [c for c, _ in table.columns], "type": [t for _, t in table.columns]},
                        hide_index=True,
                    )

        st.subheader("Model")
        if DEMO.enabled:
            # Fixed, so a visitor cannot switch to a costlier model or effort level.
            st.caption(f"{state.model} at {state.effort} effort")
            left = min(DEMO.session_limit - state.asked, daily_budget().remaining())
            st.caption(f"Questions left in this visit: {max(0, left)}")
        else:
            model = st.text_input("Model ID", value=state.model)
            effort = st.select_slider("Effort", options=EFFORT_LEVELS, value=state.effort)
            if (model, effort) != (state.model, state.effort):
                state.model, state.effort = model, effort
                if state.agent is not None:
                    state.agent.model, state.agent.effort = model, effort
        if state.turns and st.button("New conversation"):
            reset_conversation()
            st.rerun()


# -- rendering ---------------------------------------------------------------- #


def safe_markdown(text: str) -> None:
    st.markdown(text.replace("$", "\\$"))  # stop Streamlit reading $...$ as LaTeX


def render_step(step: dict, key: str) -> None:
    art = step["artifacts"]
    st.markdown(f"**{TOOL_LABELS.get(step['name'], step['name'])}** - {art.get('purpose') or ''}")
    if "sql" in art:
        st.code(art["sql"], language="sql")
    if "code" in art:
        st.code(art["code"], language="python")
    if step["is_error"]:
        st.error(step["content"])
        return
    if art.get("stdout"):
        st.code(art["stdout"], language="text")
    if "df" in art:
        note = " (row limit reached)" if art.get("truncated") else ""
        st.caption(f"{art['handle']}: {len(art['df']):,} rows{note}")
        st.dataframe(art["df"], hide_index=True, key=f"{key}_df")


def render_turn(turn: dict, index: int) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn["answer"]:
            safe_markdown(turn["answer"])
        if turn["error"]:
            st.warning(turn["error"])
        figures = [s["artifacts"]["figure"] for s in turn["steps"] if "figure" in s["artifacts"]]
        for i, figure in enumerate(figures):
            st.plotly_chart(pio.from_json(figure), key=f"fig_{index}_{i}")
        if turn["steps"]:
            with st.expander(f"How this was worked out ({len(turn['steps'])} steps)"):
                for i, step in enumerate(turn["steps"]):
                    render_step(step, key=f"step_{index}_{i}")
        usage = turn["usage"]
        if usage:
            st.caption(
                f"{usage.get('input_tokens', 0) + usage.get('cache_read_input_tokens', 0):,} input tokens "
                f"({usage.get('cache_read_input_tokens', 0):,} from cache), "
                f"{usage.get('output_tokens', 0):,} output tokens"
            )


def run_turn(question: str) -> None:
    turn = {"question": question, "answer": "", "error": None, "steps": [], "usage": {}}
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.status("Thinking...", expanded=True) as status:
        try:
            if state.agent is None:
                if DEMO.enabled:
                    state.agent = AnalystAgent(
                        state.source,
                        model=state.model,
                        effort=state.effort,
                        max_steps=DEMO.max_steps,
                        allow_python=False,
                    )
                else:
                    state.agent = AnalystAgent(state.source, model=state.model, effort=state.effort)
            for event in state.agent.ask(question):
                if isinstance(event, ToolCallEvent):
                    label = TOOL_LABELS.get(event.name, event.name)
                    purpose = event.input.get("purpose") or event.input.get("title") or ""
                    status.update(label=f"{label}: {purpose}"[:120])
                    st.write(f"{label}: {purpose}")
                elif isinstance(event, ToolResultEvent):
                    outcome = event.outcome
                    turn["steps"].append(
                        {
                            "name": event.name,
                            "content": outcome.content,
                            "is_error": outcome.is_error,
                            "artifacts": outcome.artifacts,
                        }
                    )
                    if outcome.is_error:
                        st.write("That step failed; adjusting.")
                elif isinstance(event, DoneEvent):
                    turn.update(answer=event.answer, error=event.error, usage=event.usage)
        except Exception as exc:  # e.g. no credentials configured at all
            turn["error"] = f"{type(exc).__name__}: {exc}"
        status.update(label="Done", state="complete", expanded=False)
    state.turns.append(turn)
    st.rerun()


# -- page --------------------------------------------------------------------- #

sidebar()

if state.source is None:
    st.header("Ask your data anything")
    st.markdown(
        "Load the sample data, upload CSV files or connect a database from the sidebar. "
        "Then ask a question. The agent writes the SQL, runs Python analysis where it helps, "
        "draws charts, and shows every step it took."
    )
    st.stop()

if not DEMO.enabled:  # free-form SQL is an easy way to tie up a shared server
    with st.expander("Run SQL yourself"):
        manual_sql = st.text_area("SQL", placeholder="SELECT * FROM orders LIMIT 10", label_visibility="collapsed")
        if st.button("Run query") and manual_sql.strip():
            try:
                st.dataframe(state.source.run_sql(manual_sql, max_rows=1000).df, hide_index=True)
            except QueryError as exc:
                st.error(str(exc))

for i, turn in enumerate(state.turns):
    render_turn(turn, i)

question = st.chat_input("Ask a question about your data")
if not state.turns and not question:
    st.caption("Try one of these:")
    for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
        if col.button(example):
            question = example
if question:
    refusal = demo_refusal(question) if DEMO.enabled else None
    if refusal:
        st.warning(refusal)
    else:
        run_turn(question)
