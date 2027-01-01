# AI Data Analyst

Ask questions about your data in plain English. An AI agent writes the SQL, runs
Python analysis, draws the charts, and shows every step it took.

Upload CSV files or connect a database, then ask things like *"Which product
category has the highest return rate?"* or *"Is revenue growing faster on
weekends?"*

**[Try the live demo](https://ai-data-analyst-zwvrn7zbtppk47yy5fqyr7.streamlit.app/)**: sample data only, a few questions per visit.

![The app answering "Which product category has the highest return rate?": it runs SQL, writes the answer, draws a bar chart and shows the queries it used](docs/demo.gif)

## Example run

A real run against the bundled sample data (`python -m analyst.cli "..."`), lightly trimmed:

> **Which product category brings in the most revenue, and how has monthly revenue trended? Show a chart.**

The agent took seven steps on its own. It first checked what the data means, then computed, then charted:

| Step | Tool | What it did |
|---|---|---|
| 1 | `run_sql` | Counted orders by status and found the date range |
| 2 | `run_sql` | Inspected discount, returned and price columns |
| 3 | `run_sql` | Revenue by category for completed orders, net of discounts and returns |
| 4 | `run_sql` | Monthly net revenue |
| 5 | `run_python` | Yearly totals, year-over-year growth and category shares with pandas |
| 6 | `create_chart` | Line chart of the monthly trend |
| 7 | `create_chart` | Bar chart of revenue by category |

One of the queries it wrote:

```sql
SELECT COALESCE(p.category,'(unmatched)') category,
 SUM(oi.quantity*oi.unit_price*(1-oi.discount)) gross_rev,
 SUM(CASE WHEN oi.returned=0 THEN oi.quantity*oi.unit_price*(1-oi.discount) ELSE 0 END) net_rev,
 COUNT(*) items
FROM order_items oi JOIN orders o USING(order_id) LEFT JOIN products p USING(product_id)
WHERE o.status='completed' GROUP BY 1 ORDER BY net_rev DESC
```

And the start of its answer:

> Electronics brings in the most revenue by a wide margin: about **$1.34M in net revenue, roughly 59% of the total**. Sports is next at $393K (17%), then Home & Kitchen at $260K (11%) [...]
>
> **Year over year:** net revenue rose from about **$795K in 2024 to $1.48M in 2025**, up 86%. November and December are by far the biggest months in both years. [...]
>
> **How I counted revenue:** quantity × unit price × (1 − discount), **completed** orders only (leaving out 391 cancelled and 131 pending), **excluding returned items**.

The same thing in the web UI, answering one of the built-in example questions:

![The Streamlit app answering "How has monthly revenue changed over time?" with a written answer and a line chart](docs/demo.png)

## What it demonstrates

| Skill | Where to look |
|---|---|
| **AI agents** - a hand-written agent loop that plans, acts, reads results and retries | [`analyst/agent.py`](analyst/agent.py) |
| **Tool calling** - three strict-schema tools the model chooses between | [`analyst/tools.py`](analyst/tools.py) |
| **Code execution** - model-written Python run in an isolated subprocess | [`analyst/sandbox.py`](analyst/sandbox.py) |
| **Data analysis** - SQL over DuckDB / SQLite / Postgres, pandas, Plotly | [`analyst/datasource.py`](analyst/datasource.py) |
| **Testing an LLM app without an LLM** - the loop is driven by a scripted fake client | [`tests/test_agent.py`](tests/test_agent.py) |
| **Evaluating an agent** - 25 questions with known answers, graded without a model | [`evals/`](evals/) |

## How it works

```mermaid
flowchart LR
    U[User question] --> A[Agent loop]
    A -->|schema + question + history| C[Claude]
    C -->|tool calls| A
    A --> S[run_sql]
    A --> P[run_python]
    A --> G[create_chart]
    S --> D[(DuckDB / SQLite / Postgres<br/>read-only)]
    P --> X[Subprocess<br/>pandas + plotly]
    S & P --> R[(Result store<br/>df_1, df_2, ...)]
    R -->|shape + first rows only| A
    A -->|answer, SQL, tables, charts| UI[Streamlit UI]
```

1. The table schema goes into the system prompt. The question goes to Claude with three tool definitions.
2. Claude replies with tool calls. The loop runs them and sends the results back.
3. This repeats until Claude writes a final answer (or a step limit is reached).

### Design decisions

- **Results by reference.** A query result is stored server-side under a handle
  (`df_1`). The model only sees the shape, column types and first 20 rows, so a
  50,000-row result costs the same tokens as a 20-row one. Later tool calls pass
  the handle, and Python code gets the full DataFrame.
- **Errors are information.** A failed query or a Python traceback goes back to
  the model as an error result, and it fixes its own mistake on the next step.
- **Read-only by construction, not by prompt.** DuckDB gets external file access
  disabled and its configuration locked after loading; SQLite is opened with
  `mode=ro`; every statement is checked to be a single `SELECT`.
- **Generated code never sees secrets.** The Python subprocess runs with API keys
  and database URLs stripped from its environment, in a temp directory, with a
  timeout.
- **Append-only history and a stable prompt prefix**, so prompt caching works
  across the steps of one question.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and access to the Claude API.

```bash
git clone <your-repo-url>
cd ai-data-analyst
uv sync
```

Credentials, either of:

```bash
ant auth login                      # browser sign-in to the Claude Console
# or
cp .env.example .env                # then put your ANTHROPIC_API_KEY in .env
```

Run the app:

```bash
uv run streamlit run app.py
```

Click **Load sample data** in the sidebar and try one of the suggested questions.

From the terminal instead:

```bash
uv run python -m analyst.cli "Which sales channel is growing fastest?"
uv run python -m analyst.cli --csv my_data.csv "Summarize this dataset"
uv run python -m analyst.cli --sqlite shop.db "Top 5 customers by spend" --save-charts charts
```

## Data sources

| Source | How | Notes |
|---|---|---|
| CSV / Parquet | Upload in the sidebar | Loaded into in-memory DuckDB; one table per file |
| SQLite | Path to the file | Opened read-only |
| Postgres, MySQL, ... | SQLAlchemy URL | Install the driver (`uv add "psycopg[binary]"`) and use a read-only database user |

The sample data is a synthetic online shop (customers, products, orders, order
items) generated by [`scripts/make_sample_data.py`](scripts/make_sample_data.py).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | - | API key, if you are not using `ant auth login` |
| `ANALYST_MODEL` | `claude-opus-5-5` | Model ID |
| `ANALYST_EFFORT` | `medium` | `low` to `max`: how hard the model works per step |
| `ANALYST_FALLBACKS` | `on` | If a safety classifier declines a request, let the API retry it on a fallback model. Set `off` to disable |

## Public demo

Hosting this app for strangers means they spend your API key on your server.
Setting `ANALYST_DEMO=1` locks the app down for that:

- **Sample data only.** No uploads, no database paths or URLs.
- **No Python tool.** Generated code would run on the host next to its secrets,
  so `run_python` is not offered to the model and is refused if requested. The
  agent still writes SQL and draws charts.
- **Fixed model and effort**, and no free-form SQL console.
- **Usage caps** per question, per visit and per day:

| Variable | Default | Meaning |
|---|---|---|
| `ANALYST_DEMO_DAILY_LIMIT` | `40` | Questions per day, all visitors together |
| `ANALYST_DEMO_SESSION_LIMIT` | `5` | Questions per visit |
| `ANALYST_DEMO_MAX_QUESTION_CHARS` | `300` | Longest question accepted |
| `ANALYST_DEMO_MAX_STEPS` | `8` | Tool calls the agent may make per question |

The caps slow abuse down, but the daily counter lives in memory and resets when
the app restarts. **The real spend limit is the one you set on the API key:**
create a separate key in its own Claude Console workspace, give that workspace
a monthly spend limit, and use that key only for the demo.

To deploy on [Streamlit Community Cloud](https://share.streamlit.io): create an
app from this repository with `app.py` as the entry point, pick Python 3.12
under *Advanced settings*, and paste this into *Secrets*:

```toml
ANTHROPIC_API_KEY = "your-demo-only-key"
ANALYST_DEMO = "1"
```

Dependencies install from `uv.lock` automatically.

On Streamlit Community Cloud the lockdown also turns itself on when
`ANALYST_DEMO` is missing, so a deployment that skipped the secrets is locked
instead of open. The app recognises that host by the folder it runs from, which
is a convention and not a guarantee: on any other host, set `ANALYST_DEMO=1`
yourself. `ANALYST_DEMO=0` turns the lockdown off.

## Evaluation

Tests show the loop works. They do not show the agent gets the right answer, so
there is a separate evaluation: 25 questions about the sample data, each with a
known answer.

| Measure | Result |
|---|---|
| Questions answered correctly | 25 of 25 |
| Model calls per question (average) | 3.0 |
| Estimated cost per question | $0.03 ($0.80 for all 25) |

Model `claude-opus-5-5` at `medium` effort, one run per question. Per-question
results are in [`evals/RESULTS.md`](evals/RESULTS.md).

How it works:

- **The right answers come from the data.** Each question carries a reference
  SQL query, run against `data/sample` when the evaluation starts. No expected
  value is typed in by hand.
- **Each question pins its definitions**, such as which orders count and what
  revenue means. Otherwise a case would measure which reading of an ambiguous
  question the model picked.
- **Grading uses no model.** A numeric answer must state the expected number,
  exactly for counts and within 1% otherwise. A ranking answer must name the
  right item before any other candidate.

What the score does not tell you:

- The questions are well specified and the dataset is small and clean. Vague
  questions and messy data are harder, and this does not measure them.
- It is one run per question, so it says nothing about run-to-run variation.
- The grader is simple: a number can match by coincidence. All 25 answers in
  this run were also read against the expected values, and none was such a case.
- 13 attempts failed on a dropped connection and were asked again with the
  question unchanged. No question was reworded after seeing a result.

```bash
uv run python -m evals.run   # calls the model: needs credentials, costs money
```

## Tests

```bash
uv run pytest
```

The tests need no API key. They cover the SQL guard rails, the Python runner,
each tool, the agent loop (tool results matched by id, parallel calls,
errors, step limit, refusals, truncated responses), the public-demo lockdown,
and the evaluation harness (the grader and every reference query).

## Limits you should know about

- **The Python runner is process isolation, not a security sandbox.** Generated
  code runs as your user and could read files or use the network. That is fine
  on your own machine with your own data. To expose this to other people, run
  the subprocess in a container or microVM.
- **The SQL check for external databases is a guard rail.** The real protection
  is connecting with a database user that only has `SELECT` rights.
- Query results are capped at 50,000 rows; the agent is told to aggregate in SQL.
- Your data's schema and the first rows of each result are sent to the model.
  Do not connect data you may not share with an API provider.

## Project layout

```
app.py                  Streamlit UI
analyst/
  agent.py              The agent loop and its events
  tools.py              Tool schemas and executors
  datasource.py         DuckDB and SQLAlchemy backends, read-only checks
  sandbox.py            Subprocess runner for generated Python
  _runner.py            Entry point inside the subprocess
  store.py              Result handles (df_1, df_2, ...)
  prompts.py            System prompt
  cli.py                Terminal interface
evals/
  cases.py              The questions and the SQL that defines each right answer
  grader.py             Checks an answer against the expected value
  run.py                Runs the evaluation and writes RESULTS.md
scripts/make_sample_data.py
data/sample/            Synthetic CSVs
tests/
```

## License

MIT. See [LICENSE](LICENSE).
