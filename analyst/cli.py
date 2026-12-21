"""Ask one question from the terminal.

    uv run python -m analyst.cli "Which category has the highest return rate?"
    uv run python -m analyst.cli --csv sales.csv "What was revenue by month?"
    uv run python -m analyst.cli --sqlite shop.db "Top 5 customers by spend"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from .agent import AnalystAgent, DoneEvent, ToolCallEvent, ToolResultEvent
from .datasource import DuckDBSource, SQLAlchemySource, safe_identifier

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "sample"


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about your data.")
    parser.add_argument("question")
    parser.add_argument("--csv", nargs="+", help="CSV or Parquet files (default: bundled sample data)")
    parser.add_argument("--sqlite", help="Path to a SQLite database file")
    parser.add_argument("--save-charts", metavar="DIR", help="Write charts as HTML files to this folder")
    args = parser.parse_args()
    load_dotenv()

    if args.sqlite:
        source = SQLAlchemySource.from_sqlite(args.sqlite)
    else:
        paths = [Path(p) for p in args.csv] if args.csv else sorted(SAMPLE_DIR.glob("*.csv"))
        source = DuckDBSource.from_files({safe_identifier(p.name): p for p in paths})

    agent = AnalystAgent(source)
    charts = 0
    try:
        for event in agent.ask(args.question):
            if isinstance(event, ToolCallEvent):
                print(f"\n> {event.name}: {event.input.get('purpose') or event.input.get('title', '')}")
                print(event.input.get("sql") or event.input.get("code") or "")
            elif isinstance(event, ToolResultEvent):
                print(("ERROR: " if event.outcome.is_error else "") + event.outcome.content)
                figure = event.outcome.artifacts.get("figure")
                if figure and args.save_charts:
                    import plotly.io as pio

                    charts += 1
                    out = Path(args.save_charts)
                    out.mkdir(parents=True, exist_ok=True)
                    pio.from_json(figure).write_html(out / f"chart_{charts}.html")
                    print(f"[chart saved to {out / f'chart_{charts}.html'}]")
            elif isinstance(event, DoneEvent):
                print("\n" + "=" * 60)
                print(event.answer or "(no answer)")
                if event.error:
                    print(f"\nNote: {event.error}")
    finally:
        agent.close()
        source.close()


if __name__ == "__main__":
    main()
