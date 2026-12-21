"""Data sources the agent can query.

Two backends sit behind one small interface:

* ``DuckDBSource``     - CSV / Parquet files loaded into an in-memory DuckDB.
* ``SQLAlchemySource`` - an existing database (SQLite file or any SQLAlchemy URL).

Both are read-only from the agent's point of view. The model writes the SQL, so
every statement is checked before it runs and the connection itself is locked
down as far as the engine allows.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import duckdb
import pandas as pd
import sqlalchemy as sa

MAX_ROWS = 50_000


class QueryError(Exception):
    """A query was rejected or failed. The message is safe to show the model."""


@dataclass
class TableInfo:
    name: str
    columns: list[tuple[str, str]]  # (column name, type)
    row_count: int | None = None


@dataclass
class QueryResult:
    df: pd.DataFrame
    truncated: bool = False


class DataSource(Protocol):
    label: str
    dialect: str

    def tables(self) -> list[TableInfo]: ...
    def run_sql(self, sql: str, max_rows: int = MAX_ROWS) -> QueryResult: ...
    def close(self) -> None: ...


def schema_text(source: DataSource) -> str:
    """Render the schema as compact text for the system prompt."""
    lines = [f"SQL dialect: {source.dialect}", ""]
    for table in source.tables():
        rows = f"{table.row_count:,} rows" if table.row_count is not None else "row count unknown"
        lines.append(f'Table "{table.name}" ({rows})')
        lines.extend(f"  - {name}: {dtype}" for name, dtype in table.columns)
        lines.append("")
    return "\n".join(lines).strip()


def safe_identifier(raw: str) -> str:
    """Turn a file name into a SQL-friendly table name."""
    name = re.sub(r"\W+", "_", Path(raw).stem).strip("_").lower() or "table"
    return f"t_{name}" if name[0].isdigit() else name


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


# --------------------------------------------------------------------------- #
# DuckDB: uploaded files
# --------------------------------------------------------------------------- #


@dataclass
class DuckDBSource:
    """Files loaded into an in-memory DuckDB database.

    After loading, external access is switched off and the configuration is
    locked, so model-written SQL cannot read other files on disk
    (``read_csv('C:/secrets.txt')``), attach databases or install extensions.
    """

    label: str = "Uploaded files"
    dialect: str = "DuckDB"
    _con: duckdb.DuckDBPyConnection = field(default=None, repr=False)  # type: ignore[assignment]

    @classmethod
    def from_files(cls, files: dict[str, str | Path], label: str = "Uploaded files") -> DuckDBSource:
        """``files`` maps table name -> path of a .csv or .parquet file."""
        if not files:
            raise QueryError("No files to load.")
        con = duckdb.connect(":memory:")
        for table, path in files.items():
            literal = str(path).replace("'", "''")
            reader = "read_parquet" if str(path).lower().endswith(".parquet") else "read_csv_auto"
            try:
                con.execute(f"CREATE TABLE {_quote(table)} AS SELECT * FROM {reader}('{literal}')")
            except duckdb.Error as exc:
                con.close()
                raise QueryError(f"Could not load {Path(path).name}: {exc}") from exc
        con.execute("SET enable_external_access = false")
        con.execute("SET lock_configuration = true")
        return cls(label=label, _con=con)

    def tables(self) -> list[TableInfo]:
        cur = self._con.cursor()
        names = [r[0] for r in cur.execute("SELECT table_name FROM information_schema.tables ORDER BY 1").fetchall()]
        out = []
        for name in names:
            cols = cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position",
                [name],
            ).fetchall()
            count = cur.execute(f"SELECT count(*) FROM {_quote(name)}").fetchone()[0]
            out.append(TableInfo(name, [(c, t) for c, t in cols], count))
        return out

    def run_sql(self, sql: str, max_rows: int = MAX_ROWS) -> QueryResult:
        # A cursor per call: Streamlit reruns on different threads.
        cur = self._con.cursor()
        try:
            statements = cur.extract_statements(sql)
        except duckdb.Error as exc:
            raise QueryError(f"SQL parse error: {exc}") from exc
        if len(statements) != 1:
            raise QueryError("Send exactly one SQL statement per call.")
        if statements[0].type != duckdb.StatementType.SELECT:
            raise QueryError("Only read-only SELECT queries are allowed.")
        try:
            df = cur.sql(sql).limit(max_rows + 1).df()
        except duckdb.Error as exc:
            raise QueryError(str(exc)) from exc
        return QueryResult(df.head(max_rows), truncated=len(df) > max_rows)

    def close(self) -> None:
        self._con.close()


# --------------------------------------------------------------------------- #
# SQLAlchemy: existing databases
# --------------------------------------------------------------------------- #

_READ_ONLY_START = re.compile(r"^\s*(select|with|explain)\b", re.IGNORECASE)


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", sql)


def check_read_only(sql: str) -> str:
    """Reject anything that is not a single SELECT-style statement.

    This is a guard rail, not the security boundary: the connection is also
    opened read-only where the database supports it, and you should connect
    with a read-only database user.
    """
    cleaned = _strip_sql_comments(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise QueryError("Empty SQL statement.")
    if ";" in cleaned:
        raise QueryError("Send exactly one SQL statement per call.")
    if not _READ_ONLY_START.match(cleaned):
        raise QueryError("Only read-only SELECT queries are allowed.")
    return cleaned


@dataclass
class SQLAlchemySource:
    label: str
    dialect: str
    _engine: sa.Engine = field(repr=False)

    @classmethod
    def from_sqlite(cls, path: str | Path) -> SQLAlchemySource:
        file = Path(path).expanduser().resolve()
        if not file.is_file():
            raise QueryError(f"SQLite file not found: {file}")
        # mode=ro makes SQLite itself refuse writes, whatever the SQL says.
        # as_uri() percent-encodes spaces and handles Windows drive letters.
        uri = f"{file.as_uri()}?mode=ro"
        engine = sa.create_engine(
            "sqlite://",
            creator=lambda: sqlite3.connect(uri, uri=True, check_same_thread=False),
            poolclass=sa.pool.NullPool,
        )
        return cls(label=file.name, dialect="SQLite", _engine=engine)

    @classmethod
    def from_url(cls, url: str) -> SQLAlchemySource:
        try:
            parsed = sa.make_url(url)
            engine = sa.create_engine(parsed)
            with engine.connect():
                pass
        except Exception as exc:  # driver-specific errors vary widely
            raise QueryError(f"Could not connect: {type(exc).__name__}: {exc}") from exc
        label = parsed.database or parsed.host or parsed.drivername
        return cls(label=str(label), dialect=engine.dialect.name, _engine=engine)

    def _connect(self) -> sa.Connection:
        con = self._engine.connect()
        if self._engine.dialect.name == "postgresql":
            con = con.execution_options(postgresql_readonly=True)
        return con

    def tables(self) -> list[TableInfo]:
        inspector = sa.inspect(self._engine)
        out = []
        with self._connect() as con:
            for name in sorted(inspector.get_table_names() + inspector.get_view_names()):
                cols = [(c["name"], str(c["type"])) for c in inspector.get_columns(name)]
                try:
                    quoted = self._engine.dialect.identifier_preparer.quote(name)
                    count = con.exec_driver_sql(f"SELECT count(*) FROM {quoted}").scalar()
                except Exception:
                    count = None
                out.append(TableInfo(name, cols, count))
        return out

    def run_sql(self, sql: str, max_rows: int = MAX_ROWS) -> QueryResult:
        cleaned = check_read_only(sql)
        try:
            with self._connect() as con:
                result = con.exec_driver_sql(cleaned)
                rows = result.fetchmany(max_rows + 1)
                df = pd.DataFrame(rows, columns=list(result.keys()))
                con.rollback()
        except sa.exc.SQLAlchemyError as exc:
            raise QueryError(str(getattr(exc, "orig", exc))) from exc
        return QueryResult(df.head(max_rows), truncated=len(df) > max_rows)

    def close(self) -> None:
        self._engine.dispose()
