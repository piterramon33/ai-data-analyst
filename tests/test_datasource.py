import duckdb
import pytest
import sqlalchemy.exc

from analyst.datasource import QueryError, SQLAlchemySource, check_read_only, safe_identifier, schema_text


def test_csv_loads_and_queries(source):
    result = source.run_sql(
        "SELECT region, sum(amount) AS total FROM sales GROUP BY region ORDER BY total DESC, region"
    )
    assert list(result.df["region"]) == ["North", "East", "South"]
    assert list(result.df["total"]) == [250, 200, 200]
    assert not result.truncated


def test_schema_text_lists_tables_and_columns(source):
    text = schema_text(source)
    assert 'Table "sales" (5 rows)' in text
    assert "amount: BIGINT" in text
    assert "DuckDB" in text


def test_row_limit_truncates(source):
    result = source.run_sql("SELECT * FROM sales", max_rows=2)
    assert len(result.df) == 2
    assert result.truncated


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE sales",
        "DELETE FROM sales",
        "INSERT INTO sales VALUES ('X', 1, '2025-01-01')",
        "CREATE TABLE t AS SELECT 1",
        "SELECT 1; DROP TABLE sales",
        "COPY sales TO 'out.csv'",
        "ATTACH 'other.db'",
    ],
)
def test_duckdb_rejects_writes_and_multiple_statements(source, sql):
    with pytest.raises(QueryError):
        source.run_sql(sql)
    assert source.run_sql("SELECT count(*) AS n FROM sales").df["n"][0] == 5


def test_duckdb_cannot_read_files_from_sql(source, sales_csv, tmp_path):
    """A SELECT must not be able to read arbitrary files off the disk."""
    secret = tmp_path / "secret.txt"
    secret.write_text("api_key=hunter2", encoding="utf-8")
    for sql in (
        f"SELECT * FROM read_csv_auto('{sales_csv.as_posix()}')",
        f"SELECT * FROM read_text('{secret.as_posix()}')",
        f"SELECT * FROM '{sales_csv.as_posix()}'",
    ):
        with pytest.raises(QueryError):
            source.run_sql(sql)


def test_duckdb_config_is_locked(source):
    with pytest.raises(QueryError):
        source.run_sql("SET enable_external_access = true")
    with pytest.raises(duckdb.Error):
        source._con.execute("SET enable_external_access = true")


def test_sqlite_reads_and_is_read_only(sqlite_file):
    src = SQLAlchemySource.from_sqlite(sqlite_file)
    try:
        assert [t.name for t in src.tables()] == ["sales"]
        assert src.tables()[0].row_count == 2
        assert src.run_sql("SELECT sum(amount) AS total FROM sales").df["total"][0] == 180
        with pytest.raises(QueryError):
            src.run_sql("DELETE FROM sales")
        # Even past the SQL check, the connection itself refuses writes.
        with pytest.raises(sqlalchemy.exc.OperationalError), src._connect() as con:
            con.exec_driver_sql("DELETE FROM sales")
    finally:
        src.close()


def test_sqlite_missing_file(tmp_path):
    with pytest.raises(QueryError):
        SQLAlchemySource.from_sqlite(tmp_path / "nope.db")


@pytest.mark.parametrize(
    "sql",
    ["UPDATE t SET a = 1", "SELECT 1; SELECT 2", "/* x */ DROP TABLE t", "-- hi\nDELETE FROM t", ""],
)
def test_check_read_only_rejects(sql):
    with pytest.raises(QueryError):
        check_read_only(sql)


def test_check_read_only_accepts():
    assert check_read_only("  select 1;  ") == "select 1"
    assert check_read_only("WITH a AS (SELECT 1) SELECT * FROM a").startswith("WITH")


def test_safe_identifier():
    assert safe_identifier("Q3 Sales (final).csv") == "q3_sales_final"
    assert safe_identifier("2024.csv") == "t_2024"
