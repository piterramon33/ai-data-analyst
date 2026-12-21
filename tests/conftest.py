import sqlite3

import pytest

from analyst.datasource import DuckDBSource

SALES_CSV = """region,amount,day
North,100,2025-01-01
North,150,2025-01-02
South,80,2025-01-01
South,120,2025-01-02
East,200,2025-01-01
"""


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "sales.csv"
    path.write_text(SALES_CSV, encoding="utf-8")
    return path


@pytest.fixture
def source(sales_csv):
    src = DuckDBSource.from_files({"sales": sales_csv})
    yield src
    src.close()


@pytest.fixture
def sqlite_file(tmp_path):
    path = tmp_path / "shop.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE sales (region TEXT, amount INTEGER)")
    con.executemany("INSERT INTO sales VALUES (?, ?)", [("North", 100), ("South", 80)])
    con.commit()
    con.close()
    return path
