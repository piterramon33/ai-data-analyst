"""Results by reference.

Every table a tool produces is kept here under a short handle (``df_1``,
``df_2``...). The model only ever sees the handle, the shape and a preview, so a
50,000-row result costs the same tokens as a 20-row one. Later tool calls refer
to the handle, and the Python sandbox loads the full data from the Parquet copy.
"""

from __future__ import annotations

import io
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

PREVIEW_ROWS = 20
MAX_CELL_CHARS = 80


class ResultStore:
    def __init__(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="analyst_"))
        self._frames: dict[str, pd.DataFrame] = {}

    def put(self, df: pd.DataFrame) -> str:
        handle = f"df_{len(self._frames) + 1}"
        self._frames[handle] = df
        path = self.dir / f"{handle}.parquet"
        try:
            df.to_parquet(path, index=False)
        except Exception:
            # Mixed-type object columns cannot be written as-is; store them as text.
            fallback = df.copy()
            for col in fallback.columns:
                if is_object_dtype(fallback[col]):
                    fallback[col] = fallback[col].astype("string")
            fallback.columns = [str(c) for c in fallback.columns]
            fallback.to_parquet(path, index=False)
        return handle

    def get(self, handle: str) -> pd.DataFrame:
        try:
            return self._frames[handle]
        except KeyError:
            known = ", ".join(self._frames) or "none yet"
            raise KeyError(f"Unknown data handle '{handle}'. Available: {known}.") from None

    def handles(self) -> list[str]:
        return list(self._frames)

    def close(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def describe_frame(df: pd.DataFrame, handle: str, truncated: bool = False) -> str:
    """The text the model receives in place of the full table."""
    rows, cols = df.shape
    note = " (row limit reached; aggregate in SQL to see everything)" if truncated else ""
    columns = ", ".join(f"{name} ({dtype})" for name, dtype in df.dtypes.astype(str).items())
    preview = df.head(PREVIEW_ROWS).copy()
    for col in preview.columns:
        # Text columns are `object` in older pandas and `str` in pandas 3.
        if is_object_dtype(preview[col]) or is_string_dtype(preview[col]):
            preview[col] = preview[col].map(
                lambda v: v if not isinstance(v, str) or len(v) <= MAX_CELL_CHARS else v[:MAX_CELL_CHARS] + "..."
            )
    buffer = io.StringIO()
    preview.to_csv(buffer, index=False)
    shown = min(rows, PREVIEW_ROWS)
    return (
        f"Stored as {handle}: {rows:,} rows x {cols} columns{note}\n"
        f"Columns: {columns}\n"
        f"First {shown} rows (CSV):\n{buffer.getvalue().strip()}"
    )
