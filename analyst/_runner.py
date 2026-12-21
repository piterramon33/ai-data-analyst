"""Child-process entry point for model-written Python. Not imported by the app.

Usage: python -I _runner.py <job_dir> <data_dir>

Loads every stored table from <data_dir> as a DataFrame named after its handle,
runs <job_dir>/code.py, then saves the conventional outputs:

* ``fig``    (a Plotly figure)   -> <job_dir>/fig.json
* ``result`` (DataFrame/Series)  -> <job_dir>/result.parquet
"""

import sys
import traceback
from pathlib import Path


def main() -> int:
    job_dir, data_dir = Path(sys.argv[1]), Path(sys.argv[2])

    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    scope = {"__name__": "__main__", "pd": pd, "np": np, "px": px, "go": go}
    for file in sorted(data_dir.glob("df_*.parquet")):
        scope[file.stem] = pd.read_parquet(file)

    code = (job_dir / "code.py").read_text(encoding="utf-8")
    # Tell the parent that startup is over, so its timeout measures the
    # analysis itself and not interpreter start and library imports.
    (job_dir / "ready").touch()
    try:
        exec(compile(code, "<analysis>", "exec"), scope)
    except BaseException:
        # Show only the frames inside the analysis code, not this runner.
        etype, value, tb = sys.exc_info()
        traceback.print_exception(etype, value, tb.tb_next)
        return 1

    fig = scope.get("fig")
    if fig is not None and hasattr(fig, "to_json"):
        (job_dir / "fig.json").write_text(fig.to_json(), encoding="utf-8")

    result = scope.get("result")
    if isinstance(result, pd.Series):
        result = result.reset_index()
    if isinstance(result, pd.DataFrame):
        result.columns = [str(c) for c in result.columns]
        result.to_parquet(job_dir / "result.parquet", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
