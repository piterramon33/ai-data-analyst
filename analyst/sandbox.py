"""Runs model-written Python in a separate process.

What this gives you: a crash, an infinite loop or a memory blow-up in generated
code cannot take down the app; the code never sees the app's API key or
database credentials; and each run starts from a clean interpreter.

What it does not give you: this is process isolation, not a security sandbox.
The child can still read files and open network connections as your user. For
untrusted users, run it inside a container or a microVM instead.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RUNNER = Path(__file__).with_name("_runner.py")
DEFAULT_TIMEOUT = 30  # seconds the analysis code itself may run
# Seconds allowed for the interpreter and imports to load (normally 1-3 s).
STARTUP_TIMEOUT = int(os.getenv("ANALYST_STARTUP_TIMEOUT", "300"))
MAX_OUTPUT_CHARS = 6_000
_SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|ANTHROPIC|DATABASE_URL", re.IGNORECASE)


@dataclass
class PythonResult:
    ok: bool
    stdout: str = ""
    stderr: str = ""
    figure_json: str | None = None
    result: pd.DataFrame | None = None


def _clip(text: str) -> str:
    text = text.strip()
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [output truncated, {len(text) - MAX_OUTPUT_CHARS:,} more characters]"


def _child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill the child and everything it started.

    Killing only the child is not enough: on Windows a virtualenv's python.exe
    is a launcher that starts the real interpreter as its own child, which
    would keep running (and keep the output files open) after the launcher dies.
    """
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_python(code: str, data_dir: Path, timeout: int = DEFAULT_TIMEOUT) -> PythonResult:
    with tempfile.TemporaryDirectory(prefix="analyst_job_", ignore_cleanup_errors=True) as tmp:
        job_dir = Path(tmp)
        (job_dir / "code.py").write_text(code, encoding="utf-8")
        out_path, err_path = job_dir / "stdout.txt", job_dir / "stderr.txt"
        # Output goes to files, not pipes: a pipe would keep us waiting on any
        # stray grandchild that still holds it open.
        with open(out_path, "wb") as out_file, open(err_path, "wb") as err_file:
            proc = subprocess.Popen(
                # -I: isolated mode, ignores PYTHON* variables and the user site dir.
                [sys.executable, "-I", "-X", "utf8", str(RUNNER), str(job_dir), str(data_dir)],
                cwd=job_dir,
                env=_child_env(),
                stdin=subprocess.DEVNULL,
                stdout=out_file,
                stderr=err_file,
                start_new_session=os.name != "nt",  # own process group, so killpg reaches the whole tree
            )
            # Two clocks: a generous one for startup (interpreter + pandas/plotly
            # imports, slow on a cold or busy machine) and the real limit, which
            # starts once the runner reports it is ready to execute the code.
            started = time.monotonic()
            ready_at: float | None = None
            while proc.poll() is None:
                now = time.monotonic()
                if ready_at is None and (job_dir / "ready").exists():
                    ready_at = now
                if ready_at is None and now - started > STARTUP_TIMEOUT:
                    _kill_tree(proc)
                    return PythonResult(ok=False, stderr="The Python runner failed to start in time. Try again.")
                if ready_at is not None and now - ready_at > timeout:
                    _kill_tree(proc)
                    return PythonResult(
                        ok=False, stderr=f"Timed out after {timeout} seconds. Simplify the computation."
                    )
                time.sleep(0.05)

        stdout = out_path.read_text(encoding="utf-8", errors="replace")
        stderr = err_path.read_text(encoding="utf-8", errors="replace")
        out = PythonResult(ok=proc.returncode == 0, stdout=_clip(stdout), stderr=_clip(stderr))
        if out.ok:
            fig_file = job_dir / "fig.json"
            if fig_file.exists():
                out.figure_json = fig_file.read_text(encoding="utf-8")
            result_file = job_dir / "result.parquet"
            if result_file.exists():
                out.result = pd.read_parquet(result_file)
        return out
