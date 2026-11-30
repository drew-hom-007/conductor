"""Per-case audit log: one JSON line per event (stage start/end, every agent tool call, the decision).

The first line of every file says which code, profile and model produced it, so a result can always be
traced back. Lines are appended and flushed as they happen, so a crashed or interrupted run still leaves
everything up to the crash.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import conductor


def code_version() -> dict:
    """conductor version, plus the git commit (and whether the working tree had changes) if available."""
    out = {"conductor": conductor.__version__, "python": platform.python_version(), "numpy": np.__version__}
    repo = Path(conductor.__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=repo, capture_output=True,
                                text=True, timeout=5)
        if commit.returncode == 0:
            out["git_commit"] = commit.stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                   capture_output=True, text=True, timeout=5)
            out["git_dirty"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return out


class AuditLog:
    """Append-only JSON-lines log for one case. Use `AuditLog(None)` to log nowhere (tests, quick runs)."""

    def __init__(self, path: str | Path | None, case_id: str = "", header: dict | None = None):
        self.path = None if path is None else Path(path)
        self.case_id = case_id
        self.t0 = time.time()
        self.events: list[dict] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")  # a fresh file per run of the case
        self.write("start", **(header or {}), code=code_version())

    def write(self, event: str, **fields) -> dict:
        line = {"t_s": round(time.time() - self.t0, 3), "case": self.case_id, "event": event, **fields}
        self.events.append(line)
        if self.path is not None:
            with self.path.open("a") as f:
                f.write(json.dumps(line, default=_plain) + "\n")
        return line


def _plain(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)
