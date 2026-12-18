"""
provenance.py

A small, JSON-safe "where did this result come from" block, written
into every analysis sidecar (core/session_sidecar.py, key "provenance").

It answers the questions a reviewer asks about an exported table:
which file, which samples, which time base, which units, what
preprocessing was actually applied, what was excluded, and which
thresholds were actually used. Keep entries factual (what was done),
not intentions (what was requested) -- when the two differ, record
both explicitly (e.g. csd requested vs used per channel).

No Qt dependency.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Bump on releases. Kept here (not read from git) so results can be
# traced to a version without the app touching the repository.
APP_VERSION = "0.1.0.dev0"


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays, Paths and tuples to JSON types."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def source_info(engine) -> dict:
    """Describe the recording an analysis read from."""
    info: dict[str, Any] = {}
    data_file = getattr(engine, "data_file", None)
    if data_file is not None:
        path = Path(data_file)
        info["file"] = str(path)
        try:
            st = path.stat()
            info["file_size_bytes"] = int(st.st_size)
            info["file_mtime"] = datetime.fromtimestamp(
                st.st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
        except OSError:
            pass
    info["n_channels"] = int(getattr(engine, "n_channels", 0))
    dtype = getattr(engine, "dtype", None)
    if dtype is not None:
        info["dtype"] = np.dtype(dtype).name
    info["sample_rate_hz"] = float(getattr(engine, "sr", 0.0))
    info["n_samples"] = int(getattr(engine, "total_samples", 0))
    # Values are never scaled by the app (see docs/conventions.md).
    info["units"] = "ADC counts (unscaled)"
    timebase = getattr(engine, "timebase", None)
    if timebase is not None:
        info["time_base"] = timebase.describe()
    return info


def build_provenance(engine, **analysis) -> dict:
    """Provenance block for one analysis run.

    ``analysis`` holds analysis-specific facts, for example
    preprocessing=..., exclusions=..., thresholds=..., csd=...
    """
    block = {
        "app": "neuropyxels",
        "app_version": APP_VERSION,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source_info(engine),
    }
    try:
        import scipy
        block["scipy"] = scipy.__version__
    except ImportError:  # pragma: no cover - scipy is a hard dependency
        pass
    block.update(_jsonable(analysis))
    return block
