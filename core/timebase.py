"""
timebase.py

The one place where seconds and sample indices are converted.

Convention (see docs/conventions.md):

* Everything internal -- analysis windows, detected events, exports --
  is an **absolute integer sample index** into the recording's data
  array (row 0 = first sample of the file).
* "Display time" is what the GUI shows and what users type into time
  fields. It is
    - the value of ``timestamps[sample]`` when a per-sample time vector
      (Open Ephys ``timestamps.npy``, EDF+D record onsets) is loaded, or
    - ``sample / sample_rate`` (elapsed seconds since the first sample)
      otherwise.
* Timestamps are used for display and synchronisation only. They are
  never used to compute durations or rates: a duration in seconds is
  always ``n_samples / sample_rate``.

Do not convert with ``t * sample_rate`` anywhere else: with timestamps
loaded that gives the wrong samples (the Open Ephys clock does not start
at 0 and drifts slightly against the nominal rate).

No Qt dependency.
"""

from __future__ import annotations

import numpy as np

# Tolerance (in samples) applied before flooring t * sr, so that a
# sample -> time -> sample round trip is exact despite float rounding
# (e.g. 3 / 30000 * 30000 == 2.9999999999999996).
_FLOOR_EPS = 1e-6


class TimestampError(ValueError):
    """Raised when a per-sample time vector cannot be used."""


def check_timestamps(timestamps: np.ndarray, n_samples: int,
                     chunk: int = 5_000_000) -> np.ndarray:
    """Validate a per-sample time vector and return it as float64.

    Requires one finite value per sample, in non-decreasing order
    (np.searchsorted relies on it). Equal consecutive values are
    tolerated. Checked in chunks so a 60 M-sample vector does not need
    a second full-size temporary."""
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if ts.size != n_samples:
        raise TimestampError(
            f"timestamps has {ts.size} values but the data has {n_samples} samples"
        )
    if ts.size == 0:
        raise TimestampError("timestamps is empty")
    for lo in range(0, ts.size, chunk):
        part = ts[lo:min(ts.size, lo + chunk + 1)]   # +1 overlaps the next chunk
        if not np.all(np.isfinite(part)):
            raise TimestampError("timestamps contains NaN or infinite values")
        if part.size > 1 and np.any(np.diff(part) < 0):
            bad = lo + int(np.argmax(np.diff(part) < 0))
            raise TimestampError(
                f"timestamps decrease at sample {bad} "
                f"({ts[bad]:.6f} -> {ts[bad + 1]:.6f} s); they must be non-decreasing"
            )
    return ts


class TimeBase:
    """Seconds <-> sample conversion for one recording.

    Parameters
    ----------
    sample_rate : float
        Nominal sampling rate in Hz (> 0).
    n_samples : int
        Number of samples in the recording.
    timestamps : ndarray or None
        Optional per-sample display times in seconds (validated with
        check_timestamps).
    """

    def __init__(self, sample_rate: float, n_samples: int,
                 timestamps: np.ndarray | None = None):
        sample_rate = float(sample_rate)
        if not (sample_rate > 0 and np.isfinite(sample_rate)):
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = sample_rate
        self.n_samples = int(max(0, n_samples))
        self.timestamps = (check_timestamps(timestamps, self.n_samples)
                           if timestamps is not None else None)

    # -- description ---------------------------------------------------

    @property
    def has_timestamps(self) -> bool:
        return self.timestamps is not None

    @property
    def mode(self) -> str:
        """'timestamps' or 'sample_rate' -- recorded in sidecars."""
        return "timestamps" if self.has_timestamps else "sample_rate"

    @property
    def start(self) -> float:
        """Display time of the first sample."""
        if self.has_timestamps:
            return float(self.timestamps[0])
        return 0.0

    @property
    def end(self) -> float:
        """Upper bound of display time (timestamp of the last sample, or
        n_samples / sample_rate in sample-rate mode -- matches the old
        TraceEngine.get_time_range)."""
        if self.has_timestamps:
            return float(self.timestamps[-1])
        return self.n_samples / self.sample_rate

    def describe(self) -> dict:
        """Small JSON-able summary for provenance blocks."""
        out = {
            "mode": self.mode,
            "sample_rate_hz": self.sample_rate,
            "n_samples": self.n_samples,
        }
        if self.has_timestamps:
            out["first_timestamp_s"] = self.start
            out["last_timestamp_s"] = self.end
        return out

    # -- conversion ----------------------------------------------------

    def time_to_sample(self, t, side: str = "left"):
        """Display time -> sample index, clipped to [0, n_samples].

        With timestamps: np.searchsorted(timestamps, t, side).
        Without: floor(t * sample_rate) ("left") -- the first sample at
        or after t; for side="right" the same floor + 1 when t falls
        exactly on a sample, matching searchsorted semantics.
        Scalars in -> int out; arrays in -> int64 array out.
        """
        scalar = np.ndim(t) == 0
        tt = np.asarray(t, dtype=np.float64)
        if self.has_timestamps:
            idx = np.searchsorted(self.timestamps, tt, side=side)
        else:
            x = tt * self.sample_rate
            if side == "left":
                idx = np.ceil(x - _FLOOR_EPS)
            elif side == "right":
                idx = np.floor(x + _FLOOR_EPS) + 1
            else:
                raise ValueError(f"side must be 'left' or 'right', got {side!r}")
            idx = np.nan_to_num(idx, nan=0.0, posinf=self.n_samples, neginf=0.0)
        idx = np.clip(idx, 0, self.n_samples).astype(np.int64)
        return int(idx) if scalar else idx

    def window_to_samples(self, t0: float, t1: float) -> tuple[int, int]:
        """[t0, t1] in display time -> clipped half-open [start, end).

        start = first sample at or after t0, end = one past the last
        sample at or before t1 -- in both modes (searchsorted 'left' /
        'right' semantics). Before core/timebase.py existed, sample-rate
        mode used floor(t1 * sr) as the end, so the same window was one
        sample shorter without timestamps than with them.
        """
        s0 = self.time_to_sample(float(t0), side="left")
        s1 = self.time_to_sample(float(t1), side="right")
        return s0, max(s0, s1)

    def sample_to_time(self, sample):
        """Sample index -> display time. Vectorised.

        With timestamps the index is clipped to the valid range (so the
        exclusive end index n_samples maps to the last timestamp)."""
        scalar = np.ndim(sample) == 0
        s = np.asarray(sample)
        if self.has_timestamps:
            idx = np.clip(s.astype(np.int64), 0, self.n_samples - 1)
            out = self.timestamps[idx]
        else:
            out = s.astype(np.float64) / self.sample_rate
        return float(out) if scalar else out

    def duration_s(self, n_samples) -> float:
        """Duration of n samples in seconds -- always from the sample
        rate, never from timestamps."""
        return float(n_samples) / self.sample_rate


def resolve_sample_window(params, sample_rate: float, n_samples: int) -> tuple[int, int]:
    """Analysis window of a Params object as absolute samples [s0, s1).

    Uses params.start_sample / params.end_sample when both are set (the
    GUI sets them from the engine's TimeBase, so they are right whether
    or not timestamps are loaded). Otherwise params.start_time /
    params.end_time are taken as *elapsed seconds from the first sample*
    -- the convenient form for scripts. Raises ValueError for an empty
    window."""
    s0 = getattr(params, "start_sample", None)
    s1 = getattr(params, "end_sample", None)
    if s0 is None or s1 is None:
        tb = TimeBase(sample_rate, n_samples)
        s0, s1 = tb.window_to_samples(float(params.start_time), float(params.end_time))
    s0 = max(0, min(int(s0), int(n_samples)))
    s1 = max(0, min(int(s1), int(n_samples)))
    if s0 >= s1:
        raise ValueError(f"Invalid analysis window: samples [{s0}, {s1}) is empty.")
    return s0, s1
