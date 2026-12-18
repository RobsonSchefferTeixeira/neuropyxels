"""Seconds <-> samples conversion (core/timebase.py).

The Open Ephys clock does not start at 0 and drifts against the nominal
rate; these tests use both effects so a `t * sr` shortcut would fail.
"""

import numpy as np
import pytest

from core.timebase import (
    TimeBase, TimestampError, check_timestamps, resolve_sample_window,
)

SR = 30000.0
N = 50_000
T0 = 50.2096                     # first timestamp in the lab's example data
DRIFT = 1.0 + 1e-4               # clock runs 0.01 % slow vs nominal rate


def _timestamps():
    return T0 + np.arange(N) / SR * DRIFT


# ---------------------------------------------------------------- sample-rate mode

def test_sample_rate_mode_basics():
    tb = TimeBase(SR, N)
    assert tb.mode == "sample_rate"
    assert tb.start == 0.0
    assert tb.end == pytest.approx(N / SR)
    assert tb.sample_to_time(SR) == pytest.approx(1.0)


def test_sample_rate_round_trip_is_exact():
    tb = TimeBase(SR, N)
    s = np.arange(0, N, 7)
    t = tb.sample_to_time(s)
    assert np.array_equal(tb.time_to_sample(t), s)
    # Scalars too, including ones where s / sr * sr rounds below s.
    for k in (1, 3, 29999, 49999):
        assert tb.time_to_sample(tb.sample_to_time(k)) == k


def test_sample_rate_window_inclusive_like_timestamps():
    tb = TimeBase(SR, N)
    # Sample 6000 sits exactly at t = 0.2 s and is included, as it would
    # be with timestamps (searchsorted 'right').
    assert tb.window_to_samples(0.1, 0.2) == (3000, 6001)
    # Between samples: first sample at/after t0, last at/before t1.
    assert tb.window_to_samples(0.10001, 0.19999) == (3001, 6000)
    # clipped to the recording
    assert tb.window_to_samples(-1.0, 10.0) == (0, N)
    # empty / reversed windows collapse to an empty range
    s0, s1 = tb.window_to_samples(0.5, 0.4)
    assert s0 == s1


# ---------------------------------------------------------------- timestamps mode

def test_timestamps_mode_uses_timestamps_not_rate():
    ts = _timestamps()
    tb = TimeBase(SR, N, ts)
    assert tb.mode == "timestamps"
    assert tb.start == pytest.approx(T0)
    assert tb.end == pytest.approx(ts[-1])
    idx = np.array([0, 1, 12345, N - 1])
    assert np.allclose(tb.sample_to_time(idx), ts[idx])
    assert np.array_equal(tb.time_to_sample(ts[idx]), idx)
    # A t*sr shortcut would be ~1.5 M samples off here.
    assert tb.time_to_sample(T0) == 0


def test_both_modes_give_the_same_window():
    ts = _timestamps()
    plain, stamped = TimeBase(SR, N), TimeBase(SR, N, ts)
    for a, b in [(0, 10), (123, 4567), (N - 50, N - 1)]:
        assert plain.window_to_samples(plain.sample_to_time(a), plain.sample_to_time(b)) == (a, b + 1)
        assert stamped.window_to_samples(stamped.sample_to_time(a), stamped.sample_to_time(b)) == (a, b + 1)


def test_timestamps_window_is_inclusive_of_last_sample():
    ts = _timestamps()
    tb = TimeBase(SR, N, ts)
    assert tb.window_to_samples(ts[100], ts[200]) == (100, 201)


def test_sample_to_time_clips_exclusive_end():
    ts = _timestamps()
    tb = TimeBase(SR, N, ts)
    assert tb.sample_to_time(N) == pytest.approx(ts[-1])


def test_duration_never_uses_timestamps():
    tb = TimeBase(SR, N, _timestamps())
    assert tb.duration_s(SR) == pytest.approx(1.0)


def test_describe_is_json_ready():
    import json
    d = TimeBase(SR, N, _timestamps()).describe()
    json.dumps(d)
    assert d["mode"] == "timestamps"
    assert d["first_timestamp_s"] == pytest.approx(T0)


# ---------------------------------------------------------------- validation

def test_check_timestamps_rejects_bad_vectors():
    good = _timestamps()
    with pytest.raises(TimestampError):
        check_timestamps(good[:-1], N)               # wrong length
    bad = good.copy(); bad[10] = np.nan
    with pytest.raises(TimestampError):
        check_timestamps(bad, N)
    bad = good.copy(); bad[20] = bad[19] - 1.0
    with pytest.raises(TimestampError):
        check_timestamps(bad, N)
    # A decrease exactly at a chunk boundary is still caught.
    bad = good.copy(); bad[100] = bad[99] - 1.0
    with pytest.raises(TimestampError):
        check_timestamps(bad, N, chunk=100)


def test_check_timestamps_allows_repeated_values():
    ts = _timestamps()
    ts[5] = ts[4]
    out = check_timestamps(ts, N)
    assert out.dtype == np.float64


def test_invalid_sample_rate():
    with pytest.raises(ValueError):
        TimeBase(0.0, N)


# ---------------------------------------------------------------- params windows

class _P:
    def __init__(self, start_time=0.0, end_time=1.0, start_sample=None, end_sample=None):
        self.start_time, self.end_time = start_time, end_time
        self.start_sample, self.end_sample = start_sample, end_sample


def test_resolve_sample_window_prefers_samples():
    assert resolve_sample_window(_P(99.0, 100.0, 10, 20), SR, N) == (10, 20)


def test_resolve_sample_window_elapsed_seconds_fallback():
    assert resolve_sample_window(_P(0.1, 0.2), SR, N) == (3000, 6001)


def test_resolve_sample_window_empty_raises():
    with pytest.raises(ValueError):
        resolve_sample_window(_P(start_sample=5, end_sample=5), SR, N)
