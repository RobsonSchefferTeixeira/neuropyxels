"""TraceEngine loading, validation and time base (core/trace_engine.py)."""

import numpy as np
import pytest

from core.trace_engine import TraceEngine

SR = 30000.0
N_CH = 4
N = 3000


def _write_dat(path, dtype=np.int16, extra_bytes=0):
    data = (np.arange(N * N_CH) % 1000).astype(dtype).reshape(N, N_CH)
    with open(path, "wb") as f:
        f.write(data.tobytes())
        f.write(b"\x00" * extra_bytes)
    return data


def _engine(tmp_path, **kw):
    data = _write_dat(tmp_path / "continuous.dat", **kw)
    eng = TraceEngine(n_channels=N_CH, sample_rate=SR, dtype=kw.get("dtype", np.int16))
    eng.load_data_file(tmp_path / "continuous.dat")
    return eng, data


def test_load_shape_and_values(tmp_path):
    eng, data = _engine(tmp_path)
    assert eng.data.shape == (N, N_CH)
    assert eng.load_warning is None
    assert np.array_equal(eng.data[100:110, 2], data[100:110, 2])
    assert eng.get_time_range() == (0.0, pytest.approx(N / SR))


def test_float32_dtype(tmp_path):
    eng, data = _engine(tmp_path, dtype=np.float32)
    assert eng.data.dtype == np.float32
    assert np.array_equal(eng.data[:5, 1], data[:5, 1])


def test_size_mismatch_is_reported(tmp_path):
    eng, _ = _engine(tmp_path, extra_bytes=3)
    assert eng.data.shape == (N, N_CH)
    assert eng.load_warning and "not a multiple" in eng.load_warning


def test_timestamps_change_display_time_only(tmp_path):
    eng, data = _engine(tmp_path)
    ts = 50.2096 + np.arange(N) / SR * (1 + 1e-4)
    assert eng.set_timestamps_array(ts)
    assert eng.timebase.mode == "timestamps"
    assert eng.get_time_range() == (pytest.approx(ts[0]), pytest.approx(ts[-1]))
    s0, s1 = eng.get_time_window_sample_range(ts[1000], ts[1999])
    assert (s0, s1) == (1000, 2000)
    assert np.array_equal(eng.get_channel_data(3, ts[1000], ts[1999]), data[1000:2000, 3])
    assert np.allclose(eng.sample_to_time(np.array([0, 10])), ts[[0, 10]])
    assert eng.timestamp_to_sample(ts[42]) == 42


def test_bad_timestamps_are_refused_with_reason(tmp_path):
    eng, _ = _engine(tmp_path)
    ts = np.arange(N) / SR
    ts[500] = -1.0
    assert not eng.set_timestamps_array(ts)
    assert eng.timebase.mode == "sample_rate"
    assert "decrease" in eng.timestamps_error
    assert not eng.set_timestamps_array(ts[:-1])
    assert "values" in eng.timestamps_error


def test_phy_window_goes_through_time_base(tmp_path):
    eng, _ = _engine(tmp_path)
    ts = 100.0 + np.arange(N) / SR
    eng.set_timestamps_array(ts)

    calls = []

    class _FakePhy:
        def spikes_for_unit_in_window(self, cid, s0, s1):
            calls.append((cid, s0, s1))
            return np.array([s0], dtype=np.int64)

    eng.phy_data = _FakePhy()
    eng.spikes_for_unit_in_time_window(3, ts[600], ts[899])
    assert calls == [(3, 600, 900)]


def test_array_source(tmp_path):
    eng = TraceEngine(n_channels=1, sample_rate=SR)
    arr = np.arange(20, dtype=np.int16).reshape(10, 2)
    eng.load_array_source(arr, tmp_path / "x.edf", sample_rate=250.0)
    assert eng.n_channels == 2 and eng.total_samples == 10
    assert eng.timebase.sample_rate == 250.0
    with pytest.raises(ValueError):
        eng.load_array_source(np.zeros(5), tmp_path / "y.edf")
