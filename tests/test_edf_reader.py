"""Tests for core.eeg.edf_reader (needs numpy)."""

import numpy as np
import pytest

from core.eeg.edf_reader import EdfSignalArray, open_edf
from core.eeg.edf_header import EdfFormatError
from tests.edf_synth import sample_value, write_edf

SIGS = [{"label": "EEG Fp1-REF", "spr": 50}, {"label": "EEG Fp2-REF", "spr": 50},
        {"label": "SpO2", "spr": 1}, {"label": "EEG Cz-REF", "spr": 50}]
N_REC = 5


def _expected(signal_index: int, n: int) -> np.ndarray:
    return np.array([sample_value(signal_index, s) for s in range(n)], dtype=np.int16)


@pytest.fixture
def rec(tmp_path):
    return open_edf(write_edf(tmp_path / "a.edf", SIGS, n_records=N_REC))


def test_default_group_and_shape(rec):
    assert rec.signal_indices == [0, 1, 3]
    assert rec.sample_rate == 50.0
    assert rec.data.shape == (N_REC * 50, 3)
    assert rec.skipped == [("SpO2", 1.0)]


def test_full_read_matches_file(rec):
    full = np.asarray(rec.data)
    for col, sig in enumerate(rec.signal_indices):
        np.testing.assert_array_equal(full[:, col], _expected(sig, N_REC * 50))


@pytest.mark.parametrize("lo, hi", [(0, 1), (0, 50), (49, 51), (13, 187), (200, 250), (120, 120)])
def test_window_reads_cross_record_boundaries(rec, lo, hi):
    full = np.asarray(rec.data)
    np.testing.assert_array_equal(rec.data[lo:hi, 1], full[lo:hi, 1])
    np.testing.assert_array_equal(rec.data[lo:hi, [2, 0]], full[lo:hi][:, [2, 0]])
    np.testing.assert_array_equal(rec.data[lo:hi, :], full[lo:hi, :])
    np.testing.assert_array_equal(rec.data[lo:hi], full[lo:hi])


def test_index_shapes_match_numpy(rec):
    full = np.asarray(rec.data)
    for key in [(slice(5, 20), 0), (slice(5, 20), [0]), (7, slice(None)), (7, 2),
                (slice(None, None, 3), 1), (slice(-10, None), -1),
                (slice(5, 20), np.array([True, False, True]))]:
        got, want = rec.data[key], full[key]
        assert got.shape == want.shape, key
        np.testing.assert_array_equal(got, want)


def test_clipping_like_numpy(rec):
    n = rec.data.shape[0]
    assert rec.data[n - 5:n + 100, 0].shape == (5,)
    assert rec.data[n + 1:n + 10, 0].shape == (0,)


def test_out_of_range_channel(rec):
    with pytest.raises(IndexError):
        rec.data[0:10, 3]


def test_explicit_rate_group(tmp_path):
    rec = open_edf(write_edf(tmp_path / "a.edf", SIGS, n_records=N_REC), signal_indices=[2])
    assert rec.sample_rate == 1.0
    np.testing.assert_array_equal(rec.data[:, 0], _expected(2, N_REC))


def test_mixed_rates_rejected(tmp_path):
    with pytest.raises(EdfFormatError):
        open_edf(write_edf(tmp_path / "a.edf", SIGS, n_records=2), signal_indices=[0, 2])


def test_annotations_and_continuous_time(tmp_path):
    p = write_edf(tmp_path / "a.edf", SIGS[:2], n_records=3, file_type="EDF+C",
                  annotations=[(0.5, 0, "lights off"), (1.25, 2.5, "arousal")])
    rec = open_edf(p)
    assert [(a.onset, a.duration, a.text) for a in rec.annotations] == [
        (0.5, 0.0, "lights off"), (1.25, 2.5, "arousal")]
    np.testing.assert_array_equal(rec.record_onsets, [0.0, 1.0, 2.0])
    assert rec.timestamps is None          # continuous: no time vector needed
    np.testing.assert_array_equal(rec.data[:, 1], _expected(1, 150))


def test_discontinuous_builds_timestamps(tmp_path):
    p = write_edf(tmp_path / "a.edf", SIGS[:1], n_records=3, file_type="EDF+D",
                  record_onsets=[0.0, 10.0, 11.0])
    rec = open_edf(p)
    assert rec.timestamps is not None and rec.timestamps.shape == (150,)
    assert rec.timestamps[0] == 0.0
    assert rec.timestamps[50] == 10.0
    assert abs(rec.timestamps[149] - (11.0 + 49 / 50)) < 1e-12


def test_engine_accepts_edf_source(tmp_path):
    from core.trace_engine import TraceEngine
    rec = open_edf(write_edf(tmp_path / "a.edf", SIGS, n_records=N_REC))
    eng = TraceEngine(n_channels=rec.n_channels, sample_rate=rec.sample_rate)
    eng.load_array_source(rec.data, rec.path)
    assert eng.total_samples == N_REC * 50
    assert eng.total_duration == N_REC
    seg = eng.get_channel_data(2, 1.0, 2.0)
    np.testing.assert_array_equal(seg, _expected(3, 100)[50:100])
