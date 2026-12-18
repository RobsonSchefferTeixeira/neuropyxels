"""Ripple detection on synthetic bursts (core/ripple_detector.py)."""

import numpy as np
import pytest

from core.ripple_detector import RippleDetector, RippleParams, exclusion_mask

SR = 2000.0
DURATION_S = 20.0
BURST_HZ = 170.0
BURST_MS = 60.0
BURST_CENTERS_S = [3.0, 8.0, 14.0]
SEED = 1234


def _signal(burst_centers=BURST_CENTERS_S, amplitude=60.0):
    rng = np.random.default_rng(SEED)
    n = int(DURATION_S * SR)
    t = np.arange(n) / SR
    x = rng.normal(0.0, 5.0, n)
    half = BURST_MS / 2000.0
    for c in burst_centers:
        m = np.abs(t - c) <= half
        # Gaussian-windowed 170 Hz burst
        x[m] += amplitude * np.exp(-((t[m] - c) / (half / 2)) ** 2) * np.sin(2 * np.pi * BURST_HZ * t[m])
    return x


def test_detects_each_burst_once():
    events = RippleDetector().detect(_signal(), SR, RippleParams(), channel=7)
    assert len(events) == len(BURST_CENTERS_S)
    for ev, c in zip(events, BURST_CENTERS_S):
        assert ev.channel == 7
        assert ev.start_sample <= ev.peak_sample <= ev.end_sample
        assert abs(ev.peak_sample / SR - c) < 0.02


def test_thresholds_match_detection_baseline():
    det = RippleDetector()
    params = RippleParams()
    x = _signal()
    env = det.compute_envelope(det.apply_ripple_filter(x, SR, params), SR, params)
    mask = np.zeros(env.size, dtype=bool)
    mask[: env.size // 2] = True
    thr = det.envelope_thresholds(env, params, mask)
    base = env[~mask]
    assert thr["baseline_mean"] == pytest.approx(base.mean())
    assert thr["baseline_sd"] == pytest.approx(base.std())
    assert thr["peak_threshold"] == pytest.approx(base.mean() + params.peak_threshold_sd * base.std())
    assert thr["baseline_n_samples"] == base.size
    assert det.envelope_thresholds(env, params, np.ones(env.size, bool)) is None


def test_excluded_interval_suppresses_detection():
    det = RippleDetector()
    x = _signal()
    lo = int((BURST_CENTERS_S[1] - 0.5) * SR)
    hi = int((BURST_CENTERS_S[1] + 0.5) * SR)
    mask = exclusion_mask(x.size, 0, [(lo, hi)])
    events = det.detect(x, SR, RippleParams(), exclude_mask=mask)
    peaks = [e.peak_sample for e in events]
    assert not any(lo <= p <= hi for p in peaks)
    assert len(events) == len(BURST_CENTERS_S) - 1


def test_exclusion_mask_offsets_and_inclusive_end():
    m = exclusion_mask(10, 100, [(102, 104)])
    assert m.tolist() == [False, False, True, True, True] + [False] * 5
    assert exclusion_mask(10, 100, [(0, 50)]) is None          # outside window
    assert exclusion_mask(10, 100, []) is None
    m = exclusion_mask(10, 100, [(95, 101), (108, 200)])       # clipped at both ends
    assert m.tolist() == [True, True] + [False] * 6 + [True, True]


def test_filter_rejects_band_above_nyquist():
    with pytest.raises(ValueError):
        RippleDetector().apply_ripple_filter(np.zeros(100), 400.0, RippleParams())
