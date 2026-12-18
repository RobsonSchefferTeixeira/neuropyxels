"""3-point laminar CSD (core/csd.py): sign, scale, neighbor rule and,
above all, that neighbors are read over the same samples as the center.
"""

import numpy as np
import pytest

from core.csd import CSDComputer, compute_csd

SR = 1000.0
SPACING = 20.0                   # µm between contacts
N_CONTACTS = 11
N_SAMPLES = 4000
A = 0.5                          # curvature of the potential


def _probe(layout=None):
    # Channel ids deliberately not equal to row order, to catch any
    # confusion between channel id and coordinate index.
    channels = list(range(N_CONTACTS))[::-1]
    probe = {
        "coordinates": {
            "channels": channels,
            "x": [0.0] * N_CONTACTS,
            "y": [SPACING * i for i in range(N_CONTACTS)],
        },
        "shanks": {"ids": [0] * N_CONTACTS},
    }
    if layout:
        probe["layout"] = layout
    return probe


def _raw():
    """phi(y, t) = A * y^2 * g(t) + 3 y, with g varying over time, laid
    out as (samples, channels). Its depth-Laplacian is 2 A g(t)."""
    probe = _probe()
    t = np.arange(N_SAMPLES) / SR
    g = np.sin(2 * np.pi * 3.0 * t) + 0.25 * t          # non-periodic
    raw = np.zeros((N_SAMPLES, N_CONTACTS))
    for ch, y in zip(probe["coordinates"]["channels"], probe["coordinates"]["y"]):
        raw[:, ch] = A * y ** 2 * g + 3.0 * y
    return raw, g


def _center_channel_at_row(row):
    return _probe()["coordinates"]["channels"][row]


def test_sign_and_scale():
    raw, g = _raw()
    ch = _center_channel_at_row(5)
    s0, s1 = 1000, 2500
    csd, info = CSDComputer(_probe()).compute(
        ch, raw[s0:s1, ch], raw, s0, SR, distance_um=SPACING)
    assert info["used"]
    assert info["spacing"] == pytest.approx(SPACING)
    # CSD = -sigma * d2phi/dy2 = -2 A g(t)   (sigma = 1)
    assert np.allclose(csd, -2.0 * A * g[s0:s1], atol=1e-9)


def test_neighbors_read_from_the_same_samples():
    """With a time-varying potential, reading the neighbors from a
    shifted window (the old t*sr bug under timestamps) breaks this."""
    raw, g = _raw()
    ch = _center_channel_at_row(4)
    for s0 in (0, 1, 777, N_SAMPLES - 300):
        center = raw[s0:s0 + 300, ch]
        csd, info = CSDComputer(_probe()).compute(ch, center, raw, s0, SR, distance_um=SPACING)
        assert info["used"]
        assert len(csd) == len(center)
        assert np.allclose(csd, -2.0 * A * g[s0:s0 + 300], atol=1e-9)


def test_module_wrapper_matches_method():
    raw, _ = _raw()
    ch = _center_channel_at_row(6)
    a, _ = compute_csd(ch, raw[10:200, ch], raw, _probe(), 10, SR, distance_um=SPACING)
    b, _ = CSDComputer(_probe()).compute(ch, raw[10:200, ch], raw, 10, SR, distance_um=SPACING)
    assert np.array_equal(a, b)


def test_edge_channel_unavailable():
    raw, _ = _raw()
    ch = _center_channel_at_row(0)
    out, info = CSDComputer(_probe()).compute(ch, raw[:100, ch], raw, 0, SR, distance_um=SPACING)
    assert not info["used"]
    assert np.array_equal(out, raw[:100, ch])


def test_window_outside_recording_is_reported():
    raw, _ = _raw()
    ch = _center_channel_at_row(5)
    _, info = CSDComputer(_probe()).compute(ch, raw[:100, ch], raw, N_SAMPLES - 10, SR,
                                            distance_um=SPACING)
    assert not info["used"]
    assert "outside" in info["reason"]


def test_eeg_layout_never_computes_csd():
    raw, _ = _raw()
    ch = _center_channel_at_row(5)
    _, info = CSDComputer(_probe("eeg")).compute(ch, raw[:100, ch], raw, 0, SR)
    assert not info["used"]


def test_old_time_based_call_fails_loudly():
    """compute(ch, sig, raw, start_time, end_time, sr, ...) used to be
    the signature; it must not silently run with shifted arguments."""
    raw, _ = _raw()
    ch = _center_channel_at_row(5)
    with pytest.raises(TypeError):
        CSDComputer(_probe()).compute(ch, raw[:100, ch], raw, 0.0, 0.1, SR)
