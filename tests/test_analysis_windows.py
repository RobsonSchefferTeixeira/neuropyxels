"""Analysis windows are resolved to absolute samples through the time
base, so results are the same with and without timestamps.npy."""

import numpy as np
import pytest

from core.trace_engine import TraceEngine
from core.psd_analyzer import PsdAnalyzer, PsdParams
from core.phase_amplitude import PhaseAmplitudeAnalyzer, PhaseAmplitudeParams

SR = 1000.0
N = 20_000
N_CH = 3


def _engine(tmp_path, with_timestamps):
    rng = np.random.default_rng(0)
    data = rng.integers(-500, 500, size=(N, N_CH), dtype=np.int16)
    # Separate folders: a memory-mapped file cannot be rewritten on Windows.
    folder = tmp_path / ("stamped" if with_timestamps else "plain")
    folder.mkdir(exist_ok=True)
    path = folder / "continuous.dat"
    path.write_bytes(data.tobytes())
    eng = TraceEngine(n_channels=N_CH, sample_rate=SR)
    eng.load_data_file(path)
    if with_timestamps:
        assert eng.set_timestamps_array(50.2096 + np.arange(N) / SR * (1 + 1e-4))
    return eng


@pytest.mark.parametrize("with_timestamps", [False, True])
def test_psd_whole_recording_reads_every_sample(tmp_path, with_timestamps):
    eng = _engine(tmp_path, with_timestamps)
    res = PsdAnalyzer(eng).compute(PsdParams(channel=1, use_whole_recording=True, target_sr=None))
    assert (res["start_sample"], res["end_sample"]) == (0, N)
    assert res["n_samples"] == N
    assert res["duration_s"] == pytest.approx(N / SR)


def test_psd_same_samples_with_and_without_timestamps(tmp_path):
    plain = _engine(tmp_path, False)
    stamped = _engine(tmp_path, True)
    s0, s1 = 4000, 9000
    r_plain = PsdAnalyzer(plain).compute(PsdParams(
        channel=0, start_time=plain.sample_to_time(s0), end_time=plain.sample_to_time(s1 - 1),
        target_sr=None))
    r_stamp = PsdAnalyzer(stamped).compute(PsdParams(
        channel=0, start_time=stamped.sample_to_time(s0), end_time=stamped.sample_to_time(s1 - 1),
        target_sr=None))
    assert (r_plain["start_sample"], r_plain["end_sample"]) == (s0, s1)
    assert (r_stamp["start_sample"], r_stamp["end_sample"]) == (s0, s1)
    assert np.allclose(r_plain["psd"], r_stamp["psd"])


def test_pac_refuses_channel_not_on_probe():
    probe = {"coordinates": {"channels": [0, 1, 2], "x": [0, 0, 0], "y": [0, 20, 40]},
             "shanks": {"ids": [0, 0, 0]}}
    raw = np.zeros((N, N_CH), dtype=np.int16)
    with pytest.raises(ValueError, match="not on the active probe"):
        PhaseAmplitudeAnalyzer(probe).compute(raw, SR, PhaseAmplitudeParams(channel=7))
