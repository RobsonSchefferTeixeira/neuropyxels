"""
phase_amplitude.py

Theta phase vs. amplitude coupling analysis, extracted from
neuropixels_phase_amplitude.py's PhaseAmplitudeAnalyzer.

Behavioral port: CSD computation, theta-phase Hilbert transform, wavelet
amplitude across a frequency range, and phase-binned normalized power are
all unchanged from the original. What's removed is the dependency on a
`viewer` object (self.viewer.data / self.viewer.sr) -- this version takes
raw data directly, so it works against any source (TraceEngine's memmap,
a plain numpy array, etc.) without knowing anything about Qt or matplotlib.

No GUI dependency. Safe to import from a Qt dialog or a script.

Usage
-----
    analyzer = PhaseAmplitudeAnalyzer(probe_data)
    results = analyzer.compute(
        raw_data=engine.data,        # (n_samples, n_channels) memmap/array
        sample_rate=engine.sr,
        channel=42,
        start_time=0.0,
        end_time=10.0,
    )
    # results['phase_center_bins'], results['frequencies'],
    # results['phase_energy_norm'] -> ready to render as a heatmap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from core.filters import bandpass_filter, hilbert
from core.wavelet_transform import compute_wavelet_transform, make_theta_matched_cycles
from core.csd import compute_csd as _compute_csd
from core.timebase import resolve_sample_window


@dataclass
class PhaseAmplitudeParams:
    """All tunable parameters for one analysis run. Defaults match the
    original PhaseAmplitudeAnalyzer's __init__ defaults."""
    channel: int
    start_time: float = 0.0
    end_time: float = 10.0
    # Absolute sample window [start_sample, end_sample). Set by the GUI
    # from the engine's time base; when None, start_time/end_time are
    # elapsed seconds from the first sample (see core/timebase.py).
    start_sample: int | None = None
    end_sample: int | None = None
    phase_low: float = 5.0
    phase_high: float = 10.0
    freq_low: float = 20.0
    freq_high: float = 200.0
    freq_step: float = 1.0
    min_cycles: float = 3.0
    max_cycles: float = 12.0
    fixed_cycles: bool = False
    theta_freq: float = 7.0
    target_sr: float = 1000.0
    use_csd: bool = False
    csd_spacing: float = 45.0  # µm


class PhaseAmplitudeAnalyzer:
    """
    Computes theta-phase-binned, frequency-resolved amplitude (phase-
    amplitude coupling) for one channel of a probe, optionally using
    Current Source Density (CSD) instead of the raw LFP.

    Constructed once per probe (geometry is fixed); call compute() with
    fresh raw data / parameters for each analysis run.
    """

    def __init__(self, probe_data: dict):
        coords = probe_data["coordinates"]
        shanks = probe_data.get("shanks", {})


        self.channels = np.asarray(coords["channels"], dtype=np.int64)
        self.xcoords = np.asarray(coords["x"], dtype=np.float64)
        self.ycoords = np.asarray(coords["y"], dtype=np.float64)

        if shanks.get("ids"):
            self.shank_ids = np.asarray(shanks["ids"], dtype=np.int64)
        else:
            self.shank_ids = np.zeros(len(self.channels), dtype=np.int64)

        self._probe_data = probe_data

    # ------------------------------------------------------------------
    # CSD
    # ------------------------------------------------------------------
    def check_csd_availability_distance(self, channel_idx: int, distance_um: float) -> dict:
        """Deprecated: delegates to core.csd.csd_available. Kept for
        the PAC dialog's status label; new code should call
        core.csd.csd_available directly."""
        from core.csd import csd_available
        return csd_available(channel_idx, self._probe_data, distance_um)
    
    # ------------------------------------------------------------------
    # Main analysis
    # ------------------------------------------------------------------

    def compute(self, raw_data: np.ndarray, sample_rate: float,
                params: PhaseAmplitudeParams) -> dict:
        """
        Parameters
        ----------
        raw_data : (n_samples, n_channels) array-like (e.g. a memmap)
        sample_rate : original sampling rate of raw_data, in Hz
        params : PhaseAmplitudeParams

        Returns
        -------
        dict with keys: frequencies, phase_center_bins, phase_energy,
        phase_energy_norm, theta_phase, channel, n_phase_bins, phase_bins,
        sample_rate (post-downsample), csd_info, use_csd.
        """
        sr = sample_rate
        channel_idx = params.channel
        if channel_idx not in self.channels:
            raise ValueError(
                f"Channel {channel_idx} is not on the active probe; "
                f"pick one of the probe's channels."
            )

        start_idx, end_idx = resolve_sample_window(params, sr, raw_data.shape[0])

        data_segment = raw_data[start_idx:end_idx, channel_idx].flatten().astype(np.float64)

        csd_info = None
        if params.use_csd:
            data_segment, csd_info = _compute_csd(
                channel_idx, data_segment, raw_data, self._probe_data,
                start_idx, sr,
                distance_um=params.csd_spacing,
            )

        # ---- Downsample (matches original: scipy.signal.decimate, fir) ----
        target_sr = params.target_sr
        if sr > target_sr:
            from scipy.signal import decimate
            dec_factor = int(np.round(sr / target_sr))
            if dec_factor < 1:
                dec_factor = 1
            actual_sr = sr / dec_factor
            data_segment = decimate(data_segment, dec_factor, ftype="fir")
            sr = actual_sr

        # ---- Theta phase via bandpass + Hilbert ----
        theta_filtered = bandpass_filter(
            data_segment, sr, params.phase_low, params.phase_high, order=4
        )
        theta_complex = hilbert(theta_filtered)
        theta_phase = np.angle(theta_complex)

        # ---- Wavelet amplitude across the frequency range ----
        freqvector = np.arange(params.freq_low, params.freq_high + params.freq_step,
                                params.freq_step)

        if params.fixed_cycles:
            n_cycles_vec = np.full(len(freqvector), params.min_cycles)
        else:
            n_cycles_vec = make_theta_matched_cycles(
                freqvector, theta_freq=params.theta_freq,
                min_cycles=params.min_cycles, max_cycles=params.max_cycles,
            )

        power = compute_wavelet_transform(
            data_segment, sampling_rate=sr, frequencies=freqvector,
            n_cycles=n_cycles_vec, normalization="L1", standardize=False,
            output="power",
        )

        # ---- Phase-binned, normalized power ----
        n_phase_bins = 90
        phase_bins = np.linspace(-math.pi, math.pi, n_phase_bins + 1)
        phase_dt = np.diff(phase_bins)
        phase_center_bins = phase_bins[:-1] + phase_dt / 2

        phase_energy = np.full((len(freqvector), n_phase_bins), np.nan)
        for pp in range(n_phase_bins):
            phase_idx = (theta_phase >= phase_bins[pp]) & (theta_phase <= phase_bins[pp + 1])
            if np.sum(phase_idx) > 0:
                phase_energy[:, pp] = np.nanmean(power[:, phase_idx], axis=1)

        phase_energy_means = np.reshape(
            np.repeat(np.nanmean(phase_energy, axis=1), phase_energy.shape[1]),
            phase_energy.shape,
        )
        phase_energy_norm = phase_energy / phase_energy_means

        return {
            "frequencies": freqvector,
            "phase_center_bins": phase_center_bins,
            "phase_energy": phase_energy,
            "phase_energy_norm": phase_energy_norm,
            "theta_phase": theta_phase,
            "channel": channel_idx,
            "n_phase_bins": n_phase_bins,
            "phase_bins": phase_bins,
            "sample_rate": sr,
            "csd_info": csd_info,
            # use_csd = CSD actually used; csd_requested = asked for
            # (see comodulogram.py).
            "use_csd": bool(params.use_csd and csd_info and csd_info.get("used")),
            "csd_requested": bool(params.use_csd),
        }

