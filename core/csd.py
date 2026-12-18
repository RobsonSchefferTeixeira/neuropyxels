"""
csd.py

Current Source Density (CSD) computation from LFP traces on a probe.

Consolidates what used to be spread across PhaseAmplitudeAnalyzer
(compute_csd / compute_csd_with_options) and the trace view's private
_compute_csd_for_channel. One sign convention, one neighbor rule, one
default distance, called by every consumer:
trace view, ripple detection, phase-amplitude coupling, and
comodulogram.

Sign convention
---------------
Extracellular CSD (Mitzdorf / Nicholson & Freeman):

    CSD_i = -σ · (v_above - 2·v_center + v_below) / spacing²

Positive at a current source, negative at a current sink. Conductivity
σ is normalized to 1.0 by default; the per-consumer gain in the trace
view and the wavelet/power normalizations elsewhere absorb the units.

Neighbor rule
-------------
For a center channel:

  - Same shank as the center.
  - Same x-coordinate as the center (excludes lateral siblings at the
    same depth, which are not depth-derivative neighbors).
  - Strictly different y from the center.
  - |y_gap| <= 3 × distance_um (three times the requested distance is
    a hard cap; beyond that the Laplacian is meaningless).
  - Among candidates above (y > center_y), the one whose y is closest
    to (center_y + distance_um) is chosen.
  - Among candidates below (y < center_y), the one whose y is closest
    to (center_y - distance_um) is chosen.

If either above or below is missing, CSD is unavailable for this
channel at this distance. This happens for edge channels and at gaps
in the probe.

Time window
-----------
compute() takes the absolute sample index of center_signal[0]. The
neighbors are read over exactly the same samples,
[start_sample, start_sample + len(center_signal)). It used to take
start/end *times* and convert them with t * sample_rate, which read the
neighbors from the wrong place whenever timestamps.npy was loaded
(display times then start at the Open Ephys clock, not at 0). Callers
that work in display time must convert with TraceEngine /
core.timebase.TimeBase, never with t * sample_rate.

No GUI dependency.
"""

from __future__ import annotations

import numpy as np

from core.filters import bandpass_filter


DEFAULT_CSD_DISTANCE_UM = 45.0
DEFAULT_CONDUCTIVITY = 1.0

_EEG_CSD_MESSAGE = (
    "Laminar CSD is not defined for EEG layouts (it needs a linear "
    "depth array)."
)


class CSDComputer:
    """Computes 3-point Laplacian CSD for one channel of a probe.

    Constructed once per probe (geometry is fixed); call compute()
    with fresh raw data / time windows for each analysis run.
    """

    def __init__(self, probe_data: dict):
        coords = probe_data["coordinates"]
        shanks = probe_data.get("shanks", {})

        # The 3-point laminar Laplacian assumes a linear depth array.
        # On an EEG head map, "same x, different y" would pair e.g.
        # Fz-Cz-Pz and produce a number with no physical meaning, so
        # CSD is reported as unavailable for EEG layouts.
        self.layout = probe_data.get("layout", "probe")

        self.channels = np.asarray(coords["channels"], dtype=np.int64)
        self.xcoords = np.asarray(coords["x"], dtype=np.float64)
        self.ycoords = np.asarray(coords["y"], dtype=np.float64)

        if shanks.get("ids"):
            self.shank_ids = np.asarray(shanks["ids"], dtype=np.int64)
        else:
            self.shank_ids = np.zeros(len(self.channels), dtype=np.int64)

        # Fast per-channel lookup
        self._chan_to_idx = {
            int(ch): i for i, ch in enumerate(self.channels)
        }

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    def is_available(self, channel: int, distance_um: float = DEFAULT_CSD_DISTANCE_UM) -> dict:
        """Report whether CSD can be computed for `channel` at
        `distance_um`. Same shape as
        PhaseAmplitudeAnalyzer.check_csd_availability_distance so the
        callers can swap without changes.
        """
        if self.layout == "eeg":
            return {"available": False, "message": _EEG_CSD_MESSAGE}
        idx = self._chan_to_idx.get(int(channel))
        if idx is None:
            return {
                "available": False,
                "message": f"Channel {channel} not found.",
            }

        center_shank = int(self.shank_ids[idx])
        center_y = float(self.ycoords[idx])
        center_x = float(self.xcoords[idx])

        if distance_um <= 0:
            return {"available": False, "message": "distance_um must be positive."}

        max_gap = 3.0 * distance_um

        same_shank = self.shank_ids == center_shank
        same_x = np.isclose(self.xcoords, center_x)
        different_y = self.ycoords != center_y
        within_gap = np.abs(self.ycoords - center_y) <= max_gap
        pool_mask = same_shank & same_x & different_y & within_gap
        pool_mask[idx] = False
        pool_idx = np.where(pool_mask)[0]

        def _pick_side(target_y, side):
            if len(pool_idx) == 0:
                return None
            pool_y = self.ycoords[pool_idx]
            side_idx = pool_idx[pool_y > center_y] if side == "above" else pool_idx[pool_y < center_y]
            if len(side_idx) == 0:
                return None
            side_y = self.ycoords[side_idx]
            return int(side_idx[int(np.argmin(np.abs(side_y - target_y)))])

        above_idx = _pick_side(center_y + distance_um, "above")
        below_idx = _pick_side(center_y - distance_um, "below")

        if above_idx is None and below_idx is None:
            return {
                "available": False,
                "message": (
                    f"No same-shank, same-x neighbors within "
                    f"{max_gap:.0f} µm of CH{channel}."
                ),
            }
        if above_idx is None:
            return {
                "available": False,
                "message": (
                    f"No same-shank, same-x channel above CH{channel} "
                    f"within {max_gap:.0f} µm."
                ),
            }
        if below_idx is None:
            return {
                "available": False,
                "message": (
                    f"No same-shank, same-x channel below CH{channel} "
                    f"within {max_gap:.0f} µm."
                ),
            }

        above_y = float(self.ycoords[above_idx])
        below_y = float(self.ycoords[below_idx])
        above_dist = above_y - center_y
        below_dist = center_y - below_y

        return {
            "available": True,
            "message": (
                f"Above CH{int(self.channels[above_idx])} "
                f"(y={above_y:.0f}, gap {above_dist:.0f} µm), "
                f"below CH{int(self.channels[below_idx])} "
                f"(y={below_y:.0f}, gap {below_dist:.0f} µm)."
            ),
            "above_channel": int(self.channels[above_idx]),
            "below_channel": int(self.channels[below_idx]),
            "above_dist": float(above_dist),
            "below_dist": float(below_dist),
        }

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def compute(
        self,
        center_channel: int,
        center_signal: np.ndarray,
        raw_data,
        start_sample: int,
        sample_rate: float,
        *,
        distance_um: float = DEFAULT_CSD_DISTANCE_UM,
        conductivity: float = DEFAULT_CONDUCTIVITY,
        band_low: float = 0.0,
        band_high: float = 0.0,
    ) -> tuple[np.ndarray, dict]:
        """Compute 3-point Laplacian CSD for one channel.

        Parameters
        ----------
        center_channel : int
        center_signal : 1-D ndarray
            The center channel's raw trace, at the original sample rate,
            starting at absolute sample start_sample.
        raw_data : (n_samples, n_channels)
            Full source array (memmap ok). Used to fetch the above and
            below neighbor traces over the same samples.
        start_sample : int
            Absolute sample index of center_signal[0].
        sample_rate : float
            Original sample rate of raw_data.
        distance_um : float
            Requested distance to the neighbors. The 3 × cap and the
            "closest to requested" selection rule use it directly.
        conductivity : float
            σ in the CSD formula. Normalized to 1.0 by default.
        band_low, band_high : float
            Optional bandpass pre-filter applied to center, above, and
            below before the Laplacian. Both must be > 0 and
            band_high < nyquist for the filter to apply.

        Returns
        -------
        (csd_signal, info)
            csd_signal is the same length as center_signal.
            info["used"] is False when CSD is not computable; in that
            case csd_signal is the original center_signal.
            info["reason"] explains the failure.
            When used=True, info also contains above_channel,
            below_channel, above_distance, below_distance, spacing,
            center_channel, center_y, center_x, above_y, below_y,
            band_low, band_high, band_applied.
        """
        if self.layout == "eeg":
            return center_signal, {"used": False, "reason": _EEG_CSD_MESSAGE}
        idx = self._chan_to_idx.get(int(center_channel))
        if idx is None:
            return center_signal, {"used": False, "reason": "Channel not found"}

        center_shank = int(self.shank_ids[idx])
        center_y = float(self.ycoords[idx])
        center_x = float(self.xcoords[idx])

        if distance_um <= 0:
            return center_signal, {
                "used": False,
                "reason": f"distance_um must be positive, got {distance_um}",
            }

        max_gap = 3.0 * distance_um
        same_shank = self.shank_ids == center_shank
        same_x = np.isclose(self.xcoords, center_x)
        different_y = self.ycoords != center_y
        within_gap = np.abs(self.ycoords - center_y) <= max_gap
        pool_mask = same_shank & same_x & different_y & within_gap
        pool_mask[idx] = False
        pool_idx = np.where(pool_mask)[0]

        def _pick_side(target_y, side):
            if len(pool_idx) == 0:
                return None
            pool_y = self.ycoords[pool_idx]
            side_idx = pool_idx[pool_y > center_y] if side == "above" else pool_idx[pool_y < center_y]
            if len(side_idx) == 0:
                return None
            side_y = self.ycoords[side_idx]
            return int(side_idx[int(np.argmin(np.abs(side_y - target_y)))])

        above_idx = _pick_side(center_y + distance_um, "above")
        below_idx = _pick_side(center_y - distance_um, "below")

        if above_idx is None or below_idx is None:
            reasons = []
            if above_idx is None:
                reasons.append(
                    f"no same-shank, same-x channel above within {max_gap:.0f} µm"
                )
            if below_idx is None:
                reasons.append(
                    f"no same-shank, same-x channel below within {max_gap:.0f} µm"
                )
            return center_signal, {"used": False, "reason": "; ".join(reasons)}

        above_ch = int(self.channels[above_idx])
        below_ch = int(self.channels[below_idx])
        above_y = float(self.ycoords[above_idx])
        below_y = float(self.ycoords[below_idx])
        above_dist = above_y - center_y
        below_dist = center_y - below_y

        if above_dist <= 0 or below_dist <= 0:
            return center_signal, {
                "used": False,
                "reason": (
                    f"non-positive neighbor gaps "
                    f"(above={above_dist}, below={below_dist})"
                ),
            }

        center = np.asarray(center_signal, dtype=np.float64).reshape(-1)
        start_idx = int(start_sample)
        end_idx = start_idx + center.size
        if start_idx < 0 or end_idx > raw_data.shape[0] or center.size < 2:
            return center_signal, {
                "used": False,
                "reason": (
                    f"sample range [{start_idx}, {end_idx}) is outside the "
                    f"recording (0..{raw_data.shape[0]}) or too short"
                ),
            }

        above_signal = np.asarray(raw_data[start_idx:end_idx, above_ch], dtype=np.float64).reshape(-1)
        below_signal = np.asarray(raw_data[start_idx:end_idx, below_ch], dtype=np.float64).reshape(-1)

        band_applied = False
        nyq = sample_rate / 2.0
        if band_low > 0 and band_high > band_low and band_high < nyq:
            above_signal = bandpass_filter(above_signal, sample_rate, band_low, band_high)
            below_signal = bandpass_filter(below_signal, sample_rate, band_low, band_high)
            center = bandpass_filter(center, sample_rate, band_low, band_high)
            band_applied = True

        spacing_um = (above_dist + below_dist) / 2.0

        # Extracellular CSD convention: CSD = -σ · ∇²φ.
        csd_signal = -float(conductivity) * (
            above_signal - 2.0 * center + below_signal
        ) / (spacing_um ** 2)

        info = {
            "used": True,
            "center_channel": int(center_channel),
            "above_channel": above_ch,
            "below_channel": below_ch,
            "above_distance": float(above_dist),
            "below_distance": float(below_dist),
            "spacing": float(spacing_um),
            "above_y": above_y,
            "below_y": below_y,
            "center_y": center_y,
            "center_x": center_x,
            "band_low": band_low,
            "band_high": band_high,
            "band_applied": band_applied,
            "distance_requested": float(distance_um),
            "conductivity": float(conductivity),
        }
        return csd_signal, info


# ----------------------------------------------------------------------
# Module-level convenience wrappers
# ----------------------------------------------------------------------

def compute_csd(
    center_channel: int,
    center_signal: np.ndarray,
    raw_data,
    probe_data: dict,
    start_sample: int,
    sample_rate: float,
    *,
    distance_um: float = DEFAULT_CSD_DISTANCE_UM,
    conductivity: float = DEFAULT_CONDUCTIVITY,
    band_low: float = 0.0,
    band_high: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """One-shot convenience wrapper. Builds a CSDComputer each call.
    For per-frame use (trace view), hold a CSDComputer instance and
    call .compute() directly to avoid re-parsing the probe geometry."""
    return CSDComputer(probe_data).compute(
        center_channel, center_signal, raw_data,
        start_sample, sample_rate,
        distance_um=distance_um, conductivity=conductivity,
        band_low=band_low, band_high=band_high,
    )


def csd_signal(
    center_channel: int,
    center_signal: np.ndarray,
    raw_data,
    probe_data: dict,
    start_sample: int,
    sample_rate: float,
    *,
    distance_um: float = DEFAULT_CSD_DISTANCE_UM,
) -> np.ndarray | None:
    """Return the CSD trace, or None when CSD is not computable."""
    csd, info = compute_csd(
        center_channel, center_signal, raw_data, probe_data,
        start_sample, sample_rate, distance_um=distance_um,
    )
    if not info.get("used", False):
        return None
    return csd


def csd_available(
    channel: int,
    probe_data: dict,
    distance_um: float = DEFAULT_CSD_DISTANCE_UM,
) -> dict:
    """Return {"available": bool, "message": str, ...} for a channel."""
    return CSDComputer(probe_data).is_available(channel, distance_um)