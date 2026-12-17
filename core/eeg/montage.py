"""
core/eeg/montage.py

EEG channel-label parsing and 2-D head-map positions.

Electrode positions
-------------------
Positions are an IDEALIZED 10-10 layout on a unit sphere, generated
from the system's own geometric definition rather than copied from a
measured template:

  * Midline (nasion -> inion) electrodes sit at fixed polar angles from
    the vertex (Cz = 0 deg): Fpz 72, AFz 54, Fz 36, FCz 18, Cz 0, CPz 18,
    Pz 36, POz 54, Oz 72 (back half mirrored), Nz/Iz 90.
  * The "10 % ring" (polar 72 deg) carries Fp1, AF7, F7, FT7, T7, TP7,
    P7, PO7, O1 at azimuths 18, 36, ..., 162 deg from the front.
  * The lower ring (polar 90 deg) carries F9, FT9, T9, TP9, P9, PO9.
  * Row electrodes (F1, F3, F5 between Fz and F7, etc.) are placed at
    1/4, 2/4, 3/4 of the great-circle arc between the midline electrode
    and the ring electrode of that row.

The 2-D map is an azimuthal-equidistant projection around the vertex:
radius = polar_angle / 90 deg, so the head outline (radius 1) passes
through Nz, T9/T10 and Iz, and Fpz/T7/Oz lie at radius 0.8. Nose up,
subject's left on the left of the screen (x > 0 = right hemisphere).

These positions are for DISPLAY and channel picking only. They are not
digitized positions and must not be used for source localization.

Ear / mastoid reference electrodes (A1/A2, M1/M2) are not part of the
scalp grid; they are drawn schematically next to the ears.

Channel labels
--------------
EDF labels come in many styles. parse_eeg_label() handles the common
ones:

    "Fp1"  "FP1"  "EEG Fp1"  "EEG Fp1-REF"  "Fp1-A2"  "C3-M2"   -> referential at Fp1/C3
    "Fp1-F3"  "EEG F3-C3"                                         -> bipolar, midpoint
    "EOG LOC-A2"  "ECG"  "EMG1"  "SpO2"  "Pulse"                  -> not placed (auxiliary)

Old 10-20 names T3/T4/T5/T6 are mapped to T7/T8/P7/P8 positions; the
label shown to the user is always the file's own label.

Standard library only (no numpy), so it can be tested without the
scientific stack.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


# Head radius in display units. The probe-map widget's padding and
# marker logic were written for micrometre-scale numbers; 100 keeps the
# head map in a comparable numeric range.
HEAD_RADIUS = 100.0

# Display-group ids stored in probe_data["shanks"]["ids"] for EEG.
# The probe map colors channels by this id when more than one is
# present, which visually separates scalp from auxiliary channels.
GROUP_SCALP = 0
GROUP_AUX = 1

# Type prefixes found in EDF labels ("EEG Fp1-REF", "EOG LOC-A2").
_SCALP_PREFIXES = ("EEG",)
_AUX_PREFIXES = (
    "EOG", "ECG", "EKG", "EMG", "RESP", "RES", "RESPIRATION", "SAO2",
    "SPO2", "PLETH", "PULSE", "TEMP", "POS", "POSITION", "SNORE",
    "FLOW", "THOR", "ABDO", "ABD", "CHEST", "LIGHT", "PHOTIC", "MIC",
    "ACC", "DC", "TRIG", "STATUS", "EVENT",
)

# Reference-like second tokens: "Fp1-REF", "C3-A2", "Fz-AVG" are
# referential recordings at the FIRST electrode, not bipolar pairs.
_REFERENCE_TOKENS = {
    "REF", "REFERENCE", "AVG", "AVE", "AV", "AR", "CAR", "LE", "RE",
    "LER", "A1", "A2", "M1", "M2", "A1A2", "M1M2", "EAR", "EARS",
    "LINKED", "COM", "COMMON", "GND", "N",
}

_OLD_NAME_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


# ----------------------------------------------------------------------
# Sphere helpers
# ----------------------------------------------------------------------

def _vec(polar_deg: float, azimuth_deg: float) -> tuple[float, float, float]:
    """Unit vector for (polar angle from vertex, azimuth from front,
    positive towards the subject's right). Frame: x right, y anterior
    (nose), z up (vertex)."""
    p = math.radians(polar_deg)
    a = math.radians(azimuth_deg)
    return (math.sin(p) * math.sin(a), math.sin(p) * math.cos(a), math.cos(p))


def _normalize(v):
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if n == 0:
        return (0.0, 0.0, 1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _slerp(a, b, t: float):
    """Spherical linear interpolation between unit vectors a and b."""
    dot = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))
    omega = math.acos(dot)
    if omega < 1e-9:
        return a
    s = math.sin(omega)
    wa = math.sin((1 - t) * omega) / s
    wb = math.sin(t * omega) / s
    return _normalize((wa * a[0] + wb * b[0],
                       wa * a[1] + wb * b[1],
                       wa * a[2] + wb * b[2]))


def _project(v) -> tuple[float, float]:
    """Azimuthal-equidistant projection around the vertex. Returns
    (x, y) with the head outline at radius 1."""
    polar = math.degrees(math.acos(max(-1.0, min(1.0, v[2]))))
    r = polar / 90.0
    az = math.atan2(v[0], v[1])
    return (r * math.sin(az), r * math.cos(az))


# ----------------------------------------------------------------------
# Idealized 10-10 table
# ----------------------------------------------------------------------

# (row prefix, midline name, midline polar (front +, back -),
#  ring name used for k == 7, ring azimuth magnitude)
_ROWS = [
    ("AF", "AFz", 54.0, "AF7", 36.0),
    ("F", "Fz", 36.0, "F7", 54.0),
    ("FC", "FCz", 18.0, "FT7", 72.0),
    ("C", "Cz", 0.0, "T7", 90.0),
    ("CP", "CPz", -18.0, "TP7", 108.0),
    ("P", "Pz", -36.0, "P7", 126.0),
    ("PO", "POz", -54.0, "PO7", 144.0),
]

_MIDLINE = {
    "Nz": (90.0, 0.0), "Fpz": (72.0, 0.0), "AFz": (54.0, 0.0),
    "Fz": (36.0, 0.0), "FCz": (18.0, 0.0), "Cz": (0.0, 0.0),
    "CPz": (18.0, 180.0), "Pz": (36.0, 180.0), "POz": (54.0, 180.0),
    "Oz": (72.0, 180.0), "Iz": (90.0, 180.0),
}

# Lower ring (polar 90 deg), left-side names with |azimuth|.
_LOWER_RING = [("F9", 54.0), ("FT9", 72.0), ("T9", 90.0),
               ("TP9", 108.0), ("P9", 126.0), ("PO9", 144.0)]


def _midline_vec(polar_signed: float):
    """Midline position from a signed polar angle (front positive)."""
    if polar_signed >= 0:
        return _vec(polar_signed, 0.0)
    return _vec(-polar_signed, 180.0)


def _right_name(left_name: str) -> str:
    """Mirror an odd-numbered (left) electrode name to the right side:
    F3 -> F4, FT7 -> FT8, Fp1 -> Fp2, PO9 -> PO10."""
    i = len(left_name)
    while i > 0 and left_name[i - 1].isdigit():
        i -= 1
    return left_name[:i] + str(int(left_name[i:]) + 1)


def _build_1010_positions() -> dict[str, tuple[float, float]]:
    vecs: dict[str, tuple[float, float, float]] = {}

    for name, (polar, az) in _MIDLINE.items():
        vecs[name] = _vec(polar, az)

    # 10 % ring endpoints of the two rows that have no inner electrodes.
    vecs["Fp1"] = _vec(72.0, -18.0)
    vecs["O1"] = _vec(72.0, -162.0)

    for prefix, mid_name, mid_polar, ring_name, ring_az in _ROWS:
        mid = _midline_vec(mid_polar)
        ring = _vec(72.0, -ring_az)
        for k in (1, 3, 5, 7):
            name = ring_name if k == 7 else f"{prefix}{k}"
            vecs[name] = ring if k == 7 else _slerp(mid, ring, (k + 1) / 8.0)

    for name, az in _LOWER_RING:
        vecs[name] = _vec(90.0, -az)

    # Mirror every left-hemisphere (odd-numbered) electrode.
    for name in list(vecs.keys()):
        if name[-1].isdigit() and int(name[-1]) % 2 == 1:
            v = vecs[name]
            vecs[_right_name(name)] = (-v[0], v[1], v[2])

    positions = {name: _project(v) for name, v in vecs.items()}

    # Schematic reference electrodes (ears / mastoids), outside the
    # scalp grid, drawn next to the ear outlines.
    positions["A1"] = (-1.12, 0.0)
    positions["A2"] = (1.12, 0.0)
    positions["M1"] = (-1.06, -0.28)
    positions["M2"] = (1.06, -0.28)
    return positions


STANDARD_1010: dict[str, tuple[float, float]] = _build_1010_positions()

# Case-insensitive lookup: "FP1" -> "Fp1", "fcz" -> "FCz", "T3" -> "T7".
_CANONICAL: dict[str, str] = {name.upper(): name for name in STANDARD_1010}
for _old, _new in _OLD_NAME_ALIASES.items():
    _CANONICAL[_old] = _new

_REFERENCE_ELECTRODES = {"A1", "A2", "M1", "M2"}


def canonical_electrode(token: str) -> str | None:
    """Return the canonical 10-10 name for a label token, or None."""
    return _CANONICAL.get(token.strip().upper())


# ----------------------------------------------------------------------
# Label parsing
# ----------------------------------------------------------------------

@dataclass
class ParsedLabel:
    raw: str                       # label exactly as stored in the file
    display: str                   # shown in the UI (type prefix removed)
    kind: str                      # "referential" | "bipolar" | "aux"
    electrode: str | None = None   # canonical position name (referential)
    pair: tuple[str, str] | None = None   # canonical names (bipolar)


def _split_type_prefix(label: str) -> tuple[str | None, str]:
    """'EEG Fp1-REF' -> ('EEG', 'Fp1-REF'); 'Fp1' -> (None, 'Fp1')."""
    parts = label.split(None, 1)
    if len(parts) == 2:
        head = parts[0].upper()
        if head in _SCALP_PREFIXES or head in _AUX_PREFIXES:
            return head, parts[1].strip()
    return None, label


def parse_eeg_label(label: str) -> ParsedLabel:
    raw = label
    text = label.strip()
    prefix, body = _split_type_prefix(text)
    display = body if prefix in _SCALP_PREFIXES else text

    if prefix is not None and prefix not in _SCALP_PREFIXES:
        return ParsedLabel(raw=raw, display=display, kind="aux")
    if body.split(None, 1)[0].upper() in _AUX_PREFIXES if body else False:
        return ParsedLabel(raw=raw, display=display, kind="aux")

    tokens = [t for t in body.replace(":", "-").split("-") if t.strip()]
    if not tokens:
        return ParsedLabel(raw=raw, display=display, kind="aux")

    first = canonical_electrode(tokens[0])
    if first is None:
        return ParsedLabel(raw=raw, display=display, kind="aux")

    if len(tokens) == 1:
        return ParsedLabel(raw=raw, display=display, kind="referential",
                           electrode=first)

    second_token = tokens[1].strip().upper()
    second = canonical_electrode(tokens[1])
    if (second_token in _REFERENCE_TOKENS or second is None
            or second in _REFERENCE_ELECTRODES or first in _REFERENCE_ELECTRODES):
        return ParsedLabel(raw=raw, display=display, kind="referential",
                           electrode=first)

    return ParsedLabel(raw=raw, display=display, kind="bipolar",
                       pair=(first, second))


# ----------------------------------------------------------------------
# Probe-dict construction
# ----------------------------------------------------------------------

@dataclass
class MontageLayout:
    """Result of laying out a list of channel labels on the head map.
    All coordinates are in head-radius units (head outline = 1)."""
    labels: list[str]
    x: list[float]
    y: list[float]
    groups: list[int]
    kinds: list[str]
    bipolar_segments: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    position_source: str = "idealized 10-10"


def _aux_slot(i: int, per_row: int = 6) -> tuple[float, float]:
    """Positions for channels that cannot be placed on the scalp:
    rows below the head outline."""
    row, col = divmod(i, per_row)
    x = (col - (per_row - 1) / 2.0) * 0.36
    y = -1.40 - 0.28 * row
    return (x, y)


def layout_labels(labels: list[str],
                  custom_positions: dict[str, tuple[float, float]] | None = None
                  ) -> MontageLayout:
    """Lay out channel labels on the head map.

    custom_positions, when given, maps electrode names (case-insensitive)
    or full channel labels to (x, y) in head-radius units and takes
    precedence over the idealized 10-10 table.
    """
    table = STANDARD_1010
    custom = {}
    if custom_positions:
        custom = {str(k).strip().upper(): (float(v[0]), float(v[1]))
                  for k, v in custom_positions.items()}

    def lookup(name: str) -> tuple[float, float] | None:
        if name.upper() in custom:
            return custom[name.upper()]
        return table.get(name)

    xs, ys, groups, kinds, shown = [], [], [], [], []
    segments: dict[int, tuple[float, float, float, float]] = {}
    occupied: dict[tuple[float, float], int] = {}
    n_aux = 0

    for idx, label in enumerate(labels):
        parsed = parse_eeg_label(label)
        pos = None

        # A custom entry for the full channel label wins over parsing.
        full_key = parsed.display.strip().upper()
        if full_key in custom:
            pos = custom[full_key]
        elif parsed.kind == "referential":
            pos = lookup(parsed.electrode)
        elif parsed.kind == "bipolar":
            a, b = lookup(parsed.pair[0]), lookup(parsed.pair[1])
            if a is not None and b is not None:
                pos = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
                segments[idx] = (a[0], a[1], b[0], b[1])

        if pos is None:
            pos = _aux_slot(n_aux)
            n_aux += 1
            groups.append(GROUP_AUX)
            kinds.append("aux")
        else:
            groups.append(GROUP_SCALP)
            kinds.append(parsed.kind)
            # Two channels on the same electrode (e.g. "C3-A2" and
            # "C3-M2"): nudge later ones so both stay clickable.
            key = (round(pos[0], 4), round(pos[1], 4))
            n_dupes = occupied.get(key, 0)
            occupied[key] = n_dupes + 1
            if n_dupes:
                pos = (pos[0] + 0.07 * n_dupes, pos[1] - 0.05 * n_dupes)

        xs.append(pos[0])
        ys.append(pos[1])
        shown.append(parsed.display)

    return MontageLayout(
        labels=shown, x=xs, y=ys, groups=groups, kinds=kinds,
        bipolar_segments=segments,
        position_source="custom" if custom else "idealized 10-10",
    )


def build_eeg_probe_data(labels: list[str], sample_rate: float,
                         name: str = "EEG",
                         custom_positions: dict[str, tuple[float, float]] | None = None,
                         extra: dict | None = None) -> dict:
    """Return a probe dict in the same shape as
    probe_extractor.extract_probes_from_settings()["probes"][key], so
    the rest of the app (trace view, dialogs, export) can consume it.

    EEG-specific additions:
        "layout": "eeg"                  -> head map instead of probe map,
                                            laminar CSD disabled
        "channel_labels": [...]          -> display names per channel
        "eeg": {...}                     -> montage details

    Coordinates are head-radius units * HEAD_RADIUS (not micrometres).
    "channels" are column indices into the reader's data source.
    """
    layout = layout_labels(labels, custom_positions)
    n = len(labels)
    xs = [v * HEAD_RADIUS for v in layout.x]
    ys = [v * HEAD_RADIUS for v in layout.y]
    segments = {
        int(i): tuple(c * HEAD_RADIUS for c in seg)
        for i, seg in layout.bipolar_segments.items()
    }
    probe = {
        "stream_name": name,
        "sample_rate": float(sample_rate),
        "channel_count": int(n),
        "device_name": "EEG",
        "coordinates": {
            "channels": list(range(n)),
            "x": xs,
            "y": ys,
        },
        "shanks": {
            "ids": list(layout.groups),
            "mapping": {i: g for i, g in enumerate(layout.groups)},
        },
        "num_shanks": len(set(layout.groups)) if layout.groups else 1,
        "electrode_config": "EEG",
        "serial_number": "",
        "enabled": True,
        "node_id": "eeg",
        "dtype": "int16",
        "bit_volts": 1.0,
        "is_custom": True,
        "layout": "eeg",
        "channel_labels": list(layout.labels),
        "eeg": {
            "position_source": layout.position_source,
            "kinds": list(layout.kinds),
            "bipolar_segments": segments,
            "head_radius": HEAD_RADIUS,
        },
    }
    if extra:
        probe["eeg"].update(extra)
    return probe


# ----------------------------------------------------------------------
# Custom montage files
# ----------------------------------------------------------------------

def load_custom_montage(path: str | Path) -> dict[str, tuple[float, float]]:
    """Read a custom montage JSON.

    Format (coordinates in head-radius units: head outline = 1, nose
    towards +y, subject's right towards +x):

        {
          "positions": {
            "Fp1": [-0.25, 0.77],
            "C3-A2": [-0.4, 0.0],
            ...
          }
        }

    Keys may be electrode names or full channel labels (case-insensitive).
    A bare {"Fp1": [x, y], ...} mapping is accepted as well.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    positions = data.get("positions", data) if isinstance(data, dict) else None
    if not isinstance(positions, dict) or not positions:
        raise ValueError("Montage JSON must contain a non-empty 'positions' mapping.")
    out: dict[str, tuple[float, float]] = {}
    for key, value in positions.items():
        if not (isinstance(value, (list, tuple)) and len(value) >= 2):
            raise ValueError(f"Position for {key!r} must be [x, y].")
        x, y = float(value[0]), float(value[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Position for {key!r} is not finite.")
        out[str(key)] = (x, y)
    return out
