"""Write small synthetic EDF / EDF+ files for tests (standard library
only). Identification fields are always the anonymous EDF+ placeholders."""

from __future__ import annotations

import struct
from pathlib import Path


def _field(value, width: int) -> bytes:
    text = str(value)
    if len(text) > width:
        raise ValueError(f"{text!r} does not fit in {width} chars")
    return text.ljust(width).encode("ascii")


def sample_value(channel: int, sample: int) -> int:
    """Deterministic test pattern: unique per (channel, sample), fits int16."""
    return (channel * 7919 + sample * 13) % 60000 - 30000


def write_edf(path, signals, n_records, record_duration=1.0, file_type="EDF",
              annotations=None, record_onsets=None, n_records_field=None,
              truncate_bytes=0):
    """signals: list of dicts with keys label, spr and optionally
    dim, pmin, pmax, dmin, dmax. Data are sample_value(i, global_sample).

    annotations: list of (onset, duration, text), written into the first
    record of an extra "EDF Annotations" signal (EDF+ only).
    record_onsets: per-record onset seconds for EDF+ time-keeping
    (default r * record_duration).
    """
    path = Path(path)
    sigs = [dict(s) for s in signals]
    is_plus = file_type.startswith("EDF+")
    ann_spr = 0
    if is_plus:
        ann_spr = 60
        sigs.append({"label": "EDF Annotations", "spr": ann_spr, "dim": "",
                     "pmin": -1, "pmax": 1, "dmin": -32768, "dmax": 32767,
                     "annotation": True})
    ns = len(sigs)

    header = b"".join([
        _field("0", 8),
        _field("X X X X", 80),
        _field("Startdate X X X X" if is_plus else "X", 80),
        _field("01.01.01", 8),
        _field("00.00.00", 8),
        _field(256 * (ns + 1), 8),
        _field(file_type if is_plus else "", 44),
        _field(n_records if n_records_field is None else n_records_field, 8),
        _field(record_duration, 8),
        _field(ns, 4),
    ])
    columns = [
        ("label", 16, ""), ("transducer", 80, ""), ("dim", 8, "uV"),
        ("pmin", 8, -3200), ("pmax", 8, 3200), ("dmin", 8, -32768),
        ("dmax", 8, 32767), ("prefilter", 80, ""), ("spr", 8, None),
        ("reserved", 32, ""),
    ]
    for key, width, default in columns:
        header += b"".join(_field(s.get(key, default), width) for s in sigs)
    assert len(header) == 256 * (ns + 1)

    onsets = record_onsets or [r * record_duration for r in range(n_records)]
    body = bytearray()
    for r in range(n_records):
        for i, s in enumerate(sigs):
            spr = int(s["spr"])
            if s.get("annotation"):
                tal = f"+{onsets[r]:g}\x14\x14\x00".encode()
                if r == 0 and annotations:
                    for onset, dur, text in annotations:
                        d = f"\x15{dur:g}" if dur else ""
                        tal += f"+{onset:g}{d}\x14{text}\x14\x00".encode()
                if len(tal) > 2 * spr:
                    raise ValueError("annotation block too long")
                body += tal.ljust(2 * spr, b"\x00")
            else:
                values = [sample_value(i, r * spr + j) for j in range(spr)]
                body += struct.pack(f"<{spr}h", *values)
    data = header + bytes(body)
    if truncate_bytes:
        data = data[:-truncate_bytes]
    path.write_bytes(data)
    return path
