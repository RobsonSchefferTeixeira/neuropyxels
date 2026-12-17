"""
Write a small synthetic EDF+ file for trying the EEG head map without
real (possibly identifiable) recordings.

    python tests/make_demo_edf.py demo_eeg.edf

Contents (all synthetic, seeded, standard library only):
  * 19 referential 10-20 channels "EEG <name>-REF" at 256 Hz: pink-ish
    noise plus a 10 Hz alpha rhythm that is strongest over O1/O2/Pz
    (so the head map and trace view have something recognizable),
  * 2 bipolar channels (Fp1-F3, C3-P3) at 256 Hz,
  * "ECG" at 256 Hz and "SpO2" at 1 Hz (a second rate group),
  * EDF+C annotations: "eyes closed" at 10 s, "eyes open" at 40 s.
Header identification fields are the anonymous EDF+ placeholders.
"""

from __future__ import annotations

import math
import random
import struct
import sys
from pathlib import Path

FS = 256
SECONDS = 60
SEED = 20261217

CHANNELS_1020 = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
                 "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
ALPHA_WEIGHT = {"O1": 1.0, "O2": 1.0, "Pz": 0.8, "P3": 0.7, "P4": 0.7,
                "T5": 0.5, "T6": 0.5, "Cz": 0.3, "C3": 0.25, "C4": 0.25}


def _field(value, width):
    return str(value).ljust(width)[:width].encode("ascii")


def main(out_path: str) -> None:
    rng = random.Random(SEED)
    n = FS * SECONDS
    t = [i / FS for i in range(n)]
    eyes_closed = [10.0 <= ti < 40.0 for ti in t]

    def noise_trace(scale=15.0):
        # First-order low-passed white noise (pink-ish), µV.
        out, y = [], 0.0
        for _ in range(n):
            y = 0.95 * y + rng.gauss(0.0, 1.0)
            out.append(scale * y / 3.0)
        return out

    alpha = [math.sin(2 * math.pi * 10.0 * ti + 0.3) for ti in t]
    signals = []   # (label, rate, samples_in_uV)
    referential = {}
    for name in CHANNELS_1020:
        w = ALPHA_WEIGHT.get(name, 0.1)
        base = noise_trace()
        trace = [b + (30.0 * w * a if ec else 6.0 * w * a)
                 for b, a, ec in zip(base, alpha, eyes_closed)]
        referential[name] = trace
        signals.append((f"EEG {name}-REF", FS, trace))
    signals.append(("EEG Fp1-F3", FS, [a - b for a, b in zip(referential["Fp1"], referential["F3"])]))
    signals.append(("EEG C3-P3", FS, [a - b for a, b in zip(referential["C3"], referential["P3"])]))
    ecg = [800.0 * math.exp(-((ti % 0.85) - 0.1) ** 2 / 0.0004) for ti in t]
    signals.append(("ECG", FS, ecg))
    signals.append(("SpO2", 1, [97.0 + rng.uniform(-0.5, 0.5) for _ in range(SECONDS)]))

    record_s = 1
    n_records = SECONDS
    ann_spr = 60
    ns = len(signals) + 1
    pmin, pmax, dmin, dmax = -3200.0, 3200.0, -32768, 32767
    gain = (pmax - pmin) / (dmax - dmin)

    labels = [s[0] for s in signals] + ["EDF Annotations"]
    sprs = [s[1] * record_s for s in signals] + [ann_spr]
    dims = ["uV"] * (len(signals) - 1) + ["%", ""]
    header = b"".join([
        _field("0", 8), _field("X X X X", 80), _field("Startdate X X X X", 80),
        _field("01.01.01", 8), _field("00.00.00", 8), _field(256 * (ns + 1), 8),
        _field("EDF+C", 44), _field(n_records, 8), _field(record_s, 8), _field(ns, 4),
    ])
    for vals, width in [(labels, 16), ([""] * ns, 80), (dims, 8),
                        ([pmin] * (ns - 2) + [0, -1], 8), ([pmax] * (ns - 2) + [100, 1], 8),
                        ([dmin] * ns, 8), ([dmax] * ns, 8), ([""] * ns, 80),
                        (sprs, 8), ([""] * ns, 32)]:
        header += b"".join(_field(v, width) for v in vals)

    def to_digital(value, lo, hi):
        g = (hi - lo) / (dmax - dmin)
        d = round((value - lo) / g + dmin)
        return max(dmin, min(dmax, d))

    body = bytearray()
    for r in range(n_records):
        for (label, rate, samples), spr in zip(signals, sprs):
            lo, hi = (0.0, 100.0) if label == "SpO2" else (pmin, pmax)
            chunk = samples[r * spr:(r + 1) * spr]
            body += struct.pack(f"<{spr}h", *(to_digital(v, lo, hi) for v in chunk))
        tal = f"+{r}\x14\x14\x00"
        if r == 0:
            tal += "+10\x14eyes closed\x14\x00+40\x14eyes open\x14\x00"
        body += tal.encode().ljust(2 * ann_spr, b"\x00")

    Path(out_path).write_bytes(header + bytes(body))
    print(f"Wrote {out_path}: {len(signals)} signals, {SECONDS} s, gain {gain:.4f} uV/count")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo_eeg.edf")
