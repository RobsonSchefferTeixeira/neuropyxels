"""
core/eeg/edf_header.py

EDF / EDF+ header parsing (European Data Format, Kemp et al. 1992;
EDF+ by Kemp & Olivan 2003). Standard library only.

Layout reminder
---------------
    fixed header        256 bytes (ASCII)
    signal headers      256 bytes x ns, stored field-by-field:
                        label(16) transducer(80) phys_dim(8) phys_min(8)
                        phys_max(8) dig_min(8) dig_max(8) prefilter(80)
                        samples_per_record(8) reserved(32)
    data records        n_records x sum(samples_per_record) int16 (LE),
                        each record = signal 0's samples, then signal 1's...

Privacy
-------
The fixed header carries "local patient identification" and "local
recording identification" fields (and the start date/time), which in
clinical files often contain names and birth dates. They are NOT kept
on the parsed header unless include_identifiers=True is passed, so
nothing downstream (GUI, sidecars, logs) can show them by accident.

BDF (24-bit BioSemi) uses the same layout with 3-byte samples; it is
detected and refused with a clear message for now.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ANNOTATION_LABELS = ("EDF Annotations", "BDF Annotations")


class EdfFormatError(ValueError):
    """The file is not a readable EDF/EDF+ file."""


@dataclass
class EdfSignal:
    index: int
    label: str
    transducer: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    prefiltering: str
    samples_per_record: int
    sample_rate: float
    is_annotation: bool

    @property
    def gain(self) -> float:
        """Physical units per digital count."""
        span = self.digital_max - self.digital_min
        if span == 0:
            return 1.0
        return (self.physical_max - self.physical_min) / span

    @property
    def offset(self) -> float:
        """physical = digital * gain + offset."""
        return self.physical_min - self.gain * self.digital_min


@dataclass
class EdfHeader:
    path: Path
    file_type: str                  # "EDF", "EDF+C" or "EDF+D"
    header_bytes: int
    n_records: int                  # records actually usable in the file
    n_records_declared: int         # value in the header (-1 = unknown)
    record_duration: float          # seconds
    signals: list[EdfSignal]
    record_samples: int             # int16 samples per data record (all signals)
    signal_offsets: list[int]       # start of each signal inside a record, in samples
    warnings: list[str] = field(default_factory=list)
    # Identifying fields: only populated with include_identifiers=True.
    patient_id: str | None = None
    recording_id: str | None = None
    start_date: str | None = None
    start_time: str | None = None

    @property
    def is_edf_plus(self) -> bool:
        return self.file_type.startswith("EDF+")

    @property
    def is_discontinuous(self) -> bool:
        return self.file_type == "EDF+D"

    @property
    def record_bytes(self) -> int:
        return 2 * self.record_samples

    @property
    def data_signals(self) -> list[EdfSignal]:
        return [s for s in self.signals if not s.is_annotation]

    @property
    def annotation_signals(self) -> list[EdfSignal]:
        return [s for s in self.signals if s.is_annotation]


def _ascii(raw: bytes) -> str:
    return raw.decode("ascii", errors="replace").strip()


def _num(text: str, what: str, cast=float):
    try:
        return cast(text.strip())
    except (TypeError, ValueError):
        # Some writers put "1.0" in integer fields.
        if cast is int:
            try:
                return int(float(text.strip()))
            except (TypeError, ValueError):
                pass
        raise EdfFormatError(f"Invalid {what}: {text!r}")


def read_edf_header(path: str | Path, include_identifiers: bool = False) -> EdfHeader:
    path = Path(path)
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        fixed = f.read(256)
        if len(fixed) < 256:
            raise EdfFormatError("File is too short to be EDF.")
        if fixed[:1] == b"\xff" and fixed[1:8] == b"BIOSEMI":
            raise EdfFormatError(
                "This is a BDF (24-bit BioSemi) file. Only 16-bit EDF/EDF+ "
                "is supported at the moment."
            )
        version = _ascii(fixed[0:8])
        if version != "0":
            raise EdfFormatError(f"Unsupported EDF version field {version!r}.")

        header_bytes = _num(_ascii(fixed[184:192]), "header size", int)
        reserved = _ascii(fixed[192:236])
        n_records_declared = _num(_ascii(fixed[236:244]), "number of records", int)
        record_duration = _num(_ascii(fixed[244:252]), "record duration", float)
        ns = _num(_ascii(fixed[252:256]), "number of signals", int)
        if ns <= 0:
            raise EdfFormatError("Header declares no signals.")

        sig_block = f.read(256 * ns)
        if len(sig_block) < 256 * ns:
            raise EdfFormatError("File ends inside the signal headers.")

    warnings: list[str] = []
    expected_header = 256 * (ns + 1)
    if header_bytes != expected_header:
        warnings.append(
            f"Header size field says {header_bytes} bytes; expected "
            f"{expected_header} for {ns} signals. Using {expected_header}."
        )
        header_bytes = expected_header

    if reserved.startswith("EDF+C"):
        file_type = "EDF+C"
    elif reserved.startswith("EDF+D"):
        file_type = "EDF+D"
    else:
        file_type = "EDF"

    # Signal-header fields are stored field-by-field for all signals.
    pos = 0

    def take(width: int) -> list[str]:
        nonlocal pos
        out = [_ascii(sig_block[pos + i * width: pos + (i + 1) * width]) for i in range(ns)]
        pos += width * ns
        return out

    labels = take(16)
    transducers = take(80)
    dims = take(8)
    pmins = take(8)
    pmaxs = take(8)
    dmins = take(8)
    dmaxs = take(8)
    prefilters = take(80)
    sprs = take(8)

    signals: list[EdfSignal] = []
    offsets: list[int] = []
    running = 0
    for i in range(ns):
        spr = _num(sprs[i], f"samples per record of signal {i}", int)
        if spr < 0:
            raise EdfFormatError(f"Negative samples per record for signal {i}.")
        is_ann = labels[i] in ANNOTATION_LABELS
        rate = spr / record_duration if record_duration > 0 else 0.0
        signals.append(EdfSignal(
            index=i,
            label=labels[i],
            transducer=transducers[i],
            physical_dimension=dims[i],
            physical_min=_num(pmins[i], f"physical minimum of signal {i}"),
            physical_max=_num(pmaxs[i], f"physical maximum of signal {i}"),
            digital_min=_num(dmins[i], f"digital minimum of signal {i}", int),
            digital_max=_num(dmaxs[i], f"digital maximum of signal {i}", int),
            prefiltering=prefilters[i],
            samples_per_record=spr,
            sample_rate=rate,
            is_annotation=is_ann,
        ))
        offsets.append(running)
        running += spr

    record_samples = running
    if record_samples == 0:
        raise EdfFormatError("Data records are empty (all signals have 0 samples).")

    available = max(0, file_size - header_bytes) // (2 * record_samples)
    trailing = max(0, file_size - header_bytes) % (2 * record_samples)
    if n_records_declared < 0:
        n_records = available
    elif n_records_declared > available:
        warnings.append(
            f"Header declares {n_records_declared} data records but the file "
            f"only holds {available} complete records (truncated file?). "
            f"Using {available}."
        )
        n_records = available
    else:
        n_records = n_records_declared
        if available > n_records_declared:
            warnings.append(
                f"File holds {available} records but the header declares "
                f"{n_records_declared}; extra data is ignored."
            )
    if trailing and n_records == available:
        warnings.append(f"{trailing} trailing bytes after the last complete record are ignored.")
    if n_records == 0:
        raise EdfFormatError("File contains no complete data records.")

    header = EdfHeader(
        path=path,
        file_type=file_type,
        header_bytes=header_bytes,
        n_records=n_records,
        n_records_declared=n_records_declared,
        record_duration=record_duration,
        signals=signals,
        record_samples=record_samples,
        signal_offsets=offsets,
        warnings=warnings,
    )
    if include_identifiers:
        header.patient_id = _ascii(fixed[8:88])
        header.recording_id = _ascii(fixed[88:168])
        header.start_date = _ascii(fixed[168:176])
        header.start_time = _ascii(fixed[176:184])
    return header


def rate_groups(header: EdfHeader) -> list[tuple[float, list[int]]]:
    """Group the data (non-annotation) signals by sampling rate.

    The app shows one sampling rate at a time, so a file whose signals
    use several rates (typical for PSG: EEG at 256 Hz, SpO2 at 1 Hz...)
    is opened one rate group at a time. Groups are sorted by size, then
    by rate, both descending, so the first group is the sensible default.
    """
    groups: dict[float, list[int]] = {}
    for s in header.data_signals:
        if s.sample_rate <= 0:
            continue
        groups.setdefault(round(s.sample_rate, 6), []).append(s.index)
    return sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0]), reverse=True)
