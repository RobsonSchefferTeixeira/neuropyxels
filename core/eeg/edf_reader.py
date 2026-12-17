"""
core/eeg/edf_reader.py

Lazy, memory-mapped access to EDF/EDF+ signal data.

The rest of the app reads recordings as ``data[start:end, channels]``
on a (n_samples, n_channels) int16 array (the continuous.dat memmap).
EDF stores data record-by-record instead (all of signal 0's samples
for one record, then signal 1's, ...), so a plain reshape cannot give
that view. ``EdfSignalArray`` provides the same indexing contract on top
of a memmap of the data records and only reads the records a request
touches.

Values are returned as stored (digital counts, int16). The per-signal
physical scaling is available on ``EdfRecording.gains`` / ``offsets``
(physical = counts * gain + offset, in ``physical_dimensions`` units)
but is not applied, consistent with how .dat recordings are handled.

Only signals that share one sampling rate are exposed through one
``EdfSignalArray`` (see ``edf_header.rate_groups``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from core.eeg.edf_header import EdfFormatError, EdfHeader, rate_groups, read_edf_header


class EdfSignalArray:
    """Array-like view of selected EDF signals, shape (n_samples, n_channels).

    Supported indexing (the patterns used throughout the app):
        a[start:stop]             all channels
        a[start:stop, ch]         1-D, one channel
        a[start:stop, [c1, c2]]   2-D, several channels
        a[start:stop, :]          2-D, all channels
        a[i, ...]                 a single sample row
    Row slices may have a step. ``np.asarray(a)`` reads everything.
    """

    ndim = 2

    def __init__(self, records: np.ndarray, offsets: np.ndarray, samples_per_record: int):
        self._records = records                        # (n_records, record_samples) int16
        self._offsets = np.asarray(offsets, dtype=np.int64)
        self._spr = int(samples_per_record)
        self.dtype = np.dtype("<i2")
        self.shape = (int(records.shape[0]) * self._spr, int(len(self._offsets)))

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return f"EdfSignalArray(shape={self.shape}, samples_per_record={self._spr})"

    # ---- key normalization ----

    def _rows(self, key):
        n = self.shape[0]
        if isinstance(key, slice):
            start, stop, step = key.indices(n)
            return start, stop, step, False
        if isinstance(key, (int, np.integer)):
            k = int(key)
            if k < 0:
                k += n
            if not 0 <= k < n:
                raise IndexError(f"row index {key} out of range for {n} samples")
            return k, k + 1, 1, True
        raise TypeError("EDF data rows must be indexed with an int or a slice")

    def _cols(self, key):
        n = self.shape[1]
        if key is Ellipsis:
            return np.arange(n, dtype=np.int64), False
        if isinstance(key, slice):
            return np.arange(n, dtype=np.int64)[key], False
        if isinstance(key, (int, np.integer)):
            k = int(key)
            if k < 0:
                k += n
            if not 0 <= k < n:
                raise IndexError(f"channel index {key} out of range for {n} channels")
            return np.array([k], dtype=np.int64), True
        idx = np.asarray(key)
        if idx.dtype == bool:
            if idx.shape != (n,):
                raise IndexError("boolean channel mask has the wrong length")
            return np.nonzero(idx)[0].astype(np.int64), False
        if idx.ndim != 1:
            raise IndexError("channel index lists must be 1-D")
        idx = idx.astype(np.int64)
        idx = np.where(idx < 0, idx + n, idx)
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise IndexError(f"channel index out of range for {n} channels")
        return idx, False

    # ---- access ----

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key, slice(None))
        if len(key) == 1:
            key = (key[0], slice(None))
        if len(key) != 2:
            raise IndexError("EDF data is 2-D: use data[rows, channels]")

        r0, r1, step, row_scalar = self._rows(key[0])
        cols, col_scalar = self._cols(key[1])

        if step == 1:
            block = self._read(r0, max(r0, r1), cols)
        else:
            wanted = np.arange(r0, r1, step, dtype=np.int64)
            if wanted.size == 0:
                block = np.empty((0, len(cols)), dtype=self.dtype)
            else:
                lo, hi = int(wanted.min()), int(wanted.max()) + 1
                block = self._read(lo, hi, cols)[wanted - lo]

        if row_scalar:
            block = block[0]
        if col_scalar:
            block = block[..., 0]
        return block

    def _read(self, lo: int, hi: int, cols: np.ndarray) -> np.ndarray:
        """Samples [lo, hi) for the given channel columns, as a
        contiguous (hi - lo, len(cols)) int16 array."""
        n_sel = len(cols)
        if hi <= lo or n_sel == 0:
            return np.empty((max(0, hi - lo) if n_sel == 0 else 0, n_sel), dtype=self.dtype)

        spr = self._spr
        rec_lo = lo // spr
        rec_hi = (hi - 1) // spr + 1
        records = self._records[rec_lo:rec_hi]                     # (n_rec, record_samples)
        # Column indices of every requested sample inside a record.
        within = self._offsets[cols][:, None] + np.arange(spr, dtype=np.int64)[None, :]
        block = np.asarray(records[:, within])                     # (n_rec, n_sel, spr)
        block = block.transpose(0, 2, 1).reshape(-1, n_sel)        # (n_rec * spr, n_sel)
        start = lo - rec_lo * spr
        return np.ascontiguousarray(block[start:start + (hi - lo)])

    def __array__(self, dtype=None, copy=None):
        out = self[:, :]
        return out.astype(dtype) if dtype is not None else out


@dataclass
class EdfAnnotation:
    onset: float        # seconds from file start
    duration: float     # seconds (0 when not given)
    text: str


@dataclass
class EdfRecording:
    path: Path
    header: EdfHeader
    signal_indices: list[int]
    labels: list[str]
    sample_rate: float
    data: EdfSignalArray
    gains: list[float]
    offsets: list[float]
    physical_dimensions: list[str]
    annotations: list[EdfAnnotation] = field(default_factory=list)
    record_onsets: np.ndarray | None = None
    timestamps: np.ndarray | None = None     # EDF+D only: per-sample seconds
    skipped: list[tuple[str, float]] = field(default_factory=list)  # (label, rate) not loaded

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]

    @property
    def n_channels(self) -> int:
        return self.data.shape[1]


def _parse_tal_block(raw: bytes) -> tuple[float | None, list[EdfAnnotation]]:
    """Parse one record's worth of an EDF+ annotation signal.

    Returns (record_onset, annotations). The first TAL of each record
    with no text is the record's time-keeping stamp.
    """
    record_onset = None
    annotations: list[EdfAnnotation] = []
    for tal in raw.split(b"\x00"):
        if not tal:
            continue
        parts = tal.decode("utf-8", errors="replace").split("\x14")
        head = parts[0]
        texts = [t for t in parts[1:] if t]
        if "\x15" in head:
            onset_s, dur_s = head.split("\x15", 1)
        else:
            onset_s, dur_s = head, ""
        try:
            onset = float(onset_s)
            duration = float(dur_s) if dur_s else 0.0
        except ValueError:
            continue
        if not texts:
            if record_onset is None:
                record_onset = onset
            continue
        for t in texts:
            annotations.append(EdfAnnotation(onset=onset, duration=duration, text=t))
    return record_onset, annotations


def open_edf(path: str | Path, signal_indices: list[int] | None = None) -> EdfRecording:
    """Open an EDF/EDF+ file for lazy reading.

    signal_indices selects which signals to expose; they must share one
    sampling rate. Default: the largest rate group (see rate_groups).
    Annotations (EDF+) are always parsed.
    """
    path = Path(path)
    header = read_edf_header(path)

    groups = rate_groups(header)
    if not groups:
        raise EdfFormatError("The file has no data signals (only annotations).")
    if signal_indices is None:
        signal_indices = list(groups[0][1])
    signal_indices = [int(i) for i in signal_indices]
    if not signal_indices:
        raise EdfFormatError("No signals selected.")

    sigs = [header.signals[i] for i in signal_indices]
    if any(s.is_annotation for s in sigs):
        raise EdfFormatError("Annotation signals cannot be loaded as data channels.")
    spr_set = {s.samples_per_record for s in sigs}
    if len(spr_set) != 1:
        raise EdfFormatError("Selected signals do not share one sampling rate.")
    spr = spr_set.pop()

    records = np.memmap(path, dtype="<i2", mode="r", offset=header.header_bytes,
                        shape=(header.n_records, header.record_samples))
    offsets = np.array([header.signal_offsets[i] for i in signal_indices], dtype=np.int64)
    data = EdfSignalArray(records, offsets, spr)

    selected = set(signal_indices)
    skipped = [(s.label, s.sample_rate) for s in header.data_signals if s.index not in selected]

    rec = EdfRecording(
        path=path,
        header=header,
        signal_indices=signal_indices,
        labels=[s.label for s in sigs],
        sample_rate=float(sigs[0].sample_rate),
        data=data,
        gains=[s.gain for s in sigs],
        offsets=[s.offset for s in sigs],
        physical_dimensions=[s.physical_dimension for s in sigs],
        skipped=skipped,
    )

    if header.annotation_signals:
        _read_annotations(rec)
    return rec


def _read_annotations(rec: EdfRecording) -> None:
    header = rec.header
    raw = np.memmap(rec.path, dtype=np.uint8, mode="r", offset=header.header_bytes,
                    shape=(header.n_records, header.record_bytes))
    onsets = np.full(header.n_records, np.nan)
    first_ann = True
    for sig in header.annotation_signals:
        lo = 2 * header.signal_offsets[sig.index]
        hi = lo + 2 * sig.samples_per_record
        for r in range(header.n_records):
            onset, anns = _parse_tal_block(bytes(raw[r, lo:hi]))
            if first_ann and onset is not None:
                onsets[r] = onset
            rec.annotations.extend(anns)
        first_ann = False
    rec.annotations.sort(key=lambda a: a.onset)

    if not np.all(np.isnan(onsets)):
        rec.record_onsets = onsets

    # EDF+D: records are not contiguous in time. Build a per-sample time
    # vector from the record onsets; the app treats it like
    # timestamps.npy (display/sync only, indexing stays in samples).
    if header.is_discontinuous and rec.record_onsets is not None \
            and not np.any(np.isnan(rec.record_onsets)):
        spr = rec.data._spr
        within = np.arange(spr, dtype=np.float64) / rec.sample_rate
        rec.timestamps = (rec.record_onsets[:, None] + within[None, :]).reshape(-1)
