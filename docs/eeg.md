# EEG (EDF / EDF+) support

EEG files open in the same viewer as probe recordings. The "probe map" dock
shows a **head map** with the montage. Clicking or box-selecting electrodes
plots their signals in the trace view, the same way you pick Neuropixels
sites.

## Opening a file

*File → EEG Data → Open EDF…*, or from the command line:

```
python main.py path/to/recording.edf
```

The app reads the file in place, through a memory map. Nothing is converted
or copied, and the EDF is never modified.

### Supported formats

| Format | Status |
|---|---|
| EDF (16-bit) | supported |
| EDF+C (continuous) | supported; annotations are read |
| EDF+D (discontinuous) | supported; real record onsets are used as timestamps (display only) |
| BDF / BDF+ (24-bit, BioSemi) | **not yet supported** (refused with a clear message) |
| Others (BrainVision, EEGLAB .set, FIF, …) | not yet. The reader contract in `core/eeg/__init__.py` describes how to add one |

### Multiple sampling rates

EDF allows a different sampling rate for each signal (for example EEG at
256 Hz and SpO2 at 1 Hz). The trace view handles one rate at a time, so when
a file mixes rates you are asked to pick one group. The group with the most
signals comes first. Signals at other rates are not loaded, and the status
bar says how many were skipped.

### Values and units

Traces are shown in **digital counts**, the raw int16 values stored in the
file, just as `.dat` probe recordings are. The status bar says so when a file
is loaded. The per-channel gain, offset and physical dimension from the header
are kept in the probe metadata (`probe_data["eeg"]`), but they are not
applied. To convert counts to
physical units: `physical = gain * count + offset`.

### Header problems

Some files have inconsistent headers: a wrong header-size field, a record
count of `-1`, a truncated last record, or trailing bytes. These are
corrected where it is safe, and you are shown a warning listing what was
fixed.

## The head map

### How labels are interpreted

Each channel label is parsed (`core/eeg/montage.py: parse_eeg_label`):

- **Prefixes** such as `EEG ` are removed, and case is ignored.
- **Referential** channels (`C3`, `EEG C3-REF`, `C3-A2`, `C3-M1`, `Cz-AVG`, …)
  go at the electrode position. Recognized reference tokens include REF, AVG,
  CAR, A1, A2, M1, M2, LE and linked-ears variants.
- **Bipolar** channels (`Fp1-F3`, `C3-P3`) go at the midpoint of the two
  electrodes, with a line drawn between them.
- **Old 10-20 names** map to their 10-10 equivalents: T3→T7, T4→T8, T5→P7,
  T6→P8. The original label is still shown.
- **Non-EEG channels** (EOG, ECG/EKG, EMG, respiration, SpO2, position,
  triggers, …) and labels that cannot be placed are put in an
  "Other channels" row below the head. You can still click them like any
  other channel.

If two channels map to the same spot, for example `C3-A2` and `C3-M1`, the
second one is nudged slightly so both stay clickable.

### Positions are schematic

Electrode positions come from an **idealized spherical 10-10 layout**,
generated geometrically and drawn as a flat projection: nose at the top,
the subject's right on the right. They are for display and selection only.
They are not digitized positions, and they should not be used for source
localization or spatial interpolation. Hovering over the map shows where
the positions came from.

### Custom montage

*File → EEG Data → Load Custom Montage (JSON)…* replaces positions for the
open file. Coordinates are in head-radius units: the head outline has
radius 1, +y points to the nose and +x to the subject's right.

```json
{
  "positions": {
    "Fp1":   [-0.25, 0.77],
    "C3-A2": [-0.40, 0.00],
    "EMG1":  [0.00, -1.20]
  }
}
```

- A key can be an electrode name, which applies to every channel at that
  electrode, or a full channel label, which applies to that channel only.
  Keys are not case-sensitive.
- Channels not listed keep their standard position.
- A bare `{"Fp1": [x, y], ...}` mapping, without `"positions"`, also works.
- The current channel selection is kept.

## Analyses

- **Laminar CSD is disabled** for EEG. It assumes a linear,
  regularly spaced depth array, which a scalp montage is not. The CSD
  actions say so instead of computing something meaningless.
- Filtering, spectrogram, PSD, ripple and theta tools treat EEG channels like
  any other channel. Whether a given detector makes sense for scalp EEG is
  your call. For example, the hippocampal ripple detector's defaults were
  not designed for EEG.
- Results are saved in an analysis folder next to the file, named
  `neuropyxels_<file stem>`. Each EDF in a folder gets its own folder.
  Probe recordings (`continuous.dat`) still use `neuropyxels/`.

## Privacy

EDF headers often contain a patient name, ID, birth date and recording date.
The reader **drops these fields** by default
(`read_edf_header(..., include_identifiers=False)`). They are never shown,
logged or written into analysis outputs. Do not commit real participant
recordings to the repository. Use `tests/make_demo_edf.py` to generate a
synthetic file instead:

```
python tests/make_demo_edf.py demo_eeg.edf
python main.py demo_eeg.edf
```

The demo file contains 19 channels at 10-20 positions with a posterior
10 Hz alpha rhythm between 10 s and 40 s ("eyes closed"), plus two bipolar
channels, an ECG channel and a 1 Hz SpO2 signal. The SpO2 signal triggers
the rate-group prompt.

## Tests

```
pytest tests/
```

- `test_eeg_montage.py` and `test_edf_header.py` need only the standard
  library.
- `test_edf_reader.py` needs numpy. It builds synthetic EDF/EDF+C/EDF+D
  files with `tests/edf_synth.py`, and checks that every indexing pattern
  the trace engine uses returns the right samples.

## Code map

| File | Role |
|---|---|
| `core/eeg/edf_header.py` | Header parsing and validation, rate groups (stdlib only) |
| `core/eeg/edf_reader.py` | Memory-mapped `(n_samples, n_channels)` array view, annotations, EDF+D timestamps |
| `core/eeg/montage.py` | 10-10 geometry, label parsing, layout, probe dict, custom montage JSON |
| `gui/head_map_widget.py` | Head-map variant of `ProbeMapWidget` |
| `core/trace_engine.py` | `load_array_source` / `set_timestamps_array`, used for non-`.dat` sources |
| `gui/main_window.py` | `load_eeg_file`, `_install_eeg_montage`, `_on_load_custom_montage` |
