# Conventions

Rules that the core and GUI code rely on. If code breaks one of these,
treat it as a bug.

## Time

- **Everything internal is an absolute sample index.** This covers analysis
  windows, detected events (ripples, theta epochs, theta cycles), exports
  and sidecars. Sample 0 is the first row of the data file.
- **Display time** is what the GUI shows and what you type into time fields:
  - with a `timestamps.npy` loaded (or EDF+D record times): the timestamp of
    the sample;
  - otherwise: elapsed seconds, `sample / sample_rate`.
- **Timestamps are for display and synchronisation only.** Durations and
  rates always come from the sample rate: `n_samples / sample_rate`.
- **Only `core/timebase.py` converts between seconds and samples.**
  `TraceEngine` exposes it as:
  - `get_time_window_sample_range(t0, t1)`: from the first sample at or after
    t0 to the last sample at or before t1, returned as `[start, end)`; the
    same rule applies in both modes;
  - `timestamp_to_sample(t)`: first sample at or after t;
  - `sample_to_time(s)`: vectorised.

  Never write `t * sample_rate`. With timestamps loaded that is wrong by the
  clock offset (about 50 s in the example data) and by clock drift.
- **Timestamps must be finite and non-decreasing,** with one value per
  sample. Otherwise they are refused and the reason is shown.
- Loading timestamps after an analysis does not move any events. Open
  dialogs and the trace view are re-expressed in the new display time.
- **Phy spikes** are sample indices into the sorted binary. They are drawn at
  `sample_to_time(spike_sample)`: in timestamp time when timestamps are
  loaded, in elapsed time otherwise.

### Analysis parameters

- `PhaseAmplitudeParams`, `ComodulogramParams` and `AmplitudePowerParams`
  carry `start_sample` / `end_sample`. The GUI fills them from the time base.
- In scripts you can leave them as `None`. `start_time` / `end_time` are then
  read as elapsed seconds.

## Units

- Traces are **unscaled ADC counts** (or EDF digital values). The app does
  not apply `bit_volts` or EDF gain/offset.
- Axes and status text say "counts", and sidecars record
  `"units": "ADC counts (unscaled)"`.
- If you need volts: `µV = count × bit_volts` (Open Ephys `structure.oebin`
  or the probe definition), or for EDF `physical = gain × count + offset`.
- CSD is reported as counts/µm² with σ = 1, i.e. arbitrary units.

## Channels

- The `channels` list of a probe dict holds **column indices into the data
  file**. `x` / `y` are in µm; `y` increases towards the probe tip as stored
  by Open Ephys.
- The number of columns in a `.dat` file is the stream's `channel_count` (or
  the definition's `n_channels`), not the number of electrode coordinates.
- A channel that is not on the probe is an **error**. It is not silently
  replaced by the nearest channel ID.

## Events and exports

- CSV exports store absolute samples. `*_s` columns are informational and
  are computed in the time base that was active at export.
- Interval ends: ripple and theta event `end_sample` is inclusive. Exclusion
  intervals passed to the ripple detector are inclusive as well
  (`core.ripple_detector.exclusion_mask`).
- Every detection CSV has a `.meta.json` sidecar (`core/session_sidecar.py`)
  with the parameters and a `provenance` block (`core/provenance.py`).
  The block records:
  - the source file, with size and modification time;
  - dtype, sample rate and time base;
  - what preprocessing was actually applied (for theta epochs, the
    trace-view display filters);
  - the exclusion intervals used;
  - the absolute ripple thresholds used;
  - whether CSD was actually used per channel.

## Results must not hide fallbacks

When an analysis cannot do what was asked, the result says so:
- CSD requested but no neighbours: `use_csd: false`, `csd_requested: true`,
  plus a reason.
- PSD downsampling failed: `decimation_note`.
- Invalid spatial-power values stay NaN and are drawn grey.

## Defaults

GUI dialogs read their default parameter values from the core `Params`
dataclasses, so a script and the GUI give the same result with default
settings.
