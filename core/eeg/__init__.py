"""
core.eeg

EEG support: file readers (EDF/EDF+ for now) and montage geometry for
the head map. Kept as a sub-package so further formats (BDF,
BrainVision, ...) can be added next to edf_reader.py without touching
the rest of the app: every reader only has to produce

  * an array-like data source indexable as data[start:end, channels]
    (same contract as the continuous.dat memmap), and
  * a list of channel labels + one sampling rate,

after which montage.build_eeg_probe_data() turns the labels into the
probe-dict shape the GUI already understands.

montage.py and edf_header.py use only the standard library; numpy is
only needed by edf_reader.py (data access).
"""
