"""Tests for core.eeg.edf_header (standard library only)."""

import pytest

from core.eeg.edf_header import EdfFormatError, rate_groups, read_edf_header
from tests.edf_synth import write_edf

EEG3 = [{"label": "EEG Fp1-REF", "spr": 256}, {"label": "EEG Fp2-REF", "spr": 256},
        {"label": "EEG Cz-REF", "spr": 256}]


def test_basic_fields(tmp_path):
    p = write_edf(tmp_path / "a.edf", EEG3, n_records=4)
    h = read_edf_header(p)
    assert h.file_type == "EDF"
    assert h.n_records == 4
    assert h.record_duration == 1.0
    assert [s.label for s in h.signals] == ["EEG Fp1-REF", "EEG Fp2-REF", "EEG Cz-REF"]
    assert [s.sample_rate for s in h.signals] == [256.0] * 3
    assert h.signal_offsets == [0, 256, 512]
    assert h.record_samples == 768
    assert h.warnings == []


def test_identifiers_not_kept_by_default(tmp_path):
    p = write_edf(tmp_path / "a.edf", EEG3, n_records=1)
    h = read_edf_header(p)
    assert h.patient_id is None and h.recording_id is None
    assert h.start_date is None and h.start_time is None
    h2 = read_edf_header(p, include_identifiers=True)
    assert h2.patient_id == "X X X X"


def test_gain_and_offset(tmp_path):
    sig = [{"label": "Fp1", "spr": 10, "pmin": -100, "pmax": 100,
            "dmin": -2048, "dmax": 2047}]
    h = read_edf_header(write_edf(tmp_path / "a.edf", sig, n_records=1))
    s = h.signals[0]
    assert abs(s.gain - 200 / 4095) < 1e-12
    # physical(dmin) == pmin, physical(dmax) == pmax
    assert abs(s.digital_min * s.gain + s.offset - (-100)) < 1e-9
    assert abs(s.digital_max * s.gain + s.offset - 100) < 1e-9


def test_edf_plus_and_annotation_signal(tmp_path):
    p = write_edf(tmp_path / "a.edf", EEG3, n_records=2, file_type="EDF+C",
                  annotations=[(0.5, 0, "lights off")])
    h = read_edf_header(p)
    assert h.file_type == "EDF+C" and h.is_edf_plus and not h.is_discontinuous
    assert len(h.annotation_signals) == 1
    assert len(h.data_signals) == 3


def test_unknown_record_count_uses_file_size(tmp_path):
    p = write_edf(tmp_path / "a.edf", EEG3, n_records=3, n_records_field=-1)
    assert read_edf_header(p).n_records == 3


def test_truncated_file_warns_and_uses_complete_records(tmp_path):
    p = write_edf(tmp_path / "a.edf", EEG3, n_records=3, truncate_bytes=10)
    h = read_edf_header(p)
    assert h.n_records == 2
    assert any("truncated" in w for w in h.warnings)


def test_rate_groups_largest_first(tmp_path):
    sigs = EEG3 + [{"label": "SpO2", "spr": 1}, {"label": "ECG", "spr": 512}]
    h = read_edf_header(write_edf(tmp_path / "a.edf", sigs, n_records=1))
    groups = rate_groups(h)
    assert groups[0] == (256.0, [0, 1, 2])
    assert {g[0] for g in groups} == {256.0, 1.0, 512.0}


def test_half_second_records(tmp_path):
    p = write_edf(tmp_path / "a.edf", [{"label": "Cz", "spr": 128}], n_records=2,
                  record_duration=0.5)
    assert read_edf_header(p).signals[0].sample_rate == 256.0


def test_rejects_bdf(tmp_path):
    p = tmp_path / "a.bdf"
    p.write_bytes(b"\xffBIOSEMI" + b" " * 248)
    with pytest.raises(EdfFormatError):
        read_edf_header(p)


def test_rejects_garbage(tmp_path):
    p = tmp_path / "a.edf"
    p.write_bytes(b"not an edf file" * 30)
    with pytest.raises(EdfFormatError):
        read_edf_header(p)
