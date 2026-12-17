"""Tests for core.eeg.montage (standard library only)."""

import json
import math

import pytest

from core.eeg.montage import (
    GROUP_AUX, GROUP_SCALP, HEAD_RADIUS, STANDARD_1010,
    build_eeg_probe_data, layout_labels, load_custom_montage,
    parse_eeg_label,
)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- geometry

def test_vertex_is_centre():
    assert _dist(STANDARD_1010["Cz"], (0.0, 0.0)) < 1e-9


def test_ring_electrodes_at_radius_0_8():
    for name in ("Fpz", "T7", "T8", "Oz", "Fp1", "O2", "F7", "P8"):
        r = math.hypot(*STANDARD_1010[name])
        assert abs(r - 0.8) < 1e-9, name


def test_lower_ring_on_head_outline():
    for name in ("T9", "T10", "F9", "P10"):
        assert abs(math.hypot(*STANDARD_1010[name]) - 1.0) < 1e-9, name


def test_orientation_nose_up_left_is_negative_x():
    assert STANDARD_1010["Fpz"][1] > 0          # front is +y
    assert STANDARD_1010["Oz"][1] < 0           # back is -y
    assert STANDARD_1010["T7"][0] < 0           # left hemisphere -x
    assert STANDARD_1010["T8"][0] > 0


def test_left_right_mirror_symmetry():
    for left in ("Fp1", "F3", "FC5", "C1", "CP3", "P7", "PO9", "O1", "AF7"):
        right = left[:-1] + str(int(left[-1]) + 1)
        lx, ly = STANDARD_1010[left]
        rx, ry = STANDARD_1010[right]
        assert abs(lx + rx) < 1e-9 and abs(ly - ry) < 1e-9, left


def test_row_electrodes_lie_between_midline_and_ring():
    # C3 is halfway (in angle) between Cz and T7 on the coronal arc.
    assert abs(STANDARD_1010["C3"][0] - (-0.4)) < 1e-9
    assert abs(STANDARD_1010["C3"][1]) < 1e-9
    # F3 lies inside the triangle Fz-F7-Cz, closer to the midline than F7
    assert STANDARD_1010["F7"][0] < STANDARD_1010["F3"][0] < STANDARD_1010["Fz"][0]


def test_all_1010_names_present():
    expected = {"Fp1", "Fp2", "Fpz", "AF3", "AF4", "F1", "F2", "FC1", "FC2",
                "C5", "C6", "CP1", "CP2", "P1", "P2", "PO3", "PO4", "O1",
                "O2", "Oz", "FT7", "FT8", "TP7", "TP8", "TP9", "TP10",
                "A1", "A2", "M1", "M2"}
    assert expected <= set(STANDARD_1010)


# ---------------------------------------------------------------- labels

@pytest.mark.parametrize("label, electrode", [
    ("Fp1", "Fp1"), ("FP1", "Fp1"), ("EEG Fp1", "Fp1"),
    ("EEG Fp1-REF", "Fp1"), ("C3-A2", "C3"), ("C4-M1", "C4"),
    ("Fz-AVG", "Fz"), ("T3", "T7"), ("EEG T6-LE", "P8"), ("cz", "Cz"),
])
def test_referential_labels(label, electrode):
    p = parse_eeg_label(label)
    assert p.kind == "referential"
    assert p.electrode == electrode


@pytest.mark.parametrize("label, pair", [
    ("Fp1-F3", ("Fp1", "F3")), ("EEG F3-C3", ("F3", "C3")),
    ("T3-T5", ("T7", "P7")),
])
def test_bipolar_labels(label, pair):
    p = parse_eeg_label(label)
    assert p.kind == "bipolar"
    assert p.pair == pair


@pytest.mark.parametrize("label", [
    "ECG", "EOG LOC-A2", "EMG1", "SpO2", "Pulse Rate", "LOC-A2", "", "Status",
])
def test_aux_labels(label):
    assert parse_eeg_label(label).kind == "aux"


def test_display_strips_only_eeg_prefix():
    assert parse_eeg_label("EEG Fp1-REF").display == "Fp1-REF"
    assert parse_eeg_label("EOG LOC-A2").display == "EOG LOC-A2"


# ---------------------------------------------------------------- layout

def test_layout_groups_and_aux_below_head():
    lay = layout_labels(["Fp1", "C3-A2", "ECG", "Chin EMG"])
    assert lay.groups == [GROUP_SCALP, GROUP_SCALP, GROUP_AUX, GROUP_AUX]
    for x, y, g in zip(lay.x, lay.y, lay.groups):
        if g == GROUP_AUX:
            assert y < -1.0          # below the head outline


def test_bipolar_midpoint_and_segment():
    lay = layout_labels(["F3-C3"])
    f3, c3 = STANDARD_1010["F3"], STANDARD_1010["C3"]
    assert abs(lay.x[0] - (f3[0] + c3[0]) / 2) < 1e-9
    assert abs(lay.y[0] - (f3[1] + c3[1]) / 2) < 1e-9
    assert 0 in lay.bipolar_segments


def test_duplicate_positions_are_nudged_apart():
    lay = layout_labels(["C3-A2", "C3-M2"])
    assert _dist((lay.x[0], lay.y[0]), (lay.x[1], lay.y[1])) > 0.05


def test_custom_positions_override(tmp_path):
    path = tmp_path / "montage.json"
    path.write_text(json.dumps({"positions": {"Fp1": [0.1, 0.2], "ECG": [0.9, -0.9]}}))
    custom = load_custom_montage(path)
    lay = layout_labels(["EEG Fp1-REF", "ECG"], custom)
    assert (lay.x[0], lay.y[0]) == (0.1, 0.2)
    assert (lay.x[1], lay.y[1]) == (0.9, -0.9)
    assert lay.groups == [GROUP_SCALP, GROUP_SCALP]
    assert lay.position_source == "custom"


def test_custom_montage_rejects_bad_values(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"positions": {"Fp1": [1]}}))
    with pytest.raises(ValueError):
        load_custom_montage(path)


def test_probe_dict_shape():
    probe = build_eeg_probe_data(["Fp1", "Fp2", "ECG"], 256.0, name="x")
    assert probe["layout"] == "eeg"
    assert probe["coordinates"]["channels"] == [0, 1, 2]
    assert len(probe["coordinates"]["x"]) == 3
    assert probe["channel_labels"] == ["Fp1", "Fp2", "ECG"]
    assert probe["shanks"]["ids"] == [GROUP_SCALP, GROUP_SCALP, GROUP_AUX]
    fp1 = STANDARD_1010["Fp1"]
    assert abs(probe["coordinates"]["x"][0] - fp1[0] * HEAD_RADIUS) < 1e-9
