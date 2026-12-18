"""Sidecars carry a JSON-safe provenance block (core/provenance.py)."""

from dataclasses import dataclass

import numpy as np

from core.provenance import build_provenance
from core.session_sidecar import load_sidecar, save_sidecar
from core.trace_engine import TraceEngine


@dataclass
class _Params:
    a: float = 1.0


def test_provenance_round_trip(tmp_path):
    dat = tmp_path / "continuous.dat"
    dat.write_bytes(np.zeros((100, 2), dtype=np.int16).tobytes())
    eng = TraceEngine(n_channels=2, sample_rate=1000.0)
    eng.load_data_file(dat)

    prov = build_provenance(
        eng,
        thresholds={"3": {"peak_threshold": np.float64(4.5)}},
        exclusions={"intervals": [(np.int64(1), np.int64(5))]},
    )
    csv = tmp_path / "ripples.csv"
    save_sidecar(csv, "ripples", 1000.0, 0, 100, [3], _Params(), provenance=prov)

    loaded = load_sidecar(csv)
    p = loaded["provenance"]
    assert p["source"]["file"] == str(dat)
    assert p["source"]["n_samples"] == 100
    assert p["source"]["dtype"] == "int16"
    assert p["source"]["units"].startswith("ADC counts")
    assert p["source"]["time_base"]["mode"] == "sample_rate"
    assert p["thresholds"]["3"]["peak_threshold"] == 4.5
    assert p["exclusions"]["intervals"] == [[1, 5]]
    assert loaded["params"] == {"a": 1.0}


def test_sidecar_without_provenance_still_loads(tmp_path):
    csv = tmp_path / "theta_epochs.csv"
    save_sidecar(csv, "theta_epochs", 1000.0, 0, 10, [1], {"x": 1})
    assert "provenance" not in load_sidecar(csv)
