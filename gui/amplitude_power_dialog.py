"""
amplitude_power_dialog.py

Non-modal QDialog showing per-electrode band power across the full probe,
preserving electrode geometry so spatial patterns (e.g. "where is theta
strongest") are visible directly. Replaces
neuropixels_amplitude_analyzer.py's tkinter/matplotlib AmplitudeAnalyzer
GUI; the math lives in core/amplitude_power.py.

Rendering approach mirrors gui/probe_map_widget.py: a single batched
pyqtgraph ScatterPlotItem for all electrodes (one draw call), GPU pan/
zoom via ViewBox. Electrode color encodes power value via a colormap +
colorbar instead of the probe map's selection-state colors.

Hover behavior:
  - pyqtgraph's built-in hover bubble is left enabled; it shows x, y,
    and the point's `data` field, which we now populate with the
    channel number (previously unset, hence "data = None").
  - A second, custom readout at the bottom of the dialog shows
    "Channel N: value", and highlights the hovered electrode with a
    bright outline so it's visually obvious which point the info
    refers to. Both are kept deliberately -- the bubble gives x/y, the
    custom label gives the channel number and value, and the outline
    anchors the whole thing to a specific electrode.

Computation runs on a QThread, same as the phase-amplitude dialog, since
filtering every channel on the probe can take a noticeable moment.

Usage
-----
    dialog = AmplitudePowerDialog(probe_data, engine, parent=main_window)
    dialog.show()   # non-modal
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QDoubleSpinBox,
    QSpinBox, QCheckBox, QPushButton, QComboBox, QMessageBox, QWidget,
)

from core.amplitude_power import AmplitudePowerAnalyzer, AmplitudePowerParams
from core.trace_engine import TraceEngine
from core.colormaps import COLORMAP_NAMES, resolve_name, get_pg_colormap
from gui.plot_utils import attach_double_click_fit

BG_COLOR = "#1e1e1e"
GRID_COLOR = (255, 255, 255, 15)

# Common named bands, purely a convenience preset -- picking one just
# fills in the low/high spinboxes, nothing more.
BAND_PRESETS = {
    "Custom": None,
    "Delta (1-4 Hz)": (1.0, 4.0),
    "Theta (4-12 Hz)": (4.0, 12.0),
    "Alpha (8-13 Hz)": (8.0, 13.0),
    "Beta (13-30 Hz)": (13.0, 30.0),
    "Slow Gamma (30-60 Hz)": (30.0, 60.0),
    "Mid Gamma (60-100 Hz)": (60.0, 100.0),
    "Fast Gamma (100-150 Hz)": (100.0, 150.0),
    "MUA (300-1000 Hz)": (300.0, 1000.0),
}


class _ComputeThread(QThread):
    finished_ok = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, analyzer: AmplitudePowerAnalyzer, raw_data,
                 sample_rate: float, params: AmplitudePowerParams, parent=None):
        super().__init__(parent)
        self.analyzer = analyzer
        self.raw_data = raw_data
        self.sample_rate = sample_rate
        self.params = params

    def run(self):
        try:
            result = self.analyzer.compute(self.raw_data, self.sample_rate, self.params)
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class AmplitudePowerDialog(QDialog):
    """
    Non-modal dialog: spatial band-power map across the whole probe.
    """

    def __init__(self, probe_data: dict, engine: TraceEngine, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spatial Power Map")
        self.setModal(False)
        self.resize(700, 900)

        self.engine = engine
        self.analyzer = AmplitudePowerAnalyzer(probe_data)
        self._compute_thread: _ComputeThread | None = None
        self._last_result: dict | None = None

        # Hover state for the scatter: we cache the base brushes/pens
        # computed in _render so that hovering a point only swaps in a
        # different PEN for that index, without recomputing the
        # colormap or touching the brush array. That keeps hover cheap
        # even at 384+ electrodes.
        self._hover_brushes: list | None = None
        self._base_pens: list | None = None
        self._hovered_index: int | None = None

        self._build_ui()
        self._sync_time_range_from_engine()
        self._draw_geometry_only()

    # ------------------------------------------------------------------
    # UI scaffolding
    # ------------------------------------------------------------------

    def _build_ui(self):
        pg.setConfigOption("background", BG_COLOR)
        pg.setConfigOption("foreground", "#d0d0d0")

        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        layout.addLayout(self._build_param_grid())

        btn_row = QHBoxLayout()
        self.compute_btn = QPushButton("Compute")
        self.compute_btn.clicked.connect(self._on_compute_clicked)
        btn_row.addWidget(self.compute_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        # ---- Probe map with power coloring ----
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setAspectLocked(True)
        self.plot_widget.setMenuEnabled(False)
        self.plot_widget.hideButtons()
        self.plot_widget.setLabel("bottom", "X", units="\u00b5m")
        self.plot_widget.setLabel("left", "Depth", units="\u00b5m")
        layout.addWidget(self.plot_widget, stretch=1)

        # Custom hover-bubble text. In current pyqtgraph, `tip` is a
        # CALLABLE (kwarg names x, y, data) that returns the string to
        # display -- the older format-string style was removed, which
        # is why passing a str raised "'str' object is not callable".
        # The default pyqtgraph template prints the point's `data`
        # attribute under the label "data="; here we label it
        # "channel=" instead, and reuse `data` to carry the channel
        # number (set on every setData call).
        self.scatter = pg.ScatterPlotItem(
            size=14, pxMode=True, symbol="s",
            pen=pg.mkPen((0, 0, 0, 120), width=0.5),
            hoverable=True,
            tip=lambda x, y, data: f"x={x:.1f}, y={y:.1f}, channel={data}",
        )

        self.scatter.sigHovered.connect(self._on_hover)
        self.plot_widget.addItem(self.scatter)


        def _refit():
            x = self.analyzer.xcoords
            y = self.analyzer.ycoords
            if len(x) == 0:
                return
            pad_x = max((x.max() - x.min()) * 0.15, 30)
            pad_y = max((y.max() - y.min()) * 0.03, 30)
            self.plot_widget.getViewBox().setRange(
                xRange=(x.min() - pad_x, x.max() + pad_x),
                yRange=(y.min() - pad_y, y.max() + pad_y),
                padding=0,
            )

        attach_double_click_fit(self.plot_widget, fit_callback=_refit)

        
        self.colorbar = pg.ColorBarItem(colorMap=pg.colormap.get("viridis"), interactive=False)
        # Deliberately not bound via setImageItem: ColorBarItem's binding
        # path assumes an ImageItem (it calls img.setLevels(...) on
        # whatever's passed in), which ScatterPlotItem doesn't implement
        # and raises AttributeError. Used here purely as a standalone
        # legend; colors are computed and applied to the scatter directly
        # in _render().
        self.plot_widget.plotItem.layout.addItem(self.colorbar, 2, 5)

        self.hover_label = QLabel("")
        self.hover_label.setStyleSheet("color: #ccc; font-size: 11px;")
        layout.addWidget(self.hover_label)

        self.status_label = QLabel("Set parameters and click Compute.")
        self.status_label.setStyleSheet("color: #888; font-size: 10px;")
        layout.addWidget(self.status_label)

    def _build_param_grid(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        col_pairs = []

        self.start_spin = QDoubleSpinBox()
        self.start_spin.setDecimals(2)
        self.start_spin.setRange(0.0, 1e9)
        col_pairs.append(("Start (s)", self.start_spin))

        self.end_spin = QDoubleSpinBox()
        self.end_spin.setDecimals(2)
        self.end_spin.setRange(0.01, 1e9)
        self.end_spin.setValue(10.0)
        col_pairs.append(("End (s)", self.end_spin))

        self.band_preset_combo = QComboBox()
        self.band_preset_combo.addItems(BAND_PRESETS.keys())
        self.band_preset_combo.setCurrentText("Theta (4-12 Hz)")
        self.band_preset_combo.currentTextChanged.connect(self._on_band_preset_changed)
        col_pairs.append(("Band preset", self.band_preset_combo))

        self.low_freq_spin = QDoubleSpinBox()
        self.low_freq_spin.setRange(0.1, 5000.0)
        self.low_freq_spin.setValue(4.0)
        col_pairs.append(("Low (Hz)", self.low_freq_spin))

        self.high_freq_spin = QDoubleSpinBox()
        self.high_freq_spin.setRange(0.2, 5000.0)
        self.high_freq_spin.setValue(12.0)
        col_pairs.append(("High (Hz)", self.high_freq_spin))

        self.method_combo = QComboBox()
        self.method_combo.addItems(["bandpower", "hilbert"])
        col_pairs.append(("Method", self.method_combo))

        self.target_sr_spin = QSpinBox()
        self.target_sr_spin.setRange(100, 30000)
        self.target_sr_spin.setValue(1000)
        col_pairs.append(("Target SR (Hz)", self.target_sr_spin))

        self.notch_check = QCheckBox("Notch 50Hz")
        self.notch_check.setChecked(True)
        col_pairs.append((None, self.notch_check))

        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(COLORMAP_NAMES)
        self.cmap_combo.currentTextChanged.connect(self._on_cmap_changed)
        col_pairs.append(("Colormap", self.cmap_combo))

        self.reverse_cmap_check = QCheckBox("Reverse")
        self.reverse_cmap_check.toggled.connect(
            lambda _checked: self._on_cmap_changed(self.cmap_combo.currentText())
        )
        col_pairs.append((None, self.reverse_cmap_check))

        n_cols = 4
        row = 0
        col = 0
        for label_text, widget in col_pairs:
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(2)
            if label_text is not None:
                lbl = QLabel(label_text)
                lbl.setStyleSheet("color: #aaa; font-size: 10px;")
                cell_layout.addWidget(lbl)
            else:
                cell_layout.addStretch(0)
            cell_layout.addWidget(widget)
            grid.addWidget(cell, row, col)
            col += 1
            if col >= n_cols:
                col = 0
                row += 1

        return grid

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _sync_time_range_from_engine(self):
        # Display time (timestamp seconds if timestamps.npy is loaded,
        # else elapsed seconds) -- the same values the trace view shows.
        if self.engine.data_loaded:
            t_min, t_max = self.engine.get_time_range()
            self.start_spin.setRange(t_min, t_max)
            self.end_spin.setRange(t_min + 0.01, t_max)
            self.start_spin.setValue(t_min)
            self.end_spin.setValue(t_min + min(10.0, t_max - t_min))

    def _draw_geometry_only(self):
        """Show electrode positions in neutral gray before any compute,
        same idea as the probe map's initial unselected state -- lets you
        see the layout immediately rather than a blank plot."""
        x = self.analyzer.xcoords
        y = self.analyzer.ycoords
        # Invalidate any cached hover state -- the scatter's data shape
        # is changing, so a stale index would draw an outline on the
        # wrong electrode.
        self._hover_brushes = None
        self._base_pens = None
        self._hovered_index = None

        self.scatter.setData(
            x=x, y=y,
            data=np.asarray(self.analyzer.channels),
            brush=pg.mkBrush((100, 100, 100, 180)),
            pen=pg.mkPen((0, 0, 0, 120), width=0.5),
        )
        if len(x) > 0:
            pad_x = max((x.max() - x.min()) * 0.15, 30)
            pad_y = max((y.max() - y.min()) * 0.03, 30)
            self.plot_widget.getViewBox().setRange(
                xRange=(x.min() - pad_x, x.max() + pad_x),
                yRange=(y.min() - pad_y, y.max() + pad_y),
                padding=0,
            )

    def _on_band_preset_changed(self, name: str):
        band = BAND_PRESETS.get(name)
        if band is None:
            return
        low, high = band
        self.low_freq_spin.blockSignals(True)
        self.high_freq_spin.blockSignals(True)
        self.low_freq_spin.setValue(low)
        self.high_freq_spin.setValue(high)
        self.low_freq_spin.blockSignals(False)
        self.high_freq_spin.blockSignals(False)

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def _collect_params(self) -> AmplitudePowerParams:
        params = AmplitudePowerParams(
            start_time=self.start_spin.value(),
            end_time=self.end_spin.value(),
            low_freq=self.low_freq_spin.value(),
            high_freq=self.high_freq_spin.value(),
            method=self.method_combo.currentText(),
            target_sr=self.target_sr_spin.value(),
            notch_freq=50.0 if self.notch_check.isChecked() else None,
        )
        # Resolve the display-time window to absolute samples once, here,
        # through the engine's time base; the analyser uses these.
        params.start_sample, params.end_sample = self.engine.get_time_window_sample_range(
            params.start_time, params.end_time)
        return params

    def _on_compute_clicked(self):
        if not self.engine.data_loaded:
            QMessageBox.warning(self, "No data", "No data is currently loaded.")
            return
        if self.start_spin.value() >= self.end_spin.value():
            QMessageBox.warning(self, "Invalid range", "Start time must be before end time.")
            return
        if self.low_freq_spin.value() >= self.high_freq_spin.value():
            QMessageBox.warning(self, "Invalid band", "Low frequency must be below high frequency.")
            return

        params = self._collect_params()

        self.compute_btn.setEnabled(False)
        self.compute_btn.setText("Computing...")
        self.status_label.setText("Computing power across all electrodes, please wait...")

        self._compute_thread = _ComputeThread(
            self.analyzer, self.engine.data, self.engine.sr, params, parent=self
        )
        self._compute_thread.finished_ok.connect(self._on_compute_finished)
        self._compute_thread.failed.connect(self._on_compute_failed)
        self._compute_thread.start()

    def _on_compute_failed(self, message: str):
        self.compute_btn.setEnabled(True)
        self.compute_btn.setText("Compute")
        self.status_label.setText(f"Error: {message}")
        QMessageBox.critical(self, "Computation failed", message)

    def _on_compute_finished(self, result: dict):
        self.compute_btn.setEnabled(True)
        self.compute_btn.setText("Compute")
        self._last_result = result
        self._render(result)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self, result: dict):
        values = result["values"]
        x = result["xcoords"]
        y = result["ycoords"]

        valid = values[~np.isnan(values)]
        if len(valid) == 0:
            vmin, vmax = 0.0, 1.0
        else:
            vmin, vmax = float(np.min(valid)), float(np.max(valid))
            if vmax - vmin < 1e-12:
                vmin -= 1
                vmax += 1

        try:
            cmap = get_pg_colormap(resolve_name(
                self.cmap_combo.currentText(),
                reverse=self.reverse_cmap_check.isChecked(),
            ))
        except Exception as exc:
            print(f"[spatial-power] colormap unavailable: {exc}")
            return
        
        finite = np.isfinite(values)
        norm = np.clip((np.where(finite, values, vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
        colors = cmap.map(norm, mode="qcolor")
        # Invalid values are drawn grey, not as the colormap minimum.
        brushes = [pg.mkBrush(c) if ok else pg.mkBrush((90, 90, 90, 160))
                   for c, ok in zip(colors, finite)]
        pens = [pg.mkPen((0, 0, 0, 120), width=0.5) for _ in colors]

        # Cache base brushes/pens for the hover-outline logic. The
        # hovered point gets a different pen (see _on_hover) but keeps
        # its brush, so the color-coded value stays visible.
        self._hover_brushes = brushes
        self._base_pens = pens
        self._hovered_index = None

        # Pass channel numbers as the per-point `data` field so that
        # pyqtgraph's built-in hover bubble shows "Channel N" rather
        # than "data = None", and so the custom hover label can read
        # the channel directly from the point.
        channels = np.asarray(result["channels"])
        self.scatter.setData(x=x, y=y, data=channels, brush=brushes, pen=pens)
        self._hover_values = values  # for hover readout

        self.colorbar.setColorMap(cmap)
        self.colorbar.setLevels((vmin, vmax))

        params: AmplitudePowerParams = result["params"]
        self.status_label.setText(
            f"{len(values)} electrodes  |  "
            f"{params.low_freq:.1f}-{params.high_freq:.1f} Hz  |  "
            f"Method: {params.method}  |  "
            f"{params.start_time:.2f}s\u2013{params.end_time:.2f}s  |  "
            f"Range: {vmin:.3g} \u2013 {vmax:.3g} (ADC counts)"
            + (f"  |  {result['n_invalid']} invalid (grey)" if result.get("n_invalid") else "")
        )

    def _on_hover(self, plot_item, points, ev):
        # pyqtgraph passes `points` as a numpy array of hovered spots,
        # which can be empty. `not points` on a numpy array raises
        # "The truth value of an array ... is ambiguous" -- must check
        # length explicitly.
        if self._last_result is None or points is None or len(points) == 0:
            self.hover_label.setText("")
            self._set_hovered_index(None)
            return

        idx = points[0].index()
        ch = points[0].data()          # channel number, passed via setData(data=...)
        val = self._hover_values[idx]
        # self.hover_label.setText(f"Channel {ch}: {val:.4g}")
        self._set_hovered_index(idx)

    def _set_hovered_index(self, idx: int | None):
        """Swap the hovered electrode's pen for a bright outline,
        restoring the base pen everywhere else.

        Only rebuilds and re-applies the pen array when the hovered
        index actually changes; every mouse move across empty space
        after the hover has been cleared is a no-op.
        """
        if idx == self._hovered_index:
            return
        self._hovered_index = idx

        if self._hover_brushes is None or self._base_pens is None:
            return
        if self._last_result is None:
            return

        # Rebuild the pen list: bright thick outline at the hovered
        # index, base pen everywhere else. Preserves each point's
        # brush, so the value-coloring is untouched.
        n = len(self._base_pens)
        if idx is None or not (0 <= idx < n):
            pens = list(self._base_pens)
        else:
            outline = pg.mkPen((255, 255, 255, 255), width=2.0)
            pens = list(self._base_pens)
            pens[idx] = outline

        # data= is threaded through here too so the built-in hover
        # bubble keeps reporting the correct channel after this
        # re-setData.
        self.scatter.setData(
            x=self._last_result["xcoords"],
            y=self._last_result["ycoords"],
            data=np.asarray(self._last_result["channels"]),
            brush=self._hover_brushes,
            pen=pens,
        )

    def _on_cmap_changed(self, name: str):
        if self._last_result is not None:
            self._render(self._last_result)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        if self._compute_thread is not None and self._compute_thread.isRunning():
            self._compute_thread.wait(2000)
        super().closeEvent(event)