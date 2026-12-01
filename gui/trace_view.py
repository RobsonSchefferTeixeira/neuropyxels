"""
trace_view.py

Main trace visualization widget. Displays neural data from a TraceEngine
as scrolling lines. Supports channel selection from the probe map,
time-window navigation, customizable colors, depth-based sorting, and
signal filtering.

Display model
-------------
Two independent levels of control:

1. GLOBAL (the Trace Controls panel, unchanged): filter/notch/detrend
   settings that apply to every channel by default.

2. PER-CHANNEL (new): each channel can OPT OUT of the global pipeline
   and instead draw an explicit combination of {raw, filtered, csd}.

   - A channel with NO explicit configuration follows the global
     pipeline exactly as before: raw, or globally-filtered if a global
     filter is enabled.
   - Once the user picks any signal(s) for a channel, that channel
     shows ONLY those signals, overlaid. The global filter no longer
     applies to it.

   The three signals are alternatives, not pipeline stages:
     raw       -- the raw trace from the engine
     filtered  -- the raw trace run through the current global filter
     csd       -- the 3-point Laplacian of the raw trace and its two
                  nearest same-shank neighbors

   Each mode has its own default color:
     raw       -- the channel's own color (default_trace_color or a
                  per-channel override)
     filtered  -- light cyan (#4cc9f0), clearly "processed"
     csd       -- orange (#ff9f1c), a different physical quantity

UI
--
- Left-click on a channel's per-row button (the small ⋮ at the right
  edge of the label strip) opens that channel's display-mode menu.
- A header button at the top of the label strip opens a bulk menu
  (apply-to-all, reset-all).
- The left label strip has improved contrast and legibility.
"""

from __future__ import annotations

import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QScrollBar,
    QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox, QSizePolicy,
    QGroupBox, QFrame, QToolBar, QSlider, QDockWidget, QMainWindow,
    QMenu, QToolButton, QGridLayout, QAbstractSpinBox
)

from PyQt6.QtGui import (
    QPainter, QPen, QColor, QBrush, QFont, QPainterPath, QIcon,
    QPixmap, QImage, QRegion,
)

from PyQt6.QtCore import Qt, pyqtSignal, QTimer, QRectF

from core.trace_engine import TraceEngine
from core.filters import bandpass_filter, notch_filter, hilbert

from scipy.signal import spectrogram, butter, sosfiltfilt, resample_poly
from matplotlib import colormaps
from core.colormaps import COLORMAP_NAMES, resolve_name, get_matplotlib_colormap

from gui.channel_options_panel import ChannelOptionsPanel, ChannelOptions
from core.phase_amplitude import PhaseAmplitudeAnalyzer

# Default colors for the three per-channel display signals. The 'raw'
# mode uses each channel's own color (default_trace_color or a
# per-channel override); only 'filtered' and 'csd' get fixed colors
# here, so they read as distinct regardless of the channel's base
# color.
FILTERED_COLOR = QColor("#4cc9f0")
CSD_COLOR = QColor("#ff9f1c")

# Label-strip visuals.
LABEL_STRIP_BG = QColor(0, 0, 0, 150)
LABEL_TEXT_COLOR = QColor("#e8e8e8")
LABEL_FONT_POINT_SIZE = 9
LABEL_STRIP_WIDTH = 92

# Small "menu button" drawn next to each channel's name/depth.
ROW_BUTTON_WIDTH = 20
ROW_BUTTON_HEIGHT = 16
ROW_BUTTON_BG = QColor("#2d2d2d")
ROW_BUTTON_BG_HOVER = QColor("#3d5d80")
ROW_BUTTON_BORDER = QColor("#4a4a4a")
ROW_BUTTON_BORDER_HOVER = QColor("#5a9fff")
ROW_BUTTON_GLYPH = QColor("#e8e8e8")

# Maximum allowed depth gap between a channel and a CSD neighbor.
# Comfortably above the densest Neuropixels pitch (~15 µm), well below
# any accidental cross-shank grouping.
MAX_CSD_NEIGHBOR_GAP_UM = 60.0


class TraceControlPanel(QWidget):

    """
    Control panel for trace view settings.
    Can be used as a dockable widget or embedded in the trace view.
    """

    timeChanged = pyqtSignal(float, float)
    durationChanged = pyqtSignal(float)
    gainChanged = pyqtSignal(float)
    autoScaleChanged = pyqtSignal(bool)
    animationToggled = pyqtSignal(bool)
    animationSpeedChanged = pyqtSignal(int)
    filterChanged = pyqtSignal(dict)
    zoomChanged = pyqtSignal(float)
    depthScaleChanged = pyqtSignal(bool)
    clearCursorsRequested = pyqtSignal()
    useTimestampsChanged = pyqtSignal(bool)
    goToStartRequested = pyqtSignal()
    goToEndRequested = pyqtSignal()
    stepTimeRequested = pyqtSignal(int)
    performanceChanged = pyqtSignal(dict)   
    globalFilterEnabledChanged = pyqtSignal(bool)
    resetChannelCustomizationsRequested = pyqtSignal()
    highFidelityChanged = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Trace Controls")
        self.setMinimumWidth(350)
        # Nyquist-safe upper bound, set by set_sample_rate. Handlers
        # clamp against this rather than the widget's own maximum, so
        # the widget stays permissive and typed values are accepted
        # then auto-corrected on commit -- same pattern as the ordering
        # rule between low and high.
        self._nyquist_safe_max: float | None = None
        self._build_ui()
    

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)

        self.channel_info_label = QLabel("No channels")
        self.channel_info_label.setStyleSheet("color: #888; font-size: 10px; font-weight: bold;")
        self.channel_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.channel_info_label)

        # ---- Navigation ----
        nav_group = QGroupBox("Navigation")
        nav_layout = QVBoxLayout(nav_group)
        nav_layout.setSpacing(2)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(2)

        self.start_btn = QPushButton("⏮")
        self.start_btn.setToolTip("Go to start")
        self.start_btn.clicked.connect(self.goToStartRequested.emit)
        btn_row.addWidget(self.start_btn)

        self.step_back_btn = QPushButton("◀")
        self.step_back_btn.setToolTip("Step back")
        self.step_back_btn.clicked.connect(lambda: self.stepTimeRequested.emit(-1))
        btn_row.addWidget(self.step_back_btn)

        self.step_fwd_btn = QPushButton("▶")
        self.step_fwd_btn.setToolTip("Step forward")
        self.step_fwd_btn.clicked.connect(lambda: self.stepTimeRequested.emit(1))
        btn_row.addWidget(self.step_fwd_btn)

        self.end_btn = QPushButton("⏭")
        self.end_btn.setToolTip("Go to end")
        self.end_btn.clicked.connect(self.goToEndRequested.emit)
        btn_row.addWidget(self.end_btn)

        btn_row.addStretch()
        nav_layout.addLayout(btn_row)

        time_row = QHBoxLayout()
        time_row.setSpacing(2)
        time_row.addWidget(QLabel("Time:"))
        self.start_label = QLabel("0.00s")
        self.start_label.setStyleSheet("font-weight: bold; color: #fff;")
        time_row.addWidget(self.start_label)
        time_row.addWidget(QLabel("—"))
        self.end_label = QLabel("10.00s")
        self.end_label.setStyleSheet("font-weight: bold; color: #fff;")
        time_row.addWidget(self.end_label)
        time_row.addStretch()
        nav_layout.addLayout(time_row)

        dur_row = QHBoxLayout()
        dur_row.setSpacing(2)
        dur_row.addWidget(QLabel("Duration:"))
        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(0.1, 3600.0)
        self.duration_spin.setValue(10.0)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.valueChanged.connect(self._on_duration_changed)
        dur_row.addWidget(self.duration_spin)
        dur_row.addStretch()
        nav_layout.addLayout(dur_row)

        layout.addWidget(nav_group)

        # ---- Playback ----
        playback_group = QGroupBox("Playback")
        playback_layout = QVBoxLayout(playback_group)
        playback_layout.setSpacing(2)

        play_row = QHBoxLayout()
        play_row.setSpacing(2)
        self.animation_btn = QPushButton("▶ Play")
        self.animation_btn.clicked.connect(self._on_animation_clicked)
        play_row.addWidget(self.animation_btn)

        play_row.addWidget(QLabel("Speed:"))
        self.animation_speed_spin = QSpinBox()
        self.animation_speed_spin.setRange(10, 1000)
        self.animation_speed_spin.setValue(100)
        self.animation_speed_spin.setSuffix(" ms")
        self.animation_speed_spin.valueChanged.connect(self._on_animation_speed_changed)
        play_row.addWidget(self.animation_speed_spin)
        play_row.addStretch()
        playback_layout.addLayout(play_row)

        layout.addWidget(playback_group)

        # ---- Gain & Scaling ----
        gain_group = QGroupBox("Gain & Scaling")
        gain_layout = QVBoxLayout(gain_group)
        gain_layout.setSpacing(2)

        gain_row = QHBoxLayout()
        gain_row.setSpacing(2)
        gain_row.addWidget(QLabel("Gain:"))
        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(0.1, 1000.0)
        self.gain_spin.setValue(1.0)
        self.gain_spin.setDecimals(1)
        self.gain_spin.valueChanged.connect(self._on_gain_changed)
        gain_row.addWidget(self.gain_spin)
        gain_row.addStretch()
        gain_layout.addLayout(gain_row)

        self.auto_scale_checkbox = QCheckBox("Auto-scale each channel")
        self.auto_scale_checkbox.setChecked(False)
        self.auto_scale_checkbox.setToolTip("When enabled, each channel is scaled to fill its vertical space")
        self.auto_scale_checkbox.toggled.connect(self._on_auto_scale_toggled)
        gain_layout.addWidget(self.auto_scale_checkbox)

        layout.addWidget(gain_group)

        # ---- Filters ----
        filter_group = QGroupBox("Filters")
        filter_layout = QVBoxLayout(filter_group)
        filter_layout.setSpacing(2)

        bp_row = QHBoxLayout()
        bp_row.setSpacing(2)

        self.global_filter_checkbox = QCheckBox("Enable global filtering")
        self.global_filter_checkbox.setChecked(False)
        self.global_filter_checkbox.setToolTip(
            "When off, per-channel customization (if any) is authoritative. "
            "When on, applies to channels with no customization, and to the "
            "Raw trace of channels whose per-channel panel has Raw enabled."
        )
        self.global_filter_checkbox.toggled.connect(self._on_global_filter_toggled)

        filter_layout.addWidget(self.global_filter_checkbox)

        self.filter_checkbox = QCheckBox("Bandpass:")

        self.filter_checkbox.toggled.connect(self._on_filter_toggled)
        bp_row.addWidget(self.filter_checkbox)


        self.low_freq_spin = QDoubleSpinBox()
        self.low_freq_spin.setRange(0.0, 1e9)
        self.low_freq_spin.setValue(1.0)
        self.low_freq_spin.setSuffix(" Hz")
        self.low_freq_spin.setEnabled(False)
        self.low_freq_spin.setKeyboardTracking(False)
        self.low_freq_spin.setToolTip("Set to 0 for low-pass only")
        self.low_freq_spin.setKeyboardTracking(False)
        self.low_freq_spin.editingFinished.connect(self._on_filter_params_changed)

        bp_row.addWidget(self.low_freq_spin)
        
        
        self.high_freq_spin = QDoubleSpinBox()
        self.high_freq_spin.setRange(0.0, 1e9)
        self.high_freq_spin.setValue(300.0)
        self.high_freq_spin.setSuffix(" Hz")
        self.high_freq_spin.setEnabled(False)
        self.high_freq_spin.setKeyboardTracking(False)
        self.high_freq_spin.setToolTip("Set to 0 for high-pass only")
        self.high_freq_spin.setKeyboardTracking(False)
        self.high_freq_spin.editingFinished.connect(self._on_filter_params_changed)
        
        bp_row.addWidget(self.high_freq_spin)

        # In _build_ui, right after constructing high_freq_spin:
        self.high_freq_spin.editingFinished.connect(
            lambda: print(f"[high-editing-finished] value={self.high_freq_spin.value()}"))


        
        bp_row.addStretch()
        
        filter_layout.addLayout(bp_row)

        notch_row = QHBoxLayout()
        notch_row.setSpacing(2)
        self.notch_checkbox = QCheckBox("Notch:")
        self.notch_checkbox.toggled.connect(self._on_notch_toggled)
        notch_row.addWidget(self.notch_checkbox)


        self.notch_freq_spin = QDoubleSpinBox()
        self.notch_freq_spin.setRange(0.0, 1e9)
        self.notch_freq_spin.setValue(50.0)
        self.notch_freq_spin.setSuffix(" Hz")
        self.notch_freq_spin.setEnabled(False)
        self.notch_freq_spin.setKeyboardTracking(False)
        self.notch_freq_spin.valueChanged.connect(self._on_filter_params_changed)

        notch_row.addWidget(self.notch_freq_spin)
        notch_row.addStretch()
        filter_layout.addLayout(notch_row)

        self.detrend_checkbox = QCheckBox("Detrend (remove DC offset)")
        self.detrend_checkbox.setEnabled(False)
        self.detrend_checkbox.toggled.connect(self._on_detrend_toggled)
        filter_layout.addWidget(self.detrend_checkbox)

        self.reset_channel_options_btn = QPushButton("Reset All Channel Customizations")
        self.reset_channel_options_btn.setToolTip(
            "Clear every per-channel customization. Channels will fall "
            "back to the global filter settings."
        )
        self.reset_channel_options_btn.clicked.connect(self._on_reset_channel_options)
        filter_layout.addWidget(self.reset_channel_options_btn)

        layout.addWidget(filter_group)

        # ---- Display ----
        display_group = QGroupBox("Display")
        display_layout = QVBoxLayout(display_group)
        display_layout.setSpacing(2)

        self.depth_scale_checkbox = QCheckBox("Show depth scale")
        self.depth_scale_checkbox.setChecked(True)
        self.depth_scale_checkbox.toggled.connect(self._on_depth_scale_toggled)
        display_layout.addWidget(self.depth_scale_checkbox)

        self.clear_cursors_btn = QPushButton("🗑 Clear All Cursors")
        self.clear_cursors_btn.clicked.connect(self._on_clear_cursors)
        display_layout.addWidget(self.clear_cursors_btn)

        layout.addWidget(display_group)

        # NOTE on scope: this checkbox controls ONLY how time is *displayed*.
        self.use_timestamps_checkbox = QCheckBox("Show real timestamp values on axis")
        self.use_timestamps_checkbox.setToolTip(
            "Display axis labels using the loaded timestamps.npy values "
            "instead of elapsed seconds. Does not change which samples "
            "are shown or where cursors are placed."
        )
        self.use_timestamps_checkbox.setChecked(False)
        self.use_timestamps_checkbox.setEnabled(False)
        self.use_timestamps_checkbox.toggled.connect(self._on_use_timestamps_toggled)
        display_layout.addWidget(self.use_timestamps_checkbox)

        # ---- Zoom ----
        zoom_group = QGroupBox("Zoom")
        zoom_layout = QHBoxLayout(zoom_group)
        zoom_layout.setSpacing(2)

        zoom_out_btn = QPushButton("−")
        zoom_out_btn.clicked.connect(lambda: self._on_zoom_changed(0.5))
        zoom_layout.addWidget(zoom_out_btn)

        self.zoom_label = QLabel("100%")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        zoom_layout.addWidget(self.zoom_label)

        zoom_in_btn = QPushButton("+")
        zoom_in_btn.clicked.connect(lambda: self._on_zoom_changed(2.0))
        zoom_layout.addWidget(zoom_in_btn)

        zoom_layout.addStretch()
        layout.addWidget(zoom_group)

        # ---- Performance section ----
        perf_group = QGroupBox("Performance")
        perf_layout = QGridLayout(perf_group)
        perf_layout.addWidget(QLabel("Optimal pts/ch:"), 0, 0)
        self.optimal_points_spin = QSpinBox()
        self.optimal_points_spin.setRange(200, 20000)
        self.optimal_points_spin.setSingleStep(100)
        self.optimal_points_spin.setValue(2000)
        self.optimal_points_spin.setToolTip(
            "Target number of points per channel. In the fast path, this "
            "is how many samples are kept per channel. In the high-"
            "fidelity path, this is how many min/max pairs to produce."
        )
        self.optimal_points_spin.valueChanged.connect(self._on_perf_settings_changed)
        perf_layout.addWidget(self.optimal_points_spin, 0, 1)
        perf_layout.addWidget(QLabel("Max total pts:"), 1, 0)
        self.max_total_points_spin = QSpinBox()
        self.max_total_points_spin.setRange(10000, 2000000)
        self.max_total_points_spin.setSingleStep(10000)
        self.max_total_points_spin.setValue(300000)
        self.max_total_points_spin.setToolTip(
            "Upper bound on points summed across all visible channels."
        )
        self.max_total_points_spin.valueChanged.connect(self._on_perf_settings_changed)
        perf_layout.addWidget(self.max_total_points_spin, 1, 1)

        # High-fidelity toggle. Off by default: stride sampling.
        # On: full min/max decimation. Not persisted across sessions.
        self.high_fidelity_checkbox = QCheckBox("High fidelity rendering")
        self.high_fidelity_checkbox.setChecked(False)
        self.high_fidelity_checkbox.setToolTip(
            "On: draws every peak and trough in the visible window "
            "(min/max decimation). Accurate but slower for wide time "
            "windows and many channels.\n\n"
            "Off (default): fast stride sampling. Smooth scrolling, but "
            "high-frequency content (e.g. ripple-band oscillation) can "
            "appear as noise at typical zoom. Use the trace view's "
            "ripple overlay or the Single Ripple View dialog to inspect "
            "high-frequency features accurately."
        )
        self.high_fidelity_checkbox.toggled.connect(
            self._on_high_fidelity_toggled
        )
        perf_layout.addWidget(self.high_fidelity_checkbox, 2, 0, 1, 2)

        layout.addWidget(perf_group)


        # Then the enabled-state sync, which reads the global-filter
        # checkbox and greys out (or enables) the sub-controls.
        self._on_global_filter_toggled(self.global_filter_checkbox.isChecked())
    
    '''

    def _on_low_freq_edited(self, value: float):
        """Handler for the LOW cutoff spinbox.

        Structure mirrors _on_high_freq_edited:

          1. Clamp the typed value against the Nyquist-safe upper
             bound. The widget's own maximum is wide, so this is where
             the real cap is enforced.
          2. If this spinbox was set to the sentinel (0), unconstrain
             the paired spinbox and return. For low, the sentinel means
             "no low cutoff" -- low-pass mode.
          3. Otherwise, if the edited value would cross the paired
             spinbox, push the paired spinbox out of the way (not the
             edited one).
          4. Refresh the range constraint on the LOW spinbox's max,
             based on where the high spinbox landed. Never touch the
             high spinbox's min -- high's min stays at 0 so the
             sentinel is always reachable.
        """
        # ---- 1. Clamp to Nyquist-safe bound ----
        if (value != 0.0
                and self._nyquist_safe_max is not None
                and value > self._nyquist_safe_max):
            value = self._nyquist_safe_max
            self.low_freq_spin.blockSignals(True)
            self.low_freq_spin.setValue(value)
            self.low_freq_spin.blockSignals(False)

        step = self.high_freq_spin.singleStep()
        high_value = self.high_freq_spin.value()

        # ---- 2. Sentinel: low = 0 -> low-pass mode ----
        if value == 0.0:
            self.low_freq_spin.blockSignals(True)
            self.low_freq_spin.setMaximum(
                self._nyquist_safe_max
                if self._nyquist_safe_max is not None
                else self.high_freq_spin.maximum()
            )
            self.low_freq_spin.blockSignals(False)
            self._on_filter_params_changed()
            return

        high_max = (
            self._nyquist_safe_max
            if self._nyquist_safe_max is not None
            else self.high_freq_spin.maximum()
        )
        high_is_sentinel = (high_value == 0.0)

        # ---- 3. Ordering: low must stay strictly below high ----
        if not high_is_sentinel and value >= high_value:
            new_high = min(value + step, high_max)
            if new_high <= value:
                value = max(self.low_freq_spin.minimum(),
                            new_high - step)
                self.low_freq_spin.blockSignals(True)
                self.low_freq_spin.setValue(value)
                self.low_freq_spin.blockSignals(False)
            self.high_freq_spin.blockSignals(True)
            self.high_freq_spin.setValue(new_high)
            self.high_freq_spin.blockSignals(False)

        # ---- 4. Refresh low's max from the high spinbox's final value ----
        high_now = self.high_freq_spin.value()
        self.low_freq_spin.blockSignals(True)
        if high_now == 0.0:
            self.low_freq_spin.setMaximum(high_max)
        else:
            self.low_freq_spin.setMaximum(
                min(high_now - step, high_max)
            )
        self.low_freq_spin.blockSignals(False)

        self._on_filter_params_changed()

    def _on_high_freq_edited(self, value: float):
        """Handler for the HIGH cutoff spinbox.

        Structure mirrors _on_low_freq_edited:

          1. Clamp the typed value against the Nyquist-safe upper
             bound. The widget's own maximum is wide, so this is where
             the real cap is enforced.
          2. If this spinbox was set to the sentinel (0), unconstrain
             the paired spinbox and return. For high, the sentinel
             means "no high cutoff" -- high-pass mode.
          3. Otherwise, if the edited value would cross the paired
             spinbox, push the paired spinbox out of the way (not the
             edited one).
          4. Refresh the range constraint on the LOW spinbox's max,
             based on where the high spinbox landed. Never touch the
             high spinbox's min.
        """
        # ---- 1. Clamp to Nyquist-safe bound ----
        if (value != 0.0
                and self._nyquist_safe_max is not None
                and value > self._nyquist_safe_max):
            value = self._nyquist_safe_max
            self.high_freq_spin.blockSignals(True)
            self.high_freq_spin.setValue(value)
            self.high_freq_spin.blockSignals(False)

        step = self.low_freq_spin.singleStep()

        # ---- 2. Sentinel: high = 0 -> high-pass mode ----
        if value == 0.0:
            self.low_freq_spin.blockSignals(True)
            self.low_freq_spin.setMaximum(
                self._nyquist_safe_max
                if self._nyquist_safe_max is not None
                else self.high_freq_spin.maximum()
            )
            self.low_freq_spin.blockSignals(False)
            self._on_filter_params_changed()
            return

        low_value = self.low_freq_spin.value()
        low_min = self.low_freq_spin.minimum()

        # ---- 3. Ordering: high must stay strictly above low ----
        if value <= low_value:
            new_low = max(value - step, low_min)
            if new_low >= value:
                value = min(
                    self._nyquist_safe_max
                    if self._nyquist_safe_max is not None
                    else self.high_freq_spin.maximum(),
                    new_low + step,
                )
                self.high_freq_spin.blockSignals(True)
                self.high_freq_spin.setValue(value)
                self.high_freq_spin.blockSignals(False)
            self.low_freq_spin.blockSignals(True)
            self.low_freq_spin.setValue(new_low)
            self.low_freq_spin.blockSignals(False)

        # ---- 4. Refresh low's max from the high spinbox's final value ----
        high_now = self.high_freq_spin.value()
        self.low_freq_spin.blockSignals(True)
        if high_now == 0.0:
            self.low_freq_spin.setMaximum(
                self._nyquist_safe_max
                if self._nyquist_safe_max is not None
                else self.high_freq_spin.maximum()
            )
        else:
            self.low_freq_spin.setMaximum(
                min(
                    high_now - step,
                    self._nyquist_safe_max
                    if self._nyquist_safe_max is not None
                    else high_now - step,
                )
            )
        self.low_freq_spin.blockSignals(False)

        self._on_filter_params_changed()
    '''

    def set_sample_rate(self, sample_rate: float):
        """Record the Nyquist-safe frequency bound for the current
        recording and re-prime the paired-range guards.

        Does NOT call setRange/setMaximum on the frequency spinboxes.
        The widget ranges stay wide (0..1e9) so any typed value is
        accepted; _on_low_freq_edited / _on_high_freq_edited clamp
        against self._nyquist_safe_max on commit, which gives the
        "type anything, snap to Nyquist" behavior.
        """
        if sample_rate is None or sample_rate <= 0:
            return
        nyq = 0.5 * float(sample_rate)
        safe_high = max(1.0, 0.95 * nyq)
        self._nyquist_safe_max = safe_high

        self.low_freq_spin.setRange(0.0, safe_high)
        self.high_freq_spin.setRange(0.0, safe_high)
        self.notch_freq_spin.setRange(0.0, safe_high)
        
    # ---- Signal emitters ----

    def _on_reset_channel_options(self):
        self.resetChannelCustomizationsRequested.emit()

    def _on_perf_settings_changed(self):
        self.performanceChanged.emit({
            'optimal_points': self.optimal_points_spin.value(),
            'max_total_points': self.max_total_points_spin.value(),
        })

    def _on_high_fidelity_toggled(self, checked: bool):
        self.highFidelityChanged.emit(bool(checked))

    def set_high_fidelity(self, enabled: bool):
        """Programmatic setter for the checkbox (used by MainWindow on
        reset, or by any future persistence). Blocks signals so it
        doesn't re-emit highFidelityChanged."""
        self.high_fidelity_checkbox.blockSignals(True)
        self.high_fidelity_checkbox.setChecked(bool(enabled))
        self.high_fidelity_checkbox.blockSignals(False)

    def _on_use_timestamps_toggled(self, checked: bool):
        self.useTimestampsChanged.emit(checked)

    def set_timestamps_available(self, available: bool):
        self.use_timestamps_checkbox.setEnabled(available)
        if not available:
            self.use_timestamps_checkbox.setChecked(False)

    def _on_clear_cursors(self):
        self.clearCursorsRequested.emit()

    def _on_duration_changed(self, value: float):
        self.durationChanged.emit(value)

    def _on_gain_changed(self, value: float):
        self.gainChanged.emit(value)

    def _on_auto_scale_toggled(self, checked: bool):
        self.autoScaleChanged.emit(checked)

    def _on_animation_clicked(self):
        self.animationToggled.emit(True)

    def _on_animation_speed_changed(self, value: int):
        self.animationSpeedChanged.emit(value)

    def _on_filter_toggled(self, checked: bool):
        self.low_freq_spin.setEnabled(checked)
        self.high_freq_spin.setEnabled(checked)
        self._emit_filter_settings()

    def _on_notch_toggled(self, checked: bool):
        self.notch_freq_spin.setEnabled(checked)
        self._emit_filter_settings()

    def _on_detrend_toggled(self, checked: bool):
        self._emit_filter_settings()

    def _on_filter_params_changed(self):
        self._emit_filter_settings()

    def _emit_filter_settings(self):
        settings = {
            'bandpass_enabled': self.filter_checkbox.isChecked(),
            'low_freq': self.low_freq_spin.value(),
            'high_freq': self.high_freq_spin.value(),
            'notch_enabled': self.notch_checkbox.isChecked(),
            'notch_freq': self.notch_freq_spin.value(),
            'detrend': self.detrend_checkbox.isChecked(),
        }
        self.filterChanged.emit(settings)

    def _on_depth_scale_toggled(self, checked: bool):
        self.depthScaleChanged.emit(checked)

    def _on_zoom_changed(self, factor: float):
        self.zoomChanged.emit(factor)

    # ---- Public setters ----

    def set_time_display(self, start_time: float, end_time: float):
        self.start_label.setText(f"{start_time:.2f}s")
        self.end_label.setText(f"{end_time:.2f}s")

    def set_duration(self, duration: float):
        self.duration_spin.blockSignals(True)
        self.duration_spin.setValue(duration)
        self.duration_spin.blockSignals(False)

    def set_gain(self, gain: float):
        self.gain_spin.blockSignals(True)
        self.gain_spin.setValue(gain)
        self.gain_spin.blockSignals(False)

    def set_auto_scale(self, enabled: bool):
        self.auto_scale_checkbox.blockSignals(True)
        self.auto_scale_checkbox.setChecked(enabled)
        self.auto_scale_checkbox.blockSignals(False)

    def set_animation_playing(self, playing: bool):
        self.animation_btn.setText("⏸ Pause" if playing else "▶ Play")


    def _on_global_filter_toggled(self, checked: bool):
        """Enable/disable the whole global filter block, and re-emit
        the current filter settings so the trace view can update."""
        self.filter_checkbox.setEnabled(checked)
        self.notch_checkbox.setEnabled(checked)
        self.detrend_checkbox.setEnabled(checked)
        if not checked:
            # Keep the existing values but disable their sub-controls;
            # when the user re-enables, they come back as they were.
            self.low_freq_spin.setEnabled(False)
            self.high_freq_spin.setEnabled(False)
            self.notch_freq_spin.setEnabled(False)
        else:
            self.low_freq_spin.setEnabled(self.filter_checkbox.isChecked())
            self.high_freq_spin.setEnabled(self.filter_checkbox.isChecked())
            self.notch_freq_spin.setEnabled(self.notch_checkbox.isChecked())
        self.globalFilterEnabledChanged.emit(checked)
        self._emit_filter_settings()


class TraceViewWidget(QWidget):
    """
    Scrollable trace display for neural data.

    The trace view itself contains only the plot area. The control panel
    is a separate widget that can be embedded or docked separately.
    """

    timeWindowChanged = pyqtSignal(float, float)
    spikeNavigationRequested = pyqtSignal(int)  # -1 = prev, +1 = next

    def __init__(self, engine: TraceEngine, parent: QWidget | None = None):
        super().__init__(parent)
        self.engine = engine

        self.setMinimumSize(600, 400)
        self.setMouseTracking(True)

        self.start_time = 0.0
        self.window_duration = 10.0
        self._zoom_level = 1.0
        self._channel_offset = 0.0
        self.spectrogram_auto_db = True

        self._last_view = {
            'start_time': 0.0,
            'window_duration': 10.0,
            'zoom_level': 1.0,
            'channel_offset': 0.0,
        }

        self.optimal_points_per_channel = 2000
        self.max_total_points = 300000
        # Fast default: stride-sampling. Toggle on for full min/max
        # decimation. Not persisted; resets to False at startup.
        self.high_fidelity = False
        self._trace_path_cache = {}
        self._trace_cache_key = None

        self._time_cursors: list[int] = []
        self._selected_cursor: int | None = None
        self._dragging_cursor: bool = False
        self._drag_cursor_start_x = 0.0

        # ---- Time ruler ----
        self._ruler: tuple[float, float] | None = None
        self._ruler_drag_mode: str | None = None          # 'start', 'end', 'body'
        self._ruler_drag_origin_time: float | None = None
        self._ruler_drag_origin_ruler: tuple[float, float] | None = None

        self._ruler_bar_y_fraction: float = 0.30
        self._ruler_drag_origin_bar_y_fraction: float | None = None
        self._ruler_drag_origin_mouse_y: float | None = None
        
        self._dragging = False
        self._drag_start_pos = None
        self._drag_start_time = 0.0
        self._drag_start_offset = 0.0

        self.channels: list[int] = []
        self._sorted_channels: list[int] = []

        # ---- Per-channel customization state ----
        self._channel_options: dict[int, ChannelOptions] = {}
        self._channel_options_panel: ChannelOptionsPanel | None = None
        self._channel_options_panel_channel: int | None = None
        self._global_filter_enabled = False
        self._probe_data: dict | None = None
        self._csd_analyzer: PhaseAmplitudeAnalyzer | None = None

        self._channel_coord_labels: dict[int, "QLabel"] = {}
        self._channel_buttons: dict[int, "QPushButton"] = {}

        self._trace_normalization_cache: dict[tuple[int, int], tuple[float, float]] = {}
        self._trace_normalization_key = None

        # ---- Display-selection geometry ----
        # Depth/shank/x for the channels the user has SELECTED for
        # display. Used for label-strip sorting and lane positioning.
        # NOT used for CSD -- see full_probe_* below.
        self.channel_depths: dict[int, float] = {}
        self.channel_shanks: dict[int, int] = {}
        self.channel_xcoords: dict[int, float] = {}

        # ---- FULL probe geometry ----
        # Depth/shank/x for EVERY channel on the loaded probe, not just
        # the ones currently selected for display. CSD neighbor lookup
        # uses ONLY these maps, so a channel's Laplacian always uses
        # its physically-adjacent same-shank neighbors -- even if those
        # neighbors aren't currently being drawn. A CSD computed from
        # only the displayed subset would silently use whatever
        # channels happened to be selected as "neighbors", which is
        # almost never what the user means.
        self.full_probe_depths: dict[int, float] = {}
        self.full_probe_shanks: dict[int, int] = {}
        self.full_probe_xcoords: dict[int, float] = {}

        self._overscroll_tolerance = 0.2

        self._use_timestamps = False

        self.default_trace_color = QColor("#ffffff")
        self.background_color = QColor("#1e1e1e")
        self.grid_color = QColor("#555555")
        self.show_grid = True
        self.trace_width = 1.0

        self._time_cursors: list[float] = []

        self.channel_colors: dict[int, QColor] = {}

        # Per-row button hitboxes, refreshed every paint.
        self._row_button_rects: dict[int, QRectF] = {}
        self._hovered_row_button_channel: int | None = None

        self.global_gain = 1.0
        self.auto_scale = False

        # GLOBAL filter settings (Trace Controls panel).
        self.filter_enabled = False
        self.filter_low_freq = 1.0
        self.filter_high_freq = 300.0
        self.filter_order = 4
        self.notch_enabled = False
        self.notch_freq = 50.0
        self.notch_q = 30.0
        self.detrend_enabled = False

        self._filtered_cache = {}

        # PER-CHANNEL display overrides.
        self.channel_display_modes: dict[int, dict[str, bool]] = {}

        # CSD neighbor table (per-probe, lazily built).
        self._csd_neighbors: dict[int, tuple] = {}
        self._csd_neighbor_table_valid = False

        self.animation_enabled = False
        self.animation_speed = 100
        self._animation_timer = QTimer(self)
        self._animation_timer.timeout.connect(self._on_animation_tick)
        self._is_animating = False

        self.show_channel_labels = True
        self.show_time_axis = True
        self.show_depth_scale = False

        self._cached_data = None
        self._cache_start = None
        self._cache_end = None
        self._cache_start_idx = None
        self._cache_end_idx = None

        # Fixed-scale reference, cached per normalization_key. Recomputed
        # only when the cache key changes (channel set, gain, filter,
        # zoom) -- not on every scroll. See _draw_traces for the lookup.
        self._global_scale_cache: tuple[float, float] | None = None
        self._global_scale_key = None

        
        # ---- Phy spike raster overlay ----
        # Set of cluster ids to draw as a raster, and per-unit display
        # color. The unit-to-channel mapping comes from engine.phy_data;
        # if that's None (no Phy folder loaded) nothing is drawn.
        self._raster_unit_ids: list[int] = []
        self._raster_unit_colors: dict[int, QColor] = {}
        self.show_spike_raster = True

        # ---- Spike trace recolor overlay ----
        # When enabled, at every spike of every selected unit, every
        # displayed trace is redrawn in the unit's color over a small
        # symmetric window around the spike time. The redraw uses the
        # exact same x_pixels / y_offsets the main trace uses, so the
        # recolored segment always lies pixel-for-pixel on the trace,
        # whatever the trace is (raw, filtered, CSD, per-channel
        # override, global filter).
        self.show_spike_recolor = False
        self._spike_recolor_window_ms = 1.0
        self._spike_recolor_cap_windows = 2000   # per frame, per unit
        self._spike_recolor_overflow_warned = False

        # ---- Spectrogram ----
        self.show_spectrogram = False
        self.spectrogram_channel = None
        self.spectrogram_data = None
        self.spectrogram_freqs = None
        self.spectrogram_times = None
        self._spectrogram_display_data = None
        self._spectrogram_display_freqs = None
        self.spectrogram_min_freq = 0.0
        self.spectrogram_max_freq = 40.0
        self.spectrogram_vmin = -100.0
        self.spectrogram_vmax = -40.0
        self.spectrogram_cmap = "viridis"
        self.spectrogram_sr = 100.0
        self.spectrogram_lowpass = 40.0
        self.spectrogram_filter_order = 4
        self.spectrogram_nperseg = 100
        self.spectrogram_noverlap = 90
        self._spectrogram_image = None
        self._spectrogram_cache_key = None

        self._spectrogram_update_timer = QTimer(self)
        self._spectrogram_update_timer.setSingleShot(True)
        self._spectrogram_update_timer.setInterval(150)
        self._spectrogram_update_timer.timeout.connect(self._compute_spectrogram)

        self.spectrogram_control = SpectrogramControlPanel()
        self._connect_spectrogram_controls()

        self.control_panel = TraceControlPanel()
        self._connect_control_panel()

        self._data_loaded = False

        self._setup_ui()

        if engine.data_loaded:
            self._setup_from_engine()


    # ------------------------------------------------------------------
    # UI scaffolding
    # ------------------------------------------------------------------

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.setSpacing(0)

        layout.addWidget(plot_container, stretch=1)

        self._build_scrollbar(layout)

        self.filter_warning_label = QLabel("")
        self.filter_warning_label.setStyleSheet(
            "color: #e57373; background-color: #2a1a1a; font-size: 10px; padding: 2px;"
        )
        self.filter_warning_label.setVisible(False)
        layout.addWidget(self.filter_warning_label)


        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def _connect_control_panel(self):
        self.control_panel.timeChanged.connect(self._on_control_time_changed)
        self.control_panel.durationChanged.connect(self._on_control_duration_changed)
        self.control_panel.gainChanged.connect(self._on_control_gain_changed)
        self.control_panel.autoScaleChanged.connect(self._on_control_auto_scale_changed)
        self.control_panel.animationToggled.connect(self._on_control_animation_toggled)
        self.control_panel.animationSpeedChanged.connect(self._on_control_animation_speed_changed)
        self.control_panel.filterChanged.connect(self._on_control_filter_changed)
        self.control_panel.zoomChanged.connect(self._on_control_zoom_changed)
        self.control_panel.depthScaleChanged.connect(self._on_control_depth_scale_changed)
        self.control_panel.clearCursorsRequested.connect(self._clear_time_cursors)
        self.control_panel.useTimestampsChanged.connect(self._on_use_timestamps_changed)
        self.control_panel.goToStartRequested.connect(self._go_to_start)
        self.control_panel.goToEndRequested.connect(self._go_to_end)
        self.control_panel.stepTimeRequested.connect(self._step_time)
        self.control_panel.performanceChanged.connect(self._on_performance_changed)
        self.control_panel.globalFilterEnabledChanged.connect(self._on_global_filter_enabled_changed)
        self.control_panel.resetChannelCustomizationsRequested.connect(self._on_reset_all_channel_options)
        self.control_panel.highFidelityChanged.connect(self.set_high_fidelity)


    def _build_scrollbar(self, layout: QVBoxLayout):
        self.scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.scrollbar.setRange(0, 1000)
        self.scrollbar.setFixedHeight(15)
        self.scrollbar.setStyleSheet("""
            QScrollBar:horizontal { background: #2d2d2d; height: 15px; margin: 0px; }
            QScrollBar::handle:horizontal { background: #4a9eff; min-width: 20px; border-radius: 7px; margin: 2px; }
            QScrollBar::handle:horizontal:hover { background: #5aaeff; }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: #1e1e1e; }
        """)
        self.scrollbar.valueChanged.connect(self._on_scrollbar_changed)
        layout.addWidget(self.scrollbar)
        layout.setAlignment(self.scrollbar, Qt.AlignmentFlag.AlignBottom)

    def _setup_from_engine(self):
        if self.engine.data_loaded:
            self._data_loaded = True

            if self.engine.timestamps_loaded and self.engine.timestamps is not None:
                time_start, time_end = self.engine.get_time_range()
                self.start_time = time_start
                self.window_duration = min(10.0, time_end - time_start)
            else:
                self.start_time = 0.0
                self.window_duration = min(self.engine.total_duration, max(self.window_duration, 1.0))

            self._update_scrollbar_range()
            self._update_time_labels()
            self.update()



    # ------------------------------------------------------------------
    # Control panel handlers
    # ------------------------------------------------------------------

    def _on_global_filter_enabled_changed(self, enabled: bool):
        self._global_filter_enabled = bool(enabled)
        self._filtered_cache.clear()
        self._invalidate_cache()
        self.update()

    def _on_reset_all_channel_options(self):
        from PyQt6.QtWidgets import QMessageBox
        if not self._channel_options:
            return
        reply = QMessageBox.question(
            self, "Reset Channel Customizations",
            "This will erase all per-channel customizations.\n\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Channels whose color was set through the options panel also
        # need their channel_colors entry cleared otherwise a green
        # trace stays green after "reset all customizations".
        channels_with_options_color = {
            ch for ch, opts in self._channel_options.items()
            if opts.color is not None
        }

        self._channel_options.clear()
        for ch in channels_with_options_color:
            self.channel_colors.pop(ch, None)

        if self._channel_options_panel is not None:
            self._channel_options_panel.close()
            self._channel_options_panel = None
            self._channel_options_panel_channel = None
        self._invalidate_cache()
        self.update()

    def _on_performance_changed(self, settings: dict):
        self.optimal_points_per_channel = int(settings.get('optimal_points', 2000))
        self.max_total_points = int(settings.get('max_total_points', 300000))
        self._trace_cache_key = None
        self._trace_path_cache.clear()
        self.update()

    def _on_use_timestamps_changed(self, enabled: bool):
        self._use_timestamps = enabled
        self._invalidate_cache()
        self._update_time_labels()
        self.update()

    def set_spike_recolor_visible(self, visible: bool):
        self.show_spike_recolor = bool(visible)
        self._spike_recolor_overflow_warned = False
        self.update()

    def set_spike_recolor_window_ms(self, window_ms: float):
        self._spike_recolor_window_ms = max(0.05, float(window_ms))
        self.update()

    def _on_control_time_changed(self, start_time: float, duration: float):
        if not self._data_loaded:
            return
        if start_time < 0:
            max_start = max(0.0, self.engine.total_duration - self.window_duration)
            self.start_time = max_start
        elif duration != self.window_duration:
            self.window_duration = max(0.1, duration)
        else:
            self.start_time = max(0.0, start_time)
        self._update_time_labels()
        self._invalidate_cache()
        self.update()

    def _on_control_duration_changed(self, duration: float):
        self.window_duration = max(0.1, duration)
        max_start = self._get_max_start_time()
        if self.start_time > max_start:
            self.start_time = max_start
        self._update_scrollbar_range()
        self._update_time_labels()
        self._invalidate_cache()
        self.update()

    def _on_control_gain_changed(self, gain: float):
        self.global_gain = max(0.1, gain)
        self._invalidate_cache()
        self.update()

    def _on_control_auto_scale_changed(self, enabled: bool):
        self.auto_scale = enabled
        self._invalidate_cache()
        self.update()

    def _on_control_animation_toggled(self, enabled: bool):
        self._on_animation_clicked()

    def _on_control_animation_speed_changed(self, speed_ms: int):
        self.set_animation_speed(speed_ms)

    def _on_control_filter_changed(self, settings: dict):
        # print(f"[CTRL] filter_changed: {settings}")
        self.filter_enabled = settings.get('bandpass_enabled', False)
        self.filter_low_freq = settings.get('low_freq', 1.0)
        self.filter_high_freq = settings.get('high_freq', 300.0)
        self.notch_enabled = settings.get('notch_enabled', False)
        self.notch_freq = settings.get('notch_freq', 50.0)
        self.detrend_enabled = settings.get('detrend', False)
        self._filtered_cache.clear()
        self._invalidate_cache()
        self.update()

    def _on_control_zoom_changed(self, factor: float):
        self._zoom(factor)

    def _on_control_depth_scale_changed(self, enabled: bool):
        self.show_depth_scale = enabled
        self.update()

    # ------------------------------------------------------------------
    # Spectrogram
    # ------------------------------------------------------------------

    def _schedule_spectrogram_update(self):
        if not self.show_spectrogram or self.spectrogram_channel is None:
            return
        self._spectrogram_update_timer.start()

    def _get_spectrogram_height(self):
        if not self.show_spectrogram:
            return 0
        return max(120, int(self.height() * 0.25))

    def _on_spectrogram_min_db_changed(self, value: float):
        self.spectrogram_vmin = value
        if self.show_spectrogram and self.spectrogram_data is not None:
            self._render_spectrogram_image()
        self.update()

    def _on_spectrogram_max_db_changed(self, value: float):
        self.spectrogram_vmax = value
        if self.show_spectrogram and self.spectrogram_data is not None:
            self._render_spectrogram_image()
        self.update()

    def _on_spectrogram_auto_db_changed(self, enabled: bool):
        self.spectrogram_auto_db = enabled
        if self.show_spectrogram and self.spectrogram_data is not None:
            self._render_spectrogram_image()
        self.update()

    def _connect_spectrogram_controls(self):
        self.spectrogram_control.enabledChanged.connect(self._on_spectrogram_enabled_changed)
        self.spectrogram_control.channelChanged.connect(self._on_spectrogram_channel_changed)
        self.spectrogram_control.minFreqChanged.connect(self._on_spectrogram_min_freq_changed)
        self.spectrogram_control.maxFreqChanged.connect(self._on_spectrogram_max_freq_changed)
        self.spectrogram_control.minDbChanged.connect(self._on_spectrogram_min_db_changed)
        self.spectrogram_control.maxDbChanged.connect(self._on_spectrogram_max_db_changed)
        self.spectrogram_control.cmapChanged.connect(self._on_spectrogram_cmap_changed)
        self.spectrogram_control.autoDbChanged.connect(self._on_spectrogram_auto_db_changed)

    def _on_spectrogram_enabled_changed(self, enabled: bool):
        self.show_spectrogram = bool(enabled)
        if not self.show_spectrogram:
            self._spectrogram_update_timer.stop()
            self._spectrogram_image = None
        else:
            if self.spectrogram_channel is None and self.channels:
                self.spectrogram_channel = self.channels[0]
                self.spectrogram_control.set_channel(self.spectrogram_channel)
            if self.spectrogram_channel is not None:
                self._spectrogram_cache_key = None
                self._compute_spectrogram()
        self.update()

    def _on_spectrogram_channel_changed(self, channel: int):
        self.spectrogram_channel = int(channel)
        self._spectrogram_cache_key = None
        if self.show_spectrogram:
            self._schedule_spectrogram_update()
        self.update()

    def _on_spectrogram_min_freq_changed(self, value: float):
        value = max(0.0, float(value))
        if value >= self.spectrogram_max_freq:
            value = max(0.0, self.spectrogram_max_freq - 1.0)
        self.spectrogram_min_freq = value
        if self.spectrogram_data is not None:
            self._update_spectrogram_frequency_view()
        self.update()

    def _on_spectrogram_max_freq_changed(self, value: float):
        value = min(self.spectrogram_sr / 2.0, float(value))
        if value <= self.spectrogram_min_freq:
            value = self.spectrogram_min_freq + 1.0
        self.spectrogram_max_freq = value
        if self.spectrogram_data is not None:
            self._update_spectrogram_frequency_view()
        self.update()

    def _on_spectrogram_cmap_changed(self, name: str):
        self.spectrogram_cmap = str(name)
        if self.spectrogram_data is not None:
            self._render_spectrogram_image()
        self.update()

    def _compute_spectrogram(self):
        if not self.show_spectrogram:
            return
        if not self.engine.data_loaded:
            print("Spectrogram: engine has no data")
            return
        if self.spectrogram_channel is None:
            print("Spectrogram: no channel selected")
            return

        start_time = float(self.start_time)
        end_time = start_time + float(self.window_duration)
        if end_time <= start_time:
            print("Spectrogram: invalid time range")
            return

        print(f"Spectrogram: CH{self.spectrogram_channel} {start_time:.3f}–{end_time:.3f} s")

        cache_key = (self.spectrogram_channel, round(start_time, 6), round(end_time, 6),
                     self.spectrogram_sr, self.spectrogram_lowpass, self.spectrogram_filter_order,
                     self.spectrogram_nperseg, self.spectrogram_noverlap)
        if self._spectrogram_cache_key == cache_key and self.spectrogram_data is not None:
            return

        try:
            data = self.engine.get_channel_data(self.spectrogram_channel, start_time, end_time)
            data = np.asarray(data, dtype=np.float64)
            print(f"Spectrogram: raw samples = {len(data)}")

            if data.size < 10:
                print("Spectrogram: not enough samples")
                self.spectrogram_data = None
                self._spectrogram_image = None
                self._spectrogram_cache_key = None
                return

            finite = np.isfinite(data)
            if not np.all(finite):
                if not np.any(finite):
                    print("Spectrogram: all samples invalid")
                    return
                replacement = np.median(data[finite])
                data = np.nan_to_num(data, nan=replacement, posinf=replacement, neginf=replacement)

            raw_sr = float(self.engine.sr)
            target_sr = float(self.spectrogram_sr)
            print(f"Spectrogram: {raw_sr:g} Hz -> {target_sr:g} Hz")

            cutoff = min(float(self.spectrogram_lowpass), target_sr * 0.45, raw_sr * 0.45)
            sos = butter(int(self.spectrogram_filter_order), cutoff, btype="lowpass", fs=raw_sr, output="sos")
            try:
                data = sosfiltfilt(sos, data)
            except ValueError:
                print("Spectrogram: filtering skipped because the segment is too short")

            if not np.isclose(raw_sr, target_sr):
                from math import gcd
                raw_sr_int = int(round(raw_sr))
                target_sr_int = int(round(target_sr))
                divisor = gcd(raw_sr_int, target_sr_int)
                up = target_sr_int // divisor
                down = raw_sr_int // divisor
                data = resample_poly(data, up, down)

            print(f"Spectrogram: downsampled samples = {len(data)}")

            nperseg = int(self.spectrogram_nperseg)
            noverlap = int(self.spectrogram_noverlap)
            if len(data) < nperseg:
                nperseg = len(data)
                noverlap = min(noverlap, nperseg - 1)

            if nperseg < 8:
                print("Spectrogram: segment too short")
                return

            f, t, Sxx = spectrogram(data, fs=target_sr, window="hann", nperseg=nperseg,
                                    noverlap=noverlap, detrend="constant", scaling="density", mode="psd")
            print(f"Spectrogram: PSD shape = {Sxx.shape}")

            self.spectrogram_freqs = f
            self.spectrogram_times = t + start_time
            self.spectrogram_data = Sxx
            self._spectrogram_cache_key = cache_key

            self._update_spectrogram_frequency_view()

            print(f"Spectrogram: image = {self._spectrogram_image is not None}")
            if self._spectrogram_image is not None:
                print(f"Spectrogram: image size = {self._spectrogram_image.width()} x {self._spectrogram_image.height()}")
            self.update()

        except Exception as exc:
            print(f"Spectrogram calculation failed: {type(exc).__name__}: {exc}")
            self.spectrogram_data = None
            self.spectrogram_freqs = None
            self.spectrogram_times = None
            self._spectrogram_image = None
            self._spectrogram_cache_key = None
            self.update()

    def _get_spectrogram_rect(self):
        if not self.show_spectrogram:
            return None
        rect = self.rect()
        if hasattr(self, "scrollbar"):
            rect.setBottom(rect.bottom() - self.scrollbar.height())

        plot_left = rect.left() + LABEL_STRIP_WIDTH
        plot_right = rect.right() - 30

        _, _, traces_bottom = self._get_plot_bounds()
        spectrogram_height = self._get_spectrogram_height()

        spectrogram_top = traces_bottom + 4
        spectrogram_bottom = rect.bottom() - 25

        actual_height = spectrogram_bottom - spectrogram_top
        if actual_height < 20:
            return None

        return QRectF(float(plot_left), float(spectrogram_top), float(plot_right - plot_left), float(actual_height))

    def _update_spectrogram_frequency_view(self):
        if self.spectrogram_data is None or self.spectrogram_freqs is None:
            self._spectrogram_image = None
            return

        freqs = np.asarray(self.spectrogram_freqs)
        data = np.asarray(self.spectrogram_data)

        mask = (freqs >= self.spectrogram_min_freq) & (freqs <= self.spectrogram_max_freq)
        if not np.any(mask):
            print("Spectrogram: frequency mask is empty")
            self._spectrogram_image = None
            return

        self._spectrogram_display_freqs = freqs[mask]
        self._spectrogram_display_data = data[mask, :]

        print("Spectrogram display:", self._spectrogram_display_data.shape)
        self._render_spectrogram_image()

    def _render_spectrogram_image(self):
        if self._spectrogram_display_data is None:
            self._spectrogram_image = None
            return

        Sxx_db = 10.0 * np.log10(np.maximum(self._spectrogram_display_data, np.finfo(float).tiny))

        if self.spectrogram_auto_db:
            vmin = np.percentile(Sxx_db, 5)
            vmax = np.percentile(Sxx_db, 99)
            if vmax <= vmin:
                vmax = vmin + 1.0
            self.spectrogram_vmin = vmin
            self.spectrogram_vmax = vmax
            self.spectrogram_control.min_db_spin.blockSignals(True)
            self.spectrogram_control.max_db_spin.blockSignals(True)
            self.spectrogram_control.min_db_spin.setValue(vmin)
            self.spectrogram_control.max_db_spin.setValue(vmax)
            self.spectrogram_control.min_db_spin.blockSignals(False)
            self.spectrogram_control.max_db_spin.blockSignals(False)
        else:
            vmin = self.spectrogram_vmin
            vmax = self.spectrogram_vmax
            if vmax <= vmin:
                vmax = vmin + 1.0

        normalized = np.clip((Sxx_db - vmin) / (vmax - vmin), 0.0, 1.0)
        normalized = np.flipud(normalized)

        cmap_name = resolve_name(
            self.spectrogram_cmap,
            reverse=self.spectrogram_control.reverse_cmap_enabled(),
        )
        cmap = get_matplotlib_colormap(cmap_name)

        rgba = cmap(normalized)
        rgb = (rgba[..., :3] * 255).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb)

        height, width, _ = rgb.shape
        self._spectrogram_image = QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()

    def _draw_spectrogram(self, painter: QPainter):
        if not self.show_spectrogram:
            return
        spectrogram_rect = self._get_spectrogram_rect()
        if spectrogram_rect is None:
            return

        painter.save()
        painter.fillRect(spectrogram_rect, self.background_color)

        if self._spectrogram_image is not None:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(spectrogram_rect, self._spectrogram_image)
        else:
            painter.setPen(self.default_trace_color)
            painter.drawText(spectrogram_rect, Qt.AlignmentFlag.AlignCenter, "Spectrogram: no data")
        painter.restore()

        painter.save()
        painter.setPen(QPen(self.grid_color, 1.0))
        painter.drawRect(spectrogram_rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setFont(QFont("Arial", 8))

        fmin = float(self.spectrogram_min_freq)
        fmax = float(self.spectrogram_max_freq)
        tick_values = []

        if fmax > fmin:
            import math
            target_count = 5
            raw_interval = (fmax - fmin) / target_count
            magnitude = 10 ** math.floor(math.log10(raw_interval)) if raw_interval > 0 else 1
            freq_interval = magnitude
            for multiplier in (1, 2, 5, 10):
                if multiplier * magnitude >= raw_interval:
                    freq_interval = multiplier * magnitude
                    break
            first_tick = math.ceil(fmin / freq_interval) * freq_interval
            tick_values.append(fmin)
            t = first_tick
            while t <= fmax + 1e-9:
                if abs(t - fmin) > freq_interval * 0.01 and abs(t - fmax) > freq_interval * 0.01:
                    tick_values.append(t)
                t += freq_interval
            tick_values.append(fmax)
        else:
            tick_values = [fmin]

        painter.setPen(QPen(QColor(255, 255, 255, 25), 1))
        for freq in tick_values:
            y_ratio = (freq - fmin) / (fmax - fmin) if fmax > fmin else 0.5
            y_pixel = spectrogram_rect.bottom() - y_ratio * spectrogram_rect.height()
            painter.drawLine(int(spectrogram_rect.left()), int(y_pixel), int(spectrogram_rect.right()), int(y_pixel))

        metrics = painter.fontMetrics()
        text_height = metrics.height()
        pad_x, pad_y = 4, 2

        for freq in tick_values:
            text = f"{freq:g} Hz"
            text_width = metrics.horizontalAdvance(text)
            y_ratio = (freq - fmin) / (fmax - fmin) if fmax > fmin else 0.5
            y_pixel = spectrogram_rect.bottom() - y_ratio * spectrogram_rect.height()
            if y_pixel < spectrogram_rect.top() + text_height:
                y_pixel = spectrogram_rect.top() + text_height
            if y_pixel > spectrogram_rect.bottom() - 2:
                y_pixel = spectrogram_rect.bottom() - 2
            label_x = spectrogram_rect.left() + 5
            box = QRectF(label_x - pad_x, y_pixel - text_height + 1, text_width + pad_x * 2, text_height + pad_y)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 140))
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(self.default_trace_color)
            painter.drawText(int(label_x), int(y_pixel), text)

        if self.spectrogram_channel is not None:
            text = f"CH{self.spectrogram_channel}"
            text_width = metrics.horizontalAdvance(text)
            label_x = spectrogram_rect.right() - 5 - text_width
            y_pixel = spectrogram_rect.top() + text_height
            box = QRectF(label_x - pad_x, y_pixel - text_height + 1, text_width + pad_x * 2, text_height + pad_y)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 140))
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(self.default_trace_color)
            painter.drawText(int(label_x), int(y_pixel), text)

        self._draw_spectrogram_colorbar(painter, spectrogram_rect)

        painter.restore()

    def _draw_spectrogram_colorbar(self, painter: QPainter, spectrogram_rect: QRectF):
        """Vertical colorbar drawn to the right of the spectrogram.

        Values range from ``self.spectrogram_vmin`` (bottom) to
        ``self.spectrogram_vmax`` (top), matching the dB scale the
        image itself is normalised against in
        _render_spectrogram_image. The colormap is re-resolved here
        (same name and reverse flag as the image) so toggling Reverse
        updates the bar in lockstep with the image.
        """
        if self._spectrogram_image is None:
            return

        cmap_name = resolve_name(
            self.spectrogram_cmap,
            reverse=self.spectrogram_control.reverse_cmap_enabled(),
        )
        try:
            cmap = get_matplotlib_colormap(cmap_name)
        except Exception:
            cmap = get_matplotlib_colormap("viridis")

        bar_w = 18.0
        gap = 8.0
        bar_rect = QRectF(
            spectrogram_rect.right() + gap,
            spectrogram_rect.top(),
            bar_w,
            spectrogram_rect.height(),
        )
        # Not enough room to draw it cleanly? Bail rather than overdraw
        # into the trace panel.
        if bar_rect.right() > self.rect().right() - 4:
            return

        # ---- Gradient: 64 evenly spaced samples of the colormap ----
        from PyQt6.QtGui import QLinearGradient, QGradient
        gradient = QLinearGradient(
            bar_rect.left(), bar_rect.bottom(),
            bar_rect.left(), bar_rect.top(),
        )
        for i in range(64):
            frac = i / 63.0
            r, g, b, _a = cmap(frac)
            gradient.setColorAt(
                1.0 - frac,
                QColor(int(r * 255), int(g * 255), int(b * 255)),
            )
        painter.save()
        painter.setPen(QPen(QColor(120, 120, 120), 1.0))
        painter.setBrush(QBrush(gradient))
        painter.drawRect(bar_rect)
        painter.restore()

        # ---- Tick labels at min, mid, max ----
        painter.save()
        painter.setPen(QColor(200, 200, 200))
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)

        vmin = float(self.spectrogram_vmin)
        vmax = float(self.spectrogram_vmax)
        ticks = [vmin, (vmin + vmax) / 2.0, vmax]
        metrics = painter.fontMetrics()
        for val in ticks:
            frac = (val - vmin) / max(1e-9, vmax - vmin)
            y = bar_rect.bottom() - frac * bar_rect.height()
            label = f"{val:.0f}"
            text_w = metrics.horizontalAdvance(label)
            text_x = bar_rect.right() + 4
            if text_x + text_w > self.rect().right() - 2:
                # No room for the label on the right; skip.
                continue
            painter.drawText(
                int(text_x),
                int(y + metrics.ascent() / 2 - 1),
                label,
            )
        painter.restore()


    def set_spectrogram_enabled(self, enabled: bool):
        enabled = bool(enabled)
        if self.show_spectrogram == enabled:
            self.spectrogram_control.set_enabled(enabled)
            return
        self.show_spectrogram = enabled
        self.spectrogram_control.set_enabled(enabled)
        if enabled:
            if self.spectrogram_channel is None and self.channels:
                self.spectrogram_channel = self.channels[0]
                self.spectrogram_control.set_channel(self.spectrogram_channel)
            if self.spectrogram_channel is not None:
                self._schedule_spectrogram_update()
        else:
            self._spectrogram_update_timer.stop()
            self._spectrogram_image = None
        self.update()

    def set_spectrogram_channel(self, channel: int):
        if channel is None:
            return
        channel = int(channel)
        if self.spectrogram_channel == channel:
            self.spectrogram_control.set_channel(channel)
            return
        self.spectrogram_channel = channel
        self.spectrogram_control.set_channel(channel)
        self._spectrogram_cache_key = None
        if self.show_spectrogram:
            self._schedule_spectrogram_update()
        self.update()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _get_min_start_time(self) -> float:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            return self.engine.timestamp_start
        return 0.0

    def _get_max_start_time(self) -> float:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            return self.engine.timestamp_end - self.window_duration
        return max(0.0, self.engine.total_duration - self.window_duration)

    def _get_total_duration(self) -> float:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            return self.engine.timestamp_duration
        return self.engine.total_duration

    def _go_to_start(self):
        if not self._data_loaded:
            return
        self.start_time = self._get_min_start_time()
        self._update_time_labels()
        self._update_scrollbar_position()
        self._invalidate_cache()
        self.update()
        self.control_panel.set_time_display(self.start_time, self.start_time + self.window_duration)

    def _go_to_end(self):
        if not self._data_loaded:
            return
        self.start_time = self._get_max_start_time()
        self._update_time_labels()
        self._update_scrollbar_position()
        self._invalidate_cache()
        self.update()
        self.control_panel.set_time_display(self.start_time, self.start_time + self.window_duration)

    def _step_time(self, direction: int):
        if not self._data_loaded:
            return
        time_delta = 0.1 * self.window_duration * direction
        min_start = self._get_min_start_time()
        max_start = self._get_max_start_time()
        self.start_time = min(max(min_start, self.start_time + time_delta), max_start)
        self._update_time_labels()
        self._update_scrollbar_position()
        self._invalidate_cache()
        self.update()
        self.control_panel.set_time_display(self.start_time, self.start_time + self.window_duration)

    def _update_time_labels(self):
        if self._data_loaded:
            if self._use_timestamps and self.engine.timestamps_loaded:
                start_idx = int(np.searchsorted(self.engine.timestamps, self.start_time, side='left'))
                end_idx = int(np.searchsorted(self.engine.timestamps, self.start_time + self.window_duration, side='right'))
                start_idx = max(0, min(start_idx, len(self.engine.timestamps) - 1))
                end_idx = max(0, min(end_idx, len(self.engine.timestamps) - 1))
                self.control_panel.set_time_display(self.engine.timestamps[start_idx], self.engine.timestamps[end_idx])
                return
            end_time = min(self.start_time + self.window_duration, self.engine.total_duration)
            self.control_panel.set_time_display(self.start_time, end_time)

    def _reset_view(self):
        if not self._data_loaded:
            return
        self.start_time = self._get_min_start_time()
        self.window_duration = min(10.0, self._get_total_duration())
        self._zoom_level = 1.0
        self._channel_offset = 0.0
        self.control_panel.zoom_label.setText("100%")
        self.control_panel.duration_spin.blockSignals(True)
        self.control_panel.duration_spin.setValue(self.window_duration)
        self.control_panel.duration_spin.blockSignals(False)
        self._update_time_labels()
        self._invalidate_cache()
        self.update()

    def _scroll_up(self):
        if not self._data_loaded or not self.channels:
            return

    def _scroll_down(self):
        if not self._data_loaded or not self.channels:
            return

    # ------------------------------------------------------------------
    # Channels / depths / shanks / x-coords
    # ------------------------------------------------------------------

    def _get_channel_options(self, channel: int) -> ChannelOptions:
        """Return the current options for a channel, creating a default
        entry if none exists yet. The default is Raw-only (matches the
        'opens with Show Raw checked' contract for the panel)."""
        opts = self._channel_options.get(channel)
        if opts is None:
            opts = ChannelOptions()
            self._channel_options[channel] = opts
        return opts

    def _has_channel_override(self, channel: int) -> bool:
        """True if this channel has any non-default customization active
        (i.e. the user has opened its panel and changed something, or a
        ChannelOptions entry exists with more than just raw)."""
        opts = self._channel_options.get(channel)
        if opts is None:
            return False
        return not opts.is_default()


    
    def _open_channel_options_panel(self, channel: int):
        """Open (or refocus) the floating panel for a channel. Closes
        any panel already open for a different channel."""
        if (
            self._channel_options_panel is not None
            and self._channel_options_panel_channel == channel
            and self._channel_options_panel.isVisible()
        ):
            self._channel_options_panel.raise_()
            self._channel_options_panel.activateWindow()
            return

        if self._channel_options_panel is not None:
            self._channel_options_panel.close()
            self._channel_options_panel = None
            self._channel_options_panel_channel = None

        opts = self._get_channel_options(channel)

        panel = ChannelOptionsPanel(channel, opts, parent=self)
        panel.optionsChanged.connect(self._on_channel_options_changed)
        panel.closed.connect(self._on_channel_options_panel_closed)        
        self._channel_options_panel = panel
        self._channel_options_panel_channel = channel
        
        btn = self._channel_buttons.get(channel)
        if btn is not None:
            try:
                global_pos = btn.mapToGlobal(btn.rect().bottomRight())
                from PyQt6.QtGui import QGuiApplication
                screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
                if screen is not None:
                    avail = screen.availableGeometry()
                    # After the panel is shown and has a size, clamp.
                    panel.adjustSize()
                    w, h = panel.sizeHint().width(), panel.sizeHint().height()
                    x = min(global_pos.x(), avail.right() - w)
                    y = min(global_pos.y(), avail.bottom() - h)
                    x = max(x, avail.left())
                    y = max(y, avail.top())
                    panel.move(x, y)
                else:
                    panel.move(global_pos)
            except RuntimeError:
                pass
        panel.show()

        # Trigger an initial CSD availability check so the status line
        # is populated as soon as the panel opens.
        self._refresh_csd_status_for(channel)



    def _on_channel_options_panel_closed(self):
        """Called when the panel hides itself (user pressed X, pressed
        Escape, or clicked outside). Drops our reference so the next
        click on the same channel's button reopens instead of just
        refocusing a hidden panel."""
        self._channel_options_panel = None
        self._channel_options_panel_channel = None

    def _on_channel_options_changed(self, channel: int, opts: ChannelOptions):
        self._channel_options[channel] = opts
        if opts.color is None:
            self.channel_colors.pop(channel, None)
        else:
            self.channel_colors[channel] = QColor(opts.color)
        self._refresh_csd_status_for(channel)
        self._invalidate_cache()
        self.update()


    def _refresh_csd_status_for(self, channel: int):
        """Compute whether CSD is available for this channel at its
        currently configured distance, and report it in the panel."""
        if self._channel_options_panel is None:
            return
        if self._channel_options_panel_channel != channel:
            return
        opts = self._get_channel_options(channel)
        if not opts.show_csd:
            self._channel_options_panel.set_csd_status("", "info")
            return
        analyzer = self._get_csd_analyzer()
        if analyzer is None:
            self._channel_options_panel.set_csd_status(
                "Probe geometry not available for CSD.", "warning"
            )
            return
        check = analyzer.check_csd_availability_distance(channel, opts.csd_distance)
        if check.get("available"):
            self._channel_options_panel.set_csd_status(check["message"], "ok")
        else:
            self._channel_options_panel.set_csd_status(check["message"], "warning")

            
    def set_channel_depths(self, depths: dict[int, float]):
        self.channel_depths = depths
        self._sort_channels_by_depth()
        self._csd_neighbor_table_valid = False
        self._invalidate_cache()
        self.update()

    def set_channel_shanks(self, shank_map: dict[int, int]):
        """Set the shank id for each channel. Needed for CSD neighbor
        lookup -- CSD is always within a shank, never across."""
        self.channel_shanks = dict(shank_map)
        self._csd_neighbor_table_valid = False
        self._invalidate_cache()

    def set_channel_xcoords(self, x_map: dict[int, float]):
        """Set the x-coordinate for each channel. Used by CSD neighbor
        selection to break ties among same-depth candidates: on some
        probes two electrodes can sit at the same y on the same shank
        (different x). The Laplacian only needs ONE channel per depth
        level, so we pick the one laterally closest to the center."""
        self.channel_xcoords = dict(x_map)
        self._csd_neighbor_table_valid = False
        self._invalidate_cache()

    def set_full_probe_geometry(self, depths, shanks, xcoords):
        """Store the full-probe geometry for features that need to
        reason about every channel on the probe, not just the ones
        currently selected for display (CSD neighbor lookup,
        focus-mode neighborhoods).

        Uses the same `full_probe_*` attribute names that
        compute_focus_neighborhood reads from -- see the duplicate
        `_full_probe_*` attributes in __init__, which are now unused
        and can be deleted.
        """
        self.full_probe_depths = dict(depths or {})
        self.full_probe_shanks = dict(shanks or {})
        self.full_probe_xcoords = dict(xcoords or {})
        if depths and shanks and xcoords:
            channels = sorted(depths.keys())
            self._probe_data = {
                "coordinates": {
                    "channels": channels,
                    "y": [depths[c] for c in channels],
                    "x": [xcoords[c] for c in channels],
                },
                "shanks": {
                    "ids": [shanks[c] for c in channels],
                },
            }
            self._csd_analyzer = None  # invalidate cache

    def _xcoord_of(self, channel: int) -> float | None:
        """Return the x-coordinate for a channel, or None if unknown."""
        return self.channel_xcoords.get(channel)

    def _sort_channels_by_depth(self):
        if self.channel_depths:
            self._sorted_channels = sorted(self.channels, key=lambda ch: self.channel_depths.get(ch, 0.0))
        else:
            self._sorted_channels = list(self.channels)

    def get_display_order(self) -> list[int]:
        return self._sorted_channels if self._sorted_channels else list(self.channels)

    # ------------------------------------------------------------------
    # Per-channel display modes
    # ------------------------------------------------------------------



    def _modes_for(self, channel: int) -> dict[str, bool]:
        return self.channel_display_modes.get(channel, {'raw': True, 'filtered': False, 'csd': False})

    def _ensure_csd_neighbor_table(self):
        """Build the channel -> (above, below, dist_above, dist_below)
        table once per probe, from the FULL probe geometry.

        Rules that matter for correctness:
          - Neighbors are looked up in full_probe_*, NOT in
            channel_depths. channel_depths only contains the channels
            the user has SELECTED for display; using it would make a
            channel's "neighbor" be whatever displayed channel happens
            to be next in y, which is almost never the physically
            adjacent electrode.
          - Neighbors are ALWAYS within the same shank. Never across.
          - A neighbor must be at a STRICTLY DIFFERENT depth (y). Two
            electrodes at the same y on the same shank (different x)
            are LATERAL neighbors and must NOT be used as the above
            or below term of a depth Laplacian.
          - Among the strictly-different-depth candidates, "above" is
            the next distinct y level above; "below" is the next
            distinct y level below.
          - When a depth level contains multiple channels (same-y
            siblings), the one laterally closest in x to the center
            channel is chosen, minimizing lateral offset in the
            estimator.
          - A neighbor must be within MAX_CSD_NEIGHBOR_GAP_UM; beyond
            that the Laplacian is meaningless and the neighbor is
            dropped.
          - The topmost and bottommost channel of each shank (after
            skipping same-y siblings) get (None, below) and
            (above, None) respectively, and can't produce a CSD.
        """
        if self._csd_neighbor_table_valid:
            return

        self._csd_neighbors = {}

        depths = self.full_probe_depths
        shanks = self.full_probe_shanks
        xcoords = self.full_probe_xcoords

        if not depths:
            self._csd_neighbor_table_valid = True
            return

        # The shank map MUST cover every channel that has depth info.
        missing_shanks = [ch for ch in depths if ch not in shanks]
        if missing_shanks:
            if not getattr(self, '_csd_warned_shank_map', False):
                print(
                    f"[CSD] full_probe_shanks is missing {len(missing_shanks)} "
                    f"channel(s) that have depth info -- refusing to build "
                    f"a neighbor table from incomplete geometry. "
                    f"First few missing: {missing_shanks[:5]}. "
                    f"Call set_full_probe_geometry() with the FULL probe map."
                )
                self._csd_warned_shank_map = True
            self._csd_neighbor_table_valid = True
            return

        # Group channels by shank.
        by_shank: dict[int, list[tuple[int, float]]] = {}
        for ch, y in depths.items():
            s = int(shanks.get(ch, 0))
            by_shank.setdefault(s, []).append((ch, float(y)))

        for shank, items in by_shank.items():
            # Sort by depth ascending (y increases toward the brain
            # surface in this codebase).
            items.sort(key=lambda cv: cv[1])

            # Distinct y-values on this shank, sorted ascending. We
            # index into this list -- not into `items` -- so same-y
            # siblings collapse to a single depth level.
            distinct_y = sorted(set(y for _, y in items))

            # Channels grouped by depth level.
            chans_at_y: dict[float, list[int]] = {}
            for ch, y in items:
                chans_at_y.setdefault(y, []).append(ch)

            for ch, y in items:
                above_ch = above_dist = None
                below_ch = below_dist = None

                try:
                    y_idx = distinct_y.index(y)
                except ValueError:
                    self._csd_neighbors[ch] = (None, None, None, None)
                    continue

                # ---- above: next distinct depth level up ----
                if y_idx + 1 < len(distinct_y):
                    cand_y = distinct_y[y_idx + 1]
                    gap = cand_y - y
                    if 0 < gap <= MAX_CSD_NEIGHBOR_GAP_UM:
                        candidates = chans_at_y[cand_y]
                        if len(candidates) == 1:
                            above_ch = candidates[0]
                        else:
                            center_x = xcoords.get(ch)
                            if center_x is None:
                                above_ch = candidates[0]
                            else:
                                above_ch = min(
                                    candidates,
                                    key=lambda c: abs((xcoords.get(c, center_x)) - center_x),
                                )
                        above_dist = gap

                # ---- below: next distinct depth level down ----
                if y_idx - 1 >= 0:
                    cand_y = distinct_y[y_idx - 1]
                    gap = y - cand_y
                    if 0 < gap <= MAX_CSD_NEIGHBOR_GAP_UM:
                        candidates = chans_at_y[cand_y]
                        if len(candidates) == 1:
                            below_ch = candidates[0]
                        else:
                            center_x = xcoords.get(ch)
                            if center_x is None:
                                below_ch = candidates[0]
                            else:
                                below_ch = min(
                                    candidates,
                                    key=lambda c: abs((xcoords.get(c, center_x)) - center_x),
                                )
                        below_dist = gap

                self._csd_neighbors[ch] = (above_ch, below_ch, above_dist, below_dist)

        self._csd_neighbor_table_valid = True

    def _compute_csd_for_channel(self, channel: int, basis: np.ndarray) -> np.ndarray | None:
        """3-point Laplacian CSD for `channel`, computed from RAW
        traces of the channel and its two nearest same-shank
        neighbors. `basis` is the raw trace of `channel` itself, so we
        don't re-fetch it. Never uses the global filter -- CSD is one
        of the three alternative signals.

        Every failure path prints a one-line diagnostic (once per
        unique reason) rather than silently returning None -- the
        most common reason CSD "doesn't plot" is that
        set_channel_shanks() was never called on this view, so the
        neighbor table can't be built correctly.
        """
        self._ensure_csd_neighbor_table()

        pair = self._csd_neighbors.get(channel)
        if pair is None:
            if not getattr(self, '_csd_warned_no_table', False):
                print(
                    f"[CSD] No neighbor-table entry for channel {channel}. "
                    f"channel_depths has {len(self.channel_depths)} entries, "
                    f"channel_shanks has {len(self.channel_shanks)} entries. "
                    f"Both must cover the FULL probe (not just selected channels), "
                    f"and set_channel_shanks() must have been called -- "
                    f"see MainWindow._on_channels_selected."
                )
                self._csd_warned_no_table = True
            return None

        above_ch, below_ch, above_dist, below_dist = pair
        if above_ch is None or below_ch is None:
            # Edge channel, or a channel whose neighbor gap exceeded
            # the sanity threshold. A 3-point Laplacian is undefined
            # without both terms, so CSD simply cannot be computed
            # here. This is normal and expected for the topmost and
            # bottommost channel of every shank, and for any channel
            # bordering a gap in the probe.
            return None

        end_time = self.start_time + self.window_duration
        try:
            above_raw = self.engine.get_channel_data(above_ch, self.start_time, end_time)
            below_raw = self.engine.get_channel_data(below_ch, self.start_time, end_time)
        except Exception as e:
            print(f"[CSD] CH{channel}: neighbor fetch failed: {e}")
            return None

        n = len(basis)
        if len(above_raw) != n or len(below_raw) != n:
            print(
                f"[CSD] CH{channel}: length mismatch basis={n} "
                f"above={len(above_raw)} below={len(below_raw)}"
            )
            return None

        spacing_um = (above_dist + below_dist) / 2.0
        if spacing_um <= 0:
            print(f"[CSD] CH{channel}: non-positive spacing ({spacing_um})")
            return None

        csd = -1*(above_raw.astype(np.float64)
               - 2.0 * basis.astype(np.float64)
               + below_raw.astype(np.float64)) / (spacing_um ** 2)
        
        return csd

    def _show_channel_mode_menu(self, channel: int, global_pos):
        """Popup menu for one channel: pick which of {raw, filtered,
        csd} to draw. Checking any of them overrides the global
        pipeline for this channel."""
        is_override = self._has_channel_override(channel)
        modes = self.channel_display_modes.get(channel, {'raw': False, 'filtered': False, 'csd': False})

        # Determine whether this channel can actually compute a CSD.
        self._ensure_csd_neighbor_table()
        csd_pair = self._csd_neighbors.get(channel)
        csd_available = (csd_pair is not None and csd_pair[0] is not None and csd_pair[1] is not None)

        menu = QMenu(self)
        header = menu.addAction(f"CH{channel} — per-channel display")
        header.setEnabled(False)
        menu.addSeparator()

        act_raw = menu.addAction("Raw")
        act_raw.setCheckable(True)
        act_raw.setChecked(modes['raw'])

        act_filt = menu.addAction("Filtered (current Trace Controls filter)")
        act_filt.setCheckable(True)
        act_filt.setChecked(modes['filtered'])

        act_csd = menu.addAction("CSD (Laplacian with nearest neighbors)")
        act_csd.setCheckable(True)
        act_csd.setChecked(modes['csd'])
        if not csd_available:
            act_csd.setEnabled(False)
            if csd_pair is None:
                reason = "no depth/shank info available for this channel"
            elif csd_pair[0] is None and csd_pair[1] is None:
                reason = "no same-shank neighbors above or below"
            elif csd_pair[0] is None:
                reason = "no same-shank neighbor above (edge of shank)"
            else:
                reason = "no same-shank neighbor below (edge of shank)"
            act_csd.setToolTip(
                f"CSD is not available for CH{channel}: {reason}. "
                "A 3-point Laplacian requires both an above and below "
                "neighbor at a different depth on the same shank."
            )

        menu.addSeparator()
        act_copy = menu.addAction("Apply this to all selected channels")
        act_reset = menu.addAction("Reset this channel to global default")

        chosen = menu.exec(global_pos)
        if chosen is None:
            return

        if chosen is act_copy:
            for ch in self.channels:
                self.channel_display_modes[ch] = dict(modes)
            self._invalidate_cache()
            self.update()
            return

        if chosen is act_reset:
            self.channel_display_modes.pop(channel, None)
            self._invalidate_cache()
            self.update()
            return

        new_modes = {
            'raw': act_raw.isChecked(),
            'filtered': act_filt.isChecked(),
            'csd': act_csd.isChecked(),
        }
        if not any(new_modes.values()):
            self.channel_display_modes.pop(channel, None)
        else:
            self.channel_display_modes[channel] = new_modes

        self._invalidate_cache()
        self.update()

    def _show_bulk_mode_menu(self, global_pos):
        """Top-of-strip button: bulk actions for per-channel modes."""
        n_override = len(self.channel_display_modes)
        menu = QMenu(self)
        header = menu.addAction(
            f"Per-channel display — {n_override} channel(s) overridden"
        )
        header.setEnabled(False)
        menu.addSeparator()

        act_all_raw = menu.addAction("All channels → Raw")
        act_all_filtered = menu.addAction("All channels → Filtered")
        act_all_csd = menu.addAction("All channels → CSD")
        act_all_raw_filt = menu.addAction("All channels → Raw + Filtered")
        menu.addSeparator()
        act_reset_all = menu.addAction("Reset ALL channels to global default")

        chosen = menu.exec(global_pos)
        if chosen is None:
            return

        if chosen is act_reset_all:
            self.channel_display_modes.clear()
        elif chosen is act_all_raw:
            for ch in self.channels:
                self.channel_display_modes[ch] = {'raw': True, 'filtered': False, 'csd': False}
        elif chosen is act_all_filtered:
            for ch in self.channels:
                self.channel_display_modes[ch] = {'raw': False, 'filtered': True, 'csd': False}
        elif chosen is act_all_csd:
            for ch in self.channels:
                self.channel_display_modes[ch] = {'raw': False, 'filtered': False, 'csd': True}
        elif chosen is act_all_raw_filt:
            for ch in self.channels:
                self.channel_display_modes[ch] = {'raw': True, 'filtered': True, 'csd': False}

        self._invalidate_cache()
        self.update()

    # ------------------------------------------------------------------
    # Filter methods
    # ------------------------------------------------------------------

    def _apply_filters(self, data: np.ndarray) -> np.ndarray:
        """Apply the enabled global filters (detrend, bandpass, notch) in
        that order.

        Frequency conventions, matching the spinbox behavior:
          low = 0, high > 0  -> low-pass (high is the cutoff)
          low > 0, high = 0  -> high-pass (low is the cutoff)
          low = 0, high = 0  -> no filtering (returns input unchanged)
          low > 0, high > 0  -> bandpass

        The 0-sentinel convention is intentional and matches the UI: the
        spinboxes treat 0 as "no cutoff on this side". The UI's paired-
        range guard prevents ever reaching a state where both are > 0
        and low >= high, so that case is treated as a defense-in-depth
        skip here (with a one-line diagnostic) rather than something the
        user can actually produce.
        """
        if not self.filter_enabled and not self.notch_enabled and not self.detrend_enabled:
            return data

        filtered_data = data.copy()

        # ---- Detrend (remove DC offset) ----
        if self.detrend_enabled:
            from scipy.signal import detrend as scipy_detrend
            filtered_data = scipy_detrend(filtered_data, axis=0)

        # ---- Bandpass / high-pass / low-pass ----
        if self.filter_enabled:
            nyquist = self.engine.sr / 2.0
            # Safe upper bound: below Nyquist so butter() stays well-
            # conditioned. Matches the spinbox range set by
            # TraceControlPanel.set_sample_rate.
            safe_high = max(1.0, 0.95 * nyquist)

            low = float(self.filter_low_freq)
            high = float(self.filter_high_freq)

            # Clamp to the valid range. Anything out of range is either
            # a programmatic caller bypassing the UI or a stale value
            # left over from before a sample-rate change.
            low = max(0.0, min(low, safe_high))
            high = max(0.0, min(high, safe_high))

            try:
                if low == 0.0 and high == 0.0:
                    # Both zero: no cutoff on either side. Fall through
                    # without modifying the signal.
                    pass
                elif low == 0.0:
                    # Low-pass: keep everything below `high`.
                    sos = butter(
                        self.filter_order,
                        high / nyquist,
                        btype="low",
                        output="sos",
                    )
                    filtered_data = sosfiltfilt(sos, filtered_data, axis=0)
                elif high == 0.0:
                    # High-pass: keep everything above `low`.
                    sos = butter(
                        self.filter_order,
                        low / nyquist,
                        btype="high",
                        output="sos",
                    )
                    filtered_data = sosfiltfilt(sos, filtered_data, axis=0)
                elif low < high:
                    # Normal bandpass.
                    sos = butter(
                        self.filter_order,
                        [low / nyquist, high / nyquist],
                        btype="band",
                        output="sos",
                    )
                    filtered_data = sosfiltfilt(sos, filtered_data, axis=0)
                else:
                    # low >= high, both nonzero. The UI prevents this,
                    # so reaching it means a programmatic misconfiguration
                    # or a stale value from a previous data source whose
                    # Nyquist made one of the two bounds unreachable.
                    # Skip filtering rather than letting butter() raise.
                    print(
                        f"[filter] skipping invalid bandpass: "
                        f"low ({low:.3f}) >= high ({high:.3f}); "
                        f"nyquist={nyquist:.0f} safe_high={safe_high:.1f}"
                    )
            except ValueError as exc:
                # butter/sosfiltfilt can still raise on edge cases the
                # explicit checks above didn't catch (e.g. filter_order
                # too high for the padded segment length). Report and
                # continue with unfiltered data rather than crashing
                # the paint loop.
                print(
                    f"[filter] bandpass failed: {exc}; "
                    f"low={low} high={high} order={self.filter_order}"
                )
                filtered_data = data.copy()

        # ---- Notch ----
        if self.notch_enabled:
            try:
                filtered_data = notch_filter(
                    filtered_data,
                    self.engine.sr,
                    self.notch_freq,
                    quality_factor=self.notch_q,
                )
            except ValueError as exc:
                # notch_filter raises if the frequency is at or above
                # Nyquist, which can happen if the notch spinbox kept a
                # stale value across a sample-rate change.
                print(
                    f"[filter] notch failed: {exc}; "
                    f"notch_freq={self.notch_freq} sr={self.engine.sr}"
                )

        return filtered_data

    # ------------------------------------------------------------------
    # Public color / style API
    # ------------------------------------------------------------------
    def _trace_color_for(self, channel: int, mode: str) -> QColor:
        """Return the pen color for a given channel/mode pair."""
        base = self.channel_colors.get(channel, self.default_trace_color)
        if mode == 'raw':
            return base
        if mode == 'filtered':
            return QColor(
                base.red(),
                int(base.green() * 0.85),
                int(base.blue() * 0.85),
            )
        if mode == 'csd':
            return QColor(
                int(base.red() * 0.6),
                int(base.green() * 0.9),
                255,
            )
        return base
        
    def set_trace_color(self, color: str | QColor, channel: int | None = None):
        qcolor = QColor(color) if isinstance(color, str) else color
        if not qcolor.isValid():
            return
        if channel is None:
            self.default_trace_color = qcolor
            self.channel_colors.clear()
        else:
            self.channel_colors[channel] = qcolor
        self.update()

    def get_trace_color(self, channel: int | None = None) -> str:
        if channel is not None and channel in self.channel_colors:
            return self.channel_colors[channel].name()
        return self.default_trace_color.name()

    def set_background_color(self, color: str | QColor):
        qcolor = QColor(color) if isinstance(color, str) else color
        if qcolor.isValid():
            self.background_color = qcolor
            self.update()

    def get_background_color(self) -> str:
        return self.background_color.name()

    def set_grid_color(self, color: str | QColor):
        qcolor = QColor(color) if isinstance(color, str) else color
        if qcolor.isValid():
            self.grid_color = qcolor
            self.update()

    def get_grid_color(self) -> str:
        return self.grid_color.name()

    def set_grid_visible(self, visible: bool):
        self.show_grid = visible
        self.update()

    def set_trace_width(self, width: float):
        if 0.5 <= width <= 5.0:
            self.trace_width = width
            self.update()

    def set_high_fidelity(self, enabled: bool):
        """Toggle between stride-sampling (fast, default) and full
        min/max decimation (accurate, slower). Changing this
        invalidates the cache so the next paint takes the new code
        path; the change is immediate."""
        enabled = bool(enabled)
        if enabled == self.high_fidelity:
            return
        self.high_fidelity = enabled
        self._invalidate_cache()
        self.update()

    def set_channel_color(self, channel: int, color: str | QColor):
        self.set_trace_color(color, channel=channel)

    def reset_channel_colors(self):
        self.channel_colors.clear()
        self.update()

    def set_animation_speed(self, speed_ms: int):
        self.animation_speed = max(10, min(speed_ms, 1000))
        if self._animation_timer.isActive():
            self._animation_timer.setInterval(self.animation_speed)
        self.control_panel.animation_speed_spin.setValue(self.animation_speed)

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------

    def _on_animation_clicked(self):
        if not self._data_loaded:
            return
        if self._is_animating:
            self._animation_timer.stop()
            self._is_animating = False
            self.control_panel.set_animation_playing(False)
        else:
            self._animation_timer.start(self.animation_speed)
            self._is_animating = True
            self.control_panel.set_animation_playing(True)

    def _on_animation_tick(self):
        if not self._data_loaded:
            return
        dt = self.animation_speed / 1000.0
        max_start = max(0.0, self.engine.total_duration - self.window_duration)
        self.start_time += dt
        if self.start_time > max_start:
            self.start_time = 0.0
        self._update_scrollbar_position()
        self._update_time_labels()
        self._invalidate_cache()
        self.update()

    # ------------------------------------------------------------------
    # Cursor helpers
    # ------------------------------------------------------------------

    def _cursor_to_time(self, fraction: float) -> float:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            min_time, max_time = self.engine.timestamp_start, self.engine.timestamp_end
        else:
            min_time, max_time = 0.0, self.engine.total_duration
        total_duration = max_time - min_time
        return min_time + fraction * total_duration

    def _time_to_cursor_fraction(self, time: float) -> float:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            min_time, max_time = self.engine.timestamp_start, self.engine.timestamp_end
        else:
            min_time, max_time = 0.0, self.engine.total_duration
        total_duration = max_time - min_time
        if total_duration > 0:
            return (time - min_time) / total_duration
        return 0.0

    def set_channels(self, channels: list[int]):
        """Set which channels to display."""
        selected = set(channels)

        # Release cached traces for channels being dropped from the
        # selection before anything else, so their memory is freed even
        # if this change never triggers a repaint. _get_data_for_display
        # does the same cleanup defensively, but doing it here makes the
        # release immediate.
        if self._cached_data is not None:
            for ch in list(self._cached_data.keys()):
                if ch not in selected:
                    del self._cached_data[ch]

        self.channels = channels
        self._sort_channels_by_depth()

        if hasattr(self, 'control_panel') and hasattr(self.control_panel, 'channel_info_label'):
            if channels:
                self.control_panel.channel_info_label.setText(f"{len(channels)} channels selected")
            else:
                self.control_panel.channel_info_label.setText("No channels")

        if hasattr(self, 'spectrogram_control'):
            self.spectrogram_control.set_channels(channels)
            if channels:
                self.spectrogram_control.set_channel(channels[0])

        if not channels:
            self._trace_path_cache = {}
            self._trace_cache_key = None

        # Close the per-channel options panel if its channel is no
        # longer in the selection -- the button that opened it is gone,
        # so leaving the panel floating for an invisible channel would
        # be a dangling UI element.
        if self._channel_options_panel is not None:
            if self._channel_options_panel_channel not in channels:
                self._channel_options_panel.close()
                self._channel_options_panel = None
                self._channel_options_panel_channel = None

        self._invalidate_cache()
        self.update()

    def set_data_source(self, engine: TraceEngine):
        self.engine = engine

        # A new data source means any previously-selected units no
        # longer apply -- their spike times belong to the old recording.
        # Clear raster state BEFORE the repaint so the first paint with
        # the new engine never shows stale ticks.
        self._raster_unit_ids = []
        self._raster_unit_colors = {}
        self._raster_overflow_warned = False
        if engine.data_loaded:
            self._data_loaded = True
            self._setup_from_engine()
            if engine.timestamps_loaded:
                self.control_panel.set_timestamps_available(True)
            self.control_panel.set_sample_rate(engine.sr)
        else:
            self._data_loaded = False
            self.control_panel.set_timestamps_available(False)
            # No data: leave the filter spinboxes disabled until a
            # recording is loaded.
            self.control_panel.low_freq_spin.setEnabled(False)
            self.control_panel.high_freq_spin.setEnabled(False)
            self.control_panel.notch_freq_spin.setEnabled(False)
        

        self._invalidate_cache()
        self.update()

    def _on_scrollbar_changed(self, value: int):
        if self._data_loaded and self.engine.total_duration > 0:
            min_start = self._get_min_start_time()
            max_start = self._get_max_start_time()
            total_range = max_start - min_start
            if total_range > 0:
                self.start_time = min_start + (value / self.scrollbar.maximum()) * total_range
                self._update_time_labels()
                self._invalidate_cache()
                self.update()

    def _update_scrollbar_position(self):
        if self._data_loaded and hasattr(self, 'scrollbar') and self.engine.total_duration > 0:
            min_start = self._get_min_start_time()
            max_start = self._get_max_start_time()
            total_range = max_start - min_start
            if total_range > 0:
                pos = int(((self.start_time - min_start) / total_range) * self.scrollbar.maximum())
                self.scrollbar.blockSignals(True)
                self.scrollbar.setValue(pos)
                self.scrollbar.blockSignals(False)

    def _update_scrollbar_range(self):
        if self._data_loaded and hasattr(self, 'scrollbar'):
            self.scrollbar.setMaximum(1000)
            self._update_scrollbar_position()

    def _zoom_to_cursor(self, factor: float, cursor_pos):
        if not self._data_loaded:
            return
        self._last_view = {
            'start_time': self.start_time,
            'window_duration': self.window_duration,
            'zoom_level': self._zoom_level,
            'channel_offset': self._channel_offset,
        }
        plot_left, plot_right, _ = self._get_plot_bounds()
        plot_width = plot_right - plot_left
        x_ratio = (cursor_pos.x() - plot_left) / max(1, plot_width)
        cursor_time = self.start_time + x_ratio * self.window_duration
        new_duration = self.window_duration / factor
        new_duration = max(0.1, min(new_duration, self._get_total_duration()))
        new_start = cursor_time - x_ratio * new_duration
        min_start = self._get_min_start_time()
        max_start = self._get_max_start_time()
        new_start = max(min_start, min(new_start, max_start))
        self.start_time = new_start
        self.window_duration = new_duration
        self._zoom_level *= factor
        self._zoom_level = max(0.1, min(self._zoom_level, 10.0))
        self.control_panel.zoom_label.setText(f"{int(self._zoom_level * 100)}%")
        self.control_panel.duration_spin.blockSignals(True)
        self.control_panel.duration_spin.setValue(self.window_duration)
        self.control_panel.duration_spin.blockSignals(False)
        self._update_time_labels()
        self._invalidate_cache()
        self.update()

    def _zoom(self, factor: float):
        if not self._data_loaded:
            return
        self._last_view = {
            'start_time': self.start_time,
            'window_duration': self.window_duration,
            'zoom_level': self._zoom_level,
            'channel_offset': self._channel_offset,
        }
        view_center = self.start_time + self.window_duration / 2
        self._zoom_level *= factor
        self._zoom_level = max(0.1, min(self._zoom_level, 10.0))
        self.control_panel.zoom_label.setText(f"{int(self._zoom_level * 100)}%")
        new_duration = self.window_duration / factor
        new_duration = max(0.1, min(new_duration, self._get_total_duration()))
        new_start = view_center - new_duration / 2
        min_start = self._get_min_start_time()
        max_start = self._get_max_start_time()
        new_start = max(min_start, min(new_start, max_start))
        self.start_time = new_start
        self.window_duration = new_duration
        self.control_panel.duration_spin.blockSignals(True)
        self.control_panel.duration_spin.setValue(self.window_duration)
        self.control_panel.duration_spin.blockSignals(False)
        self._update_time_labels()
        self._invalidate_cache()
        self.update()

    def _get_plot_bounds(self):
        """Return the bounds of the neural trace region."""
        rect = self.rect()
        if hasattr(self, "scrollbar"):
            rect.setBottom(rect.bottom() - self.scrollbar.height())

        plot_left = rect.left() + LABEL_STRIP_WIDTH
        plot_right = rect.right() - 30

        time_axis_height = 25
        plot_bottom = rect.bottom() - time_axis_height

        if self.show_spectrogram:
            spectrogram_height = self._get_spectrogram_height()
            plot_bottom -= (spectrogram_height + 8)

        return (plot_left, plot_right, plot_bottom)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def _sample_to_time(self, sample: int) -> float:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            sample = max(0, min(sample, len(self.engine.timestamps) - 1))
            return float(self.engine.timestamps[sample])
        return sample / self.engine.sr

    def _time_to_sample(self, time: float) -> int:
        if self.engine.timestamps_loaded and self.engine.timestamps is not None:
            idx = int(np.searchsorted(self.engine.timestamps, time, side='left'))
            return max(0, min(idx, len(self.engine.timestamps) - 1))
        return int(time * self.engine.sr)

    def _invalidate_cache(self):
        self._cached_data = None
        self._cache_start = None
        self._cache_end = None
        self._cache_start_idx = None
        self._cache_end_idx = None
        self._filtered_cache.clear()
        self._spectrogram_cache_key = None
        if self.show_spectrogram and self.spectrogram_channel is not None:
            self._schedule_spectrogram_update()
        self._trace_cache_key = None
        self._trace_path_cache.clear()
        
    def _get_data_for_display(self):
        """Fetch data for the current window, per channel.

        Returns {channel: [{'mode': 'raw'|'filtered'|'csd'|'global',
                            'data': ndarray, 'gain': float}, ...]}.

        The cache stores FULL-RESOLUTION data for every trace, in both
        fidelity modes. The stride-vs-min/max decision lives in
        _draw_traces, not here, so the renderer gets the original
        samples to work with. This means the cache is bigger than a
        decimated cache would be, but the "high fidelity" toggle is
        actually meaningful: turning it off uses stride sampling (fast,
        aliased), turning it on uses min/max decimation (slower, exact).
        """
        if not self._data_loaded or not self.channels:
            return None

        # Clamp start_time against the recording's valid range. Several
        # zoom / duration-change paths used to skip this clamp, which
        # left start_time past total_duration at certain zooms and made
        # every channel read return an empty array.
        max_start = self._get_max_start_time()
        if self.start_time > max_start:
            self.start_time = max_start
            self._update_scrollbar_position()
            self._update_time_labels()

        # Release any cached traces for channels that are no longer selected.
        if self._cached_data is not None:
            selected = set(self.channels)
            for ch in list(self._cached_data.keys()):
                if ch not in selected:
                    del self._cached_data[ch]

        if self._cached_data is not None and self._cache_start is not None:
            if (self._cache_start <= self.start_time
                    and self._cache_end >= self.start_time + self.window_duration):
                return self._cached_data

        end_time = self.start_time + self.window_duration
        start_idx, end_idx = self.engine.get_time_window_sample_range(
            self.start_time, end_time
        )
        global_filter_on = self._global_filter_enabled
        global_filter_active = global_filter_on and (
            self.filter_enabled or self.notch_enabled or self.detrend_enabled
        )

        global_filter_invalid = (
            self.filter_enabled
            and self.filter_low_freq > 0 and self.filter_high_freq > 0
            and self.filter_low_freq >= self.filter_high_freq
        )
        if global_filter_invalid:
            global_filter_active = False

        data: dict[int, list[dict]] = {}

        for ch in self.channels:
            try:
                raw = self.engine.get_channel_data(ch, self.start_time, end_time)
            except Exception as e:
                print(f"Error getting channel {ch}: {e}")
                continue
            if raw is None or len(raw) == 0:
                continue

            opts = self._channel_options.get(ch)
            has_override = opts is not None and not opts.is_default()

            if has_override:
                traces: list[dict] = []
                if opts.show_raw:
                    src = self._apply_filters(raw) if global_filter_active else raw
                    traces.append({'mode': 'raw', 'data': src, 'gain': opts.raw_gain})
                if opts.show_filtered and not opts.filter_band_invalid():
                    filtered = self._apply_channel_filter(raw, opts.filter_low, opts.filter_high)
                    if filtered is not None:
                        traces.append({'mode': 'filtered', 'data': filtered, 'gain': opts.filtered_gain})
                if opts.show_csd and not opts.csd_band_invalid():
                    csd = self._compute_channel_csd(ch, raw, opts, end_time)
                    if csd is not None:
                        traces.append({'mode': 'csd', 'data': csd, 'gain': opts.csd_gain})
                data[ch] = traces
            else:
                if global_filter_active:
                    filtered = self._apply_filters(raw)
                    data[ch] = [{'mode': 'global', 'data': filtered, 'gain': 1.0}]
                else:
                    data[ch] = [{'mode': 'global', 'data': raw, 'gain': 1.0}]

        msgs = []
        if global_filter_invalid:
            msgs.append(
                f"Global filter: Low ({self.filter_low_freq:.0f} Hz) "
                f"must be < High ({self.filter_high_freq:.0f} Hz)."
            )
        for ch, opts in self._channel_options.items():
            if ch not in self.channels:
                continue
            if opts.filter_band_invalid():
                msgs.append(f"CH{ch} Filtered band invalid.")
            if opts.csd_band_invalid():
                msgs.append(f"CH{ch} CSD band invalid.")
        if msgs:
            # Deduplicate and cap so the label doesn't grow to hundreds of lines.
            uniq = list(dict.fromkeys(msgs))[:6]
            self.filter_warning_label.setText("  |  ".join(uniq))
            self.filter_warning_label.setVisible(True)
        else:
            self.filter_warning_label.setVisible(False)

        self._cached_data = data
        self._cache_start = self.start_time
        self._cache_end = end_time
        self._cache_start_idx = start_idx
        self._cache_end_idx = end_idx

        return data
    
    def _apply_channel_filter(self, raw, low, high):
        """Per-channel filtered trace: low-pass, high-pass, or bandpass,
        chosen by the same 0-sentinel convention as the global filter.

        Applied to the channel's source raw signal. Never applied to a
        globally filtered version.
        """
        nyquist = self.engine.sr / 2.0
        safe_high = max(1.0, 0.95 * nyquist)

        low = max(0.0, min(float(low), safe_high))
        high = max(0.0, min(float(high), safe_high))

        if low == 0.0 and high == 0.0:
            return raw

        try:
            if low == 0.0:
                sos = butter(
                    self.filter_order,
                    high / nyquist,
                    btype="low",
                    output="sos",
                )
            elif high == 0.0:
                sos = butter(
                    self.filter_order,
                    low / nyquist,
                    btype="high",
                    output="sos",
                )
            elif low < high:
                sos = butter(
                    self.filter_order,
                    [low / nyquist, high / nyquist],
                    btype="band",
                    output="sos",
                )
            else:
                return None
            
            return sosfiltfilt(sos, raw, axis=0)
        except ValueError as exc:
            print(f"[filter] ch filter failed: {exc}; low={low} high={high}")
            return raw

    def _get_trace_normalization(
        self, channel: int, trace_idx: int, mode: str, draw_y: np.ndarray
    ) -> tuple[float, float]:
        """Return (center, half_range) for normalizing a trace.

        Computed once per cache-key change (channel set, gain, filter,
        mode, zoom) and then held frozen. This removes BOTH the jitter
        that came from recomputing every repaint AND the drift that
        came from re-deriving the reference when the view moved out of
        a bounded "reference window".

        The cache is cleared by _draw_traces whenever the normalization
        key changes, so the only ways to get a new scale are:
        - zoom change
        - gain change
        - filter setting change
        - mode set change per channel
        - channel list change

        Scrolling does not clear it, so scale is stable across scroll.
        """
        cache_key = (channel, trace_idx)
        cached = self._trace_normalization_cache.get(cache_key)
        if cached is not None:
            center, half_range = cached
            return center, half_range

        data = np.asarray(draw_y, dtype=np.float64)
        finite = np.isfinite(data)
        if np.any(finite):
            finite_vals = data[finite]
            center = float(np.mean(finite_vals))
            half_range = max(
                abs(float(np.max(finite_vals)) - center),
                abs(center - float(np.min(finite_vals))),
            )
            if half_range <= 0:
                half_range = 1.0
        else:
            center = 0.0
            half_range = 1.0

        self._trace_normalization_cache[cache_key] = (center, half_range)
        return center, half_range

    def _get_csd_analyzer(self):
        """Lazily build the CSD analyzer from the probe geometry we were
        given by MainWindow via set_full_probe_geometry(). Returns None
        if geometry hasn't been set yet (e.g. before any settings.xml
        was loaded) or if the analyzer fails to construct."""
        if self._csd_analyzer is not None:
            return self._csd_analyzer
        if not self._probe_data:
            return None
        try:
            self._csd_analyzer = PhaseAmplitudeAnalyzer(self._probe_data)
        except Exception as exc:
            print(f"CSD analyzer init failed: {exc}")
            return None
        return self._csd_analyzer



    def _compute_channel_csd(self, channel, raw, opts, end_time):
        """Per-channel CSD using the new distance rule."""
        analyzer = self._get_csd_analyzer()
        if analyzer is None:
            return None
        try:
            csd_signal, info = analyzer.compute_csd_with_options(
                raw, channel, self.engine.sr, self.engine.data,
                self.start_time, end_time,
                distance_um=opts.csd_distance,
                band_low=opts.csd_low,
                band_high=opts.csd_high,
            )
        except Exception as exc:
            print(f"CSD compute failed for ch {channel}: {exc}")
            return None
        if not info.get("used", False):
            return None
        print(
            f"CSD ch={channel} spacing={info.get('spacing')} "
            f"above={info.get('above_channel')} below={info.get('below_channel')} "
            f"above_y={info.get('above_y')} center_y={info.get('center_y')} "
            f"below_y={info.get('below_y')} "
            f"csd_std={np.std(csd_signal):.6g} raw_std={np.std(raw):.6g} "
            f"ratio={np.std(csd_signal) / max(1e-12, np.std(raw)):.6g}"
        )
        return csd_signal

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)

            self._update_channel_buttons()

            rect = self.rect()
            if hasattr(self, 'scrollbar'):
                rect.setBottom(rect.bottom() - self.scrollbar.height())

            painter.fillRect(rect, self.background_color)

            if not self._data_loaded:
                painter.setPen(QColor("#888888"))
                font = QFont()
                font.setPointSize(14)
                painter.setFont(font)
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No data loaded.")
                return

            if not self.channels:
                painter.setPen(QColor("#888888"))
                font = QFont()
                font.setPointSize(12)
                painter.setFont(font)
                painter.drawText(
                    rect, Qt.AlignmentFlag.AlignCenter,
                    "Select channels from the probe map to display traces."
                )
                return

            if self.show_grid:
                self._draw_grid(painter, rect)

            data = self._get_data_for_display()
            self._draw_traces(painter, rect, data)

            if self.show_spike_raster and self._raster_unit_ids:
                self._draw_spike_raster(painter, rect)

            if self.show_spectrogram:
                self._draw_spectrogram(painter)

            # Time cursors are drawn last by the topmost subclass
            # (RippleTraceViewWidget.paintEvent), via
            # _draw_time_cursors_on_top, so they sit above every
            # overlay.

            if self.show_time_axis:
                self._draw_time_axis(painter, rect)

            if self.show_depth_scale:
                self._draw_depth_scale(painter, rect, data)

            self._draw_time_ruler(painter, rect)
            self._draw_time_cursors_on_top(painter)
        finally:
            painter.end()

            

    def _draw_time_cursors(self, painter: QPainter, rect: QRectF):
        if not self._time_cursors:
            return

        plot_left, plot_right, _ = self._get_plot_bounds()
        plot_width = plot_right - plot_left


        for i, cursor_fraction in enumerate(self._time_cursors):
            cursor_time = self._cursor_to_time(cursor_fraction)
            if cursor_time < self.start_time or cursor_time > self.start_time + self.window_duration:
                continue

            x_ratio = (cursor_time - self.start_time) / self.window_duration
            x = plot_left + x_ratio * plot_width

 
            is_selected = (i == self._selected_cursor)
            if is_selected:
                pen = QPen(QColor("#ffd23f"), 3, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)
            else:
                pen = QPen(QColor("#27b452"), 2, Qt.PenStyle.DashLine)
                pen.setCosmetic(True)

            # Vertical line spanning the full plot height. Drawn before
            # the label so the text sits on top of the line.
            painter.setPen(pen)
            plot_top = rect.top()
            _, _, plot_bottom = self._get_plot_bounds()
            painter.drawLine(int(x), int(plot_top), int(x), int(plot_bottom))

            painter.setPen(pen)
            font = QFont()
            font.setPointSize(8)
            painter.setFont(font)
            label = f"{cursor_time:.3f}s"
            label_color = QColor("#ffd23f") if is_selected else QColor("#27b452")
            painter.setPen(QPen(label_color, 1))
            painter.drawText(
                int(x - 50), int(rect.top() + 5), 50, 15,
                Qt.AlignmentFlag.AlignCenter, label
            )

            painter.setPen(pen)

    def _draw_time_cursors_on_top(self, painter: QPainter):
        """Draw vertical time cursors on top of every other layer.

        Called last in the paint chain by the topmost subclass
        (RippleTraceViewWidget.paintEvent), so the ruler sits above the
        traces, spectrogram, theta-epoch overlay, and ripple-event
        overlay. The base paintEvent does NOT draw the cursors itself.
        """
        rect = self.rect()
        if hasattr(self, "scrollbar"):
            rect.setBottom(rect.bottom() - self.scrollbar.height())
        self._draw_time_cursors(painter, rect)

    def _draw_time_ruler(self, painter: QPainter, rect: QRectF):
        """Draw the time ruler: a horizontal bar with a duration /
        frequency label, two dashed vertical alignment lines at the
        ends, and two round end handles. No-op when there is no ruler
        or when it lies entirely outside the visible window."""
        if self._ruler is None:
            return
        t_start, t_end = self._ruler
        if t_end <= t_start:
            return

        plot_left, plot_right, plot_bottom = self._get_plot_bounds()
        plot_top = rect.top()
        if plot_right <= plot_left or plot_bottom <= plot_top:
            return

        vis_start = self.start_time
        vis_end = self.start_time + self.window_duration
        if t_end < vis_start or t_start > vis_end:
            return

        def _time_to_x(t):
            return plot_left + (
                (t - self.start_time) / self.window_duration
            ) * (plot_right - plot_left)

        x1 = _time_to_x(t_start)
        x2 = _time_to_x(t_end)
        # Clamp the DRAWN positions to the plot area so a ruler that
        # extends off-screen still shows its visible portion. The
        # STORED (t_start, t_end) values are untouched.
        draw_x1 = max(plot_left, min(plot_right, x1))
        draw_x2 = max(plot_left, min(plot_right, x2))
        if draw_x2 <= draw_x1:
            return

        # Bar sits in the top third of the plot, out of the way of
        # typical trace content.
        # bar_y = plot_top + (plot_bottom - plot_top) * 0.30
        bar_y = plot_top + (plot_bottom - plot_top) * self._ruler_bar_y_fraction
        bar_h = 22.0

        # ---- Dashed vertical alignment lines at the ends ----
        dashed = QPen(QColor(255, 215, 0, 200), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(dashed)
        if plot_left <= x1 <= plot_right:
            painter.drawLine(int(x1), int(plot_top), int(x1), int(plot_bottom))
        if plot_left <= x2 <= plot_right:
            painter.drawLine(int(x2), int(plot_top), int(x2), int(plot_bottom))

        # ---- Bar ----
        bar_rect = QRectF(
            draw_x1, bar_y, max(1.0, draw_x2 - draw_x1), bar_h,
        )
        painter.setBrush(QBrush(QColor(255, 215, 0, 60)))
        painter.setPen(QPen(QColor(255, 215, 0, 230), 1.5))
        painter.drawRect(bar_rect)

        # ---- Duration / frequency label ----
        duration_s = t_end - t_start
        freq_hz = (1.0 / duration_s) if duration_s > 0 else 0.0
        if duration_s < 1.0:
            dur_text = f"{duration_s * 1000:.0f} ms"
        else:
            dur_text = f"{duration_s:.2f} s"
        text = f"{dur_text}  ({freq_hz:.2f} Hz)"

        painter.setPen(QColor("#f0f0f0"))
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(bar_rect, Qt.AlignmentFlag.AlignCenter, text)

        # ---- End handles ----
        handle_r = 5.0
        painter.setBrush(QBrush(QColor(255, 215, 0)))
        painter.setPen(QPen(QColor(20, 20, 20), 1.2))
        for hx in (draw_x1, draw_x2):
            painter.drawEllipse(
                QRectF(
                    hx - handle_r,
                    bar_y + bar_h / 2 - handle_r,
                    2 * handle_r,
                    2 * handle_r,
                )
            )

    def _ruler_hit_at(self, pos) -> str | None:
        """Return 'start', 'end', 'body', or None for the ruler at the
        given widget position. Uses the same bar geometry the drawing
        method uses, so hit-testing always matches what's on screen."""
        if self._ruler is None:
            return None
        t_start, t_end = self._ruler
        if t_end <= t_start:
            return None

        plot_left, plot_right, plot_bottom = self._get_plot_bounds()
        rect = self.rect()
        plot_top = rect.top()

        def _time_to_x(t):
            return plot_left + (
                (t - self.start_time) / self.window_duration
            ) * (plot_right - plot_left)

        x1 = _time_to_x(t_start)
        x2 = _time_to_x(t_end)

        # bar_y = plot_top + (plot_bottom - plot_top) * 0.30
        bar_y = plot_top + (plot_bottom - plot_top) * self._ruler_bar_y_fraction
        bar_h = 22.0

        hit_x = 10.0
        hit_y_pad = 8.0

        if not (bar_y - hit_y_pad <= pos.y() <= bar_y + bar_h + hit_y_pad):
            return None

        if abs(pos.x() - x1) <= hit_x:
            return "start"
        if abs(pos.x() - x2) <= hit_x:
            return "end"
        if min(x1, x2) <= pos.x() <= max(x1, x2):
            return "body"
        return None

    def _place_ruler_at(self, center_time: float):
        """Create a ruler centered on `center_time`, with initial
        duration = 10% of the current visible window. Replaces any
        existing ruler."""
        width = max(self.window_duration * 0.10, 1e-3)
        self._ruler = (center_time - width / 2.0, center_time + width / 2.0)
        self.update()

    def _reset_ruler_width(self):
        """Reset the current ruler to a centered 10%-of-window width,
        keeping its midpoint."""
        if self._ruler is None:
            return
        t_start, t_end = self._ruler
        self._place_ruler_at((t_start + t_end) / 2.0)

    def _remove_ruler(self):
        """Remove the ruler and clear any in-progress drag state."""
        self._ruler = None
        self._ruler_bar_y_fraction = 0.30
        self._ruler_drag_mode = None
        self._ruler_drag_origin_time = None
        self._ruler_drag_origin_ruler = None
        self._ruler_drag_origin_bar_y_fraction = None
        self.unsetCursor()
        self.update()

    def _compute_time_ticks(self, rect: QRectF):
        plot_left = rect.left() + LABEL_STRIP_WIDTH
        plot_right = rect.right() - 30
        plot_width = plot_right - plot_left

        if plot_width <= 0 or self.window_duration <= 0:
            return [], []

        start_time = self.start_time
        end_time = self.start_time + self.window_duration

        target_major_count = 6
        raw_interval = self.window_duration / target_major_count

        import math
        magnitude = 10 ** math.floor(math.log10(raw_interval))
        for multiplier in (1, 2, 5, 10):
            major_interval = multiplier * magnitude
            if major_interval >= raw_interval:
                break

        minor_interval = major_interval / 5.0
        first_major = math.ceil(start_time / major_interval) * major_interval
        first_minor = math.ceil(start_time / minor_interval) * minor_interval

        major_ticks = []
        minor_ticks = []

        t = first_major
        while t <= end_time + 1e-9:
            x_ratio = (t - start_time) / self.window_duration
            major_ticks.append((plot_left + x_ratio * plot_width, t))
            t += major_interval

        t = first_minor
        while t <= end_time + 1e-9:
            is_major = any(abs(t - mt) < minor_interval * 0.01 for _, mt in major_ticks)
            if not is_major:
                x_ratio = (t - start_time) / self.window_duration
                minor_ticks.append((plot_left + x_ratio * plot_width, t))
            t += minor_interval

        return major_ticks, minor_ticks

    def _draw_grid(self, painter: QPainter, rect: QRectF):
        major_ticks, minor_ticks = self._compute_time_ticks(rect)
        plot_left, plot_right, plot_bottom = self._get_plot_bounds()

        painter.setPen(QPen(QColor(255, 255, 255, 15), 1, Qt.PenStyle.DotLine))
        for x, _ in minor_ticks:
            painter.drawLine(int(x), int(rect.top()), int(x), int(plot_bottom))

        painter.setPen(QPen(QColor(255, 255, 255, 40), 1, Qt.PenStyle.DotLine))
        for x, _ in major_ticks:
            painter.drawLine(int(x), int(rect.top()), int(x), int(plot_bottom))

        painter.setPen(QPen(self.grid_color, 1, Qt.PenStyle.DotLine))
        num_h_lines = 5
        for i in range(num_h_lines + 1):
            y = rect.top() + ((plot_bottom - rect.top()) * i / num_h_lines)
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))

    def _draw_spike_raster(self, painter: QPainter, rect: QRectF):
        """Draw one vertical tick per spike, in the lane of the unit's
        assigned channel. Only draws units whose channel is in the
        currently-displayed set, and only spikes within the visible
        time window.

        The tick spans a fraction of the lane height (not the full
        height) so it doesn't obscure the trace underneath.
        """
        phy_data = getattr(self.engine, "phy_data", None)
        if phy_data is None:
            return

        display_channels = self.get_display_order()
        if not display_channels:
            return

        channel_to_row = {ch: idx for idx, ch in enumerate(display_channels)}

        plot_left, plot_right, plot_bottom = self._get_plot_bounds()
        plot_top = rect.top()
        plot_width = plot_right - plot_left
        plot_height = plot_bottom - plot_top
        if plot_width <= 0 or plot_height <= 0:
            return

        n_channels = len(display_channels)
        channel_height = plot_height / n_channels

        start_time = float(self.start_time)
        end_time = start_time + float(self.window_duration)
        if end_time <= start_time:
            return

        tick_half_h = max(2.0, channel_height * 0.28)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Cap the total number of ticks drawn in one frame to keep the
        # paint cost bounded, even if the user selects a huge number
        # of high-firing-rate units. If exceeded, we stop drawing and
        # emit a one-time warning to stderr (not per-paint).
        max_total_ticks = 200_000
        total_drawn = 0

        for cid in self._raster_unit_ids:
            unit = phy_data.units.get(cid)
            if unit is None or unit.channel is None:
                continue

            ch = int(unit.channel)
            row = channel_to_row.get(ch)
            if row is None:
                # Unit's channel isn't currently displayed -- skip.
                continue

            spikes = self.engine.spikes_for_unit_in_time_window(cid, start_time, end_time)
            if spikes.size == 0:
                continue

            # Convert absolute spike samples to seconds (elapsed-time
            # convention, same as the ripple detector).
            spike_times = spikes.astype(np.float64) / float(self.engine.sr)
            x_ratios = (spike_times - start_time) / (end_time - start_time)
            x_pixels = plot_left + x_ratios * plot_width

            y_center = (
                plot_bottom
                - (row + 0.5) * channel_height
                + self._channel_offset * channel_height
            )
            if y_center + tick_half_h < plot_top or y_center - tick_half_h > plot_bottom:
                continue

            color = self._raster_unit_colors.get(
                cid, self._default_raster_color(0)
            )
            painter.setPen(QPen(color, 1.4))

            y_top = int(y_center - tick_half_h)
            y_bottom = int(y_center + tick_half_h)

            for x in x_pixels:
                if x < plot_left or x > plot_right:
                    continue
                painter.drawLine(int(x), y_top, int(x), y_bottom)
                total_drawn += 1
                if total_drawn >= max_total_ticks:
                    if not getattr(self, "_raster_overflow_warned", False):
                        print(
                            f"[raster] drew {max_total_ticks} spike ticks and "
                            f"stopped; reduce the number of selected units or "
                            f"zoom in for full detail."
                        )
                        self._raster_overflow_warned = True
                    painter.restore()
                    return

        painter.restore()

    def _draw_traces(self, painter: QPainter, rect: QRectF, data: dict):
        display_channels = self.get_display_order()
        display_channels = [ch for ch in display_channels if ch in data]
        n_channels = len(display_channels)
        if n_channels == 0:
            return

        plot_left, plot_right, plot_bottom = self._get_plot_bounds()
        plot_top = rect.top()
        plot_width = plot_right - plot_left
        plot_height = plot_bottom - plot_top
        if plot_width <= 0 or plot_height <= 0:
            return
        channel_height = plot_height / n_channels

        start_time = float(self.start_time)
        end_time = start_time + float(self.window_duration)
        if end_time <= start_time:
            return

        max_total = max(1000, int(self.max_total_points))
        target_per_channel = max(64, int(self.optimal_points_per_channel))
        if target_per_channel * n_channels > max_total:
            target_per_channel = max(64, max_total // n_channels)

        # Path cache key: depends on view position, so it invalidates on
        # every scroll. Trace paths are built at absolute pixel positions,
        # which change whenever the view moves. high_fidelity is part of
        # the key so toggling it rebuilds the paths with the new
        # rendering strategy rather than reusing the old paths.
        path_cache_key = (
            round(start_time, 6),
            round(float(self.window_duration), 6),
            round(float(self._channel_offset), 6),
            round(float(self.global_gain), 6),
            bool(self.auto_scale),
            bool(self.filter_enabled),
            round(float(self.filter_low_freq), 3),
            round(float(self.filter_high_freq), 3),
            bool(self.notch_enabled),
            round(float(self.notch_freq), 3),
            bool(self.detrend_enabled),
            bool(self.high_fidelity),
            int(target_per_channel),
            tuple(display_channels),
            tuple(
                tuple(
                    (t['mode'], round(float(t.get('gain', 1.0)), 4))
                    for t in data[c]
                )
                for c in display_channels
            ),
        )

        # Normalization cache key: does NOT depend on view position. It
        # only invalidates when something that changes "what the trace
        # is" changes -- channel set, gain, filter settings, zoom level
        # (window_duration), mode per trace. Scrolling does not change
        # it, so both the per-trace normalization and the fixed-scale
        # global reference stay stable while the user scrolls.
        normalization_key = (
            round(float(self.window_duration), 6),
            round(float(self.global_gain), 6),
            bool(self.auto_scale),
            bool(self.filter_enabled),
            round(float(self.filter_low_freq), 3),
            round(float(self.filter_high_freq), 3),
            bool(self.notch_enabled),
            round(float(self.notch_freq), 3),
            bool(self.detrend_enabled),
            tuple(display_channels),
            tuple(
                tuple(
                    (t['mode'], round(float(t.get('gain', 1.0)), 4))
                    for t in data[c]
                )
                for c in display_channels
            ),
        )

        if path_cache_key != self._trace_cache_key:
            self._trace_path_cache = {}
            self._trace_cache_key = path_cache_key

        if normalization_key != self._trace_normalization_key:
            self._trace_normalization_cache = {}
            self._trace_normalization_key = normalization_key
            # Invalidate the fixed-scale reference too: any change that
            # would invalidate per-trace normalization also changes what
            # the fixed-scale reference should be.
            self._global_scale_cache = None
            self._global_scale_key = None

        # ---- Fixed-scale reference ----
        # Frozen per normalization_key, so scrolling doesn't change it.
        # Previously this was recomputed from the visible window on every
        # frame, which made the trace amplitudes drift as the user
        # scrolled. The reference is now stable until something that
        # genuinely changes the trace (channel set, gain, filter, zoom)
        # invalidates it.
        global_min = -1.0
        global_max = 1.0
        if not self.auto_scale:
            if (self._global_scale_cache is not None
                    and self._global_scale_key == normalization_key):
                global_min, global_max = self._global_scale_cache
            else:
                gmin = None
                gmax = None
                for channel in display_channels:
                    for trace in data[channel]:
                        channel_data = np.asarray(trace['data'], dtype=np.float64)
                        if channel_data.size == 0:
                            continue
                        finite = np.isfinite(channel_data)
                        if not np.any(finite):
                            continue
                        finite_vals = channel_data[finite]
                        ch_min = float(np.min(finite_vals))
                        ch_max = float(np.max(finite_vals))
                        if gmin is None or ch_min < gmin:
                            gmin = ch_min
                        if gmax is None or ch_max > gmax:
                            gmax = ch_max
                if gmin is not None and gmax is not None:
                    global_min = gmin
                    global_max = gmax
                self._global_scale_cache = (global_min, global_max)
                self._global_scale_key = normalization_key

        global_range = global_max - global_min
        if global_range <= 0:
            global_range = 1.0

        # ---- Precompute spike recolor regions (once per frame) ----
        # The spike-time regions are identical for every channel and
        # every trace on this frame: they depend only on the time
        # window and the plot geometry, not on the channel. Building
        # them once here instead of once per trace-per-channel-per-unit
        # eliminates a surprising amount of redundant work (each
        # spikes_for_unit_in_time_window call does two searchsorted on
        # the full spike array).
        recolor_regions: list[tuple[QColor, QRegion]] = []
        if self.show_spike_recolor and self._raster_unit_ids:
            phy_data = getattr(self.engine, "phy_data", None)
            if phy_data is not None:
                half_window_s = self._spike_recolor_window_ms / 2000.0
                half_px = max(
                    0.75,
                    (half_window_s / (end_time - start_time)) * plot_width,
                )
                for cid in self._raster_unit_ids:
                    color = self._raster_unit_colors.get(cid)
                    if color is None:
                        continue

                    spikes = self.engine.spikes_for_unit_in_time_window(
                        cid,
                        start_time - half_window_s,
                        end_time + half_window_s,
                    )
                    if spikes.size == 0:
                        continue

                    if spikes.size > self._spike_recolor_cap_windows:
                        if not self._spike_recolor_overflow_warned:
                            print(
                                f"[recolor] unit {cid}: "
                                f"{spikes.size} spike windows in view, "
                                f"capped at {self._spike_recolor_cap_windows}. "
                                f"Zoom in for full detail."
                            )
                            self._spike_recolor_overflow_warned = True
                        spikes = spikes[: self._spike_recolor_cap_windows]

                    spike_times = spikes.astype(np.float64) / float(self.engine.sr)
                    x_centers = (
                        plot_left
                        + ((spike_times - start_time) / (end_time - start_time))
                        * plot_width
                    )

                    region = QRegion()
                    for xc in x_centers:
                        left = int(xc - half_px)
                        right = int(xc + half_px)
                        if right < int(plot_left) or left > int(plot_right):
                            continue
                        region = region.united(
                            QRegion(
                                left, int(plot_top),
                                max(1, right - left), int(plot_height),
                            )
                        )
                    if not region.isEmpty():
                        recolor_regions.append((color, region))

        for idx, channel in enumerate(display_channels):
            y_center = (
                plot_bottom
                - (idx + 0.5) * channel_height
                + self._channel_offset * channel_height
            )
            if y_center + channel_height < plot_top or y_center - channel_height > plot_bottom:
                continue

            traces = data[channel]
            if not traces:
                continue

            for trace_idx, trace in enumerate(traces):
                cached = self._trace_path_cache.get((channel, trace_idx))
                if cached is None:
                    channel_data = np.asarray(trace['data'], dtype=np.float64)
                    if channel_data.size == 0:
                        continue

                    n_samples = channel_data.size
                    if n_samples <= target_per_channel:
                        # Source is already smaller than the paint
                        # target -- just draw it as-is.
                        draw_y = channel_data
                        x_ratios = (
                            np.linspace(0.0, 1.0, n_samples)
                            if n_samples > 1
                            else np.array([0.0])
                        )
                    elif self.high_fidelity:
                        # Reliable path: min/max decimation preserves
                        # every peak and trough. Slower for wide windows
                        # and many channels, but visually exact.
                        draw_y, x_ratios = self._decimate_minmax(
                            channel_data, target_per_channel
                        )
                        if draw_y.size == 0:
                            continue
                    else:
                        # Fast path: stride sample. Aliases high-
                        # frequency content (ripple-band oscillation at
                        # typical zoom can look like noise), but renders
                        # in constant time per channel regardless of
                        # window duration. This is the default because
                        # the trace view is expected to be a bird's-eye
                        # view, not a precision instrument.
                        stride = max(1, n_samples // max(1, target_per_channel))
                        draw_y = channel_data[::stride]
                        sample_positions = np.arange(0, n_samples, stride)
                        x_ratios = (
                            sample_positions / max(1, n_samples - 1)
                            if n_samples > 1
                            else np.array([0.0])
                        )
                        if draw_y.size == 0:
                            continue

                    finite = np.isfinite(draw_y)
                    if not np.any(finite):
                        continue

                    trace_gain = float(trace.get('gain', 1.0))
                    trace_mode = trace.get('mode', 'raw')
                    # CSD is in different units from LFP (typically 1e-5
                    # of raw std), so force per-trace normalization for
                    # CSD regardless of the auto-scale toggle. Otherwise
                    # a modest csd_gain would produce a flat line.
                    force_auto = (trace_mode in ('csd', 'filtered'))

                    if self.auto_scale or force_auto:
                        _, half_range = self._get_trace_normalization(
                            channel, trace_idx, trace_mode, draw_y
                        )
                        # Re-center on the current view's own mean.
                        # half_range stays frozen (no jitter), but the
                        # trace is always centered on its own current
                        # baseline, so a drifting mean (which filtered
                        # traces are more prone to than raw or CSD,
                        # because the filter's edge behavior depends on
                        # the window) doesn't become a visual drift.
                        finite_vals = draw_y[finite]
                        current_center = float(np.mean(finite_vals))
                        normalized = (draw_y - current_center) / half_range
                        y_offsets = (
                            -normalized
                            * (channel_height * 0.40)
                            * self.global_gain
                            * trace_gain
                        )
                    else:
                        # Fixed-scale mode is intentionally global, not
                        # per-trace: all channels share one reference so
                        # relative amplitudes are preserved.
                        center = (global_min + global_max) / 2.0
                        half_range = max(
                            abs(global_max - center),
                            abs(center - global_min),
                        )
                        if half_range <= 0:
                            half_range = 1.0
                        normalized = (draw_y - center) / half_range
                        y_offsets = (
                            -normalized
                            * (channel_height * 0.40)
                            * self.global_gain
                            * trace_gain
                        )

                    x_pixels = plot_left + x_ratios * plot_width
                    path = QPainterPath()
                    started = False
                    for x, y_off, ok in zip(x_pixels, y_offsets, finite):
                        if not ok:
                            started = False
                            continue
                        y = y_center + float(y_off)
                        if y < plot_top:
                            y = plot_top
                        elif y > plot_bottom:
                            y = plot_bottom
                        if not started:
                            path.moveTo(float(x), float(y))
                            started = True
                        else:
                            path.lineTo(float(x), float(y))
                    self._trace_path_cache[(channel, trace_idx)] = path
                    cached = path

                color = self._trace_color_for(channel, trace.get('mode', 'raw'))
                pen = QPen(color, self.trace_width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(cached)

                # ---- Spike recolor overlay ----
                # Redraw the same cached path, clipped to the union of
                # every selected unit's spike time-windows, once per
                # unit so each unit's spikes get its own color.
                # `recolor_regions` was precomputed once per frame at
                # the top of _draw_traces.
                if recolor_regions:
                    for recolor_color, region in recolor_regions:
                        painter.save()
                        painter.setClipRegion(region)
                        recolor_pen = QPen(recolor_color, self.trace_width)
                        recolor_pen.setCosmetic(True)
                        painter.setPen(recolor_pen)
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawPath(cached)
                        painter.restore()



    def _decimate_minmax(self, data: np.ndarray, target_points: int) -> tuple[np.ndarray, np.ndarray]:

        """Min/max decimate a 1-D array to at most ~2*target_points values,
        preserving peaks and troughs.

        This operates on the array PASSED IN, not on engine.data. That is
        the whole point: the caller may be handing us a filtered (or CSD)
        array, and decimating directly from the engine's raw memmap would
        silently discard the filter/CSD result and draw raw data. This was
        the actual cause of the "filter does nothing when min/max
        decimation kicks in" bug.

        Returns (y_values, x_ratios), where x_ratios spans [0, 1] over the
        original array's extent, so the caller can map it to pixels
        without needing to know absolute sample indices.
        """
                
        data = np.asarray(data, dtype=np.float64)
        n = data.size
        if n == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        if target_points < 2 or n <= target_points:
            y = data   # already float64, no copy
            x = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.0])
            return y, x
        bin_size = int(np.ceil(n / target_points))
        n_bins = int(np.ceil(n / bin_size))
        padded_len = n_bins * bin_size
        if n < padded_len:
            padded = np.concatenate([data, np.full(padded_len - n, np.nan)])
        else:
            padded = data[:padded_len]
        reshaped = padded.reshape(n_bins, bin_size)
        all_nan = np.all(np.isnan(reshaped), axis=1)
        with np.errstate(invalid="ignore"):
            min_vals = np.nanmin(reshaped, axis=1)
            max_vals = np.nanmax(reshaped, axis=1)
        min_vals[all_nan] = np.nan
        max_vals[all_nan] = np.nan
        argmin_vals = np.nanargmin(np.where(np.isnan(reshaped), np.inf, reshaped), axis=1)
        argmax_vals = np.nanargmax(np.where(np.isnan(reshaped), -np.inf, reshaped), axis=1)
        argmin_vals[all_nan] = 0
        argmax_vals[all_nan] = 0
        bin_starts = np.arange(n_bins) * bin_size
        min_samples = bin_starts + argmin_vals
        max_samples = bin_starts + argmax_vals
        min_first = argmin_vals <= argmax_vals
        x_out = np.empty(n_bins * 2, dtype=np.float64)
        y_out = np.empty(n_bins * 2, dtype=np.float64)
        x_out[0::2] = np.where(min_first, min_samples, max_samples)
        x_out[1::2] = np.where(min_first, max_samples, min_samples)
        y_out[0::2] = np.where(min_first, min_vals, max_vals)
        y_out[1::2] = np.where(min_first, max_vals, min_vals)
        valid = ~np.isnan(y_out)
        x_out = x_out[valid]
        y_out = y_out[valid]
        x_ratios = x_out / max(1, n - 1)
        return y_out, x_ratios  

    def _draw_time_axis(self, painter: QPainter, rect: QRectF):
        painter.setPen(QColor("#888888"))
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)

        plot_left, plot_right, plot_bottom = self._get_plot_bounds()
        major_ticks, minor_ticks = self._compute_time_ticks(rect)

        tick_len_minor = 4
        tick_len_major = 8

        painter.setPen(QPen(QColor("#777777"), 1))
        for x, _ in minor_ticks:
            painter.drawLine(int(x), int(plot_bottom), int(x), int(plot_bottom + tick_len_minor))

        painter.setPen(QPen(QColor("#aaaaaa"), 1))
        for x, _ in major_ticks:
            painter.drawLine(int(x), int(plot_bottom), int(x), int(plot_bottom + tick_len_major))

        painter.setPen(QColor("#aaaaaa"))
        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)

        for x, t in major_ticks:
            if self._use_timestamps and self.engine.timestamps_loaded:
                idx = int(np.searchsorted(self.engine.timestamps, t, side='left'))
                idx = max(0, min(idx, len(self.engine.timestamps) - 1))
                label = f"{self.engine.timestamps[idx]:.3f}s"
            else:
                label = f"{t:.2f}s"
            text_width = 60
            text_x = max(int(x - text_width / 2), 2)
            painter.drawText(text_x, int(plot_bottom + tick_len_major + 2), text_width, 14, Qt.AlignmentFlag.AlignCenter, label)

    def _label_strip_header_height(self) -> int:
        return 22

    def _label_strip_header_rect(self, rect: QRectF) -> QRectF:
        return QRectF(
            float(rect.left() + 4),
            float(rect.top() + 2),
            float(LABEL_STRIP_WIDTH - 8),
            float(self._label_strip_header_height() - 4),
        )

    def _update_channel_buttons(self):
        """Ensure a QPushButton exists for every visible channel and is
        positioned correctly. Also maintain a small (x, y) label placed
        directly BELOW each button, horizontally centered on it, showing
        the channel's probe coordinates. Called from paintEvent before
        drawing."""
        from PyQt6.QtWidgets import QPushButton, QLabel

        display_channels = self.get_display_order()
        visible = set(display_channels)

        # ---- Cleanup: release widgets for channels no longer visible ----
        for ch in list(self._channel_buttons.keys()):
            if ch not in visible:
                btn = self._channel_buttons.pop(ch)
                btn.deleteLater()
        for ch in list(self._channel_coord_labels.keys()):
            if ch not in visible:
                lbl = self._channel_coord_labels.pop(ch)
                lbl.deleteLater()

        if not display_channels:
            return

        _, _, plot_bottom = self._get_plot_bounds()
        rect = self.rect()
        plot_top = rect.top()
        n_channels = len(display_channels)
        if n_channels <= 0:
            return
        channel_height = (plot_bottom - plot_top) / n_channels

        button_width = 60
        button_height = max(18, min(int(channel_height) - 2, 26))

        for idx, ch in enumerate(display_channels):
            y_center = (
                plot_bottom
                - (idx + 0.5) * channel_height
                + self._channel_offset * channel_height
            )

            # ---- Channel-number button (unchanged) ----
            btn = self._channel_buttons.get(ch)
            if btn is None:
                btn = QPushButton(str(ch), self)
                btn.setFixedSize(button_width, button_height)
                btn.setStyleSheet(
                    "QPushButton {"
                    "  background-color: #2d2d2d;"
                    "  color: #ddd;"
                    "  border: 1px solid #555;"
                    "  border-radius: 3px;"
                    "  font-size: 9px;"
                    "}"
                    "QPushButton:hover { background-color: #3d3d3d; }"
                    "QPushButton:pressed { background-color: #4a9eff; }"
                )
                btn.clicked.connect(
                    lambda checked=False, c=ch: self._open_channel_options_panel(c)
                )
                btn.show()
                self._channel_buttons[ch] = btn
            btn.move(5, int(y_center - button_height / 2))
            btn.setFixedSize(button_width, button_height)

            # ---- Coordinate label below the button, centered on it ----
            x_um = self.full_probe_xcoords.get(ch)
            y_um = self.full_probe_depths.get(ch)
            lbl = self._channel_coord_labels.get(ch)

            if x_um is None or y_um is None:
                if lbl is not None:
                    lbl.setVisible(False)
                continue

            text = f"({int(round(x_um))}, {int(round(y_um))})"
            if lbl is None:
                lbl = QLabel(text, self)
                lbl.setStyleSheet(
                    "color: #9a9a9a; font-size: 12px;"
                    "background: transparent;"
                    "padding: 0px;"
                )
                # Purely decorative; never steals clicks from the
                # channel button or the plot area.
                lbl.setAttribute(
                    Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
                )
                lbl.show()
                self._channel_coord_labels[ch] = lbl
            else:
                if lbl.text() != text:
                    lbl.setText(text)

            # Hide the label when the row is too short to fit both a
            # button and a label (font ≈ 10 px at 8 pt). Keeps the
            # strip readable when many channels are selected.
            if button_height < 16:
                lbl.setVisible(False)
                continue

            lbl.adjustSize()
            lbl_w = lbl.width()
            lbl_h = lbl.height()

            # Center horizontally on the button: button spans
            # [5, 5 + button_width]; its center is 5 + button_width/2.
            # Label left = center - label_w/2.
            label_x = 5 + (button_width - lbl_w) // 2
            # Button bottom edge is y_center - button_height/2 +
            # button_height = y_center + button_height/2. Label top
            # = button bottom + 1 px gap.
            label_y = int(y_center + button_height / 2) + 1

            # If the label would extend below the plot bottom, hide
            # it — it would otherwise overdraw the time axis.
            if label_y + lbl_h > plot_bottom - 2:
                lbl.setVisible(False)
                continue

            lbl.move(label_x, label_y)
            lbl.setVisible(True)


    def compute_focus_neighborhood(self, center_channel: int, n_levels: int) -> list[int]:
        """Return the list of channels forming the local neighborhood
        of `center_channel` on its shank.

        Rules:
          - Same shank as center_channel.
          - Neighborhood is defined in terms of DEPTH LEVELS, not
            individual channels: on probes where multiple channels
            share the same y on the same shank (different x), they
            count as ONE level. All channels at a chosen level are
            included in the result, regardless of x.
          - N levels above and N levels below the center channel's
            level, inclusive of the center's own level.

        Returns an empty list if the full-probe geometry hasn't been
        loaded or center_channel isn't in it.
        """
        print(f"[focus] center={center_channel} "
              f"n_depths={len(self.full_probe_depths)} "
              f"n_shanks={len(self.full_probe_shanks)} "
              f"center_in_depths={center_channel in self.full_probe_depths}")


        depths = self.full_probe_depths
        shanks = self.full_probe_shanks
        if not depths or not shanks or center_channel not in depths:
            return []

        center_shank = int(shanks.get(center_channel, 0))
        center_y = float(depths[center_channel])

        # Group channels on this shank by depth level.
        levels: dict[float, list[int]] = {}
        for ch, y in depths.items():
            if int(shanks.get(ch, 0)) != center_shank:
                continue
            levels.setdefault(float(y), []).append(int(ch))

        if center_y not in levels:
            return []

        sorted_depths = sorted(levels.keys())
        center_idx = sorted_depths.index(center_y)

        lo = max(0, center_idx - int(n_levels))
        hi = min(len(sorted_depths) - 1, center_idx + int(n_levels))

        neighborhood: list[int] = []
        for y in sorted_depths[lo:hi + 1]:
            neighborhood.extend(sorted(levels[y]))

        return neighborhood

    def set_raster_units(self, cluster_ids: list[int]):
        """Set which units to draw as a spike raster."""
        self._raster_unit_ids = list(cluster_ids)
        # Ensure every unit has a color assigned.
        for cid in self._raster_unit_ids:
            if cid not in self._raster_unit_colors:
                self._raster_unit_colors[cid] = self._default_raster_color(len(self._raster_unit_colors))
        self.update()

    def set_spike_raster_visible(self, visible: bool):
        self.show_spike_raster = bool(visible)
        self.update()

    @staticmethod
    def _default_raster_color(index: int) -> QColor:
        """A small palette that reads on the dark background and
        cycles if the user selects more units than colors."""
        palette = [
            "#ffd23f", "#4cc9f0", "#f72585", "#42d77d",
            "#c77dff", "#ff9f1c", "#3a86ff", "#ff6b6b",
        ]
        from PyQt6.QtGui import QColor
        return QColor(palette[index % len(palette)])
    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def wheelEvent(self, event):
        """Handle mouse wheel for scrolling, zooming, and gain.

        Modifier combos are ordered most-specific first so that Ctrl+Shift
        is checked before Ctrl alone (otherwise Ctrl alone would swallow it).
        Alt+wheel is deliberately NOT used: on Windows, holding Alt zeroes
        out the vertical wheel delta (angleDelta().y() == 0), so Alt+wheel
        events arrive but carry no usable delta.
        """
        if not self._data_loaded:
            return

        delta = event.angleDelta().y()
        modifiers = event.modifiers()
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)

        if ctrl and shift:
            # Ctrl + Shift + wheel: fast scroll (5x).
            time_delta = (delta / 120.0) * 0.5 * self.window_duration
            min_start = self._get_min_start_time()
            max_start = self._get_max_start_time()
            self.start_time = min(max(min_start, self.start_time - time_delta), max_start)
            self._update_time_labels()
            self._update_scrollbar_position()
            self._invalidate_cache()
            self.update()

        elif ctrl:
            # Ctrl + wheel: zoom to cursor.
            if delta > 0:
                self._zoom_to_cursor(1.2, event.position())
            else:
                self._zoom_to_cursor(1 / 1.2, event.position())

        elif shift:
            # Shift + wheel: adjust gain.
            factor = 1.15 if delta > 0 else 1 / 1.15
            new_gain = self.global_gain * factor
            new_gain = max(0.1, min(new_gain, 1000.0))
            self.global_gain = new_gain
            self.control_panel.gain_spin.blockSignals(True)
            self.control_panel.gain_spin.setValue(new_gain)
            self.control_panel.gain_spin.blockSignals(False)
            self._invalidate_cache()
            self.update()

        else:
            # Plain wheel: scroll through time.
            time_delta = (delta / 120.0) * 0.1 * self.window_duration
            min_start = self._get_min_start_time()
            max_start = self._get_max_start_time()
            self.start_time = min(max(min_start, self.start_time - time_delta), max_start)
            self._update_time_labels()
            self._update_scrollbar_position()
            self._invalidate_cache()
            self.update()

        event.accept()

    def keyPressEvent(self, event):
        if not self._data_loaded:
            super().keyPressEvent(event)
            return

        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        meta = bool(event.modifiers() & Qt.KeyboardModifier.MetaModifier)

        # Ctrl+PageUp / Ctrl+PageDown: zoom. Must be checked before the
        # unmodified branch below, since event.key() is the same for
        # both. Requires Ctrl to be the ONLY modifier so e.g.
        # Ctrl+Shift+PageUp isn't accidentally swallowed as zoom.
        if ctrl and not (alt or shift or meta):
            if event.key() == Qt.Key.Key_PageUp:
                self._zoom(2.0)
                event.accept()
                return
            if event.key() == Qt.Key.Key_PageDown:
                self._zoom(0.5)
                event.accept()
                return

        # Alt/Shift/Meta-modified keys are not handled here at all --
        # let them fall through (menu accelerators, subclass handlers,
        # etc.). Bare PageUp/PageDown are intentionally NOT handled
        # here either; NeuralTraceViewWidget translates them into
        # spikeNavigationRequested, and PhyUnitsPanel handles them on
        # the panel side.
        if alt or shift or meta:
            super().keyPressEvent(event)
            return

        if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._zoom(1.2)
        elif event.key() == Qt.Key.Key_Minus:
            self._zoom(1 / 1.2)
        elif event.key() == Qt.Key.Key_Left:
            self._step_time(-1)
        elif event.key() == Qt.Key.Key_Right:
            self._step_time(1)
        elif event.key() == Qt.Key.Key_Home:
            self._go_to_start()
        elif event.key() == Qt.Key.Key_End:
            self._go_to_end()
        elif event.key() == Qt.Key.Key_0:
            self._reset_view()
        elif event.key() == Qt.Key.Key_Up:
            self._scroll_up()
        elif event.key() == Qt.Key.Key_Down:
            self._scroll_down()
            
        elif event.key() == Qt.Key.Key_Delete and self._ruler is not None:
            self._remove_ruler()
            event.accept()
            return
        
        super().keyPressEvent(event)

    def contextMenuEvent(self, event):
        if not self._data_loaded:
            return

        plot_left, plot_right, _ = self._get_plot_bounds()
        plot_width = max(1, plot_right - plot_left)

        # Compute the time under the right-click, for "add here" items.
        click_x = event.pos().x()
        click_x = max(plot_left, min(plot_right, click_x))
        click_ratio = (click_x - plot_left) / plot_width
        click_time = self.start_time + click_ratio * self.window_duration

        menu = QMenu(self)

        add_cursor_action = menu.addAction("Add time cursor here")
        add_cursor_action.triggered.connect(
            lambda _checked=False, t=click_time: self._add_cursor_at(t)
        )

        add_ruler_action = menu.addAction("Add time ruler here")
        add_ruler_action.triggered.connect(
            lambda _checked=False, t=click_time: self._place_ruler_at(t)
        )

        menu.addSeparator()

        # ---- Remove ----
        has_cursors = len(self._time_cursors) > 0
        has_selected = (
            self._selected_cursor is not None
            and 0 <= self._selected_cursor < len(self._time_cursors)
        )
        has_ruler = self._ruler is not None

        remove_selected_action = menu.addAction("Remove selected cursor")
        remove_selected_action.setEnabled(has_selected)
        remove_selected_action.triggered.connect(self._remove_selected_cursor)

        clear_cursors_action = menu.addAction("Clear all cursors")
        clear_cursors_action.setEnabled(has_cursors)
        clear_cursors_action.triggered.connect(self._clear_time_cursors)

        remove_ruler_action = menu.addAction("Remove ruler")
        remove_ruler_action.setEnabled(has_ruler)
        remove_ruler_action.triggered.connect(self._remove_ruler)

        menu.exec(event.globalPos())

    def _add_cursor_at(self, time: float):
        if not self._data_loaded:
            return
        # Clamp to the recording's absolute range so the cursor is
        # always drawable.
        t_min, t_max = self._get_min_start_time(), self._get_max_start_time() + self.window_duration
        time = max(t_min, min(t_max, time))
        fraction = self._time_to_cursor_fraction(time)
        self._time_cursors.append(fraction)
        self._time_cursors.sort()
        self._selected_cursor = self._time_cursors.index(fraction)
        self.update()

    def _remove_selected_cursor(self):
        """Remove the currently-selected cursor, if any."""
        i = self._selected_cursor
        if i is None or not (0 <= i < len(self._time_cursors)):
            return
        self._time_cursors.pop(i)
        self._selected_cursor = None
        self.update()

    def _remove_cursor(self, index: int):
        if 0 <= index < len(self._time_cursors):
            self._time_cursors.pop(index)
            self._selected_cursor = None
            self.update()

    def _clear_time_cursors(self):
        self._time_cursors.clear()
        self._selected_cursor = None
        self.update()

    def add_cursor_at_playhead(self):
        """Menu-bar entry point: place a time cursor at the center of
        the currently-visible window and select it."""
        if not self._data_loaded:
            return
        center_time = self.start_time + self.window_duration / 2.0
        self._add_cursor_at(center_time)

    def add_ruler_at_playhead(self):
        """Menu-bar entry point: place a time ruler centered at the
        center of the currently-visible window."""
        if not self._data_loaded:
            return
        center_time = self.start_time + self.window_duration / 2.0
        self._place_ruler_at(center_time)

    def clear_all_cursors(self):
        """Menu-bar entry point: clear every time cursor. Delegates to
        the existing internal method so state is consistent."""
        self._clear_time_cursors()

    def remove_ruler(self):
        """Menu-bar entry point: remove the time ruler (if any)."""
        self._remove_ruler()

    def remove_selected_cursor(self):
        """Menu-bar entry point: remove the selected cursor (if any).
        Same behavior as the context-menu item, kept as a public method
        so MainWindow can wire it without touching private state."""
        self._remove_selected_cursor()
        
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            ruler_hit = self._ruler_hit_at(event.position())
            if ruler_hit is not None and self._ruler is not None:
                self._ruler_drag_mode = ruler_hit
                self._ruler_drag_origin_ruler = self._ruler
                self._ruler_drag_origin_bar_y_fraction = self._ruler_bar_y_fraction
                self._ruler_drag_origin_mouse_y = event.position().y()

                plot_left, plot_right, _ = self._get_plot_bounds()
                plot_width = max(1, plot_right - plot_left)
                self._ruler_drag_origin_time = self.start_time + (
                    (event.position().x() - plot_left) / plot_width
                ) * self.window_duration

                if ruler_hit == "body":
                    self.setCursor(Qt.CursorShape.SizeAllCursor)
                else:
                    self.setCursor(Qt.CursorShape.SizeHorCursor)

                return
            
            # ---- Left label strip ----
            if event.position().x() < self.rect().left() + LABEL_STRIP_WIDTH:
                # Header button first.
                header_hitbox = getattr(self, '_label_strip_header_hitbox', None)
                if header_hitbox is not None and header_hitbox.contains(event.position()):
                    self._show_bulk_mode_menu(event.globalPosition().toPoint())
                    event.accept()
                    return

                # Per-row buttons: only the visible button opens the
                # channel menu now, not the entire row.
                for ch, r in self._row_button_rects.items():
                    if r.contains(event.position()):
                        self._show_channel_mode_menu(ch, event.globalPosition().toPoint())
                        event.accept()
                        return

   

            # ---- Cursor drag ----
            if self._data_loaded and self._time_cursors:
                plot_left, plot_right, _ = self._get_plot_bounds()
                plot_width = plot_right - plot_left
                for i, cursor_fraction in enumerate(self._time_cursors):
                    cursor_time = self._cursor_to_time(cursor_fraction)
                    x_ratio = (cursor_time - self.start_time) / self.window_duration
                    cursor_x = plot_left + x_ratio * plot_width
                    if abs(event.position().x() - cursor_x) < 10:
                        self._selected_cursor = i
                        self._dragging_cursor = True
                        self._drag_cursor_start_x = event.position().x()
                        self.update()
                        event.accept()
                        return

            # ---- Pan ----
            self._dragging = True
            self._drag_start_pos = event.position()
            self._drag_start_time = self.start_time
            self._drag_start_offset = self._channel_offset
            event.accept()



    def mouseMoveEvent(self, event):

        # ---- Time ruler drag ----
        if (
            self._ruler_drag_mode is not None
            and self._ruler is not None
            and self._ruler_drag_origin_ruler is not None
            and self._ruler_drag_origin_time is not None
        ):
            plot_left, plot_right, _ = self._get_plot_bounds()
            plot_width = max(1, plot_right - plot_left)
            current_time = self.start_time + (
                (event.position().x() - plot_left) / plot_width
            ) * self.window_duration

            t_start, t_end = self._ruler_drag_origin_ruler
            dt = current_time - self._ruler_drag_origin_time
            min_gap = max(self.window_duration * 0.001, 1e-9)

            if self._ruler_drag_mode == "body":
                # Move horizontally (time) as before.
                self._ruler = (t_start + dt, t_end + dt)

                # Also move vertically if the mouse has moved in y.
                # The fraction is delta-based on the drag start, so
                # horizontal-only drags don't nudge the bar up or
                # down by rounding error.
                origin_y = self._ruler_drag_origin_bar_y_fraction
                if origin_y is not None:
                    plot_top = self.rect().top()
                    _, _, plot_bottom = self._get_plot_bounds()
                    plot_height = max(1, plot_bottom - plot_top)
                    delta_y_fraction = (
                        event.position().y() - self._ruler_drag_origin_mouse_y
                    ) / plot_height
                    new_frac = origin_y + delta_y_fraction
                    self._ruler_bar_y_fraction = max(
                        0.02, min(0.95, new_frac)
                    )

            elif self._ruler_drag_mode == "start":
                new_start = t_start + dt
                if t_end - new_start >= min_gap:
                    self._ruler = (new_start, t_end)
            elif self._ruler_drag_mode == "end":
                new_end = t_end + dt
                if new_end - t_start >= min_gap:
                    self._ruler = (t_start, new_end)

            self.update()
            event.accept()
            return
        
        # ---- Hover cursor over the ruler ----
        if self._ruler_drag_mode is None:
            ruler_hit = self._ruler_hit_at(event.position())
            if ruler_hit == "body":
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif ruler_hit in ("start", "end"):
                self.setCursor(Qt.CursorShape.SizeHorCursor)
            elif self._hovered_row_button_channel is None:
                self.unsetCursor()

        # ---- Hover state for the per-row buttons ----
        new_hover: int | None = None
        pos = event.position()
        for ch, r in self._row_button_rects.items():
            if r.contains(pos):
                new_hover = ch
                break
        if new_hover != self._hovered_row_button_channel:
            self._hovered_row_button_channel = new_hover
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if new_hover is not None
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

        if self._dragging_cursor and self._selected_cursor is not None:
            plot_left, plot_right, _ = self._get_plot_bounds()
            plot_width = plot_right - plot_left
            delta_x = event.position().x() - self._drag_cursor_start_x
            time_delta_per_pixel = self.window_duration / max(1, plot_width)
            current_fraction = self._time_cursors[self._selected_cursor]
            current_time = self._cursor_to_time(current_fraction)
            new_time = current_time + delta_x * time_delta_per_pixel
            min_time = self._get_min_start_time()
            max_time = self._get_max_start_time() + self.window_duration
            new_time = max(min_time, min(new_time, max_time))
            self._time_cursors[self._selected_cursor] = self._time_to_cursor_fraction(new_time)
            self._drag_cursor_start_x = event.position().x()
            self.update()
            event.accept()
            return

        if hasattr(self, '_dragging') and self._dragging and self._drag_start_pos is not None:
            current_pos = event.position()
            delta_x = current_pos.x() - self._drag_start_pos.x()
            delta_y = current_pos.y() - self._drag_start_pos.y()
            time_delta_per_pixel = self.window_duration / max(1, self.width())
            time_delta = -delta_x * time_delta_per_pixel
            min_start = self._get_min_start_time()
            max_start = self._get_max_start_time()
            self.start_time = min(max(min_start, self._drag_start_time + time_delta), max_start)
            channel_height = self.height() / max(1, len(self.channels))
            channel_delta = delta_y / max(1, channel_height)
            self._channel_offset = self._drag_start_offset + channel_delta
            self._update_time_labels()
            self._update_scrollbar_position()
            self._invalidate_cache()
            self.update()
            event.accept()

    def mouseReleaseEvent(self, event):

        if self._ruler_drag_mode is not None:
            self._ruler_drag_mode = None
            self._ruler_drag_origin_time = None
            self._ruler_drag_origin_ruler = None
            self._ruler_drag_origin_mouse_y = None
            self.unsetCursor()
            event.accept()
            return
        
        if self._dragging_cursor:
            self._dragging_cursor = False
            event.accept()
            return
        
        if hasattr(self, '_dragging') and self._dragging:
            self._dragging = False
            self._drag_start_pos = None
            self._last_view = {
                'start_time': self.start_time,
                'window_duration': self.window_duration,
                'zoom_level': self._zoom_level,
                'channel_offset': self._channel_offset,
            }
            event.accept()

    def mouseDoubleClickEvent(self, event):
        if not self._data_loaded:
            return
        cursor_pos = event.position()
        plot_left, plot_right, _ = self._get_plot_bounds()
        plot_width = plot_right - plot_left
        x_ratio = (cursor_pos.x() - plot_left) / max(1, plot_width)
        cursor_time = self.start_time + x_ratio * self.window_duration
        new_duration = min(10.0, self._get_total_duration())
        new_start = cursor_time - new_duration / 2
        min_start = self._get_min_start_time()
        max_start = self._get_max_start_time()
        new_start = max(min_start, min(new_start, max_start))
        self._channel_offset = 0.0
        self._zoom_level = 1.0
        self.start_time = new_start
        self.window_duration = new_duration
        self.control_panel.zoom_label.setText("100%")
        self.control_panel.duration_spin.blockSignals(True)
        self.control_panel.duration_spin.setValue(self.window_duration)
        self.control_panel.duration_spin.blockSignals(False)
        self._update_time_labels()
        self._update_scrollbar_range()
        self._invalidate_cache()
        self.update()
        event.accept()


class SpectrogramControlPanel(QWidget):
    """
    Control panel for spectrogram settings.
    """

    channelChanged = pyqtSignal(int)
    enabledChanged = pyqtSignal(bool)
    minFreqChanged = pyqtSignal(float)
    maxFreqChanged = pyqtSignal(float)
    minDbChanged = pyqtSignal(float)
    maxDbChanged = pyqtSignal(float)
    autoDbChanged = pyqtSignal(bool)
    cmapChanged = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Spectrogram Controls")
        self.setMinimumWidth(250)
        self._building_channel_list = False
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self.enabled_checkbox = QCheckBox("Show Spectrogram")
        self.enabled_checkbox.setChecked(False)
        self.enabled_checkbox.toggled.connect(self._on_enabled_toggled)
        layout.addWidget(self.enabled_checkbox)

        channel_group = QGroupBox("Channel")
        channel_layout = QVBoxLayout(channel_group)
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        channel_layout.addWidget(self.channel_combo)
        layout.addWidget(channel_group)

        freq_group = QGroupBox("Frequency Range (Hz)")
        freq_layout = QGridLayout(freq_group)
        freq_layout.addWidget(QLabel("Min:"), 0, 0)
        self.min_freq_spin = QDoubleSpinBox()
        self.min_freq_spin.setRange(0.0, 49.0)
        self.min_freq_spin.setDecimals(1)
        self.min_freq_spin.setSingleStep(1.0)
        self.min_freq_spin.setValue(0.0)
        self.min_freq_spin.valueChanged.connect(self._on_min_freq_changed)
        freq_layout.addWidget(self.min_freq_spin, 0, 1)
        freq_layout.addWidget(QLabel("Max:"), 1, 0)
        self.max_freq_spin = QDoubleSpinBox()
        self.max_freq_spin.setRange(1.0, 50.0)
        self.max_freq_spin.setDecimals(1)
        self.max_freq_spin.setSingleStep(1.0)
        self.max_freq_spin.setValue(40.0)
        self.max_freq_spin.valueChanged.connect(self._on_max_freq_changed)
        freq_layout.addWidget(self.max_freq_spin, 1, 1)
        layout.addWidget(freq_group)

        color_group = QGroupBox("Color Scale (dB)")
        color_layout = QGridLayout(color_group)
        self.auto_db_checkbox = QCheckBox("Automatic")
        self.auto_db_checkbox.setChecked(True)
        self.auto_db_checkbox.toggled.connect(self._on_auto_db_changed)
        color_layout.addWidget(self.auto_db_checkbox)
        color_layout.addWidget(QLabel("Color min:"))
        self.min_db_spin = QDoubleSpinBox()
        self.min_db_spin.setRange(-300.0, 100.0)
        self.min_db_spin.setSingleStep(1.0)
        self.min_db_spin.setValue(-100.0)
        self.min_db_spin.setSuffix(" dB")
        self.min_db_spin.setEnabled(False)
        self.min_db_spin.valueChanged.connect(self._on_min_db_changed)
        color_layout.addWidget(self.min_db_spin)
        color_layout.addWidget(QLabel("Color max:"))
        self.max_db_spin = QDoubleSpinBox()
        self.max_db_spin.setRange(-300.0, 100.0)
        self.max_db_spin.setSingleStep(1.0)
        self.max_db_spin.setValue(0.0)
        self.max_db_spin.setSuffix(" dB")
        self.max_db_spin.setEnabled(False)
        self.max_db_spin.valueChanged.connect(self._on_max_db_changed)
        color_layout.addWidget(self.max_db_spin)
        layout.addWidget(color_group)

        cmap_group = QGroupBox("Colormap")
        cmap_layout = QVBoxLayout(cmap_group)

        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(COLORMAP_NAMES)
        self.cmap_combo.setCurrentText("viridis")
        self.cmap_combo.currentTextChanged.connect(self._on_cmap_changed)
        cmap_layout.addWidget(self.cmap_combo)

        self.reverse_cmap_check = QCheckBox("Reverse")
        self.reverse_cmap_check.setToolTip(
            "Draw the colormap with its ends swapped (append the "
            "'_r' suffix at render time)."
        )
        self.reverse_cmap_check.toggled.connect(
            lambda _checked: self._on_cmap_changed(self.cmap_combo.currentText())
        )
        cmap_layout.addWidget(self.reverse_cmap_check)

        layout.addWidget(cmap_group)

    def _on_min_db_changed(self, value: float):
        self.minDbChanged.emit(value)

    def _on_max_db_changed(self, value: float):
        self.maxDbChanged.emit(value)

    def _on_auto_db_changed(self, checked: bool):
        self.min_db_spin.setEnabled(not checked)
        self.max_db_spin.setEnabled(not checked)
        self.autoDbChanged.emit(checked)

    def _on_enabled_toggled(self, checked: bool):
        self.enabledChanged.emit(bool(checked))

    def _on_channel_changed(self, index: int):
        if self._building_channel_list or index < 0:
            return
        channel = self.channel_combo.itemData(index)
        if channel is not None:
            self.channelChanged.emit(int(channel))

    def _on_min_freq_changed(self, value: float):
        self.minFreqChanged.emit(float(value))

    def _on_max_freq_changed(self, value: float):
        self.maxFreqChanged.emit(float(value))

    def _on_cmap_changed(self, name: str):
        self.cmapChanged.emit(str(name))

    def reverse_cmap_enabled(self) -> bool:
        return bool(self.reverse_cmap_check.isChecked())
    
    def set_channels(self, channels: list[int]):

        self._building_channel_list = True
        current_channel = None
        if self.channel_combo.currentIndex() >= 0:
            current_channel = self.channel_combo.currentData()
        self.channel_combo.clear()
        for channel in channels:
            self.channel_combo.addItem(f"CH{channel}", int(channel))
        if current_channel is not None:
            self.set_channel(int(current_channel))
        self._building_channel_list = False

                
    def set_channel(self, channel: int):
        for i in range(self.channel_combo.count()):
            if self.channel_combo.itemData(i) == channel:
                self._building_channel_list = True
                self.channel_combo.setCurrentIndex(i)
                self._building_channel_list = False
                return

    def set_enabled(self, enabled: bool):
        enabled = bool(enabled)
        if self.enabled_checkbox.isChecked() != enabled:
            self.enabled_checkbox.setChecked(enabled)

    def set_min_db(self, value: float):
        self.min_db_spin.setValue(float(value))

    def set_max_db(self, value: float):
        self.max_db_spin.setValue(float(value))

