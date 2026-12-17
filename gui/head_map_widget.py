"""
head_map_widget.py

EEG counterpart of ProbeMapWidget: the same interaction model (click to
select/deselect, Shift-drag or Box Select for rectangles, rejected
channels inert, double-click to fit) and the same signals
(channelsSelected / channelsRejectedChanged), drawn as a top-down head
map instead of a probe.

Expects the probe dict produced by core.eeg.montage.build_eeg_probe_data
("layout" == "eeg"): coordinates in head-radius units * HEAD_RADIUS,
"channel_labels" for display, and "eeg"["bipolar_segments"] for the
electrode pairs of bipolar derivations.

Positions are schematic (idealized 10-10 or a user montage file), so
there are no physical axes.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtGui import QColor, QFont

from gui.probe_map_widget import ProbeMapWidget, LABEL_COLOR

OUTLINE_COLOR = (205, 205, 205, 170)
GUIDE_COLOR = (255, 255, 255, 28)
SEGMENT_COLOR = (120, 170, 255, 90)


class HeadMapWidget(ProbeMapWidget):

    def __init__(self, probe_data: dict, parent=None):
        super().__init__(probe_data, parent)

        eeg = probe_data.get("eeg", {})
        self._head_r = float(eeg.get("head_radius", 100.0))
        names = probe_data.get("channel_labels") or [str(int(c)) for c in self.channels]
        self._names = [str(n) for n in names]
        self._segments = eeg.get("bipolar_segments", {}) or {}

        self.plot_widget.hideAxis("bottom")
        self.plot_widget.hideAxis("left")
        self.plot_widget.showGrid(x=False, y=False)

        source = eeg.get("position_source", "")
        if source:
            self.plot_widget.setToolTip(f"Electrode positions: {source} (display only)")

        self._draw_head()
        self._auto_range()
        self._update_label_visibility()

    # ------------------------------------------------------------------
    # Background
    # ------------------------------------------------------------------

    def _draw_depth_grid(self):
        # The probe map's horizontal depth lines make no sense on a
        # head; the outline is drawn in _draw_head once geometry is set.
        pass

    def _add_line(self, xs, ys, color, width=1.5, z=-10, style=None):
        pen = pg.mkPen(color=color, width=width)
        if style is not None:
            pen.setStyle(style)
        item = pg.PlotCurveItem(x=np.asarray(xs, float), y=np.asarray(ys, float), pen=pen)
        item.setZValue(z)
        self.plot_widget.addItem(item)
        return item

    def _draw_head(self):
        from PyQt6.QtCore import Qt

        r = self._head_r
        t = np.linspace(0, 2 * math.pi, 241)
        self._add_line(r * np.cos(t), r * np.sin(t), OUTLINE_COLOR, width=2)

        # Nose (pointing to +y)
        self._add_line([-0.12 * r, 0.0, 0.12 * r], [0.99 * r, 1.13 * r, 0.99 * r],
                       OUTLINE_COLOR, width=2)
        # Ears
        e = np.linspace(-math.pi / 2, math.pi / 2, 40)
        self._add_line(r + 0.07 * r * np.cos(e), 0.18 * r * np.sin(e), OUTLINE_COLOR, width=2)
        self._add_line(-r - 0.07 * r * np.cos(e), 0.18 * r * np.sin(e), OUTLINE_COLOR, width=2)

        # Faint guides: midline, interaural line, 10 % ring (radius 0.8)
        dash = Qt.PenStyle.DashLine
        self._add_line([0, 0], [-r, r], GUIDE_COLOR, width=1, z=-11, style=dash)
        self._add_line([-r, r], [0, 0], GUIDE_COLOR, width=1, z=-11, style=dash)
        self._add_line(0.8 * r * np.cos(t), 0.8 * r * np.sin(t), GUIDE_COLOR, width=1,
                       z=-11, style=dash)

        # Bipolar derivations: a line between the two electrodes; the
        # clickable marker sits at the midpoint.
        for seg in self._segments.values():
            x0, y0, x1, y1 = seg
            self._add_line([x0, x1], [y0, y1], SEGMENT_COLOR, width=2, z=5)

        # Caption above the auxiliary rows (channels without a scalp position).
        aux_mask = self.ycoords < -1.05 * r
        if np.any(aux_mask):
            caption = pg.TextItem("Other channels", color=(170, 170, 170), anchor=(0.5, 1.0))
            caption.setPos(0.0, float(self.ycoords[aux_mask].max()) + 0.17 * r)
            self.plot_widget.addItem(caption)

    def _auto_range(self):
        r = getattr(self, "_head_r", 100.0)
        x_lo = min(-1.3 * r, float(self.xcoords.min()) - 0.2 * r)
        x_hi = max(1.3 * r, float(self.xcoords.max()) + 0.2 * r)
        y_lo = min(-1.15 * r, float(self.ycoords.min()) - 0.2 * r)
        y_hi = 1.25 * r
        self.view_box.setRange(xRange=(x_lo, x_hi), yRange=(y_lo, y_hi), padding=0)

    # ------------------------------------------------------------------
    # Labels: channel names, always shown (EEG montages are small)
    # ------------------------------------------------------------------

    def _update_label_visibility(self):
        names = getattr(self, "_names", None)
        if names is None:
            return      # called by the base __init__ before names exist

        show = self.labels_checkbox.isChecked()
        (x0, x1), (y0, y1) = self.view_box.viewRange()
        view_h = max(y1 - y0, 1e-6)
        zoom = max(0.6, min(3.0, (2.6 * self._head_r) / view_h))
        size = max(5.0, min(float(self.label_size_slider.maximum()),
                            self.base_font_size * zoom))

        for i in range(len(self.channels)):
            item = self._label_items[i]
            if not show:
                if item is not None:
                    item.setVisible(False)
                continue
            if item is None:
                item = pg.TextItem(text=names[i], color=LABEL_COLOR, anchor=(0.5, 1.35))
                item.setPos(float(self.xcoords[i]), float(self.ycoords[i]))
                item.setZValue(20)
                self.plot_widget.addItem(item)
                self._label_items[i] = item
            font = QFont()
            font.setPointSizeF(size)
            font.setBold(True)
            item.setFont(font)
            item.setColor(QColor(255, 255, 255, 255))
            item.setVisible(True)
